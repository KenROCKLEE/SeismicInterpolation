import copy
import functools
import os
import signal
from random import randint

import blobfile as bf
import numpy as np
import torch
import torch as th
import torch.distributed as dist
from torch.nn.parallel.distributed import DistributedDataParallel as DDP
from torch.optim import AdamW

from . import dist_util, logger
from .fp16_util import MixedPrecisionTrainer
from .nn import update_ema
from .resample import LossAwareSampler, UniformSampler

INITIAL_LOG_LOSS_SCALE = 20.0


class TrainLoop:
    def __init__(
            self,
            *,
            model,
            diffusion,
            data,
            batch_size,
            microbatch,
            lr,
            ema_rate,
            log_interval,
            save_interval,
            resume_checkpoint,
            use_fp16=False,
            fp16_scale_growth=1e-3,
            schedule_sampler=None,
            weight_decay=0.0,
            lr_anneal_steps=0,
            lr_warmup_steps=0,
            use_bnb=False,
            single_unet=False,
            cond_dropout=0.0,
            adapter_unet=False,
            freeze_backbone=False,
            init_backbone="",
            tta=False,
            tta_keep_frac=0.5,
            tta_hold="random",
    ):
        self.model = model
        self.diffusion = diffusion
        self.data = data
        self.batch_size = batch_size
        self.microbatch = microbatch if microbatch > 0 else batch_size
        self.lr = lr
        self.ema_rate = (
            [ema_rate]
            if isinstance(ema_rate, float)
            else [float(x) for x in ema_rate.split(",")]
        )
        self.log_interval = log_interval
        self.save_interval = save_interval
        self.resume_checkpoint = resume_checkpoint
        self.use_fp16 = use_fp16
        self.fp16_scale_growth = fp16_scale_growth
        self.schedule_sampler = schedule_sampler or UniformSampler(diffusion)
        self.weight_decay = weight_decay
        self.lr_anneal_steps = lr_anneal_steps
        self.lr_warmup_steps = lr_warmup_steps
        self.use_bnb = use_bnb
        self.single_unet = single_unet
        self.cond_dropout = cond_dropout   # CFG: prob of nulling the condition per sample
        self.adapter_unet = adapter_unet   # Phase 3: concat_U backbone + spatial cond encoder
        self.freeze_backbone = freeze_backbone  # ControlNet de-risk: train encoder only
        self.init_backbone = init_backbone      # load backbone weights (strict=False), fresh opt/ema
        self.tta = tta                          # observation-only test-time adaptation (masked loss)
        self.tta_keep_frac = tta_keep_frac      # TTA: condition on this fraction of OBSERVED traces
        self.tta_hold = tta_hold                # TTA held-out structure: 'random' | 'consec' | 'mixed'

        self.step = 0
        self.resume_step = 0
        self.global_batch = self.batch_size * dist.get_world_size()

        self.sync_cuda = th.cuda.is_available()

        self._load_and_sync_parameters()
        self.mp_trainer = MixedPrecisionTrainer(
            model=self.model,
            use_fp16=self.use_fp16,
            fp16_scale_growth=fp16_scale_growth,
        )

        # ControlNet-style de-risk: freeze the backbone, optimize the condition encoder
        # only. fp32 required (MixedPrecisionTrainer's flattened fp16 master params can't
        # freeze a subset). In fp32, master_params ARE the model params, so filtering by
        # requires_grad selects the encoder, and _optimize_normal skips None (frozen) grads.
        self._opt_params = self.mp_trainer.master_params
        if self.freeze_backbone:
            assert self.adapter_unet, "--freeze_backbone requires --adapter_unet"
            assert not self.use_fp16, \
                "--freeze_backbone needs fp32 (--use_fp16 False); fp16 subset-freeze unsupported"
            for p in self.model.model.parameters():
                p.requires_grad_(False)
            for p in self.model.cond_encoder.parameters():
                p.requires_grad_(True)
            self._opt_params = [p for p in self.mp_trainer.master_params if p.requires_grad]
            n_tr = sum(p.numel() for p in self._opt_params) / 1e6
            logger.log(f"freeze_backbone: optimizing condition encoder only ({n_tr:.1f}M params)")

        if self.use_bnb:
            try:
                import bitsandbytes as bnb
            except Exception as e:
                # Covers "not installed" AND "installed but broken build" (wrong CUDA
                # binary / triton mismatch). 8-bit Adam is optional — fall back to
                # plain AdamW by rerunning with --use_bnb False.
                raise ImportError(
                    f"--use_bnb True: could not import bitsandbytes "
                    f"({type(e).__name__}: {e}). It is either not installed or the "
                    f"installed build is incompatible with this torch/CUDA/triton. "
                    f"Either `pip install \"bitsandbytes==0.43.1\"` (matching cu118), "
                    f"or just rerun with --use_bnb False (plain AdamW)."
                ) from e
            self.opt = bnb.optim.AdamW8bit(
                self._opt_params, lr=self.lr, weight_decay=self.weight_decay
            )
            logger.log("optimizer: bitsandbytes AdamW8bit (8-bit)")
        else:
            self.opt = AdamW(
                self._opt_params, lr=self.lr, weight_decay=self.weight_decay
            )
        if self.resume_step:
            self._load_optimizer_state()
            # Model was resumed, either due to a restart or a checkpoint
            # being specified at the command line.
            self.ema_params = [
                self._load_ema_parameters(rate) for rate in self.ema_rate
            ]
        else:
            self.ema_params = [
                copy.deepcopy(self.mp_trainer.master_params)
                for _ in range(len(self.ema_rate))
            ]

        if th.cuda.is_available():
            self.use_ddp = True
            self.ddp_model = DDP(
                self.model,
                device_ids=[dist_util.dev()],
                output_device=dist_util.dev(),
                broadcast_buffers=False,
                bucket_cap_mb=128,
                find_unused_parameters=False,
            )
        else:
            if dist.get_world_size() > 1:
                logger.warn(
                    "Distributed training requires CUDA. "
                    "Gradients will not be synchronized properly!"
                )
            self.use_ddp = False
            self.ddp_model = self.model

    def _load_and_sync_parameters(self):
        resume_checkpoint = find_resume_checkpoint() or self.resume_checkpoint

        if resume_checkpoint:
            self.resume_step = parse_resume_step_from_filename(resume_checkpoint)
            if dist.get_rank() == 0:
                logger.log(f"loading model from checkpoint: {resume_checkpoint}...")
                self.model.load_state_dict(
                    dist_util.load_state_dict(
                        resume_checkpoint, map_location=dist_util.dev()
                    )
                )
        elif self.init_backbone:
            # adapter_U: initialize the backbone from a concat_U checkpoint (strict=False so
            # the fresh condition encoder is allowed); resume_step stays 0 -> opt + EMA start
            # fresh (EMA = copy of the initialized model, incl. zero-init encoder).
            if dist.get_rank() == 0:
                logger.log(f"init backbone from: {self.init_backbone} (strict=False; fresh encoder/opt/EMA)")
            res = self.model.load_state_dict(
                dist_util.load_state_dict(self.init_backbone, map_location=dist_util.dev()),
                strict=False,
            )
            new_params = [k for k in res.missing_keys]
            if dist.get_rank() == 0:
                logger.log(f"  backbone loaded; fresh (not-in-ckpt) params={len(new_params)}, "
                           f"unexpected={len(res.unexpected_keys)}")
                assert not res.unexpected_keys, f"unexpected keys in init_backbone: {res.unexpected_keys[:3]}"

        # dist_util.sync_params(self.model.parameters())

    def _load_ema_parameters(self, rate):
        ema_params = copy.deepcopy(self.mp_trainer.master_params)

        main_checkpoint = find_resume_checkpoint() or self.resume_checkpoint
        ema_checkpoint = find_ema_checkpoint(main_checkpoint, self.resume_step, rate)
        if ema_checkpoint:
            if dist.get_rank() == 0:
                logger.log(f"loading EMA from checkpoint: {ema_checkpoint}...")
                state_dict = dist_util.load_state_dict(
                    ema_checkpoint, map_location=dist_util.dev()
                )
                ema_params = self.mp_trainer.state_dict_to_master_params(state_dict)

        dist_util.sync_params(ema_params)
        return ema_params

    def _load_optimizer_state(self):
        main_checkpoint = find_resume_checkpoint() or self.resume_checkpoint
        opt_checkpoint = bf.join(
            bf.dirname(main_checkpoint), f"opt{self.resume_step:06}.pt"
        )
        if bf.exists(opt_checkpoint):
            logger.log(f"loading optimizer state from checkpoint: {opt_checkpoint}")
            state_dict = dist_util.load_state_dict(
                opt_checkpoint, map_location=dist_util.dev()
            )
            try:
                self.opt.load_state_dict(state_dict)
            except (ValueError, KeyError, RuntimeError) as e:
                # Optimizer state is NOT compatible across an AdamW <-> 8-bit Adam
                # swap (--use_bnb). Skip it cleanly: model + EMA weights are already
                # resumed above; we just start the optimizer moments fresh.
                logger.log(
                    f"WARNING: could not load optimizer state "
                    f"({type(e).__name__}: {e}). This is expected when switching "
                    f"AdamW <-> 8-bit Adam. Continuing with a FRESH optimizer "
                    f"(model & EMA weights are still resumed)."
                )

    def _install_sigint_handler(self):
        # Graceful Ctrl+C: first interrupt finishes the current step, saves a
        # checkpoint, then exits. A second interrupt aborts immediately.
        self._stop_requested = False
        self._prev_sigint = signal.getsignal(signal.SIGINT)

        def _handler(signum, frame):
            if self._stop_requested:
                logger.log("Second interrupt — aborting now without saving.")
                signal.signal(signal.SIGINT, self._prev_sigint)
                raise KeyboardInterrupt
            self._stop_requested = True
            logger.log(
                "Interrupt received — will save a checkpoint after the current "
                "step finishes. Press Ctrl+C again to abort immediately."
            )

        try:
            signal.signal(signal.SIGINT, _handler)
        except ValueError:
            # signal only works in the main thread; skip otherwise.
            self._stop_requested = False

    def run_loop(self):
        self._install_sigint_handler()
        while (
                not self.lr_anneal_steps
                or self.step + self.resume_step < self.lr_anneal_steps
        ):
            batch, cond = next(self.data)

            # Condition's missing pattern (mixed): ~70% random TRACE (vertical)
            # dropout of 10-90% of (inline,crossline) columns, ~30% a CONSECUTIVE
            # crossline slab (width 4..H/2) to match the consec_w8 eval. Both
            # broadcast over time. Mixed (not replaced) and RESUMED from the
            # random-only checkpoint, so the model keeps its random skill while
            # learning contiguous gaps.
            loss_mask = None
            batch_c = batch.clone()
            N, _, D, H, W = batch.shape
            if self.tta:
                # Observation-only TTA. 'observed' traces = non-zero time-columns (the
                # acquisition gap is exactly 0 in the observed-filled patches). Condition
                # on a random subset of the OBSERVED traces and restrict the loss to the
                # observed region -> the model learns the target domain's texture from its
                # own acquired traces; the missing-region truth is NEVER used.
                acq = (batch.abs().sum(dim=4, keepdim=True) > 0).float()        # (N,1,D,H,1) observed
                keep = (torch.rand(N, 1, D, H, 1) < self.tta_keep_frac).float() * acq
                if self.tta_hold in ("consec", "mixed"):
                    # hold out a CONSECUTIVE crossline band (within observed) so the model
                    # practices filling contiguous gaps, not just scattered traces. 'mixed' does
                    # random-drop OR a band per-sample (a general model for any acquisition).
                    for n in range(N):
                        if self.tta_hold == "mixed" and torch.rand(1).item() < 0.5:
                            continue                                    # keep this sample's random-drop
                        keep[n] = acq[n].clone()
                        w = int(torch.randint(4, H // 2 + 1, (1,)).item())
                        s = int(torch.randint(0, H - w + 1, (1,)).item())
                        keep[n, 0, :, s:s + w, 0] = 0.0                  # remove a band from the condition
                mask_batch = batch_c * keep
                loss_mask = acq.expand(N, 1, D, H, W).contiguous()
                logger.logkv_mean("obs_frac", float(acq.mean()))
            else:
                mask = torch.ones(N, 1, D, H, 1)
                for n in range(N):
                    if torch.rand(1).item() < 0.3:                     # consecutive crossline slab
                        w = int(torch.randint(4, H // 2 + 1, (1,)).item())
                        s = int(torch.randint(0, H - w + 1, (1,)).item())
                        mask[n, 0, :, s:s + w, 0] = 0.0
                    else:                                              # random trace dropout (10-90%)
                        frac = torch.rand(1).item() * 0.8 + 0.1
                        mask[n, 0, :, :, 0] = (torch.rand(D, H) > frac).float()
                mask_batch = batch_c * mask
                logger.logkv_mean("miss_frac", float((1.0 - mask).mean()))

                if self.single_unet or self.adapter_unet:
                    # concat_U / adapter_U also need the keep-mask as an input channel. Expand
                    # it over the time axis to (N,1,D,H,W) and route it via model_kwargs;
                    # forward_backward slices [i:i+mb] and moves it to the device, and
                    # training_losses forwards **model_kwargs into the model's forward.
                    cond = dict(cond)
                    cond["mask"] = mask.expand(N, 1, D, H, W).contiguous()

                # CFG condition-dropout: with prob cond_dropout, NULL a sample's condition
                # (observed traces -> 0) AND its keep-mask channel -> 0 ("nothing known"),
                # so the model learns an unconditional mode usable at inference via cfg_scale.
                if self.cond_dropout > 0.0:
                    drop = torch.rand(N) < self.cond_dropout
                    if drop.any():
                        mask_batch[drop] = 0.0
                        if self.single_unet or self.adapter_unet:
                            cond["mask"][drop] = 0.0
                    logger.logkv_mean("cond_drop_frac", float(drop.float().mean()))

            self.run_step(batch, mask_batch, cond, loss_mask)
            if self.step % self.log_interval == 0:
                logger.dumpkvs()
            if self.step % self.save_interval == 0:
                self.save()
                # Run for a finite amount of time in integration tests.
                if os.environ.get("DIFFUSION_TRAINING_TEST", "") and self.step > 0:
                    return
            if self._stop_requested:
                logger.log("Graceful stop: saving checkpoint before exit...")
                self.save()
                break
            self.step += 1
        # Save the last checkpoint if it wasn't already saved.
        if not self._stop_requested and (self.step - 1) % self.save_interval != 0:
            self.save()

    def run_step(self, batch, mask_batch, cond, loss_mask=None):
        self.forward_backward(batch, mask_batch, cond, loss_mask)
        took_step = self.mp_trainer.optimize(self.opt)
        if took_step:
            self._update_ema()
        self._anneal_lr()
        self.log_step()

    def forward_backward(self, batch, mask_batch, cond, loss_mask=None):
        self.mp_trainer.zero_grad()
        for i in range(0, batch.shape[0], self.microbatch):
            micro = batch[i: i + self.microbatch].to(dist_util.dev())
            micro_mask = mask_batch[i: i + self.microbatch].to(dist_util.dev())
            micro_cond = {
                k: v[i: i + self.microbatch].to(dist_util.dev())
                for k, v in cond.items()
            }
            micro_loss_mask = (loss_mask[i: i + self.microbatch].to(dist_util.dev())
                               if loss_mask is not None else None)
            last_batch = (i + self.microbatch) >= batch.shape[0]
            t, weights = self.schedule_sampler.sample(micro.shape[0], dist_util.dev())

            compute_losses = functools.partial(
                self.diffusion.training_losses,
                self.ddp_model,
                micro,
                t,
                condition=micro_mask,  # 传入condition
                model_kwargs=micro_cond,
                loss_mask=micro_loss_mask,
            )

            if last_batch or not self.use_ddp:
                losses = compute_losses()
            else:
                with self.ddp_model.no_sync():
                    losses = compute_losses()

            if isinstance(self.schedule_sampler, LossAwareSampler):
                self.schedule_sampler.update_with_local_losses(
                    t, losses["loss"].detach()
                )

            loss = (losses["loss"] * weights).mean()
            log_loss_dict(
                self.diffusion, t, {k: v * weights for k, v in losses.items()}
            )
            self.mp_trainer.backward(loss)

    def _update_ema(self):
        for rate, params in zip(self.ema_rate, self.ema_params):
            update_ema(params, self.mp_trainer.master_params, rate=rate)

    def _anneal_lr(self):
        step = self.step + self.resume_step
        # Linear warmup over the first lr_warmup_steps, ramping lr/100 -> lr, then
        # hand off to the existing anneal (a no-op when lr_anneal_steps=0).
        # Resume-aware: a run resumed past the warmup window is already at full lr
        # and won't re-warm. When lr_warmup_steps=0 the whole block is skipped, so
        # the old recipe reproduces exactly.
        if self.lr_warmup_steps and step < self.lr_warmup_steps:
            warm = step / self.lr_warmup_steps            # 0 at step 0 -> lr/100
            lr = self.lr * (0.01 + 0.99 * warm)
            for param_group in self.opt.param_groups:
                param_group["lr"] = lr
            return
        if not self.lr_anneal_steps:
            return
        frac_done = step / self.lr_anneal_steps
        lr = self.lr * (1 - frac_done)
        for param_group in self.opt.param_groups:
            param_group["lr"] = lr

    def log_step(self):
        logger.logkv("step", self.step + self.resume_step)
        logger.logkv("samples", (self.step + self.resume_step + 1) * self.global_batch)

    def save(self):
        def save_checkpoint(rate, params):
            state_dict = self.mp_trainer.master_params_to_state_dict(params)
            if dist.get_rank() == 0:
                logger.log(f"saving model {rate}...")
                if not rate:
                    filename = f"model{(self.step + self.resume_step):06d}.pt"
                else:
                    filename = f"ema_{rate}_{(self.step + self.resume_step):06d}.pt"
                with bf.BlobFile(bf.join(get_blob_logdir(), filename), "wb") as f:
                    th.save(state_dict, f)

        save_checkpoint(0, self.mp_trainer.master_params)
        for rate, params in zip(self.ema_rate, self.ema_params):
            save_checkpoint(rate, params)

        if dist.get_rank() == 0:
            with bf.BlobFile(
                    bf.join(get_blob_logdir(), f"opt{(self.step + self.resume_step):06d}.pt"),
                    "wb",
            ) as f:
                th.save(self.opt.state_dict(), f)

        dist.barrier()


def parse_resume_step_from_filename(filename):
    """
    Parse filenames of the form path/to/modelNNNNNN.pt, where NNNNNN is the
    checkpoint's number of steps.
    """
    split = filename.split("model")
    if len(split) < 2:
        return 0
    split1 = split[-1].split(".")[0]
    try:
        return int(split1)
    except ValueError:
        return 0


def get_blob_logdir():
    # You can change this to be a separate path to save checkpoints to
    # a blobstore or some external drive.
    return logger.get_dir()


def find_resume_checkpoint():
    # On your infrastructure, you may want to override this to automatically
    # discover the latest checkpoint on your blob storage, etc.
    return None


def find_ema_checkpoint(main_checkpoint, step, rate):
    if main_checkpoint is None:
        return None
    filename = f"ema_{rate}_{(step):06d}.pt"
    path = bf.join(bf.dirname(main_checkpoint), filename)
    if bf.exists(path):
        return path
    return None


def log_loss_dict(diffusion, ts, losses):
    for key, values in losses.items():
        logger.logkv_mean(key, values.mean().item())
        # Log the quantiles (four quartiles, in particular).
        for sub_t, sub_loss in zip(ts.cpu().numpy(), values.detach().cpu().numpy()):
            quartile = int(4 * sub_t / diffusion.num_timesteps)
            logger.logkv_mean(f"{key}_q{quartile}", sub_loss)
