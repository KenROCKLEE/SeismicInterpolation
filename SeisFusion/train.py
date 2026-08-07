"""
Train a diffusion model on datas.
"""

import argparse
from guided_diffusion import dist_util, logger
from guided_diffusion.datasets import load_data
from guided_diffusion.resample import create_named_schedule_sampler
from guided_diffusion.script_util import (
    model_and_diffusion_defaults,
    create_model_and_diffusion,
    args_to_dict,
    add_dict_to_argparser,
)
from guided_diffusion.train_util import TrainLoop


def main():
    args = create_argparser().parse_args()

    dist_util.setup_dist()
    logger.configure(args.out_dir, log_suffix=args.log_suffix)

    logger.log("creating model and diffusion...")
    model, diffusion = create_model_and_diffusion(
        **args_to_dict(args, model_and_diffusion_defaults().keys())
    )
    model.to(dist_util.dev())
    schedule_sampler = create_named_schedule_sampler(args.schedule_sampler, diffusion)

    logger.log("creating data loader...")
    data = load_data(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        data_size=args.data_size,
        class_cond=args.class_cond,
        augment=args.augment,
    )

    logger.log("training...")
    TrainLoop(
        model=model,
        diffusion=diffusion,
        data=data,
        batch_size=args.batch_size,
        microbatch=args.microbatch,
        lr=args.lr,
        ema_rate=args.ema_rate,
        log_interval=args.log_interval,
        save_interval=args.save_interval,
        resume_checkpoint=args.resume_checkpoint,
        use_fp16=args.use_fp16,
        fp16_scale_growth=args.fp16_scale_growth,
        schedule_sampler=schedule_sampler,
        weight_decay=args.weight_decay,
        lr_anneal_steps=args.lr_anneal_steps,
        lr_warmup_steps=args.lr_warmup_steps,
        use_bnb=args.use_bnb,
        single_unet=args.single_unet,
        cond_dropout=args.cond_dropout,
        adapter_unet=args.adapter_unet,
        freeze_backbone=args.freeze_backbone,
        init_backbone=args.init_backbone,
        tta=args.tta,
        tta_keep_frac=args.tta_keep_frac,
        tta_hold=args.tta_hold,
    ).run_loop()


def create_argparser():
    defaults = dict(
        data_dir="./datasets2/iso",
        schedule_sampler="uniform",
        lr=2e-5,
        weight_decay=0.0,
        lr_anneal_steps=0,
        batch_size=1,
        microbatch=-1,
        ema_rate="0.9999",
        log_interval=20,
        save_interval=40000,
        resume_checkpoint="",
        use_fp16=False,
        fp16_scale_growth=1e-3,
        out_dir="mod3/iso",    # where checkpoints/logs are written (per-run to avoid clobber)
        log_suffix="",         # appended to log.txt/progress.csv names (use on resume to keep old logs)
        lr_warmup_steps=0,     # linear LR warmup over the first N steps (0 = off)
        use_bnb=False,         # True -> bitsandbytes 8-bit AdamW optimizer
        augment=False,         # True -> inline-flip + polarity-flip augmentation
        cond_dropout=0.0,      # CFG: prob per sample of nulling the condition (0 = off)
        freeze_backbone=False, # adapter_U de-risk: train condition encoder only (needs fp32)
        init_backbone="",      # adapter_U: load backbone from this ckpt (strict=False), fresh opt/EMA
        tta=False,             # observation-only test-time adaptation (masked-loss self-supervision)
        tta_keep_frac=0.5,     # TTA: condition on this fraction of OBSERVED traces, predict the rest
        tta_hold="random",     # TTA held-out structure: 'random' | 'consec' (band) | 'mixed'
    )
    defaults.update(model_and_diffusion_defaults())
    parser = argparse.ArgumentParser()
    add_dict_to_argparser(parser, defaults)
    return parser


if __name__ == "__main__":
    main()
