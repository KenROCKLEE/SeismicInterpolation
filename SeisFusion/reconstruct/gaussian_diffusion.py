"""
This code started out as a PyTorch port of Ho et al's diffusion models:
https://github.com/hojonathanho/diffusion/blob/1e0dceb3b3495bbe19116a5e1b3596cd0706c543/diffusion_tf/diffusion_utils_2.py

Docstrings have been added, as well as DDIM sampling and a new collection of beta schedules.
"""

import enum
import math

import numpy as np
import torch as th

from collections import defaultdict

from reconstruct.scheduler import get_schedule_jump


def get_named_beta_schedule(schedule_name, num_diffusion_timesteps, use_scale):
    """
    Get a pre-defined beta schedule for the given name.

    The beta schedule library consists of beta schedules which remain similar
    in the limit of num_diffusion_timesteps.
    Beta schedules may be added, but should not be removed or changed once
    they are committed to maintain backwards compatibility.
    """
    if schedule_name == "linear":
        # Linear schedule from Ho et al, extended to work for any number of
        # diffusion steps.

        if use_scale:
            scale = 1000 / num_diffusion_timesteps
        else:
            scale = 1

        beta_start = scale * 0.0001
        beta_end = scale * 0.02
        return np.linspace(
            beta_start, beta_end, num_diffusion_timesteps, dtype=np.float64
        )
    elif schedule_name == "cosine":
        return betas_for_alpha_bar(
            num_diffusion_timesteps,
            lambda t: math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2,
        )


def betas_for_alpha_bar(num_diffusion_timesteps, alpha_bar, max_beta=0.999):
    """
    Create a beta schedule that discretizes the given alpha_t_bar function,
    which defines the cumulative product of (1-beta) over time from t = [0,1].

    :param num_diffusion_timesteps: the number of betas to produce.
    :param alpha_bar: a lambda that takes an argument t from 0 to 1 and
                      produces the cumulative product of (1-beta) up to that
                      part of the diffusion process.
    :param max_beta: the maximum beta to use; use values lower than 1 to
                     prevent singularities.
    """
    betas = []
    for i in range(num_diffusion_timesteps):
        t1 = i / num_diffusion_timesteps
        t2 = (i + 1) / num_diffusion_timesteps
        betas.append(min(1 - alpha_bar(t2) / alpha_bar(t1), max_beta))
    return np.array(betas)


class ModelMeanType(enum.Enum):
    """
    Which type of output the model predicts.
    """

    PREVIOUS_X = enum.auto()  # the model predicts x_{t-1}
    START_X = enum.auto()  # the model predicts x_0
    EPSILON = enum.auto()  # the model predicts epsilon


class ModelVarType(enum.Enum):
    """
    What is used as the model's output variance.

    The LEARNED_RANGE option has been added to allow the model to predict
    values between FIXED_SMALL and FIXED_LARGE, making its job easier.
    """

    LEARNED = enum.auto()
    FIXED_SMALL = enum.auto()
    FIXED_LARGE = enum.auto()
    LEARNED_RANGE = enum.auto()


class LossType(enum.Enum):
    MSE = enum.auto()  # use raw MSE loss (and KL when learning variances)
    RESCALED_MSE = (
        enum.auto()
    )  # use raw MSE loss (with RESCALED_KL when learning variances)
    KL = enum.auto()  # use the variational lower-bound
    RESCALED_KL = enum.auto()  # like KL, but rescale to estimate the full VLB

    def is_vb(self):
        return self == LossType.KL or self == LossType.RESCALED_KL


class GaussianDiffusion:
    """
    Utilities for training and sampling diffusion models.

    Ported directly from here, and then adapted over time to further experimentation.
    https://github.com/hojonathanho/diffusion/blob/1e0dceb3b3495bbe19116a5e1b3596cd0706c543/diffusion_tf/diffusion_utils_2.py#L42

    :param betas: a 1-D numpy array of betas for each diffusion timestep,
                  starting at T and going to 1.
    :param model_mean_type: a ModelMeanType determining what the model outputs.
    :param model_var_type: a ModelVarType determining how variance is output.
    :param loss_type: a LossType determining the loss function to use.
    :param rescale_timesteps: if True, pass floating point timesteps into the
                              model so that they are always scaled like in the
                              original paper (0 to 1000).
    """

    def __init__(
            self,
            *,
            betas,
            model_mean_type,
            model_var_type,
            loss_type,
            rescale_timesteps=False,
            conf=None
    ):
        self.model_mean_type = model_mean_type
        self.model_var_type = model_var_type
        self.loss_type = loss_type
        self.rescale_timesteps = rescale_timesteps

        self.conf = conf

        # Use float64 for accuracy.
        betas = np.array(betas, dtype=np.float64)
        self.betas = betas
        assert len(betas.shape) == 1, "betas must be 1-D"
        assert (betas > 0).all() and (betas <= 1).all()

        self.num_timesteps = int(betas.shape[0])

        alphas = 1.0 - betas
        self.alphas_cumprod = np.cumprod(alphas, axis=0)
        self.alphas_cumprod_prev = np.append(1.0, self.alphas_cumprod[:-1])
        self.alphas_cumprod_prev_prev = np.append(
            1.0, self.alphas_cumprod_prev[:-1])

        self.alphas_cumprod_next = np.append(self.alphas_cumprod[1:], 0.0)

        assert self.alphas_cumprod_prev.shape == (self.num_timesteps,)

        self.sqrt_alphas_cumprod = np.sqrt(self.alphas_cumprod)
        self.sqrt_alphas_cumprod_prev = np.sqrt(self.alphas_cumprod_prev)
        self.sqrt_one_minus_alphas_cumprod = np.sqrt(1.0 - self.alphas_cumprod)
        self.log_one_minus_alphas_cumprod = np.log(1.0 - self.alphas_cumprod)
        self.sqrt_recip_alphas_cumprod = np.sqrt(1.0 / self.alphas_cumprod)
        self.sqrt_recipm1_alphas_cumprod = np.sqrt(
            1.0 / self.alphas_cumprod - 1)

        self.posterior_variance = (
                betas * (1.0 - self.alphas_cumprod_prev) /
                (1.0 - self.alphas_cumprod)
        )
        self.posterior_log_variance_clipped = np.log(
            np.append(self.posterior_variance[1], self.posterior_variance[1:])
        )
        self.posterior_mean_coef1 = (
                betas * np.sqrt(self.alphas_cumprod_prev) /
                (1.0 - self.alphas_cumprod)
        )
        self.posterior_mean_coef2 = (
                (1.0 - self.alphas_cumprod_prev)
                * np.sqrt(alphas)
                / (1.0 - self.alphas_cumprod)
        )

    def _observability_weight(self, mask, wmin=0.5, gamma=1.0, dref=4.0,
                              mode="distance", const=None, rng=None):
        """Observability-Adaptive Resampling (OAR) weight for the RePaint jump (see _undo).

        Per-voxel resample intensity set by distance to the nearest OBSERVED (known) trace:
        w in [wmin, 1], ~wmin at/near observed columns and ->1 in the interior of a wide gap
        (far from any recorded trace), so resampling concentrates where the reconstruction is
        least constrained. mask = gt_keep_mask (1=known, 0=missing), shape (N,1,D,H,W); a trace
        is a full time-column at one (inline=D, crossline=H), so distance is computed on the
        (D,H) face and broadcast over time. Returns (N,1,D,H,1). Only called when the
        obs_resample flag is on -> off leaves _undo bit-identical.

        `mode` controls the SPATIAL pattern of w (the "is the gain spatial or just less
        re-noise?" ablation). All modes keep the same NFE and leave the final projection exact:
          'distance' (default) = original OAR distance ramp -> byte-identical to before.
          'const'    = w == `const` everywhere (uniform_scaled): a uniform re-noise cut with NO
                       spatial structure -> isolates "less re-noise" from "where".
          'permuted' = the distance-w multiset shuffled over MISSING voxels (via `rng`): the
                       SAME total re-noise variance, spatial structure destroyed.
          'inverted' = ramp flipped (full re-noise next to data, weak inside gaps): the opposite
                       spatial hypothesis, a sanity control.
          'scaled'   = distance ramp rescaled so its MEAN re-noise over MISSING voxels == `const`:
                       keeps OAR's spatial STRUCTURE at a matched low average (the fair-OAR test).
        """
        m = mask.detach().to("cpu").numpy()
        face = (m > 0.5).any(axis=4)[:, 0]                 # (N,D,H): column known anywhere in time
        try:
            from scipy.ndimage import distance_transform_edt as _edt
            dist = lambda f: _edt(~f).astype(np.float32)   # 0 at known, grows into the gap
        except Exception:                                  # scipy-free fallback (patches are tiny)
            dist = self._cheb_dist_to_known
        if mode in ("const", "scaled") and const is None:
            raise ValueError(f"obs_resample_mode={mode!r} requires obs_resample_const")
        w = np.empty(face.shape, dtype=np.float32)
        for n in range(face.shape[0]):
            f = face[n].astype(bool)
            if f.any():
                wn = np.clip(dist(f) / max(float(dref), 1e-6), 0.0, 1.0) ** float(gamma)
            else:
                wn = np.ones(f.shape, dtype=np.float32)    # nothing observed -> full resampling
            wd = float(wmin) + (1.0 - float(wmin)) * wn    # distance weight in [wmin, 1]
            if mode == "distance":
                w[n] = wd
            elif mode == "const":
                w[n] = np.float32(const)                   # uniform_scaled: w == c everywhere
            elif mode == "inverted":
                w[n] = float(wmin) + (1.0 - float(wmin)) * (1.0 - wn)
            elif mode == "permuted":
                miss = ~f
                vals = wd[miss].copy()
                (rng if rng is not None else np.random).shuffle(vals)  # same multiset, no structure
                wp = wd.copy(); wp[miss] = vals; w[n] = wp
            elif mode == "scaled":
                miss = ~f                                  # fair-OAR: keep distance STRUCTURE but
                mu = float(wd[miss].mean()) if miss.any() else 1.0   # rescale mean re-noise -> const
                w[n] = np.clip(wd * (float(const) / max(mu, 1e-6)), 0.0, 1.0)
            else:
                raise ValueError(f"unknown obs_resample_mode {mode!r}")
        return th.from_numpy(w).to(mask.device)[:, None, :, :, None]   # (N,1,D,H,1)

    @staticmethod
    def _cheb_dist_to_known(face):
        """Chebyshev distance from each cell to the nearest True (known) cell; 0 at known.
        Brute force over known cells; patches are tiny (D,H ~ 16x32) so this is cheap."""
        D, H = face.shape
        known = np.argwhere(face)
        out = np.zeros((D, H), dtype=np.float32)
        if known.size == 0:
            return out
        for i in range(D):
            for j in range(H):
                if not face[i, j]:
                    out[i, j] = float(np.max(np.abs(known - (i, j)), axis=1).min())
        return out

    def undo(self, image_before_step, img_after_model, est_x_0, t, debug=False):
        return self._undo(img_after_model, t)

    def _undo(self, img_out, t):
        beta = _extract_into_tensor(self.betas, t, img_out.shape)

        w = getattr(self, "_obs_w", None)
        if w is not None:                                  # OAR: observability-adaptive resample
            beta = beta * w

        img_in_est = th.sqrt(1 - beta) * img_out + \
                     th.sqrt(beta) * th.randn_like(img_out)

        return img_in_est

    def q_posterior_mean_variance(self, x_start, x_t, t):
        """
        Compute the mean and variance of the diffusion posterior:

            q(x_{t-1} | x_t, x_0)

        """
        assert x_start.shape == x_t.shape
        posterior_mean = (
                _extract_into_tensor(self.posterior_mean_coef1,
                                     t, x_t.shape) * x_start
                + _extract_into_tensor(self.posterior_mean_coef2,
                                       t, x_t.shape) * x_t
        )
        posterior_variance = _extract_into_tensor(
            self.posterior_variance, t, x_t.shape)
        posterior_log_variance_clipped = _extract_into_tensor(
            self.posterior_log_variance_clipped, t, x_t.shape
        )
        assert (
                posterior_mean.shape[0]
                == posterior_variance.shape[0]
                == posterior_log_variance_clipped.shape[0]
                == x_start.shape[0]
        )
        return posterior_mean, posterior_variance, posterior_log_variance_clipped

    def p_mean_variance(
            self, model, x, t, x_start, clip_denoised=True, denoised_fn=None, model_kwargs=None
    ):
        """
        Apply the model to get p(x_{t-1} | x_t), as well as a prediction of
        the initial x, x_0.

        :param model: the model, which takes a signal and a batch of timesteps
                      as input.
        :param x: the [N x C x ...] tensor at time t.
        :param t: a 1-D Tensor of timesteps.
        :param clip_denoised: if True, clip the denoised signal into [-1, 1].
        :param denoised_fn: if not None, a function which applies to the
            x_start prediction before it is used to sample. Applies before
            clip_denoised.
        :param model_kwargs: if not None, a dict of extra keyword arguments to
            pass to the model. This can be used for conditioning.
        :return: a dict with the following keys:
                 - 'mean': the model mean output.
                 - 'variance': the model variance output.
                 - 'log_variance': the log of 'variance'.
                 - 'pred_xstart': the prediction for x_0.
        """
        if model_kwargs is None:
            model_kwargs = {}

        B, C = x.shape[:2]
        assert t.shape == (B,)

        cfg_w = getattr(self, "_cfg_scale", 1.0)
        if cfg_w != 1.0:
            # classifier-free guidance: eps = eps_u + w*(eps_c - eps_u); variance from
            # the CONDITIONAL forward. Unconditional forward nulls the condition (x_start=0)
            # and the keep-mask channel (-> "nothing known"). w=1.0 -> single forward.
            out_c = model(x, self._scale_timesteps(t), x_start, **model_kwargs)
            uncond_kwargs = dict(model_kwargs)
            if uncond_kwargs.get("gt_keep_mask") is not None:
                uncond_kwargs["gt_keep_mask"] = th.zeros_like(uncond_kwargs["gt_keep_mask"])
            out_u = model(x, self._scale_timesteps(t), th.zeros_like(x_start), **uncond_kwargs)
            eps = out_u[:, :C] + cfg_w * (out_c[:, :C] - out_u[:, :C])
            model_output = th.cat([eps, out_c[:, C:]], dim=1)
        else:
            model_output = model(x, self._scale_timesteps(t), x_start, **model_kwargs)

        assert model_output.shape == (B, C * 2, *x.shape[2:])
        model_output, model_var_values = th.split(model_output, C, dim=1)

        if self.model_var_type == ModelVarType.LEARNED:
            model_log_variance = model_var_values
            model_variance = th.exp(model_log_variance)
        else:
            min_log = _extract_into_tensor(
                self.posterior_log_variance_clipped, t, x.shape
            )
            max_log = _extract_into_tensor(np.log(self.betas), t, x.shape)
            frac = (model_var_values + 1) / 2
            model_log_variance = frac * max_log + (1 - frac) * min_log
            model_variance = th.exp(model_log_variance)

        def process_xstart(x):
            if denoised_fn is not None:
                x = denoised_fn(x)
            if clip_denoised:
                return x.clamp(-1, 1)
            return x

        if self.model_mean_type == ModelMeanType.PREVIOUS_X:
            pred_xstart = process_xstart(
                self._predict_xstart_from_xprev(x_t=x, t=t, xprev=model_output)
            )
            model_mean = model_output
        elif self.model_mean_type in [ModelMeanType.START_X, ModelMeanType.EPSILON]:
            if self.model_mean_type == ModelMeanType.START_X:
                pred_xstart = process_xstart(model_output)
            else:
                pred_xstart = process_xstart(
                    self._predict_xstart_from_eps(x_t=x, t=t, eps=model_output)
                )
            # x0-space data-consistency projection (DDNM). For a binary trace mask A=diag(m),
            # A^dagger = A, so the null-space update reduces to: pin the CLEAN known traces in
            # x0-space and keep the model's prediction in the gap. (RePaint instead pins a NOISY
            # known in x_t-space.) gt = masked observation (known=true, gap=0). Applied BEFORE the
            # posterior mean so DDPM/DDIM/dpmpp all consume the projected x0. Flag off -> unchanged.
            if self.conf is not None and self.conf.get("x0_proj", False):
                gkm = model_kwargs.get("gt_keep_mask")
                gtv = model_kwargs.get("gt")
                if gkm is not None and gtv is not None:
                    pred_xstart = gkm * gtv + (1.0 - gkm) * pred_xstart
            model_mean, _, _ = self.q_posterior_mean_variance(
                x_start=pred_xstart, x_t=x, t=t
            )
        else:
            raise NotImplementedError(self.model_mean_type)

        assert (
                model_mean.shape == model_log_variance.shape == pred_xstart.shape == x.shape
        )

        return {
            "mean": model_mean,
            "variance": model_variance,
            "log_variance": model_log_variance,
            "pred_xstart": pred_xstart,
        }

    def _predict_xstart_from_eps(self, x_t, t, eps):
        assert x_t.shape == eps.shape
        return (
                _extract_into_tensor(
                    self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t
                - _extract_into_tensor(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape) * eps
        )

    def _predict_eps_from_xstart(self, x_t, t, pred_xstart):
        return (
                _extract_into_tensor(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t
                - pred_xstart
        ) / _extract_into_tensor(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape)

    def condition_mean(self, cond_fn, p_mean_var, x, t, model_kwargs=None):
        """
        Compute the mean for the previous step, given a function cond_fn that
        computes the gradient of a conditional log probability with respect to
        x. In particular, cond_fn computes grad(log(p(y|x))), and we want to
        condition on y.

        This uses the conditioning strategy from Sohl-Dickstein et al. (2015).
        """

        gradient = cond_fn(x, self._scale_timesteps(t), **model_kwargs)

        new_mean = (
                p_mean_var["mean"].float() + p_mean_var["variance"] *
                gradient.float()
        )
        return new_mean

    def p_sample(
            self,
            model,
            x,
            t,
            clip_denoised=True,
            denoised_fn=None,
            cond_fn=None,
            model_kwargs=None,
            conf=None,
            meas_fn=None,
            pred_xstart=None,
            idx_wall=-1
    ):
        """
        Sample x_{t-1} from the model at the given timestep.

        :param model: the model to sample from.
        :param x: the current tensor at x_{t-1}.
        :param t: the value of t, starting at 0 for the first diffusion step.
        :param clip_denoised: if True, clip the x_start prediction to [-1, 1].
        :param denoised_fn: if not None, a function which applies to the
            x_start prediction before it is used to sample.
        :param cond_fn: if not None, this is a gradient function that acts
                        similarly to the model.
        :param model_kwargs: if not None, a dict of extra keyword arguments to
            pass to the model. This can be used for conditioning.
        :return: a dict containing the following keys:
                 - 'sample': a random sample from the model.
                 - 'pred_xstart': a prediction of x_0.
        """
        noise = th.randn_like(x)

        if conf.inpa_inj_sched_prev:

            if pred_xstart is not None:
                gt_keep_mask = model_kwargs.get('gt_keep_mask')
                if gt_keep_mask is None:
                    gt_keep_mask = conf.get_inpa_mask(x)

                gt = model_kwargs['gt']

                alpha_cumprod = _extract_into_tensor(
                    self.alphas_cumprod, t, x.shape)

                if conf.inpa_inj_sched_prev_cumnoise:
                    weighed_gt = self.get_gt_noised(gt, int(t[0].item()))
                else:
                    gt_weight = th.sqrt(alpha_cumprod)
                    gt_part = gt_weight * gt

                    noise_weight = th.sqrt((1 - alpha_cumprod))
                    noise_part = noise_weight * th.randn_like(x)

                    weighed_gt = gt_part + noise_part

                x = (
                        gt_keep_mask * (
                    weighed_gt
                )
                        +
                        (1 - gt_keep_mask) * (
                            x
                        )
                )

        xstart = model_kwargs['gt']
        out = self.p_mean_variance(
            model,
            x,
            t,
            x_start=xstart,
            clip_denoised=clip_denoised,
            denoised_fn=denoised_fn,
            model_kwargs=model_kwargs,
        )

        nonzero_mask = (
            (t != 0).float().view(-1, *([1] * (len(x.shape) - 1)))
        )

        if cond_fn is not None:
            out["mean"] = self.condition_mean(
                cond_fn, out, x, t, model_kwargs=model_kwargs
            )

        sample = out["mean"] + nonzero_mask * \
                 th.exp(0.5 * out["log_variance"]) * noise

        result = {"sample": sample,
                  "pred_xstart": out["pred_xstart"], 'gt': model_kwargs.get('gt')}

        return result

    def ddim_sample(
            self,
            model,
            x,
            t,
            clip_denoised=True,
            denoised_fn=None,
            cond_fn=None,
            model_kwargs=None,
            conf=None,
            meas_fn=None,
            pred_xstart=None,
            idx_wall=-1,
            eta=0.0,
    ):
        """
        One DDIM reverse step (eta=0 -> deterministic) with the SAME RePaint
        hard-consistency injection as p_sample (known region pinned to noised GT).
        Drop-in replacement for p_sample in the sampling loop.
        """
        # --- RePaint injection: pin known region to (noised) GT (identical to p_sample) ---
        if conf.inpa_inj_sched_prev:
            if pred_xstart is not None:
                gt_keep_mask = model_kwargs.get('gt_keep_mask')
                if gt_keep_mask is None:
                    gt_keep_mask = conf.get_inpa_mask(x)
                gt = model_kwargs['gt']
                alpha_cumprod = _extract_into_tensor(self.alphas_cumprod, t, x.shape)
                if conf.inpa_inj_sched_prev_cumnoise:
                    weighed_gt = self.get_gt_noised(gt, int(t[0].item()))
                else:
                    gt_part = th.sqrt(alpha_cumprod) * gt
                    noise_part = th.sqrt(1 - alpha_cumprod) * th.randn_like(x)
                    weighed_gt = gt_part + noise_part
                x = gt_keep_mask * weighed_gt + (1 - gt_keep_mask) * x

        if cond_fn is not None:
            raise NotImplementedError("classifier guidance not wired for the DDIM path")

        out = self.p_mean_variance(
            model, x, t, x_start=model_kwargs['gt'],
            clip_denoised=clip_denoised, denoised_fn=denoised_fn, model_kwargs=model_kwargs,
        )

        # --- DDIM update ---
        eps = self._predict_eps_from_xstart(x, t, out["pred_xstart"])
        alpha_bar = _extract_into_tensor(self.alphas_cumprod, t, x.shape)
        alpha_bar_prev = _extract_into_tensor(self.alphas_cumprod_prev, t, x.shape)
        sigma = (eta * th.sqrt((1 - alpha_bar_prev) / (1 - alpha_bar))
                 * th.sqrt(1 - alpha_bar / alpha_bar_prev))
        mean_pred = (out["pred_xstart"] * th.sqrt(alpha_bar_prev)
                     + th.sqrt(1 - alpha_bar_prev - sigma ** 2) * eps)
        nonzero_mask = (t != 0).float().view(-1, *([1] * (len(x.shape) - 1)))
        sample = mean_pred + nonzero_mask * sigma * th.randn_like(x)

        return {"sample": sample, "pred_xstart": out["pred_xstart"], 'gt': model_kwargs.get('gt')}

    def ddim_sample_loop(self, model, shape, **kwargs):
        """RePaint reconstruction with DDIM reverse steps. Same signature as p_sample_loop."""
        kwargs.pop("reverse_fn", None)
        return self.p_sample_loop(model, shape, reverse_fn=self.ddim_sample, **kwargs)

    def plms_reverse(
            self, model, x, t, clip_denoised=True, denoised_fn=None, cond_fn=None,
            model_kwargs=None, conf=None, meas_fn=None, pred_xstart=None, idx_wall=-1, eta=0.0,
    ):
        """One PLMS (Pseudo Linear Multi-Step / PNDM) reverse step: a variable-order
        Adams-Bashforth multistep on the eps prediction, then the DDIM(eta=0) transfer with the
        combined eps. Carries the SAME RePaint hard-consistency injection as ddim_sample. The eps
        history (self._plms_ets) is reset at every forward resampling jump (see the undo branch)."""
        # --- RePaint injection (identical to ddim_sample) ---
        if conf.inpa_inj_sched_prev and pred_xstart is not None:
            gt_keep_mask = model_kwargs.get('gt_keep_mask')
            if gt_keep_mask is None:
                gt_keep_mask = conf.get_inpa_mask(x)
            gt = model_kwargs['gt']
            alpha_cumprod = _extract_into_tensor(self.alphas_cumprod, t, x.shape)
            if conf.inpa_inj_sched_prev_cumnoise:
                weighed_gt = self.get_gt_noised(gt, int(t[0].item()))
            else:
                weighed_gt = th.sqrt(alpha_cumprod) * gt + th.sqrt(1 - alpha_cumprod) * th.randn_like(x)
            x = gt_keep_mask * weighed_gt + (1 - gt_keep_mask) * x

        out = self.p_mean_variance(model, x, t, x_start=model_kwargs['gt'],
                                   clip_denoised=clip_denoised, denoised_fn=denoised_fn,
                                   model_kwargs=model_kwargs)
        eps = self._predict_eps_from_xstart(x, t, out["pred_xstart"])

        # variable-order Adams-Bashforth on eps (order 1 on the first step == DDIM, up to 4)
        ets = getattr(self, "_plms_ets", None)
        if ets is None:
            ets = self._plms_ets = []
        ets.append(eps)
        if len(ets) == 1:
            e_p = ets[-1]
        elif len(ets) == 2:
            e_p = (3 * ets[-1] - ets[-2]) / 2
        elif len(ets) == 3:
            e_p = (23 * ets[-1] - 16 * ets[-2] + 5 * ets[-3]) / 12
        else:
            e_p = (55 * ets[-1] - 59 * ets[-2] + 37 * ets[-3] - 9 * ets[-4]) / 24
            del ets[0]

        abar = _extract_into_tensor(self.alphas_cumprod, t, x.shape)
        abar_prev = _extract_into_tensor(self.alphas_cumprod_prev, t, x.shape)
        x0_p = (x - th.sqrt(1 - abar) * e_p) / th.sqrt(abar)         # x0 from the combined eps
        sample = x0_p * th.sqrt(abar_prev) + th.sqrt(1 - abar_prev) * e_p
        return {"sample": sample, "pred_xstart": out["pred_xstart"], 'gt': model_kwargs.get('gt')}

    def plms_sample_loop(self, model, shape, **kwargs):
        """PLMS reconstruction: p_sample_loop with the PLMS reverse step. Eps history reset here
        and at every forward resampling jump so the multistep never uses stale/cross-jump history."""
        kwargs.pop("reverse_fn", None)
        self._plms_active = True
        self._plms_ets = []
        try:
            return self.p_sample_loop(model, shape, reverse_fn=self.plms_reverse, **kwargs)
        finally:
            self._plms_active = False
            self._plms_ets = []

    def _langevin_correct(self, model, x, t, model_kwargs, conf):
        """S2: LanPaint-style Langevin/BiG corrector (inference-only). Runs `lan_inner` overdamped
        Langevin steps at the FIXED noise level t, letting the gap harmonize with the known region.
        The known region uses the Bidirectional-Guided (BiG) score (LanPaint Eq.12):
            g_known = (1+lambda)*(sqrt(abar)*y_obs - x)/(1-abar)  -  lambda*score
        (lambda=0 -> pull toward the observed only = RePaint-like; lambda>0 -> bidirectional
        feedback that escapes the local optima large DDIM steps create). The gap uses the model
        score. Step size uses Song et al.'s SNR-controlled rule (stable across noise levels).
        lan_inner<=0 -> no-op (bit-identical). Known-region error stays 0 via the final projection.
        """
        n = int(conf.get("lan_inner", 0) or 0)
        if n <= 0:
            return x
        lam = float(conf.get("lan_lambda", 0.0))
        r = float(conf.get("lan_snr", 0.15))
        gkm = model_kwargs.get("gt_keep_mask")
        gtv = model_kwargs.get("gt")
        abar = _extract_into_tensor(self.alphas_cumprod, t, x.shape)
        one_m = (1.0 - abar).clamp(min=1e-8)
        sqrt_ab = th.sqrt(abar)
        for _ in range(n):
            out = self.p_mean_variance(model, x, t, x_start=model_kwargs["gt"],
                                       clip_denoised=False, model_kwargs=model_kwargs)
            eps = self._predict_eps_from_xstart(x, t, out["pred_xstart"])
            score = -eps / th.sqrt(one_m)
            if gkm is not None and gtv is not None:
                score_obs = (sqrt_ab * gtv - x) / one_m
                g = gkm * ((1.0 + lam) * score_obs - lam * score) + (1.0 - gkm) * score
            else:
                g = score
            noise = th.randn_like(x)
            flat = lambda v: v.reshape(v.shape[0], -1).norm(dim=1).view(-1, *([1] * (x.ndim - 1)))
            step = 2.0 * (r * flat(noise) / (flat(g) + 1e-12)) ** 2
            x = x + step * g + th.sqrt(2.0 * step) * noise
        return x

    def dpmpp_reverse(
            self,
            model,
            x,
            t,
            clip_denoised=True,
            denoised_fn=None,
            cond_fn=None,
            model_kwargs=None,
            conf=None,
            meas_fn=None,
            pred_xstart=None,
            idx_wall=-1,
    ):
        """
        One DPM-Solver++ (data-prediction, multistep order<=2) reverse step, with the
        SAME RePaint x_t injection as ddim_sample so it composes with resampling.

        DPM-Solver++ is an x0-solver; p_mean_variance already returns pred_xstart (x0)
        with eps-extraction / learn_sigma split / clip / CFG handled, so we consume it
        directly. Multistep history (previous x0 and its log-SNR) lives on self and is
        RESET at every resampling forward-jump (see p_sample_loop_progressive) so the
        2nd-order term is never stale across a jump (order-1 right after a reset).

        Step is from s=t (current) to the next lower-noise node t-1 (alphas_cumprod_prev),
        matching how the RePaint schedule steps by 1 on the (respaced) grid.
        """
        # --- RePaint injection: pin known region to (noised) GT (identical to ddim_sample) ---
        if conf.inpa_inj_sched_prev:
            if pred_xstart is not None:
                gt_keep_mask = model_kwargs.get('gt_keep_mask')
                if gt_keep_mask is None:
                    gt_keep_mask = conf.get_inpa_mask(x)
                gt = model_kwargs['gt']
                alpha_cumprod = _extract_into_tensor(self.alphas_cumprod, t, x.shape)
                if conf.inpa_inj_sched_prev_cumnoise:
                    weighed_gt = self.get_gt_noised(gt, int(t[0].item()))
                else:
                    gt_part = th.sqrt(alpha_cumprod) * gt
                    noise_part = th.sqrt(1 - alpha_cumprod) * th.randn_like(x)
                    weighed_gt = gt_part + noise_part
                x = gt_keep_mask * weighed_gt + (1 - gt_keep_mask) * x

        if cond_fn is not None:
            raise NotImplementedError("classifier guidance not wired for the DPM-Solver++ path")

        out = self.p_mean_variance(
            model, x, t, x_start=model_kwargs['gt'],
            clip_denoised=clip_denoised, denoised_fn=denoised_fn, model_kwargs=model_kwargs,
        )
        x0 = out["pred_xstart"]

        # log-SNR nodes: s = current t, target = t-1 (alphas_cumprod_prev)
        abar_s = _extract_into_tensor(self.alphas_cumprod, t, x.shape)
        abar_t = _extract_into_tensor(self.alphas_cumprod_prev, t, x.shape)
        sig_s = th.sqrt(1.0 - abar_s)
        sig_t = th.sqrt(1.0 - abar_t)
        alp_t = th.sqrt(abar_t)
        lam_s = 0.5 * th.log(abar_s / (1.0 - abar_s))
        lam_t = 0.5 * th.log(abar_t / (1.0 - abar_t))
        h = lam_t - lam_s
        eh1 = th.exp(-h) - 1.0

        order = int(conf.get('dpm_order', 2))
        x0_prev = getattr(self, "_dpmpp_x0_prev", None)
        lam_prev = getattr(self, "_dpmpp_lam_prev", None)
        # final denoising node: alphas_cumprod_prev == 1 -> sigma_t=0, lambda_t=+inf, so
        # the 2M correction (1/r0 term) is degenerate; drop to order-1 there
        # (lower_order_final). order-1 stays finite: e^{-h}-1 -> -1, giving exactly x0.
        final_step = bool((abar_t >= 1.0 - 1e-8).all())
        if order < 2 or x0_prev is None or lam_prev is None or final_step:
            # DPM-Solver++(1) == DDIM (eta=0): first step / post-jump / final fallback
            sample = (sig_t / sig_s) * x - alp_t * eh1 * x0
        else:
            h_prev = lam_s - lam_prev                       # previous step's h
            r0 = h_prev / h
            D1 = (1.0 / r0) * (x0 - x0_prev)                # DPM-Solver++(2M) correction
            sample = (sig_t / sig_s) * x - alp_t * eh1 * x0 - 0.5 * alp_t * eh1 * D1

        # advance the multistep history
        self._dpmpp_x0_prev = x0
        self._dpmpp_lam_prev = lam_s

        return {"sample": sample, "pred_xstart": x0, 'gt': model_kwargs.get('gt')}

    def dpmpp_sample_loop(self, model, shape, **kwargs):
        """
        DPM-Solver++ reconstruction. Two modes (selected by conf):
          - conf.dpm_lambda_uniform True  -> self-contained lambda-uniform sweep
            (NO resampling; _dpmpp_lambda_loop), N = conf.dpm_steps.
          - else                          -> RePaint schedule (uniform-t) with
            DPM-Solver++ reverse steps + multistep-buffer reset at each forward jump
            (dpmpp_reverse via p_sample_loop).
        `dpm_order` selects order 1 (==DDIM) or 2 (2M). Inference-only, flag-gated.
        """
        kwargs.pop("reverse_fn", None)
        conf = kwargs.get("conf")
        self._dpmpp_active = True
        self._dpmpp_x0_prev = None
        self._dpmpp_lam_prev = None
        try:
            if conf is not None and conf.get("dpm_lambda_uniform", False):
                return self._dpmpp_lambda_loop(model, shape, **kwargs)
            return self.p_sample_loop(model, shape, reverse_fn=self.dpmpp_reverse, **kwargs)
        finally:
            self._dpmpp_active = False
            self._dpmpp_x0_prev = None
            self._dpmpp_lam_prev = None

    def _dpmpp_lambda_loop(
            self, model, shape, noise=None, clip_denoised=True, denoised_fn=None,
            cond_fn=None, model_kwargs=None, device=None, progress=False, conf=None,
            return_all=False, **kw):
        """
        Self-contained DPM-Solver++ (data-prediction) loop with timesteps UNIFORM IN
        log-SNR lambda. N = conf.dpm_steps, order = conf.dpm_order (1 or 2). Optional
        RePaint resampling: conf.dpm_resample_U > 1 revisits nodes U times (schedule
        from get_schedule_jump over the node grid); a forward jump re-noises with the
        exact transition q(x_hi | x_lo) and RESETS the multistep buffer. RePaint x_t
        injection each reverse step; final pixel projection (reconstruction.py) -> err 0.
        NFE = number of reverse steps (~ (#nodes) * U). U=1 == the no-resample sweep.
        """
        device = device or model_kwargs["gt"].device
        img = noise if noise is not None else th.randn(*shape, device=device)
        self._cfg_scale = float(conf.get("cfg_scale", 1.0))   # CFG off unless set

        # ---- lambda-uniform nodes, most-noise (T-1) -> least (0) ----
        T = self.num_timesteps
        abar = self.alphas_cumprod.astype(np.float64)
        lam = 0.5 * np.log(abar / (1.0 - abar))
        N = int(conf.get("dpm_steps", 20))
        targets = np.linspace(lam[T - 1], lam[0], N + 1)
        # unique nearest integer timesteps (+ endpoints); collisions in the flat
        # high-noise region are dropped (actual NFE <= N) rather than forced onto
        # consecutive integers, whose degenerate spacing blew up the order-2 term.
        ts = sorted({int(np.argmin(np.abs(lam - g))) for g in targets} | {0, T - 1},
                    reverse=True)
        M = len(ts) - 1                                       # base reverse steps
        order = int(conf.get("dpm_order", 2))
        U = int(conf.get("dpm_resample_U", 1))
        if U > 1:                                            # RePaint schedule over node LEVELS
            jl = max(1, min(int(conf.get("dpm_jump_length", 10)), max(1, M // 2)))
            levels = get_schedule_jump(t_T=M, n_sample=1, jump_length=jl, jump_n_sample=U)
        else:
            levels = list(range(M, -1, -1))

        def node_t(ell):                                     # level -> timestep (M=most noise)
            return ts[M - max(0, min(M, ell))]

        self._dpmpp_x0_prev = None
        self._dpmpp_lam_prev = None
        pairs = list(zip(levels[:-1], levels[1:]))
        if progress:
            from tqdm.auto import tqdm
            pairs = tqdm(pairs)

        x0_last = None
        for l_last, l_cur in pairs:
            with th.no_grad():
                if l_cur < l_last:                           # ---- reverse (denoise one node) ----
                    s_i, t_i = node_t(l_last), node_t(l_cur)
                    s_t = th.tensor([s_i] * shape[0], device=device)
                    if conf.inpa_inj_sched_prev:             # RePaint x_t injection at level s_i
                        gkm = model_kwargs.get("gt_keep_mask")
                        if gkm is None:
                            gkm = conf.get_inpa_mask(img)
                        gt = model_kwargs["gt"]
                        ac = _extract_into_tensor(self.alphas_cumprod, s_t, img.shape)
                        if conf.inpa_inj_sched_prev_cumnoise:
                            wg = self.get_gt_noised(gt, int(s_i))
                        else:
                            wg = th.sqrt(ac) * gt + th.sqrt(1 - ac) * th.randn_like(img)
                        img = gkm * wg + (1 - gkm) * img

                    out = self.p_mean_variance(
                        model, img, s_t, x_start=model_kwargs["gt"],
                        clip_denoised=clip_denoised, denoised_fn=denoised_fn,
                        model_kwargs=model_kwargs)
                    x0 = out["pred_xstart"]
                    abar_s = _extract_into_tensor(self.alphas_cumprod, s_t, img.shape)
                    t_t = th.tensor([t_i] * shape[0], device=device)
                    abar_t = _extract_into_tensor(self.alphas_cumprod, t_t, img.shape)
                    sig_s, sig_t = th.sqrt(1.0 - abar_s), th.sqrt(1.0 - abar_t)
                    alp_t = th.sqrt(abar_t)
                    lam_s = 0.5 * th.log(abar_s / (1.0 - abar_s))
                    lam_t = 0.5 * th.log(abar_t / (1.0 - abar_t))
                    h = lam_t - lam_s
                    eh1 = th.exp(-h) - 1.0
                    x0p, lamp = self._dpmpp_x0_prev, self._dpmpp_lam_prev
                    base = (sig_t / sig_s) * img - alp_t * eh1 * x0    # order-1 (==DDIM), finite
                    if order >= 2 and x0p is not None and lamp is not None:
                        r0 = (lam_s - lamp) / h                         # h_prev / h
                        cand = base - 0.5 * alp_t * eh1 * (1.0 / r0) * (x0 - x0p)
                        img = cand if bool(th.isfinite(cand).all()) else base   # 2M finite-guard
                    else:
                        img = base
                    self._dpmpp_x0_prev, self._dpmpp_lam_prev = x0, lam_s
                    x0_last = x0
                else:                                        # ---- forward jump: re-noise + reset ----
                    lo = th.tensor([node_t(l_last)] * shape[0], device=device)
                    hi = th.tensor([node_t(l_cur)] * shape[0], device=device)
                    r = (_extract_into_tensor(self.alphas_cumprod, hi, img.shape) /
                         _extract_into_tensor(self.alphas_cumprod, lo, img.shape))   # < 1 (more noise)
                    img = th.sqrt(r) * img + th.sqrt(1.0 - r) * th.randn_like(img)
                    self._dpmpp_x0_prev = None
                    self._dpmpp_lam_prev = None

        return {"sample": img, "pred_xstart": x0_last, "gt": model_kwargs.get("gt")}

    def p_sample_loop(
            self,
            model,
            shape,
            noise=None,
            clip_denoised=True,
            denoised_fn=None,
            cond_fn=None,
            model_kwargs=None,
            device=None,
            progress=True,
            return_all=False,
            conf=None,
            reverse_fn=None
    ):
        """
        Generate samples from the model.

        :param model: the model module.
        :param shape: the shape of the samples, (N, C, H, W).
        :param noise: if specified, the noise from the encoder to sample.
                      Should be of the same shape as `shape`.
        :param clip_denoised: if True, clip x_start predictions to [-1, 1].
        :param denoised_fn: if not None, a function which applies to the
            x_start prediction before it is used to sample.
        :param cond_fn: if not None, this is a gradient function that acts
                        similarly to the model.
        :param model_kwargs: if not None, a dict of extra keyword arguments to
            pass to the model. This can be used for conditioning.
        :param device: if specified, the device to create the samples on.
                       If not specified, use a model parameter's device.
        :param progress: if True, show a tqdm progress bar.
        :return: a non-differentiable batch of samples.
        """
        final = None
        for sample in self.p_sample_loop_progressive(
                model,
                shape,
                noise=noise,
                clip_denoised=clip_denoised,
                denoised_fn=denoised_fn,
                cond_fn=cond_fn,
                model_kwargs=model_kwargs,
                device=device,
                progress=progress,
                conf=conf,
                reverse_fn=reverse_fn
        ):
            final = sample

        if return_all:
            return final
        else:
            return final["sample"]

    def p_sample_loop_progressive(
            self,
            model,
            shape,
            noise=None,
            clip_denoised=True,
            denoised_fn=None,
            cond_fn=None,
            model_kwargs=None,
            device=None,
            progress=False,
            conf=None,
            reverse_fn=None
    ):
        """
        Generate samples from the model and yield intermediate samples from
        each timestep of diffusion.

        Arguments are the same as p_sample_loop().
        Returns a generator over dicts, where each dict is the return value of
        p_sample(). `reverse_fn` selects the reverse step (p_sample or ddim_sample).
        """
        if reverse_fn is None:
            reverse_fn = self.p_sample
        if device is None:
            device = next(model.parameters()).device
        assert isinstance(shape, (tuple, list))
        if noise is not None:
            image_after_step = noise
        else:
            image_after_step = th.randn(*shape, device=device)

        debug_steps = conf.pget('debug.num_timesteps')

        self.gt_noises = None  # reset for next image

        pred_xstart = None

        # classifier-free guidance scale (1.0 = off -> single conditional forward)
        self._cfg_scale = float(conf.get('cfg_scale', 1.0))

        # Observability-Adaptive Resampling (OAR): per-voxel resample intensity from distance to
        # the nearest observed trace, applied inside _undo. Off (flag) -> None -> bit-identical.
        self._obs_w = None
        if conf.get("obs_resample", False) and model_kwargs is not None \
                and model_kwargs.get("gt_keep_mask") is not None:
            _oar_mode = conf.get("obs_resample_mode", "distance")
            _oar_rng = np.random.default_rng(conf.get("seed", None)) \
                if _oar_mode == "permuted" else None
            self._obs_w = self._observability_weight(
                model_kwargs["gt_keep_mask"],
                wmin=conf.get("obs_resample_wmin", 0.5),
                gamma=conf.get("obs_resample_gamma", 1.0),
                dref=conf.get("obs_resample_dref", 4.0),
                mode=_oar_mode,
                const=conf.get("obs_resample_const", None),
                rng=_oar_rng,
            )

        idx_wall = -1
        sample_idxs = defaultdict(lambda: 0)

        if conf.schedule_jump_params:
            times = get_schedule_jump(**conf.schedule_jump_params)

            time_pairs = list(zip(times[:-1], times[1:]))
            if progress:
                from tqdm.auto import tqdm
                time_pairs = tqdm(time_pairs)

            for t_last, t_cur in time_pairs:
                idx_wall += 1
                t_last_t = th.tensor([t_last] * shape[0],  # pylint: disable=not-callable
                                     device=device)

                if t_cur < t_last:  # reverse
                    with th.no_grad():
                        image_before_step = image_after_step.clone()
                        out = reverse_fn(
                            model,
                            image_after_step,
                            t_last_t,
                            clip_denoised=clip_denoised,
                            denoised_fn=denoised_fn,
                            cond_fn=cond_fn,
                            model_kwargs=model_kwargs,
                            conf=conf,
                            pred_xstart=pred_xstart
                        )
                        image_after_step = out["sample"]
                        if conf.get("lan_inner", 0) and t_cur > 0:
                            t_cur_t = th.tensor([t_cur] * shape[0], device=device)
                            image_after_step = self._langevin_correct(
                                model, image_after_step, t_cur_t, model_kwargs, conf)
                        pred_xstart = out["pred_xstart"]

                        sample_idxs[t_cur] += 1

                        yield out

                else:
                    t_shift = conf.get('inpa_inj_time_shift', 1)

                    image_before_step = image_after_step.clone()
                    image_after_step = self.undo(
                        image_before_step, image_after_step,
                        est_x_0=out['pred_xstart'], t=t_last_t + t_shift, debug=False)
                    pred_xstart = out["pred_xstart"]
                    if getattr(self, "_dpmpp_active", False):
                        # resampling jumped back up in noise -> the DPM-Solver++ multistep
                        # history is stale; reset so the next reverse step restarts order-1.
                        self._dpmpp_x0_prev = None
                        self._dpmpp_lam_prev = None


def _extract_into_tensor(arr, timesteps, broadcast_shape):
    """
    Extract values from a 1-D numpy array for a batch of indices.

    :param arr: the 1-D numpy array.
    :param timesteps: a tensor of indices into the array to extract.
    :param broadcast_shape: a larger shape of K dimensions with the batch
                            dimension equal to the length of timesteps.
    :return: a tensor of shape [batch_size, 1, ...] where the shape has K dims.
    """
    res = th.from_numpy(arr).to(device=timesteps.device)[timesteps].float()
    while len(res.shape) < len(broadcast_shape):
        res = res[..., None]
    return res.expand(broadcast_shape)
