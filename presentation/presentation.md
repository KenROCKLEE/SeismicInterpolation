---
marp: true
theme: default
paginate: true
size: 16:9
math: katex
style: |
  section { font-size: 23px; }
  h1 { color: #1565c0; }
  h2 { color: #1565c0; }
  h3 { color: #1565c0; }
  img { display:block; margin: 0 auto; }
  .small { font-size: 18px; color:#555; }
  .tag  { color:#b00; font-weight:bold; }
  code { font-size: 0.9em; }
  table { font-size: 20px; }
---

<!--
HOW TO RENDER
  npm i -g @marp-team/marp-cli
  marp presentation/presentation.md --pdf       # or --pptx, or --html
Figures:
  figs_builtin/*  = conceptual diagrams (Codex-made)
  figs/*          = our own 3D renders (f3_cover, f3_slices)
  ../eval_viz/*   = 3D reconstruction results (GT|input|recon|residual)
Speaker notes live in HTML comments under each slide.
Slides marked [DEEP DIVE] can be skipped if you are short on time (~30 min target).
Everything technical here is grounded in OUR code, not only the paper:
  guided_diffusion/unet.py (condition_U, UNetModel), script_util.py
  guided_diffusion/gaussian_diffusion.py (training_losses), train_util.py (masking)
  reconstruct/gaussian_diffusion.py (p_sample RePaint + ddim_sample), reconstruct/scheduler.py
-->

# Reconstructing Missing 3D Seismic Data with Diffusion Models

### Reproducing & extending *SeisFusion* on the F3 field dataset

**\<your name\>** · Internship project
For: \<mentor\> & \<visiting professor\> · \<date\>

![h:230](figs/f3_cover.png)

<!-- Speaker notes: One-line intro. "I'll walk you through, step by step, how we take real 3D seismic data that has gaps in it, and fill those gaps using a modern generative AI model — a diffusion model. I'll explain BOTH the seismic side and the AI side from scratch, then show exactly how the system is built and what results we get." This cover is a real render of the F3 volume we work on. -->

---

## Talk roadmap

1. **The problem** — what seismic data is, and why traces go missing
2. **Diffusion models from scratch** — forward noising, reverse denoising, the U-Net, the training loss
3. **From generation to reconstruction** — conditioning, the dual-U-Net, hard data-consistency (RePaint), resampling
4. **The pipeline, end to end** — 6 concrete steps (load → patches → masks → train → reconstruct → evaluate)
5. **Results** — 3D reconstructions, numbers, and a big speed-up (DDIM)
6. **Wrap-up** — summary, limitations, and future work

<!-- Speaker notes: Set expectations. Parts 1–2 are background (anyone can follow). Part 3 is the core idea. Part 4 is "what I actually did, step by step". Part 5 is results. ~30 minutes. -->

---

# Part 1 — The problem

<!-- Speaker notes: Start with the real-world problem before any AI. -->

---

## The problem: seismic data comes with gaps

- Seismic surveys image the underground by sending sound waves down and recording the **reflections** on a grid of sensors.
- In practice, many recordings — called **traces** — are **missing**: obstacles at the surface, rough terrain, equipment failure, cost limits, acquisition geometry.
- But every downstream step (imaging, interpretation, inversion) assumes a **complete, regular** 3D volume.
- **Goal:** fill the missing traces *faithfully* — not just a smooth blur, but physically **plausible reflections** consistent with the surrounding data.

<!-- Speaker notes: Emphasize the gaps are unavoidable, and they hurt everything downstream. "Faithful" is the key word: we want the filled-in part to look like real geology and to agree exactly with the data we did measure. -->

---

## What is seismic data? A 3D cube

![h:380](figs_builtin/02_seismic_data_anatomy.png)

- Three axes: **inline × crossline × time** (time ≈ depth). Each voxel = a reflection **amplitude** (a signed number).
- A **trace** = one vertical column (all time samples) at a single (inline, crossline) surface point.
- Our F3 volume is roughly **651 × 951 × 462** ≈ 285 million amplitudes.

<!-- Speaker notes: This vocabulary is used for the rest of the talk. Inline/crossline are the two horizontal directions of the sensor grid; time is downward (deeper reflections arrive later). A "missing trace" = an entire vertical column is absent — it's all-or-nothing per surface location, which is why this is a structured problem, not random pixel noise. -->

---

## A real slice through F3

![h:430](figs/f3_slices.png)

<span class="small">Left: an inline section (a vertical slice). Middle: a crossline section. Right: a time slice (a horizontal "map" view). The layered bands are geological reflectors.</span>

<!-- Speaker notes: Show what real data looks like. The continuous bright/dark bands are rock-layer boundaries. Human interpreters read these layers — so a reconstruction that breaks a layer or invents a fake one is worse than useless. This is why structure matters. -->

---

## What "missing" looks like

![h:400](figs_builtin/03_missing_patterns.png)

- **Random missing:** scattered traces dropped across the survey (we test **50%** and **80%**).
- **Consecutive missing:** a contiguous **slab** of traces gone — the *hard* case: inside the gap there are **no nearby known traces** to lean on.

<!-- Speaker notes: We evaluate BOTH. Random is "easier" because every gap has known neighbours close by. Consecutive (a whole block missing) is hard because the model must synthesize structure across a wide empty region while staying consistent with the edges. Classical methods fall apart here. -->

---

## Why it's hard (and why we go generative)

- **Classical interpolation** (prediction filters, sparse/low-rank transforms, wave-equation methods): need hand-tuned parameters and **degrade badly on large/continuous gaps**.
- **Plain neural networks** (CAE / U-Net / GAN regressors): learn a single **point-to-point** mapping → can't cover the full *variety* of real seismic; blur or hallucinate under heavy/complex missing.
- We instead want a model that has **learned the probability distribution of real seismic data**, and is then **constrained** to agree with the traces we actually measured.
- → **Diffusion models** (distribution coverage) **+ hard data-consistency** (the constraint).

<!-- Speaker notes: The conceptual leap. A regressor outputs one fixed answer; a generative model knows "what real seismic looks like" as a whole space of possibilities and can produce a plausible completion, which we then pin to the known data. This combination is the whole idea of SeisFusion (and of our baseline). -->

---

# Part 2 — Diffusion models, from scratch

<!-- Speaker notes: Now the AI background. Build it up slowly; no prior ML assumed. -->

---

## Diffusion models, the intuition

![h:320](figs_builtin/04_diffusion_intuition.png)

- **Forward process:** take real data and add a little random noise, over and over, until it becomes **pure static** (Gaussian noise).
- **Reverse process:** train a neural network to **undo one noising step** at a time. Run it from pure noise → it **generates** realistic data.
- Training = "learn to denoise." Sampling = "start from noise, denoise all the way down."

<!-- Speaker notes: The single most important slide for the AI side. Forward is fixed and needs no learning — it's just adding noise on a schedule. The network only ever learns the reverse. If it can remove noise well, then chaining many small denoise steps turns random static into a realistic seismic volume. -->

---

## The forward process, a bit more precisely  <span class="small">[DEEP DIVE]</span>

- Over $T=1000$ steps we gradually turn data $x_0$ into noise $x_T \approx \mathcal{N}(0, I)$.
- There's a closed form — we can jump to **any** noise level $t$ in one shot:

$$ x_t = \sqrt{\bar\alpha_t}\, x_0 \;+\; \sqrt{1-\bar\alpha_t}\,\epsilon, \qquad \epsilon \sim \mathcal{N}(0, I) $$

- $\bar\alpha_t$ goes from $\approx 1$ (almost clean) to $\approx 0$ (almost pure noise), set by a **noise schedule**. We use the **cosine** schedule (`noise_schedule: cosine`, `diffusion_steps: 1000`).
- This matters later: the same formula is how we **re-noise known traces to level $t$** during reconstruction.

<!-- Speaker notes: Don't dwell on the algebra. The takeaways: (1) noising is a fixed recipe with a known formula; (2) we can noise to any level instantly; (3) the cosine schedule just controls how fast we add noise. Bookmark this equation — the reconstruction step reuses it to put the known data at the right noise level so it can be blended with the in-progress sample. -->

---

## The reverse process — predict the noise  <span class="small">[DEEP DIVE]</span>

- Given a noisy $x_t$, the network's job is to **predict the noise** $\epsilon_\theta(x_t, t)$ that was added.
- From that prediction we recover an estimate of the clean data and take **one step back**: $x_t \rightarrow x_{t-1}$.
- Our model also **learns the variance** of each step (`learn_sigma: true`) → the network outputs **2 channels**: the noise estimate **+** a variance term (better-calibrated steps).
- Repeat for all $t$: $x_T \rightarrow x_{T-1} \rightarrow \dots \rightarrow x_0$.

<!-- Speaker notes: Key reframing: the network does NOT directly output a clean image; it outputs "what noise do I think is in here?" Subtract it (roughly) and you've denoised a little. learn_sigma means it also predicts HOW confident/large each denoise step should be. In code this is why out_channels = 2 (one for the noise, one for the variance). -->

---

## The training objective  <span class="small">[DEEP DIVE]</span>

![h:300](figs/concept_training_loop.png)

$$ \mathcal{L} = \underbrace{\lVert \epsilon - \epsilon_\theta(x_t,t)\rVert^2}_{\text{MSE on the noise}} \;+\; \lambda\,\mathcal{L}_{\text{vb}} \qquad (\text{code: } \texttt{training\_losses} \rightarrow \texttt{mse} + \texttt{vb}) $$

- No labels needed — the **target is the noise we added ourselves**. The small `vb` term trains the learned variance.

<!-- Speaker notes: Self-supervised: we make our own training targets by adding noise we know. The MSE term teaches the mean (the noise direction); the small variational-bound term (vb) trains the learned variance from learn_sigma. This is exactly what's in training_losses(): terms["mse"] + terms["vb"]. The loss going down = the network getting better at denoising = better generation. -->

---

## The engine: a U-Net

![h:300](figs/concept_unet.png)

- **Encoder** (down): shrink the volume, grow channels → captures **large-scale structure**. **Decoder** (up): restore full size → **fine detail**.
- **Skip connections** copy each encoder level across to the decoder, so detail isn't lost in the squeeze.
- Denoising needs *both* the big picture and the local texture — the U-shape sees both.

<!-- Speaker notes: The U-shape is the workhorse of modern image/video generation. Encoder = "understand the scene at low resolution," decoder = "paint it back in at full resolution," skips = "don't forget the crisp edges you saw on the way down." We use the 3D version: everything operates on volumes, not pictures. -->

---

## Our U-Net, concretely (from the code)

![h:330](figs/concept_unet_concrete.png)

<div class="small">

- Numbers come straight from `script_util.create_model` + `unet.py`: 6 levels, widths **64→256**, `num_res_blocks=3`, **self-attention** at the 3 coarsest levels, `learn_sigma` → **2 output channels** (noise + variance).
- The **time-step $t$ is injected into every block** (FiLM), so one network handles all 1000 noise levels. (Paper: base width **128 on two GPUs**; us: **64 on one GPU**.)

</div>

<!-- Speaker notes: This is the "I actually read the architecture" slide. The numbers come straight from script_util.create_model + unet.py. Attention at the coarse levels is what lets the network enforce long-range coherence (important for wide gaps). The time embedding is crucial: one network handles ALL 1000 noise levels by being told which level it's on. -->

---

# Part 3 — From "generate" to "reconstruct"

<!-- Speaker notes: We have a model that can dream up realistic seismic. Now make it respect the data we measured. -->

---

## The conditioning problem

- A plain diffusion model is **unconditional**: from random noise it generates *some* realistic seismic — but **not our** seismic.
- For reconstruction we must **condition** generation on the observed traces, so the output agrees with what we measured.
- SeisFusion does this **two ways at once**:
  1. **Architecturally** — a second U-Net that *reads the known traces* and steers the noise prediction (this slide series).
  2. **At sampling time** — **hard data-consistency**: physically pin the known traces every step (next slides).

<!-- Speaker notes: Two complementary mechanisms. (1) is "soft" guidance baked into the network; (2) is a "hard" constraint applied during sampling. Using both is what makes SeisFusion's known-region fidelity essentially exact. -->

---

## The network: a dual U-Net (`condition_U`)

![h:300](figs_builtin/08_dual_unet_architecture.png)

- **UNet-1** sees the **noisy volume** $x_t$. **UNet-2** sees the **condition** = the observed (known) traces.
- Their noise predictions are **blended**:

$$ \epsilon_\theta = \gamma\,\text{UNet}_1(x_t,t) \;+\; (1-\gamma)\,\text{UNet}_2(\text{condition},t), \qquad \gamma=0.5 $$

<!-- Speaker notes: Straight from condition_U.forward(): gama*model1(x) + (1-gama)*model2(condition). Two FULL 3D U-Nets — so ~2x the parameters and memory of a normal diffusion model. That memory cost is exactly why the authors needed two GPUs, and why our single-GPU adaptation matters. gama=0.5 = equal trust in "what the noisy data suggests" and "what the known traces demand." -->

---

## Hard data-consistency (RePaint) — the core idea

![h:300](figs_builtin/05_hard_data_consistency.png)

- At **every** reverse step, split the volume by the mask:
  - **Known region** → take it from the **real data, noised to the current level $t$** (using the forward formula).
  - **Missing region** → take it from the **model's denoised sample**.
- Glue them together and continue. The model **only ever fills the holes**; the known data is never invented.

<!-- Speaker notes: This is the RePaint trick (Lugmayr 2022), adopted by SeisFusion. The known traces are clamped to the measured data at the correct noise level so they blend seamlessly with the in-progress generation. Because we re-impose this every single step, the final known region matches the measurements — that's the "exact known-region fidelity" we verify later. -->

---

## RePaint, precisely — Equation 11  <span class="small">[DEEP DIVE]</span>

At step $t$, with **keep-mask** $m$ (1 = known, 0 = missing):

$$ x^{\text{known}}_{t-1} = \sqrt{\bar\alpha_t}\,x_0^{\text{obs}} + \sqrt{1-\bar\alpha_t}\,\epsilon \quad(\text{re-noise the measured data})$$
$$ x^{\text{unknown}}_{t-1} = \text{one denoise step of } x_t \quad(\text{from the dual U-Net})$$
$$ x_{t-1} = m \odot x^{\text{known}}_{t-1} \;+\; (1-m)\odot x^{\text{unknown}}_{t-1} $$

In our code (`reconstruct/gaussian_diffusion.py`, `p_sample`):
```python
weighed_gt = sqrt(alpha_cumprod)*gt + sqrt(1-alpha_cumprod)*noise
x = gt_keep_mask*weighed_gt + (1 - gt_keep_mask)*x   # 1 = known
```

<!-- Speaker notes: Note our mask convention is 1=known (the opposite of the paper's symbol m). This was a real footgun: the code blends gt*mask + sample*(1-mask), so mask MUST be 1 on known traces. The "weighed_gt" line is literally the forward-noising formula from Part 2 — that's why I said to bookmark it. -->

---

## Why resampling? Harmonizing the seam  <span class="small">[DEEP DIVE]</span>

![h:290](figs/concept_resampling.png)

- After one pass the new gap can be **locally plausible but not consistent** with the known data at the boundary. **Fix:** re-noise a few steps and denoise again — repeat **U** times so the gap re-settles against the pinned data.
- `schedule_jump_params`: **`jump_n_sample = U`** (paper U=10). More U → better seams, **linearly more compute** (→ DDIM next).

<!-- Speaker notes: Intuition: imagine erasing and redrawing the patch a few times, each time looking again at the fixed surroundings, so the result "settles" into agreement. U=1 = no resampling (fast, can leave seams); U=10 = the paper's quality setting. This back-and-forth is generated by get_schedule_jump as a sequence of t's that dips down and bumps back up. -->

---

## Guided sampling — the whole loop

![h:300](figs_builtin/06_guided_sampling_loop.png)

1. start from **pure noise**
2. **pin** known traces to the (noised) measured data — Eq. 11
3. **denoise** one step with the dual U-Net
4. **resample** (repeat up/down U times) to harmonize the seam
5. go to the next $t$; repeat down to $x_0$
6. **final output = known traces (exact) + generated gap**

<!-- Speaker notes: This is Algorithm 1 of the paper, and exactly what our reconstruct/ loop does. Walk it slowly once. The output by construction keeps the measured traces and only synthesizes the holes. -->

---

# Part 4 — The pipeline, end to end

<!-- Speaker notes: Now the concrete engineering: what I built, in order. This is the heart of "first step to last step." -->

---

## Pipeline overview

![h:200](figs_builtin/01_pipeline_flowchart.png)

**1** load data → **2** patches + normalize → **3** masks → **4** train → **5** reconstruct → **6** evaluate

<span class="small">Six steps. One slide each, with the real settings and the traps I hit.</span>

<!-- Speaker notes: The backbone of the talk. Each step is a script in data_prep/ or SeisFusion/. I'll show the actual choices and the bugs I caught. -->

---

## Step 1 — Load F3 into a 3D array

- **F3**: a real marine seismic dataset (North Sea) — our test bed.
- We load the field data into a single 3D array **(inline, crossline, time)** ≈ **651 × 951 × 462**, continuous signed amplitudes (`f3_cube.npy`).
- This **full** volume is our **ground truth**: we will *remove* traces ourselves, so we always know the correct answer to score against.

<!-- Speaker notes: Because we own the complete volume, we can simulate any missing pattern and measure reconstruction error exactly against the held-out truth. This is what makes an honest evaluation possible. -->

---

## Step 1 (detail) — how the SEG-Y becomes a 3D array

![h:235](figs/concept_segy.png)

<div class="small">

- A SEG-Y file is **a flat list of traces, not a cube** — each trace carries **headers** giving its **inline & crossline** position.
- We read every trace + its headers and **scatter** it into `cube[inline, crossline, :]`. *Why not just reshape?* the survey isn't a perfect rectangle — **651 × 951 = 619,101** cells but only **600,515** traces recorded (~**3%** never acquired); missing cells stay **0**.
- Samples are stored as **16-bit integers → cast to float32** (true signed amplitudes, not 0–255 images). **No filtering / denoising** — the raw full-amplitude volume is the ground truth. Output order **(inline, crossline, time)** is used identically everywhere downstream.

</div>

<!-- Speaker notes: This is the one real data-engineering step, and the professor will appreciate it. SEG-Y is the industry-standard seismic format, but it's a LIST of traces with positional headers — not a ready-made array. The naive one-liner segyio.tools.cube() assumes a full rectangular grid and FAILS on F3, so we scatter each trace into its own (inline, crossline) cell using the INLINE_3D / CROSSLINE_3D headers, and zero-fill the ~3% acquisition footprint that was never recorded. We cast 16-bit ints to float32 and deliberately do NOT denoise/filter — the full-amplitude volume must stay the ground truth. The axis order (inline, crossline, time) is fixed here and reused by patches, masks, training and inference (a mismatch there is the silent killer). Script: data_prep/segy_to_npy.py. -->

---

## Step 2 — Cut into patches & normalize

- The full cube is far too big for the model at once → cut into **16 × 32 × 128** patches (inline × crossline × time) — `data_prep/make_patches.py`.
- Keep only **complete** patches; **normalize each** to amplitude range **[−1, 1]** by its own max-abs value (**invertible** — we store the scale and restore true amplitudes for metrics).
- Split **train / val / test** (≈ 3 / 1 / 1).

<span class="small"><span class="tag">Trap I verified:</span> the training data-loader computes a per-patch scale but **does not divide by it** — so normalizing again there would be a bug. Patches are normalized **once**, here at creation. (Confirmed by reading `__getitem__` *and* by printing one batch's min/max = [−1, 1].)</span>

<!-- Speaker notes: Patches make it fit in GPU memory and give thousands of training examples. Normalization stabilizes training and is reversible so final numbers are in real amplitude units. The "double-normalize" trap was footgun #2: the loader looks like it might normalize but doesn't — I checked the code and confirmed empirically with a batch print. -->

---

## Step 3 — Masks: define "known" vs "missing"

- A **mask** marks each trace: **1 = known, 0 = missing**, broadcast down the whole time column — `data_prep/make_masks.py`.
- Two families: **random** (fraction dropped) and **consecutive** (slab width).
- The **same masks** simulate the gaps at evaluation time.

<span class="small"><span class="tag">Trap (footgun #1):</span> the paper's equation uses the opposite convention. The **code** blends `gt*mask + sample*(1−mask)`, so mask **must be 1 on known traces**. Getting this backwards silently reconstructs the wrong region.</span>

<!-- Speaker notes: Simple but critical convention. 1=known. The mask is how the model knows which traces to trust and which to fill, both in training and in the RePaint blend. The inverted-convention trap is the kind of bug that "runs fine" but produces garbage — worth calling out. -->

---

## Step 4 — Train the diffusion model

- Objective: learn to **denoise** seismic patches **conditioned on the observed traces** (Part 2 + dual U-Net).
- **What the training loop does each step** (`train_util.py`): take a clean patch, build a random mask on the fly, make the masked observation = `patch × mask`, and feed it as the **condition** while the network learns to denoise the full patch.
- Settings (run as shipped): `diffusion_steps 1000`, `cosine`, `learn_sigma`, `gama 0.5`, `lr 1e-5`, EMA.

<span class="small"><span class="tag">Fix I made:</span> the shipped loader masked the **wrong axis**, so the model never practiced realistic whole-trace gaps. I rewrote the training mask to drop **whole traces** with a **mix of random *and* consecutive** patterns → big jump on consecutive gaps.</span>

<!-- Speaker notes: Two of my contributions live here. (1) The mask fix: masks must zero whole vertical traces (a missing trace = a missing surface location), and the model must train on both gap types it will be tested on — the shipped code didn't, so consecutive-gap performance was poor until I fixed it. (2) The single-GPU adaptation, next slide. -->

---

## Step 4 — Making a 2-GPU model fit on one card

- The model is a **dual U-Net** (two full 3D U-Nets) → roughly **2× the memory** of a normal diffusion model. The authors used **two** RTX 3090 Ti at **128** base channels.
- We have **one** 24 GB card. I tried the memory-savers in order:
  - `batch_size 1`, then **fp16**, then **gradient checkpointing** (and I had to fix `convert_to_fp16` so it reached **both** sub-U-Nets, not just one).
  - At 128 channels the wall was **optimizer memory**, not activations → still OOM.
- **Decision:** drop to **64 base channels** → fits comfortably at **batch 4**, *no* memory tricks needed. A consistent, documented single-GPU baseline.

<!-- Speaker notes: Honest engineering story. The interesting finding: with checkpointing+fp16 the activation memory was fine, but the optimizer state (Adam moments over a huge flattened parameter tensor) was the real ceiling at 128ch. 64ch is a legitimate, clean baseline and it's what all our numbers use. Don't claim to match the paper's 128ch/2-GPU setup — we deliberately traded width for fit. -->

---

## Step 5 — Reconstruct (guided sampling)

- Load a test patch's **masked observation** + its mask → run the **guided sampling loop** (Part 3): pin known, denoise, resample, repeat → output.
- Output = **known traces exact** + **generated** missing traces.
- Key sampling knobs (`confs/reconstruction_f3.yml`): number of steps (`timestep_respacing`), resampling **U** (`jump_n_sample`), DDPM vs **DDIM**.

<span class="small">I added a **DDIM** sampler to `reconstruct/` (the repo shipped DDPM only) — same RePaint injection, deterministic update → far fewer steps for the same quality (Part 5).</span>

<!-- Speaker notes: Reconstruction is inference only — no training. The same dual U-Net + RePaint loop. I extended the sampler with DDIM, which is the speed story at the end. Stress: the condition fed here is the MASKED observation, never the full truth — that's the leak fix on the next slide. -->

---

## Step 6 — Honest evaluation (and a trap we avoided)

![h:260](figs_builtin/07_leakage_pitfall.png)

- **Metrics on the *missing* region:** **SNR**, **SSIM**, **relative RMSE %** (de-normalized to true amplitudes first).
- <span class="tag">The trap (GT leakage):</span> if you feed the **full** ground truth as the condition, the model can *see the answer* → fake-perfect scores.
- **Our fix:** feed the **observed traces only** (masked). We verified **no leak** structurally *and* behaviourally (the model can still fail on hard cases — impossible if it saw the answer). **Known-region error ≈ 0** by construction.

<!-- Speaker notes: This is the subtle correctness point I'm proudest of. The condition branch must see ONLY known traces. I proved no leak two ways: the reconstruct code path was untouched (git), and the model still makes mistakes on hard gaps (a leaking model would be perfect everywhere). The 0 known-region error comes from the RePaint pin, not from leakage. -->

---

## Engineering challenges I solved (recap)

- **Single-GPU memory:** 128ch OOM'd even with fp16 + checkpointing (optimizer state was the wall) → **64 channels**, batch 4, clean.
- **Mask axis / train–test mismatch:** retrained on **whole-trace** masks with **mixed** random + consecutive gaps → large gain on consecutive.
- **Mask convention (1 = known):** matched the code's blend, not the paper's symbol.
- **No double-normalization:** verified the loader doesn't re-scale; normalize once at patch creation.
- **GT-leakage:** condition on the **masked observation**, proved honest.
- **Faster sampling:** implemented **DDIM** (repo had none).

<!-- Speaker notes: The "what I actually contributed beyond running a script" slide. The professors care that you found and fixed real issues and understood the system end to end. Keep it crisp; each bullet is a slide we already covered. -->

---

# Part 5 — Results

<!-- Speaker notes: Now show it works, on both gap types, honestly. -->

---

## Results — 3D reconstructions

![h:250](../eval_viz/consec_w8_patch_00000_DDPM.png)
![h:250](../eval_viz/random_50_patch_00000_DDPM.png)

<span class="small">Each row: **Ground truth · Input (masked) · Reconstruction · Residual**. Top: consecutive slab. Bottom: 50% random.</span>

<!-- Speaker notes: Point at the panels. The reconstruction rebuilds coherent layering even from heavy gaps; the known region is identical to GT; the residual (last cube) is faint = small error. Explain the residual reading on the next slide if asked. -->

---

## How to read the residual

- The **residual** = Ground truth − Reconstruction, shown on the **same color scale** as the data.
- **Pale / white = small error** (reconstruction ≈ truth). Strong red/blue = large error.
- In the **known region** the residual is **flat zero** (the pin guarantees it) → all visible error is inside the gap, exactly where the model had to invent.

<!-- Speaker notes: This pre-answers a likely question ("how do I know the error is small?"). The residual is the most honest panel: if it's mostly blank, the reconstruction is faithful. The dead-flat known region is a visual proof of the hard-consistency pin. -->

---

## DDPM vs DDIM — two ways to run the reverse process

![h:335](figs/concept_ddpm_vs_ddim.png)

- **DDIM is not a new model** — it walks the *same* trained network's reverse process in far fewer, **deterministic** steps (both still keep the RePaint pin).
- **Sampling time per patch (our single GPU): DDPM ≈ 3 min · DDIM ≈ 1 s · DDIM+U3 ≈ 3 s** — and U=3 keeps quality on par with DDPM (next slide).

<!-- Speaker notes: The key message: DDIM is NOT a new model — it's a different way to walk the SAME reverse process, so you drop it onto an already-trained DDPM network with no retraining (exactly what I did). DDPM follows the full stochastic Markov chain and needs many small steps; DDIM (Song et al. 2020) reformulates the reverse process as a deterministic, non-Markovian trajectory that shares the identical training objective, so you can take big strides and skip most steps. η (eta) tunes stochasticity: η=1 ≈ DDPM, η=0 = fully deterministic (what we use). Fewer steps = fewer network evaluations = the speed-up shown in the results. -->

---

## Results — the numbers

| Pattern | Method (steps) | SNR (dB) | SSIM | rel.RMSE % | rel.MAE % | Time / patch |
|---|---|--:|--:|--:|--:|--:|
| **Consecutive slab** | DDPM (250) | 9.96 | 0.970 | 31.8 | 32.6 | ~3 min |
| | DDIM (20) | **10.16** | 0.971 | 31.1 | 31.7 | ~1 s |
| | DDIM + U3 (20) | **10.16** | 0.970 | 31.0 | 31.7 | ~3 s |
| **Random 50%** | DDPM (250) | 11.39 | 0.966 | 26.9 | 28.2 | ~3 min |
| | DDIM (20) | 10.58 | 0.919 | 29.6 | 31.1 | ~1 s |
| | DDIM + U3 (20) | **12.00** | **0.970** | **25.1** | **26.1** | ~3 s |
| **Random 80%** | DDPM (250) | 10.38 | 0.932 | 30.3 | 31.5 | ~3 min |
| | DDIM (20) | 7.74 | 0.312 | 41.0 | 46.0 | ~1 s |
| | DDIM + U3 (20) | **10.76** | **0.935** | **29.0** | **29.9** | ~3 s |

<span class="small">Bold = best per pattern. Errors on the **missing** region; **known-region error = 0** everywhere. *Time / patch* = wall-clock sampling on our single GPU — **DDIM+U3 is ~60× faster than DDPM at matched quality**. F3 is real field data, so absolute numbers differ from the paper's synthetic sets — the point is a credible, honest baseline.</span>

<!-- Speaker notes: The headline: DDIM+U3 at 20 steps matches or beats DDPM at 250 steps on every pattern, while known-region error stays exactly 0. Pure DDIM (U=1) collapses on Random 80% (SSIM 0.31) — heavy gaps need a little resampling; U3 restores it to 0.935. On the consecutive slab DDIM and DDIM+U3 tie and both edge out DDPM. Don't over-claim vs the paper (different datasets, 64 vs 128 channels, single GPU). -->

---

## Bonus — much faster sampling with DDIM

![h:300](figs_builtin/09_ddim_ablation.png)

- Quality **saturates by ~20 steps** — more steps barely help.
- **DDIM + U3 (20 steps) matches DDPM (250 steps)** at **~60× faster wall-clock (≈3 s vs ≈3 min/patch)**; plain DDIM is even faster (~1 s) but **wobbles on the hardest gaps** — see the table on the previous slide.
- I **added DDIM** to `reconstruct/` (the repo shipped DDPM only) — same RePaint injection, deterministic update.

<!-- Speaker notes: The practical win, in wall-clock: DDPM ≈3 min/patch, DDIM+U3 ≈3 s (~60× faster) at the SAME quality; plain DDIM ≈1 s but collapses on Random 80% (SSIM 0.31). (In model-evaluation terms DDPM ≈250 steps × U=10 vs DDIM+U3 ≈20 × U=3 — same order of speed-up.) A touch of resampling (U=3) is the sweet spot.
WHY pure DDIM craters on Random 80% (likely question): with no resampling (U=1) the freshly-generated gap never gets to re-harmonize against the known data, and at 80% missing there is very little known data to anchor it — so the deterministic DDIM path locks in an off-manifold guess early and can't correct it. U=3 gives it a few re-noise→denoise loops to settle back onto plausible, consistent structure. -->

---

# Part 6 — Wrap-up

---

## Summary

- Built a **complete, working** 3D seismic reconstruction pipeline on **real F3** data: **load → patches → masks → train → reconstruct → evaluate**.
- Method = **diffusion model** (learns the data distribution) **+ dual-U-Net conditioning + hard data-consistency** (pins known traces) → fills **both** random and consecutive gaps; known traces stay **exact**.
- **Honest, leak-free** evaluation; sensible SNR/SSIM on both patterns.
- Went **beyond the repo**: single-GPU fit, mask/leak fixes, and **DDIM** for ~60× faster sampling at matched quality (≈3 s vs ≈3 min/patch).

<!-- Speaker notes: The "what I accomplished" recap. Emphasize: end-to-end, rigorous, understood AND improved the system, not just ran it. -->

---

## Limitations

- **Capacity vs. memory:** a single 24 GB GPU forced **64 channels** (paper: 128 on two GPUs) and a small batch — likely a quality ceiling.
- **Accuracy gap:** SNR plateaus around **~10 dB** on F3 — below the paper's synthetic-data numbers; partly because **real field data is harder**, partly capacity/data.
- **Limited training data:** ~2k non-overlapping patches; overlapping crops would give far more.
- **Patch-wise, no tiling at inference:** each patch is reconstructed **independently**, so gaps **wider than a patch** aren't handled directly and stitched regions can show seams (no global context).
- **Sampling cost:** the dual-U-Net runs in pixel space and is heavy; DDIM helps, but the hardest gaps still need resampling.
- **One dataset:** validated on **F3 only** — generalization is untested.

<!-- Speaker notes: Be honest and specific — professors respect this. The headline limitations are the single-GPU capacity cap (64 vs 128 ch), the ~10 dB plateau on real F3 (the paper's high numbers are on synthetic data), the small patch / no-tiling constraint, and the cost of the pixel-space dual-U-Net. None of these are fatal — they're exactly what the future-work directions target. -->

---

## Future work

- **Higher fidelity:** close the quality gap — more (overlapping) training data, more capacity, longer/better training.
- **More efficient:** reduce the memory and sampling cost so it scales beyond one patch on one GPU.
- **Larger gaps & whole volumes:** move beyond independent patches toward globally-consistent, full-cube reconstruction.
- **Generalization:** test and fine-tune on other surveys / datasets.
- Overall: keep **optimizing the pipeline and exploring ways to make the method faster and more accurate.**

<!-- Speaker notes: Keep this open-ended on purpose — the exact next direction is still being decided. The throughline is simply "make it better and more efficient." Each bullet maps to a limitation on the previous slide, so the two slides read as a pair: here's what's weak, here's how we'd improve it. -->

---

# Thank you — questions?

<!-- Speaker notes: Invite questions. Likely Qs: Why 64 not 128 channels? (single-GPU memory, documented). How do you know there's no leak? (condition is the masked observation, and the model still errs on hard cases). Why diffusion over a plain U-Net regressor? (distribution coverage on complex gaps). What is U? (resampling count for seam consistency). Why does pure DDIM crater at 80% missing? (no resampling + little known data to anchor it). -->

---

## Backup — glossary  <span class="small">[BACKUP]</span>

<div class="small">

- **Trace** — one vertical (time) column at a surface point; the unit that goes missing.
- **Inline / crossline** — the two horizontal grid directions; **time** — vertical (≈ depth).
- **Diffusion model** — generative model that learns to denoise; samples by denoising from pure noise.
- **U-Net** — encoder–decoder network with skip connections; predicts the noise here.
- **$\epsilon_\theta$** — the network's predicted noise. **$\bar\alpha_t$** — how much signal survives at noise level $t$.
- **RePaint / hard data-consistency** — pin known traces to (noised) measured data every step.
- **U (resampling)** — number of back-and-forth harmonizing loops per step (`jump_n_sample`).
- **DDPM / DDIM** — stochastic / deterministic samplers; DDIM needs far fewer steps.
- **SNR / SSIM** — error & structural-similarity metrics (higher = better).

</div>

<!-- Speaker notes: Keep as a backup slide to answer terminology questions quickly. -->

---

## Backup — what are the red/blue bands?  <span class="small">[BACKUP]</span>

- Each voxel is a reflection **amplitude** — a *signed* number. We plot it with a **diverging colormap**: **red = positive, blue = negative, white = zero**. The colors just encode the **sign**.
- **Why it alternates red–blue–red (physics):** seismic is the **echo** of a sound wave off boundaries between rock layers. The echo's sign flips depending on whether you cross into **harder** rock (impedance ↑) or **softer** rock (impedance ↓); the source pulse (a **wavelet**) also oscillates. Layered geology → many alternating boundaries with depth → amplitude swings +,−,+,− .
- **The horizontal bands = laterally-continuous rock layers** (interpreters track them as *horizons*).
- **How we render it:** matplotlib `"seismic"` colormap on a **symmetric** range `Normalize(−A, +A)` (A = a percentile of |amplitude| for contrast) → 0 = white, +A = deep red, −A = deep blue. The red/blue is our **display choice**; the alternation is **real signal**.

<!-- Speaker notes: Likely professor question. Short version to say out loud: "the values are signed reflection amplitudes; red = positive, blue = negative, white = zero. The alternation is physics — seismic is an echo off layer boundaries, and the echo flips sign when impedance goes up vs down, so layered rock gives oscillating +/- bands. We just color the sign with a diverging colormap." Impedance = density × seismic velocity. The trace = earth reflectivity convolved with the source wavelet, which is why even one reflector prints a small red-blue-red. -->
