# Quanti-mons: Teaching an IBM Quantum Computer to Design Pixel-Art Creatures

> **From a hackathon spark to pixel-art elemental creatures born on an IBM Heron quantum processor (`ibm_marrakesh`).**

This devlog documents the full engineering journey behind **Quanti-mons**—the early monochrome baselines, the custom VAE-GAN codec, the hardware-aware 8-qubit circuit, the latent-manifold filtering, and the real quantum hardware benchmarks that turned noisy superconducting qubit measurements into adorable 16-bit sprites.

![IBM Quantum](https://img.shields.io/badge/Hardware-IBM_Heron_(ibm__marrakesh)-6929C4?style=for-the-badge&logo=ibm)
![Qubits](https://img.shields.io/badge/Circuit-8_Qubits_%7C_160_Params-ff5c77?style=for-the-badge)
![Pipeline](https://img.shields.io/badge/Pipeline-ConvVAE_%2B_16c_Shader_%2B_Nano_Banana_3-4cd98c?style=for-the-badge)

---

## The Origin: A Hackathon Spark

Quanti-mons started as a simple, slightly reckless hackathon question: **Can a near-term, noisy quantum computer actually design recognizable pixel-art?**

Modern diffusion models can paint a dragon in two seconds with billions of parameters. A real superconducting Quantum Processing Unit (QPU) gives you a handful of noisy qubits, tight circuit depth budgets, and shot noise. The goal was never to beat Stable Diffusion at photorealism—it was to see if a tiny, genuinely quantum generative model could learn the *distribution* of retro creature silhouettes and colors, execute on real IBM hardware, and produce sprites charming enough to live in an interactive Pokédex.

---

## Act I — The $16 \times 16$ Monochrome WGAN-GP Baseline & Patch-QGAN

The first instinct was the textbook approach — **Patch-QGAN**: split a tiny 16×16 image into patches, let small quantum sub-generators paint each patch, and stitch them together.

* **Monochrome & inked sprites:** Limiting the problem to 1-bit/grayscale inked sprites kept the qubit count manageable, and the circuits *did* learn rough high-contrast shapes.
* **Classical Sanity Check (`03_train_baseline.py`, `wgan_common.py`):** Before bringing in quantum circuits, I trained a compact classical WGAN-GP baseline (`ClassicalGenerator16` + `Critic16`, $z \in [0, 1]^7$, 1,000 epochs, $n_{\text{critic}} = 4$, $\lambda_{\text{GP}} = 10.0$) on upright humanoid ink sprites (`ink_16x16.npy`). I used zero-padded $\pm 1\text{px}$ shift augmentation (so silhouettes never wrapped across borders) and a final $3 \times 3$ convolution to strip transposed-convolution checkerboard artifacts.
* **The Patch-QGAN Detour:** Next, I split the $16 \times 16$ canvas into patches, assigning tiny quantum sub-generators to each patch and stitching them together for the shared `Critic16`.
* **Why It Hit a Ceiling:**
  Patch boundaries created visible seams, 16×16 resolution left almost no room for readable creature anatomy (eyes, limbs, horns), and training a quantum generator directly in pixel space meant spending precious quantum capacity just learning that *"the background corners should be white."*

![Early 16x16 Monochrome WGAN-GP & Patch-QGAN Grid](docs/images/patch_qgan_monochrome_grid.png) 


*Figure 1: Early $16 \times 16$ monochrome experiments—a fun proof of concept, but too fragmented and low-res for a full-color Creature Dex.*

**The Takeaway:** Don't ask 8 qubits to paint individual pixels. Ask 8 qubits to invent *concepts*, and let a classical neural network handle the pixels.

---

## Act II —  The Pivot to a 32×32 Conv-VAE & Latent QGAN

To give the creatures room to breathe (and color!), I moved to a **two-stage Latent Quantum Generative architecture**:

```mermaid
flowchart LR
    A["8-Qubit Circuit<br/>(Z + ZZ + X Ansatz)<br/>160 Trainable Params"] -->|Expectation Values| B["Latent Vector z<br/>(Standardized)"]
    B --> C["32×32 Conv-VAE<br/>Decoder"]
    C --> D["Raw QPU Sprite<br/>(32×32 RGB)"]
    D --> E["Deterministic 16c<br/>K-Means Shader"]
    E --> F["Guided Remaster<br/>(Nano Banana 3)"]
    F --> G["RGBA Cutout<br/>(Q-Dex Ready)"]
```

* **Architecture:** Residual encoder/decoder blocks (`GroupNorm` + `SiLU`) using nearest-neighbor upsampling + $3 \times 3$ convolutions instead of transposed convolutions to keep pixel grids crisp.
* **Fighting VAE Blur on Pixel Art:** Standard L1/MSE VAEs smear 1px outlines and eyes into mush. I solved this with three targeted training tricks:
  1. **Foreground-weighted L1 Loss:** Applies $3\times$ weight to non-white pixels so the network cannot cheat by getting an easy low loss on the white background.
  2. **Edge L1 Loss:** Explicitly matches horizontal and vertical pixel differences ($\Delta_x, \Delta_y$) to preserve sharp 1px outlines and eyes.
  3. **Delayed PatchGAN Sharpening:** A spectral-normed `PatchDiscriminator32` (Hinge loss) stays off for the first 40 epochs while reconstruction stabilizes, then ramps in smoothly over 20 epochs alongside a tiny KL weight ($\beta = 10^{-4}$).
* **Why a Naive Gaussian Prior Wasn't Enough:** Decoding random draws from a naive Gaussian prior in 24D space (`prior_vs_noisy.png`) still produced blurry, off-manifold blobs—proving that the real sprites lived on a structured, non-Gaussian manifold inside $\mathbb{R}^{24}$. That gave the quantum generator a clear job: **learn that exact 24D latent manifold.**

---

## Act III — The Hardware-Efficient 8-Qubit Latent QGAN

With `ConvVAE32` frozen, I trained an 8-qubit parameterized quantum circuit (`QuantumLatentGenerator` in `latent_qgan.py`) via WGAN-GP directly in the 24D standardized latent space (`08_train_latent_qgan.py`). Every design choice was made with real IBM superconducting silicon in mind:

* **160 Trainable Parameters (No Classical Mixing):** 6 layers of $R_Y, R_Z$ rotations ($7 \times 8 \times 2 = 112$ quantum gate angles) plus 48 per-axis diagonal scale and shift parameters—zero classical cross-feature mixing, ensuring the quantum circuit itself learns the latent correlations.
* **Mid-Circuit Data Re-Uploading:** Input noise angles $u \in [-\pi, \pi]^8$ are encoded via $R_Y(u_q)$ at the start *and* re-uploaded at layer 3 to boost expressivity without adding extra qubits.
* **Zero-SWAP Entanglement:** Alternating nearest-neighbor `CZ` brickwall layers map natively onto IBM Heron's heavy-hex coupling graph with **zero SWAP gate overhead**.
* **24 Observables in Only 2 Measurement Bases:** The circuit reads out:
  $$\langle Z_q \rangle\;(8) \;\;+\;\; \langle Z_q Z_{q+1} \rangle\;(8) \;\;+\;\; \langle X_q \rangle\;(8) \;=\; 24\text{ latent dims}$$
  Because single-qubit $Z_q$ and adjacent $Z_q Z_{q+1}$ observables commute, **all 24 latent dimensions are measured on real hardware using just 2 circuit executions per creature** (one $Z$-basis shot batch and one $X$-basis shot batch).

### Quantum vs. Classical: Does the Quantum Circuit Actually Pull Its Weight?

A fair criticism of hybrid QML projects is: *"Isn't the classical VAE doing all the work?"*
To test whether the 8-qubit generator genuinely learned the latent distribution—rather than just outputting random noise that the VAE decoded—I tracked multi-scale RBF Maximum Mean Discrepancy ($\sigma \in \{1, 2, 4, 8\}$, lower is better) every 10 epochs and restored the best checkpoint. On 512 held-out test draws, the 160-parameter quantum generator was benchmarked against a naive Gaussian prior, a parameter-matched classical MLP (`8 → 4 → 24`, 156 params), and an unconstrained classical MLP (`8 → 64 → 64 → 24`, ~6.3k params):

| Generator Architecture | Trainable Parameters | Held-Out MMD ($\downarrow$) | Notes |
| :--- | :---: | :---: | :--- |
| **8-Qubit `Z+ZZ+X` Quantum Generator** | **160** | **0.0062** | Strong manifold alignment at extreme parameter efficiency |
| Classical Baseline (Matched Size) | 156 | 0.0661 | ~10× worse MMD at the same parameter budget |
| Classical Baseline (Unconstrained MLP) | ~6,300 | 0.0051 | Slightly better, but requires ~39× more parameters |

At nearly identical parameter counts (`160` vs. `156`), the entangled 8-qubit circuit achieved an **order-of-magnitude lower MMD** (`0.0062` vs. `0.0661`), nearly matching a classical network with **39$\times$ more parameters**.

---

## Act IV — Fighting Blobbiness (`d1` / `d5`) & Muddiness (K-Means)

Getting a low MMD score on paper is one thing; getting sprites that actually look like *creatures* instead of colorful amoebas is another. Two distinct visual enemies showed up immediately:

### Enemy #1: Blobbiness (Tuning `d1` and `d5`)
Early VAE/latent decodes suffered from classic "average-face" syndrome—limbs melted into torsos, silhouettes rounded off into soft blobs, and sharp features like horns or wings got smoothed away. To pull genuinely distinct, limbed creatures out of the 24D latent space without cherry-picking by hand, I built a deterministic **Goldilocks Selector** (`src/eval/goldilocks.py`) combining $k$-NN manifold distances with pixel-level silhouette geometry:

* **Novelty Floor ($d_1$ — 1-NN Euclidean distance):**
  $$d_1(z) = \min_{i} \| z - z_i^{\text{real}} \|_2$$
  Enforcing a self-calibrated floor ($d_1 \ge \max(1.20, P_{60}(\text{real } d_1))$) guarantees the quantum circuit is inventing a genuinely new hybrid rather than memorizing an existing Pokémon.
* **Manifold Fidelity ($d_5$ — 5-NN mean Euclidean distance):**
  $$d_5(z) = \frac{1}{5} \sum_{j=1}^{5} \| z - z_{(j)}^{\text{real}} \|_2$$
  Targeting the healthy **mid-ring manifold band** $d_5 \in [2.75, 4.35]$ avoids both overly safe dead-center blobs ($d_5 < 2.75$) and off-manifold static ($d_5 > 4.35$).
* **Anti-Blob Silhouette Scoring (`score_silhouette`):** Every surviving $32 \times 32$ decode is scored on:
  * **Silhouette Complexity ($P / \sqrt{A}$):** 4-connected boundary edge count divided by $\sqrt{\text{area}}$. A featureless square/blob scores $\approx 4.0$, whereas a limbed creature scores $5.5\text{–}7.8$ (capped at $8.2$ so jagged static cannot game the score).
  * **Footprint & Cohesion:** Keeps foreground area within $[17\%, 56\%]$ and requires $\ge 80\%$ of foreground pixels to belong to a single 8-connected body.
  * **Vibrancy:** Rewards bold foreground chroma.
* **Greedy Latent Spacing:** When curating the Top-25 QPU roster from a 256-candidate pool (with mild input truncation $u \in [-0.88\pi, 0.88\pi]^8$), the selector enforces a minimum pairwise $L_2$ distance ($\ge \max(3.2, 1.45 \times \text{median real } d_1)$) so the final Dex has zero near-clones. The same selector powers the on-demand **Personal Quanti-mon** mode—hashing any trainer name via SHA-256 into a 32-draw quantum mini-pool and returning the single highest-appeal pick.

![Goldilocks Anti-Blob Top-25 Roster](docs/images/goldilocks_antiblob_top25.png)
*Figure 2: The Goldilocks Anti-Blob Top-25 roster—combining $d_1$/$d_5$ manifold filtering with $P/\sqrt{A}$ silhouette complexity to pull distinct, limbed creatures out of the 24D latent space.*

### Enemy #2: Muddiness (Palette Snapping & K-Means)

Even with crisp silhouettes, a convolutional decoder naturally outputs continuous, anti-aliased RGB gradients—which look muddy when blown up as retro pixel art.

To fix this deterministically , I built a **16-Color Crisp Pixel Shader**:
1. **K-Means Palette Quantization:** Extracts the 16 dominant colors of each raw 32×32 QPU decode and snaps every foreground pixel to its nearest cluster center, instantly killing color mud.
2. **Automatic Dark Outlining:** Traces the foreground silhouette with a 1px dark outline so every creature reads cleanly like a Game Boy Advance / Nintendo DS sprite.
![Raw QPU vs 16c Crisp Shader](docs/images/preset_shootout.png)
*Figure 3: Raw $32 \times 32$ Conv-VAE decodes compared against the deterministic 16-color K-Means pixel shader and automatic dark outlining.*

---

## Act V — Running on Real IBM Quantum Hardware (`ibm_marrakesh`)

With the trained weights and Top-25 anti-blob seeds exported to pure JSON, I executed inference on IBM's Heron-class superconducting processor, **`ibm_marrakesh`**.

Real quantum hardware isn't a noiseless simulator: gate errors and readout noise gently attenuate Pauli expectation values toward zero, creating a measurable latent drift $\Delta z = \| z_{\text{QPU}} - z_{\text{sim}} \|_2$ on every creature slot.

![Simulator vs IBM Marrakesh Observable Drift](docs/images/observable_drift.png)
*Figure 4: Simulator vs. real `ibm_marrakesh` QPU expectation values—hardware noise attenuates extreme amplitudes slightly while preserving the core latent structure.*

Because the `ConvVAE32` latent space is smooth, this small hardware drift didn't ruin the creatures—it acted like a subtle, physical perturbation on the creature's traits.

All 25 QPU-generated latent vectors and their hardware telemetry are archived in `assets/qpu_results/ibm_qpu_top25.json`.

---

## Act VI — Guided Post-Processing (Nano Banana 3 + Transparency)
At 32×32, the deterministic **16c Shader** sprites are genuinely charming and faithful to the QPU—you can inspect every single one of them in the Q-Dex by clicking the **`16c`** or **`Raw QPU`** toggle. To elevate the 25 `ibm_marrakesh` sprites to a polished indie-game standard *without* letting an AI model ignore the quantum computer and hallucinate something unrelated, I ran a **restrictive image-to-image refinement pass** using `google/gemini-nano-banana-3` (`1K` resolution):

* **Strict Silhouette Fidelity:** The prompt explicitly forbade changing the creature's pose, silhouette, or core color palette—restricting the model to acting as a pixel-art illustrator cleaning up the QPU's $32 \times 32$ sketch.
* **Quantitative Faithfulness Checks:** Every refined sprite was automatically scored against its raw `ibm_marrakesh` QPU parent (`assets/refined/openrouter/manifest.json`), with **0 of 25 sprites flagged** for drifting off-model:

| Faithfulness Metric | Mean (25 Slots) | Min | Max |
| :--- | :---: | :---: | :---: |
| **Silhouette IoU** | **0.925** | 0.769 (`#17` Voltiram) | 0.991 (`#00` Mossgolem) |
| **Color Correlation** | **0.841** | 0.694 (`#12` Axoflutter) | 0.923 (`#04` Amethor) |
| **Flagged Hallucinations** | **0 / 25** | — | — |

* **Highlight-Safe Transparency:** To let creatures bob freely over animated sunbursts and pixel habitats, I wrote a local RGBA background stripper (`strip_white_background`). Instead of naive global white thresholding (which punches holes in white wool, eyes, and blades), it runs an exterior border flood-fill + outline-guarded interior hole check + 2px anti-aliasing defringe.

![3-Stage QPU Roster Comparison](docs/images/qpu_3stage_roster_2.png)
*Figure 5: The complete 25-creature `ibm_marrakesh` roster across all three stages: Raw QPU Decode → 16c Deterministic Shader → Remastered Pixel Art.*

![Transparency QA Sheet](docs/images/transparency_qa_grid.png)
*Figure 6: Transparency QA sheet on a dark slate checkerboard—verifying clean cutouts with zero white halos and intact interior white highlights.*

---

## Epilogue — Putting It All Together: The $0-Cost Q-Dex

To showcase the creatures with a playful, handheld-console aesthetic (and keep hosting strictly `$0/month`), the frontend was built as a **modular Vanilla HTML/CSS/JS Single-Page Application**:

* **Zero Build Step, Instant Transitions:** Hash-based routing (`#home`, `#dex`, `#about`) caches lightweight HTML partials in memory so switching screens is instantaneous with zero page reloads.
* **Full Transparency Into the Pipeline:** Every creature card in the Q-Dex includes a live **`Remastered | 16c | Raw QPU`** toggle—so anyone browsing the cute pixel art is always one click away from seeing the exact raw $32 \times 32$ `ibm_marrakesh` output underneath.

### What's Next?
* **Habitats:** Generating pixel-art biomes (*Crystal Cavern*, *Ember Highlands*, *Whispering Canopy*, *Frost Peak*, *Starlight Meadow*) where transparent Quanti-mons roam and bob.
* **Trainer Summoner:** Letting visitors draw their own personal 8-qubit Quanti-mon and submit fresh captures to the global Q-Dex.