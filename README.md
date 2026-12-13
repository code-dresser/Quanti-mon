# Quanti-mons

**Pixel-art elemental creatures born on an IBM Heron quantum processor (`ibm_marrakesh`) and housed in an interactive retro Q-Dex.**

[![Live Q-Dex](https://img.shields.io/badge/Live_Demo-Open_Q--Dex-ff8599?style=for-the-badge)](https://code-dresser.github.io/Quanti-mon/)
[![Hardware](https://img.shields.io/badge/QPU-IBM_Heron_(ibm__marrakesh)-6929C4?style=for-the-badge&logo=ibm)](assets/qpu_results/ibm_qpu_top25.json)
[![Devlog](https://img.shields.io/badge/Read-Technical_Devlog-ffd447?style=for-the-badge)](DEVLOG.md)

Every creature in the Q-Dex starts as a real superconducting quantum measurement—not a text prompt. An 8-qubit parameterized circuit (`160` trainable parameters) learns the 24D latent manifold of a custom 32×32 Conv-VAE, executes on real IBM Quantum hardware, and passes through deterministic pixel-art shading and silhouette-locked refinement.

![3-Stage IBM QPU Roster](docs/images/qpu_3stage_roster_2.png)

---

## Highlights

* **Real Quantum Hardware Execution:** All 25 Q-Dex creatures were sampled on **`ibm_marrakesh`** (`4,096` shots per basis, 2Q depth `6`, **zero SWAP gates** on heavy-hex topology, 24 observables measured in just 2 bases).
* **Parameter-Efficient Quantum Manifold Learning:** At `160` trainable parameters (with zero classical cross-feature mixing), the entangled 8-qubit `Z + ZZ + X` circuit reaches **0.0062 RBF-MMD**—an order of magnitude better than a parameter-matched 156-parameter classical MLP (`0.0661`), nearly matching a ~6.3k-parameter unconstrained MLP (`0.0051`).
* **Anti-Blob Curation (`GoldilocksSelector`):** Combines $k$-NN manifold bounds ($d_1$ novelty floor and $d_5 \in [2.75, 4.35]$) with perimeter-to-area silhouette complexity ($P / \sqrt{A}$) to surface distinct, limbed creatures without hand cherry-picking.
* **Full Pipeline Transparency:** Every entry in the web Q-Dex lets you toggle live between **Remastered**, **16c** (deterministic K-Means++ pixel shader), and **Raw QPU** (32×32 `ibm_marrakesh` decode).
* **Interactive Archipelago & Wildlife Live Cams:** Explore a pixel-art region map across 5 biomes (*Frost Peak*, *Whispering Canopy*, *Ember Highlands*, *Starlight Meadow*, and *Crystal Cavern*) with deterministic session- and time-based creature migrations.

> For the full engineering write-up—from early 16×16 monochrome Patch-QGAN baselines to MMD benchmarks, hardware observable drift plots, and faithfulness checks—read **[DEVLOG.md](DEVLOG.md)**.

---

## Pipeline at a Glance

```text
8-Qubit Z+ZZ+X Circuit (ibm_marrakesh, 160 params)
        │  2 measurement bases -> 24D standardized latent vector
        ▼
32×32 Conv-VAE Decoder (GroupNorm + SiLU + PatchGAN sharpening)
        │  Raw 32×32 RGB QPU sprite
        ├──► Deterministic 16-Color K-Means++ Shader + 1px sel-out  ("16c" view)
        └──► Silhouette-Locked Neural Remaster (0.925 mean IoU)
                └──► Flood-Fill RGBA Cutout                         ("Remastered" view)
```

---

## Run the Web App Locally

The frontend is a zero-build Vanilla HTML/CSS/JS Single-Page Application—any static HTTP server works:

```bash
python -m http.server -d web 8000
```

Then open **`http://localhost:8000`** in your browser. *(Tip: inside the Q-Dex, use arrow keys to browse the shelf and `1` / `2` / `3` to flip between Remastered, 16c, and Raw QPU.)*

---

## Repository Layout

```text
├── DEVLOG.md                 # Full technical devlog, benchmarks & drift analysis
├── web/                      # Static SPA deployed to GitHub Pages
│   ├── index.html            # Shell & hash router entry point
│   ├── styles.css            # Handheld-console UI, type palettes & live-cam HUD
│   ├── views/                # HTML partials (home, dex, habitats, trainers, about)
│   ├── js/                   # Modular ES6 view controllers & migration RNG
│   ├── data/pokedex.json     # 25-creature metadata & biome assignments
│   └── assets/               # Transparent 3-stage sprites + pixel-art habitats
├── src/
│   ├── models/               # ConvVAE32, PatchDiscriminator32, QuantumLatentGenerator
│   ├── eval/goldilocks.py    # d1/d5 manifold filter & P/sqrt(A) silhouette scorer
│   └── postprocess/          # 16c K-Means shader, neural refiner & RGBA stripper
├── scripts/                  # End-to-end training, IBM QPU execution & web export scripts
├── assets/                   # Frozen quantum weights & archived ibm_marrakesh telemetry
└── docs/images/              # Devlog figures & QA grids
```

---

## Roadmap

- [x] 32×32 Conv-VAE + 8-qubit Latent QGAN trained & benchmarked
- [x] Live inference executed on `ibm_marrakesh` (`25` curated creatures)
- [x] Interactive Q-Dex with 3-stage pipeline viewer (`Remastered | 16c | Raw QPU`)
- [x] Pixel-art Archipelago map & 5 wildlife live-cam biomes
- [ ] **Trainers / Quantum Sea Fishing:** Python FastAPI backend for on-demand personal 8-qubit creature summoning