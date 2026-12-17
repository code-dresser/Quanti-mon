# Quanti-mons

**Pixel-art elemental creatures born on an IBM Heron quantum processor (`ibm_marrakesh`) and housed in an interactive retro Q-Dex.**

[![Play Quanti-mons](https://img.shields.io/badge/Live_App-Enter_the_Quantum_Sea-ff8599?style=for-the-badge)](https://jvut123--quantimons-quantum-sea-web.us-east.modal.run/) [![Hardware](https://img.shields.io/badge/QPU-IBM_Heron_\(ibm__marrakesh\)-6929C4?style=for-the-badge&logo=ibm)](assets/qpu_results/ibm_qpu_top25.json) [![Devlog](https://img.shields.io/badge/Read-Technical_Devlog-ffd447?style=for-the-badge)](DEVLOG.md)

Every creature in the Q-Dex starts as a real superconducting quantum measurement—not a text prompt. An 8-qubit parameterized circuit (`160` trainable parameters) learns the 24D latent manifold of a custom 32×32 Conv-VAE, executes on real IBM Quantum hardware, and passes through deterministic pixel-art shading and silhouette-locked refinement.

> **[Launch the Live Q-Dex & Quantum Sea Fishing App →](https://jvut123--quantimons-quantum-sea-web.us-east.modal.run/)** *(serverless container on Modal—if it's been idle, give the QPU \~3–5 seconds to wake up on first load!)*

![3-Stage IBM QPU Roster](docs/images/qpu_3stage_roster_2.png)

---

## Highlights

* **Real Quantum Hardware Execution:** The founding 25 Q-Dex creatures (`#001`–`#025`) were sampled on **`ibm_marrakesh`** (`4,096` shots per basis, 2Q depth `6`, **zero SWAP gates** on heavy-hex topology, 24 observables measured in just 2 bases).
* **Live Quantum Sea Fishing (`#trainers`):** Cast a line on demand into the 8-qubit latent sea. Enter a **Trainer Name** for a deterministic personal catch or leave it blank to pull a random drifter from the quantum foam—complete with live Nano Banana remastering, Vision AI Dex lore, and one-click **Register to Q-Dex** (`#026+`) that immediately releases your creature into the global Q-Dex and its matching biome.
* **Parameter-Efficient Quantum Manifold Learning:** At `160` trainable parameters (with zero classical cross-feature mixing), the entangled 8-qubit `Z + ZZ + X` circuit reaches **0.0062 RBF-MMD**—an order of magnitude better than a parameter-matched 156-parameter classical MLP (`0.0661`), nearly matching a \~6.3k-parameter unconstrained MLP (`0.0051`).
* **Anti-Blob Curation (`GoldilocksSelector`):** Combines $k$-NN manifold bounds ($d_1$ novelty floor and $d_5 \in [2.75, 4.35]$) with perimeter-to-area silhouette complexity ($P / \sqrt{A}$) to surface distinct, limbed creatures without hand cherry-picking.
* **Full Pipeline Transparency & Paginated Q-Dex:** Browse the 20-per-page wooden shelf and toggle any entry—static or community-caught—live between **Remastered**, **16c** (deterministic K-Means++ pixel shader), and **Raw QPU** (32×32 decode).
* **Interactive Archipelago & Wildlife Live Cams:** Explore a pixel-art region map across 5 biomes (*Frost Peak*, *Whispering Canopy*, *Ember Highlands*, *Starlight Meadow*, and *Crystal Cavern*) with deterministic session- and time-based creature migrations.
* **Unified Single-Origin Architecture:** FastAPI on Modal serves the Vanilla JS SPA, SQLite-backed Q-Dex (`#001`–`#025` seeded + `#026+` persisted on a Modal Volume), sprite endpoints, and live quantum inference from one roof—zero CORS, zero split-host drift, and built-in rate/daily cost caps.

> For the full engineering write-up—from early 16×16 monochrome Patch-QGAN baselines to MMD benchmarks, hardware observable drift plots, and faithfulness checks—read **[DEVLOG.md](DEVLOG.md)**.

---

## Pipeline at a Glance

```text
8-Qubit Z+ZZ+X Circuit (ibm_marrakesh / PennyLane live sim, 160 params)
        │  2 measurement bases -> 24D standardized latent vector
        ▼
32×32 Conv-VAE Decoder (GroupNorm + SiLU + PatchGAN sharpening)
        │  Raw 32×32 RGB sprite
        ├──► Deterministic 16-Color K-Means++ Shader + 1px sel-out  ("16c" view)
        └──► Silhouette-Locked Neural Remaster (0.925 mean IoU)
                └──► Flood-Fill RGBA Cutout + Vision AI Lore        ("Remastered" view)
                        └──► SQLite Q-Dex & Habitat Live Cams       (#026+ community catches)
```

---

## Run the Web App Locally

The frontend, SQLite Q-Dex, and Quantum Sea API all run from a single FastAPI server:

```bash
uvicorn app.main:app --reload --port 7860
```

Then open **`http://127.0.0.1:7860`** in your browser.

* **Free Local Sandbox:** Without `OPENROUTER_API_KEY` set, `/api/fish` runs the full 8-qubit PennyLane + Conv-VAE + 16-color shader pipeline locally for `$0` and uses fallback lore.
* **Enable Live Remastering Locally (Optional):** Export `OPENROUTER_API_KEY` in your shell before starting `uvicorn` to test Nano Banana remastering and Vision AI Dex entries locally.
* **Keyboard Shortcuts:** Inside the Q-Dex, use arrow keys to browse the shelf and `1` / `2` / `3` to flip between **Remastered**, **16c**, and **Raw QPU**.

---

## Repository Layout

```text
├── DEVLOG.md                 # Full technical devlog, benchmarks & drift analysis
├── modal_app.py              # Serverless Modal ASGI deployment + persistent Volume
├── app/                      # Unified FastAPI backend & Quantum Sea fishing API
│   ├── main.py               # /health, /api/dex, /api/fish, /api/register, /api/sprites + SPA mount
│   ├── dex_store.py          # SQLite Q-Dex (#001-#025 seeded + #026+ community), pending staging & caps
│   ├── pipeline.py           # End-to-end 8-qubit -> VAE -> shader -> remaster -> lore orchestrator
│   ├── quantum_engine.py     # Frozen 8-qubit PennyLane + Conv-VAE inference wrapper
│   ├── schemas.py            # Pydantic request/response contracts
│   └── config.py             # Paths, model IDs, type-to-biome map & rate/daily guardrails
├── web/                      # Zero-build Vanilla HTML/CSS/JS SPA served by FastAPI
│   ├── index.html            # Shell & hash router entry point
│   ├── styles.css            # Handheld-console UI, type palettes, fishing deck & live-cam HUD
│   ├── views/                # HTML partials (home, dex, habitats, trainers, about)
│   ├── js/                   # Modular ES6 controllers (store, dex, habitats, trainers, home, about)
│   ├── data/pokedex.json     # Founding 25-creature seed metadata & biome assignments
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

* \[x\] 32×32 Conv-VAE + 8-qubit Latent QGAN trained & benchmarked
* \[x\] Live inference executed on `ibm_marrakesh` (`25` curated creatures)
* \[x\] Interactive Q-Dex with 3-stage pipeline viewer (`Remastered | 16c | Raw QPU`) & 20-per-page pagination
* \[x\] Pixel-art Archipelago map & 5 wildlife live-cam biomes
* \[x\] **Trainers / Quantum Sea Fishing:** Unified FastAPI + SQLite + Modal deployment for on-demand 8-qubit summoning and global `#026+` Q-Dex registration