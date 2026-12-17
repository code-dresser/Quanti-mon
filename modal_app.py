import os
import sys
from pathlib import Path
import modal

ROOT = Path(__file__).resolve().parent

app = modal.App("quantimons-quantum-sea")
dex_volume = modal.Volume.from_name("quantimons-dex-vol", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.4,<2.7",
        index_url="https://download.pytorch.org/whl/cpu",
        extra_index_url="https://pypi.org/simple",
    )
    .pip_install(
        "fastapi[standard]>=0.115,<1.0",
        "pennylane>=0.42.3,<0.46",
        "numpy>=1.26,<3.0",
        "pillow>=10.4,<12.0",
        "requests>=2.32,<3.0",
    )
    .add_local_dir(
        ROOT / "app",
        remote_path="/root/app",
        ignore=["**/__pycache__", "**/*.pyc"],
    )
    .add_local_dir(
        ROOT / "src",
        remote_path="/root/src",
        ignore=["**/__pycache__", "**/*.pyc"],
    )
    .add_local_dir(
        ROOT / "web",
        remote_path="/root/web",
    )
    .add_local_file(
        ROOT / "assets/trained_weights/latent_qgan_8q_qpu_ready.json",
        remote_path="/root/assets/trained_weights/latent_qgan_8q_qpu_ready.json",
    )
    .add_local_file(
        ROOT / "checkpoints/conv_vae_gan_32.pt",
        remote_path="/root/checkpoints/conv_vae_gan_32.pt",
    )
)


@app.function(
    image=image,
    cpu=1.0,
    memory=2048,
    scaledown_window=60,
    max_containers=1,
    timeout=120,
    volumes={"/data": dex_volume},
    secrets=[modal.Secret.from_name("quantimons-secrets")],
)
@modal.concurrent(max_inputs=50)
@modal.asgi_app()
def web():
    os.environ["DEX_DATA_DIR"] = "/data"
    if "/root" not in sys.path:
        sys.path.insert(0, "/root")

    from app.dex_store import set_commit_hook
    from app.main import app as fastapi_app

    set_commit_hook(dex_volume.commit)
    return fastapi_app
