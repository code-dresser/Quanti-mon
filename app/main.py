import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from app.config import ALLOWED_ORIGINS
from app.dex_store import DexStore
from app.pipeline import FishingPipeline, resolve_seed
from app.quantum_engine import QuantumEngine
from app.schemas import DexEntry, DexListResponse, FishRequest, FishResponse, RegisterRequest

_runtime: dict = {}


def _client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for")
    if fwd:
        return fwd.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _runtime["store"] = DexStore()
    _runtime["pipeline"] = FishingPipeline(QuantumEngine())
    yield
    _runtime.clear()


app = FastAPI(title="Quanti-mons Quantum Sea API", lifespan=lifespan)


app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)


@app.get("/")
@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "quantimons-quantum-sea",
        "ready": "pipeline" in _runtime,
        "remaster_enabled": bool(os.environ.get("OPENROUTER_API_KEY")),
    }
    
@app.get("/api/dex", response_model=DexListResponse)
def list_comunity_dex():
    store: DexStore = _runtime["store"]
    return DexListResponse(creatures=store.list_creatures())

@app.get("/api/sprites/{stage}/{dex_id}.png")
def get_community_sprite(stage: str, dex_id: str):
    store: DexStore = _runtime["store"]
    path = store.get_sprite_path(stage,dex_id)
    return FileResponse(path,media_type="image/png", headers={"Cache-Control": "public, max-age=31536000, immutable"})


@app.post("/api/fish", response_model=FishResponse)
def fish_quantum_sea(req: FishRequest, request: Request):
    store: DexStore = _runtime["store"]
    pipeline: FishingPipeline = _runtime["pipeline"]

    seed_text, seed_hash = resolve_seed(req.seed)

    # Reuse existing registered or recent pending catch for the same seed (saves OpenRouter credits)
    existing = store.lookup_existing_seed(seed_hash)
    if existing is not None:
        return existing

    will_remaster = bool(req.remaster and os.environ.get("OPENROUTER_API_KEY"))
    store.check_and_reserve(_client_ip(request), uses_remaster=will_remaster)

    out = pipeline.cast(req, seed_text=seed_text, seed_hash=seed_hash)
    return store.stage_pending_catch(
        seed_hash=seed_hash,
        lore=out.lore,
        raw_pil=out.raw_pil,
        crisp_pil=out.crisp_pil,
        remastered_pil=out.remastered_pil,
    )


@app.post("/api/register", response_model=DexEntry)
def register_to_dex(req: RegisterRequest):
    store: DexStore = _runtime["store"]
    return store.register_catch(req.catch_token)