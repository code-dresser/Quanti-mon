from pydantic import BaseModel, Field

class FishRequest(BaseModel):
    seed: str | None = Field(
    default=None,
    max_length=96,
    description="Trainer name or browser-generated unique hash. Empty = random quantum-foam cast.",
    )
    pool_size: int = Field(default=32, ge=8, le=48)
    angle_scale: float = Field(default=0.88, ge=0.5, le=1.0)
    remaster: bool = Field(
        default=True,
        description="Run Nano Banana remaster + Vision lore. Set false for free/instant 16c preview.",
    )
    
class CreatureLore(BaseModel):
    name: str
    type: str
    habitat: str
    description: str


class SpriteStages(BaseModel):
    raw: str
    crisp: str
    remastered: str | None = None


class QuantumMetrics(BaseModel):
    d1: float
    d5: float
    complexity: float
    appeal: float
    silhouette_iou: float | None = None
    color_corr: float | None = None
    
class FishResponse(BaseModel):
    seed: str
    seed_hash: str
    cached: bool = False
    remastered_ok: bool
    lore: CreatureLore
    sprites: SpriteStages
    metrics: QuantumMetrics
    quantum_angles: list[float]