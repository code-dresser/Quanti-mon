import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

WEIGHTS_PATH = Path(
    os.getenv("QGAN_WEIGHTS_PATH", ROOT / "assets/trained_weights/latent_qgan_8q_qpu_ready.json")
)
VAE_CKPT_PATH = Path(
    os.getenv("VAE_CKPT_PATH", ROOT / "checkpoints/conv_vae_gan_32.pt")
)
# Uses /data on Modal Volume in production, ./data/dex_vol when testing locally
DATA_DIR = Path(os.getenv("DEX_DATA_DIR", ROOT / "data/dex_vol"))


ALLOWED_ORIGINS = [
    "https://code-dresser.github.io",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
]

# OpenRouter models (both use OPENROUTER_API_KEY)
REMASTER_MODEL = os.getenv("REMASTER_MODEL", "google/gemini-nano-banana-3")
REMASTER_RESOLUTION = os.getenv("REMASTER_RESOLUTION", "1K")
LORE_MODEL = os.getenv("LORE_MODEL", "google/gemini-3.5-flash-lite")
# Static Q-Dex holds #001..#025; community catches begin at #026
DEX_START_NUMBER = 25
PENDING_TTL_S = 3600  # Unregistered previews stay claimable for 1 hour

# Cost & abuse guardrails
IP_RATE_LIMIT_MAX = int(os.getenv("IP_RATE_LIMIT_MAX", "5"))
IP_RATE_LIMIT_WINDOW_S = float(os.getenv("IP_RATE_LIMIT_WINDOW_S", "300"))  # 5 casts / 5 min / IP
DAILY_REMASTER_CAP = int(os.getenv("DAILY_REMASTER_CAP", "40"))
SEED_CACHE_MAX = int(os.getenv("SEED_CACHE_MAX", "64"))

# Matches web/styles.css & web/js/habitats.js exactly
OFFICIAL_TYPES: tuple[str, ...] = (
    "Normal", "Fire", "Water", "Electric", "Grass", "Ice",
    "Fighting", "Poison", "Ground", "Flying", "Psychic", "Bug",
    "Rock", "Ghost", "Dragon", "Dark", "Steel", "Fairy",
)

VALID_HABITATS: tuple[str, ...] = (
    "frost-peak",
    "whispering-canopy",
    "ember-highlands",
    "starlight-meadow",
    "crystal-cavern",
)

TYPE_TO_BIOME: dict[str, str] = {
    "Ice": "frost-peak",
    "Water": "frost-peak",
    "Flying": "frost-peak",
    "Grass": "whispering-canopy",
    "Bug": "whispering-canopy",
    "Poison": "whispering-canopy",
    "Fire": "ember-highlands",
    "Ground": "ember-highlands",
    "Fighting": "ember-highlands",
    "Electric": "starlight-meadow",
    "Fairy": "starlight-meadow",
    "Normal": "starlight-meadow",
    "Rock": "crystal-cavern",
    "Steel": "crystal-cavern",
    "Psychic": "crystal-cavern",
    "Ghost": "crystal-cavern",
    "Dark": "crystal-cavern",
    "Dragon": "crystal-cavern",
}