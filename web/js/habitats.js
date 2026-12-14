import { loadCreatures, spritePath } from "./store.js";

// Rotates wildlife activity every 10 minutes AND on each new browser session
const MIGRATION_WINDOW_MS = 10 * 60 * 1000;
const SESSION_SEED_KEY = "quantimons_migration_seed";

const BIOMES = [
  {
    id: "frost-peak",
    cam: "CAM-01",
    name: "Frost Peak",
    image: "assets/habitats/frost_peak.webp",
    pin: { x: 47, y: 26 },
    accent: "#7ee0f0",
    fallbackBg: "linear-gradient(180deg, #9bd3ff 0%, #d9f4ff 55%, #eef9ff 100%)",
    tagline: "Crisp alpine glaciers and shimmering aurora winds.",
    spots: [
      { x: 35, y: 68, scale: 0.80, flip: false }, // left pine & crystal snowbank
      { x: 53, y: 66, scale: 0.78, flip: true },  // center valley overlook under aurora
      { x: 72, y: 71, scale: 0.86, flip: true },  // right stepped crystal terrace
      { x: 26, y: 79, scale: 0.94, flip: false }, // left-mid open snow drift
      { x: 58, y: 84, scale: 1.02, flip: true },  // center-right foreground snowfield
      { x: 80, y: 84, scale: 1.00, flip: true },  // far-right snow clearing
    ],
  },
  {
    id: "whispering-canopy",
    cam: "CAM-02",
    name: "Whispering Canopy",
    image: "assets/habitats/whispering_canopy.webp",
    pin: { x: 20, y: 44 },
    accent: "#6ee09a",
    fallbackBg: "linear-gradient(180deg, #87d6a5 0%, #c6f2c2 55%, #8ec77b 100%)",
    tagline: "Sun-dappled ancient oaks and quiet mossy clearings.",
    spots: [
      { x: 30, y: 56, scale: 0.76, flip: false }, // perched on mossy fallen log in sunbeams
      { x: 46, y: 56, scale: 0.72, flip: true },  // sunlit grass bank beside the brook
      { x: 73, y: 72, scale: 0.88, flip: true },  // right clearing near flowering bush
      { x: 25, y: 76, scale: 0.94, flip: false }, // left-mid meadow by oak roots
      { x: 53, y: 76, scale: 0.94, flip: false }, // center sunlit meadow clearing
      { x: 68, y: 86, scale: 1.04, flip: true },  // foreground dirt path (right)
    ],
  },
  {
    id: "ember-highlands",
    cam: "CAM-03",
    name: "Ember Highlands",
    image: "assets/habitats/ember_highlands.webp",
    pin: { x: 77, y: 40 },
    accent: "#ff8c5a",
    fallbackBg: "linear-gradient(180deg, #ffae82 0%, #e07655 55%, #754942 100%)",
    tagline: "Warm basalt plateaus beside glowing magma falls.",
    spots: [
      { x: 32, y: 63, scale: 0.80, flip: false }, // left flat cliff-rim overlook slab
      { x: 49, y: 65, scale: 0.82, flip: true },  // center flat cliff-rim overlook slab
      { x: 70, y: 73, scale: 0.88, flip: true },  // right plateau beside lava falls
      { x: 24, y: 77, scale: 0.95, flip: false }, // left-mid cracked basalt plateau
      { x: 52, y: 81, scale: 1.00, flip: false }, // center-foreground plateau
      { x: 76, y: 85, scale: 1.02, flip: true },  // right-foreground rocky plateau
    ],
  },
  {
    id: "starlight-meadow",
    cam: "CAM-04",
    name: "Starlight Meadow",
    image: "assets/habitats/starlight_meadow.webp",
    pin: { x: 36, y: 72 },
    accent: "#ffd95e",
    fallbackBg: "linear-gradient(180deg, #4b5699 0%, #8b7cc2 52%, #7bb890 100%)",
    tagline: "Wildflower hills twinkling beneath a twilight sky.",
    spots: [
      { x: 19, y: 66, scale: 0.80, flip: false }, // left grassy bank above the pond
      { x: 40, y: 68, scale: 0.82, flip: true },  // center-left hillside trail
      { x: 63, y: 65, scale: 0.80, flip: false }, // mid-right slope near fireflies
      { x: 82, y: 68, scale: 0.86, flip: true },  // beneath the crooked firefly tree
      { x: 51, y: 79, scale: 0.96, flip: false }, // center open twilight meadow
      { x: 73, y: 85, scale: 1.04, flip: true },  // right-foreground wildflower patch
    ],
  },
  {
    id: "crystal-cavern",
    cam: "CAM-05",
    name: "Crystal Cavern",
    image: "assets/habitats/crystal_cavern.webp",
    pin: { x: 75, y: 72 },
    accent: "#c58aff",
    fallbackBg: "linear-gradient(180deg, #3b376b 0%, #5e4b96 55%, #3f5578 100%)",
    tagline: "Bioluminescent amethyst spires echoing by the coast.",
    spots: [
      { x: 32, y: 72, scale: 0.82, flip: false }, // back-left slate floor by crystal ledge
      { x: 51, y: 69, scale: 0.80, flip: true },  // center floor under skylight beam
      { x: 77, y: 74, scale: 0.88, flip: true },  // right floor beside glowing crystal spires
      { x: 24, y: 80, scale: 0.94, flip: false }, // mid-left floor above reflective puddle
      { x: 58, y: 84, scale: 1.02, flip: false }, // center-right foreground slate floor
      { x: 83, y: 86, scale: 1.04, flip: true },  // far-right foreground cave floor
    ],
  },
];

// Fallback type -> biome mapping if a creature entry lacks an explicit habitat
const TYPE_TO_BIOME = {
  Ice: "frost-peak",
  Water: "frost-peak",
  Flying: "frost-peak",
  Grass: "whispering-canopy",
  Bug: "whispering-canopy",
  Poison: "whispering-canopy",
  Fire: "ember-highlands",
  Ground: "ember-highlands",
  Fighting: "ember-highlands",
  Electric: "starlight-meadow",
  Fairy: "starlight-meadow",
  Normal: "starlight-meadow",
  Rock: "crystal-cavern",
  Steel: "crystal-cavern",
  Psychic: "crystal-cavern",
  Ghost: "crystal-cavern",
  Dark: "crystal-cavern",
  Dragon: "crystal-cavern",
};

function normalizeBiomeId(rawHabitat, fallbackType) {
  if (rawHabitat) {
    const slug = String(rawHabitat).trim().toLowerCase().replace(/[\s_]+/g, "-");
    if (BIOMES.some((b) => b.id === slug)) return slug;
  }
  return TYPE_TO_BIOME[fallbackType] || "starlight-meadow";
}

function getSessionSeed() {
  try {
    let raw = sessionStorage.getItem(SESSION_SEED_KEY);
    if (!raw) {
      raw = String(Math.floor(Math.random() * 0x7fffffff));
      sessionStorage.setItem(SESSION_SEED_KEY, raw);
    }
    return Number(raw) || 1337;
  } catch {
    return 1337;
  }
}

function hashString(str) {
  let h = 2166136261;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}


function shuffleWithRng(items, rng) {
  const arr = [...items];
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
  return arr;
}
/**
 * Picks 0–5 currently active creatures + randomized standing spots for a biome.
 * Consistent across Region Map and Live Cam within the current session + time window.
 */
function getActiveSpottings(biome, residents) {
  if (!residents.length) return [];

  const timeBucket = Math.floor(Date.now() / MIGRATION_WINDOW_MS);
  const seed = hashString(`${getSessionSeed()}:${timeBucket}:${biome.id}`);
  const rng = mulberry32(seed);

  // Weighted roll for 0..5 creatures: mostly 1–3, occasional quiet (0) or lively (4–5)
  const roll = rng();
  let targetCount;
  if (roll < 0.12) targetCount = 0;
  else if (roll < 0.34) targetCount = 1;
  else if (roll < 0.64) targetCount = 2;
  else if (roll < 0.86) targetCount = 3;
  else if (roll < 0.96) targetCount = 4;
  else targetCount = 5;

  const count = Math.min(targetCount, residents.length, biome.spots.length);
  if (count === 0) return [];

  const chosenCreatures = shuffleWithRng(residents, rng).slice(0, count);
  const chosenSpots = shuffleWithRng(biome.spots, rng).slice(0, count);

  return chosenCreatures
    .map((creature, idx) => ({
      creature,
      spot: chosenSpots[idx],
      idx,
    }))
    .sort((a, b) => a.spot.y - b.spot.y);
}

export async function mountHabitats(root, biomeParam = null) {
  const mapView = root.querySelector("#habitat-map-view");
  const mapPins = root.querySelector("#map-pins");
  const camView = root.querySelector("#habitat-cam-view");
  const camBg = root.querySelector("#cam-bg");
  const camMissing = root.querySelector("#cam-missing");
  const camMissingText = root.querySelector("#cam-missing-text");
  const camCode = root.querySelector("#cam-code");
  const camName = root.querySelector("#cam-name");
  const camDesc = root.querySelector("#cam-desc");
  const camCount = root.querySelector("#cam-count");
  const camStage = root.querySelector("#cam-stage");

  let creatures = [];
  try {
    creatures = await loadCreatures();
  } catch (err) {
    console.error("Failed to load creatures for Habitats:", err);
  }

  // Group creatures by normalized biome ID
  const byBiome = new Map(BIOMES.map((b) => [b.id, []]));
  for (const c of creatures) {
    const bid = normalizeBiomeId(c.habitat, c.type);
    byBiome.get(bid).push(c);
  }

  const activeBiome = biomeParam ? BIOMES.find((b) => b.id === biomeParam) : null;

  if (!activeBiome) {
    // --- MODE 1: Continent Map ---
    mapView.hidden = false;
    camView.hidden = true;
    mapPins.innerHTML = "";

    BIOMES.forEach((biome, idx) => {
      const residents = byBiome.get(biome.id) || [];
      const active = getActiveSpottings(biome, residents);
      const pin = document.createElement("a");
      pin.className = "map-pin" + (active.length === 0 ? " is-quiet" : "");
      pin.href = `#habitats/${biome.id}`;
      pin.style.left = `${biome.pin.x}%`;
      pin.style.top = `${biome.pin.y}%`;
      pin.style.setProperty("--pin-accent", biome.accent);
      pin.style.setProperty("--pulse-delay", `${(-idx * 0.45).toFixed(2)}s`);
      pin.setAttribute(
        "aria-label",
        `Open ${biome.name} live camera (${active.length} Quanti-mons)`
      );
      pin.innerHTML = `
        <span class="pin-label">
          <span class="pin-name">${biome.name}</span>
          <span class="pin-count">${active.length}</span>
        </span>
        <span class="pin-beacon" aria-hidden="true"></span>
      `;
      mapPins.appendChild(pin);
    });

    return;
  }

  // --- MODE 2: Wildlife Live Cam ---
  mapView.hidden = true;
  camView.hidden = false;
  camView.style.background = activeBiome.fallbackBg;

  camCode.textContent = activeBiome.cam;
  camName.textContent = activeBiome.name.toUpperCase();
  camDesc.textContent = activeBiome.tagline;


  // Load biome backdrop with graceful fallback if PNG isn't saved yet
  camMissing.hidden = true;
  camBg.hidden = false;
  camBg.alt = `${activeBiome.name} habitat live camera feed`;
  camBg.onload = () => {
    camMissing.hidden = true;
    camBg.hidden = false;
  };
  camBg.onerror = () => {
    camBg.hidden = true;
    camMissing.hidden = false;
    camMissingText.textContent = `Save ${activeBiome.image} to activate this habitat backdrop.`;
  };
  camBg.src = activeBiome.image;

// Place currently migrated Quanti-mons onto this biome's curated ground spots
  const residents = byBiome.get(activeBiome.id) || [];
  const spottings = getActiveSpottings(activeBiome, residents); 

  camCount.classList.toggle("is-quiet", spottings.length === 0);
  if (spottings.length === 0) {
    camCount.textContent = "All quiet";
  } else if (spottings.length === 1) {
    camCount.textContent = "1 spotted";
  } else {
    camCount.textContent = `${spottings.length} spotted`;
  }

  camStage.innerHTML = "";

  spottings.forEach(({ creature, spot, idx }) => {
    const actor = document.createElement("a");
    actor.className = "cam-actor";
    actor.href = `#dex/${encodeURIComponent(creature.id)}`;
    actor.style.left = `${spot.x}%`;
    actor.style.top = `${spot.y}%`;
    actor.style.zIndex = String(Math.round(spot.y));
    actor.style.setProperty("--actor-scale", String(spot.scale));
    actor.style.setProperty("--bob-delay", `${(-idx * 0.42).toFixed(2)}s`);
    actor.style.setProperty("--bob-dur", `${(2.1 + (idx % 4) * 0.25).toFixed(2)}s`);
    actor.setAttribute(
      "aria-label",
      `Inspect ${creature.name} (#${creature.id}, ${creature.type} type) in Q-Dex`
    );

    actor.innerHTML = `
      <span class="cam-actor-tag">#${creature.id} ${creature.name}</span>
      <span class="cam-actor-shadow" aria-hidden="true"></span>
      <span class="cam-actor-flip${spot.flip ? " is-flipped" : ""}">
        <img
          class="cam-actor-sprite"
          src="${spritePath(creature.id, "remastered")}"
          alt="${creature.name}"
        />
      </span>
    `;
    camStage.appendChild(actor);
  });


}