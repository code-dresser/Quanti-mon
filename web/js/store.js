export const store = {
  creatures: [],
  loaded: false,
  selectedId: null,
  stage: "remastered",
  typeFilter: "all",
};

export function spritePath(id, stage = "remastered") {
  return `assets/sprites/${stage}/${id}.png`;
}

export async function loadCreatures() {
  if (store.loaded) return store.creatures;

  const resp = await fetch("data/pokedex.json");
  if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
  const raw = await resp.json();
  const list = Array.isArray(raw) ? raw : raw.creatures || [];

  store.creatures = list.map((item, idx) => ({
    id: String(item.id || item.dex_id || String(idx + 1).padStart(3, "0")),
    name: item.name || `Quanti-mon ${idx + 1}`,
    type: item.type || "Normal",
    habitat: item.habitat || "starlight-meadow",
    description: item.description || "",
  }));

  if (!store.selectedId && store.creatures.length > 0) {
    store.selectedId = store.creatures[0].id;
  }

  store.loaded = true;
  return store.creatures;
}