export const store = {
  creatures: [],
  loaded: false,
  selectedId: null,
  stage: "remastered",
  typeFilter: "all",
};

let loadPromise = null;

export function spritePath(id, stage = "remastered") {
  return `/api/sprites/${stage}/${id}.png`;
}

export async function loadCreatures() {
  if (store.loaded) return store.creatures;
  if (loadPromise) return loadPromise;

  loadPromise = fetch("/api/dex")
    .then((resp) => {
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      return resp.json();
    })
    .then((data) => {
      store.creatures = (data.creatures || []).map((item) => ({
        id: item.dex_id,
        name: item.name,
        type: item.type,
        habitat: item.habitat,
        description: item.description,
      }));

      if (!store.selectedId && store.creatures.length > 0) {
        store.selectedId = store.creatures[0].id;
      }

      store.loaded = true;
      return store.creatures;
    })
    .catch((err) => {
      loadPromise = null;
      throw err;
    });

  return loadPromise;
}

export function addRegisteredCreature(entry) {
  if (!store.loaded) return;
  if (store.creatures.some((c) => c.id === entry.dex_id)) return;
  store.creatures.push({
    id: entry.dex_id,
    name: entry.name,
    type: entry.type,
    habitat: entry.habitat,
    description: entry.description,
  });
}
