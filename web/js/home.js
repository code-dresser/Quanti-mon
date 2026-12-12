import { loadCreatures, spritePath } from "./store.js";

const FEATURED_IDS = ["001", "003", "016", "022"];

export async function mountHome(root) {
  const paradeGrid = root.querySelector("#home-parade-grid");
  const pipeRaw = root.querySelector("#pipe-raw");
  const pipeCrisp = root.querySelector("#pipe-crisp");
  const pipeRemastered = root.querySelector("#pipe-remastered");

  const updatePipeline = (creature) => {
    if (!creature) return;
    pipeRaw.src = spritePath(creature.id, "raw");
    pipeCrisp.src = spritePath(creature.id, "crisp");
    pipeRemastered.src = spritePath(creature.id, "remastered");
  };

  try {
    const creatures = await loadCreatures();
    const featured = FEATURED_IDS
      .map((id) => creatures.find((c) => c.id === id))
      .filter(Boolean);
    const picks = featured.length ? featured : creatures.slice(0, 4);

    if (picks[0]) updatePipeline(picks[0]);

    paradeGrid.innerHTML = "";
    picks.forEach((c, idx) => {
      const link = document.createElement("a");
      link.className = "parade-creature";
      link.href = `#dex/${encodeURIComponent(c.id)}`;
      link.title = `Inspect ${c.name} in the Q-Dex`;
      link.setAttribute("aria-label", `Inspect ${c.name} in the Q-Dex`);
      link.style.setProperty("--bob-delay", `${(-idx * 0.55).toFixed(2)}s`);
      link.innerHTML = `
        <div class="parade-shadow" aria-hidden="true"></div>
        <img class="parade-sprite" src="${spritePath(c.id, "remastered")}" alt="${c.name}" />
      `;
      link.addEventListener("mouseenter", () => updatePipeline(c));
      link.addEventListener("focus", () => updatePipeline(c));
      paradeGrid.appendChild(link);
    });
  } catch (err) {
    console.error("Failed to mount Home view:", err);
  }
}