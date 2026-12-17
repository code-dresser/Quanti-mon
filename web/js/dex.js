import { loadCreatures, spritePath, store } from "./store.js";

const PAGE_SIZE = 20;

const STAGE_CAPTIONS = {
  remastered: "",
  crisp: "Deterministic 16-color pixel shader",
  raw: "Raw 32×32 IBM Heron QPU decode",
};

export async function mountDex(root, requestedId = null) {
  const els = {
    spotlightCard: root.querySelector("#spotlight-card"),
    typeBadgeLabel: root.querySelector("#type-badge-label"),
    spotlightSprite: root.querySelector("#spotlight-sprite"),
    stageCaption: root.querySelector("#stage-caption"),
    creatureNumber: root.querySelector("#creature-number"),
    creatureName: root.querySelector("#creature-name"),
    creatureDesc: root.querySelector("#creature-desc"),
    shelfScroll: root.querySelector("#shelf-scroll"),
    typeFilter: root.querySelector("#type-filter"),
    stageButtons: root.querySelectorAll(".stage-btn"),
  };

  // Inject pagination bar directly inside .shelf-card (no dex.html changes needed)
  const paginationBar = document.createElement("div");
  paginationBar.className = "shelf-pagination";
  paginationBar.hidden = true;
  paginationBar.innerHTML = `
    <button type="button" class="page-btn" data-dir="prev">← Prev</button>
    <span class="page-indicator"></span>
    <button type="button" class="page-btn" data-dir="next">Next →</button>
  `;
  els.shelfScroll.parentElement.appendChild(paginationBar);

  const prevBtn = paginationBar.querySelector('[data-dir="prev"]');
  const nextBtn = paginationBar.querySelector('[data-dir="next"]');
  const pageIndicator = paginationBar.querySelector(".page-indicator");

  let filtered = [];
  let currentPage = 0;

  const getFiltered = () =>
    store.typeFilter === "all"
      ? [...store.creatures]
      : store.creatures.filter((c) => c.type === store.typeFilter);

  const getTotalPages = () => Math.max(1, Math.ceil(filtered.length / PAGE_SIZE));

  const populateTypeFilter = () => {
    const counts = new Map();
    for (const c of store.creatures) {
      counts.set(c.type, (counts.get(c.type) || 0) + 1);
    }

    els.typeFilter.innerHTML = `<option value="all">All types (${store.creatures.length})</option>`;
    [...counts.entries()]
      .sort((a, b) => a[0].localeCompare(b[0]))
      .forEach(([type, count]) => {
        const opt = document.createElement("option");
        opt.value = type;
        opt.textContent = `${type} (${count})`;
        els.typeFilter.appendChild(opt);
      });
    els.typeFilter.value = store.typeFilter;
  };

  const updateSpotlight = (creature, animateSwitch = false) => {
    if (!creature) return;

    els.spotlightCard.dataset.type = creature.type;
    els.typeBadgeLabel.textContent = `${creature.type} type`;
    els.creatureNumber.textContent = `No. ${creature.id}`;
    els.creatureName.textContent = creature.name;
    els.creatureDesc.textContent = creature.description;

    const caption = STAGE_CAPTIONS[store.stage] || "";
    els.stageCaption.textContent = caption;
    els.stageCaption.hidden = !caption;

    const img = els.spotlightSprite;
    img.src = spritePath(creature.id, store.stage);
    img.alt = `${creature.name} (${store.stage} sprite)`;
    img.classList.toggle("is-pixelated", store.stage !== "remastered");

    if (animateSwitch) {
      img.classList.remove("is-switching");
      void img.offsetWidth;
      img.classList.add("is-switching");
      img.addEventListener("animationend", () => img.classList.remove("is-switching"), { once: true });
    }
  };

  const renderPagination = () => {
    const totalPages = getTotalPages();
    if (totalPages <= 1) {
      paginationBar.hidden = true;
      return;
    }

    paginationBar.hidden = false;
    prevBtn.disabled = currentPage <= 0;
    nextBtn.disabled = currentPage >= totalPages - 1;
    pageIndicator.textContent = `Page ${currentPage + 1} / ${totalPages}`;
  };

  const renderShelf = () => {
    const totalPages = getTotalPages();
    currentPage = Math.min(Math.max(0, currentPage), totalPages - 1);

    els.shelfScroll.innerHTML = "";
    if (filtered.length === 0) {
      els.shelfScroll.innerHTML = `<p class="shelf-empty">No creatures found for this type.</p>`;
      renderPagination();
      return;
    }

    const start = currentPage * PAGE_SIZE;
    const items = filtered.slice(start, start + PAGE_SIZE);
    const isLastPage = currentPage === totalPages - 1;

    if (store.typeFilter === "all" && isLastPage) {
      items.push({ isMystery: true });
    }

    for (let i = 0; i < items.length; i += 4) {
      const chunk = items.slice(i, i + 4);
      const wrap = document.createElement("div");
      wrap.className = "shelf-row-wrap";

      const row = document.createElement("div");
      row.className = "shelf-row";

      for (const c of chunk) {
        if (c.isMystery) {
          const link = document.createElement("a");
          link.className = "shelf-item is-mystery";
          link.href = "#trainers";
          link.setAttribute("aria-label", "Fish a new Quanti-mon in Trainers");
          link.innerHTML = `
            <span class="mystery-icon" aria-hidden="true">?</span>
            <span class="shelf-id">#???</span>
          `;
          row.appendChild(link);
        } else {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "shelf-item" + (c.id === store.selectedId ? " is-selected" : "");
          btn.dataset.id = c.id;
          btn.setAttribute("aria-label", `No. ${c.id} ${c.name}`);
          btn.innerHTML = `
            <img class="shelf-thumb" src="${spritePath(c.id, "remastered")}" alt="${c.name}" loading="lazy" />
            <span class="shelf-id">#${c.id}</span>
          `;
          btn.addEventListener("click", () => selectCreature(c.id, true));
          row.appendChild(btn);
        }
      }

      const plank = document.createElement("div");
      plank.className = "shelf-plank";
      plank.setAttribute("aria-hidden", "true");

      wrap.appendChild(row);
      wrap.appendChild(plank);
      els.shelfScroll.appendChild(wrap);
    }

    renderPagination();
  };

  const selectCreature = (id, animateSwitch = false) => {
    const creature = store.creatures.find((c) => c.id === id);
    if (!creature) return;

    store.selectedId = id;
    updateSpotlight(creature, animateSwitch);

    const idx = filtered.findIndex((c) => c.id === id);
    if (idx !== -1) {
      const targetPage = Math.floor(idx / PAGE_SIZE);
      if (targetPage !== currentPage) {
        currentPage = targetPage;
        renderShelf();
      }
    }

    els.shelfScroll.querySelectorAll(".shelf-item[data-id]").forEach((el) => {
      const active = el.dataset.id === id;
      el.classList.toggle("is-selected", active);
      if (active) el.scrollIntoView({ block: "nearest", behavior: "smooth" });
    });
  };

  const setStage = (stage) => {
    store.stage = stage;
    els.stageButtons.forEach((btn) => {
      btn.classList.toggle("is-active", btn.dataset.stage === stage);
    });
    const current = store.creatures.find((c) => c.id === store.selectedId);
    updateSpotlight(current, false);
  };

  els.stageButtons.forEach((btn) => {
    btn.classList.toggle("is-active", btn.dataset.stage === store.stage);
    btn.addEventListener("click", () => setStage(btn.dataset.stage));
  });

  els.typeFilter.addEventListener("change", () => {
    store.typeFilter = els.typeFilter.value;
    filtered = getFiltered();
    currentPage = 0;
    renderShelf();
    els.shelfScroll.scrollTop = 0;
    if (filtered.length && !filtered.some((c) => c.id === store.selectedId)) {
      selectCreature(filtered[0].id, true);
    }
  });

  prevBtn.addEventListener("click", () => {
    if (currentPage > 0) {
      currentPage -= 1;
      renderShelf();
      els.shelfScroll.scrollTop = 0;
    }
  });

  nextBtn.addEventListener("click", () => {
    if (currentPage < getTotalPages() - 1) {
      currentPage += 1;
      renderShelf();
      els.shelfScroll.scrollTop = 0;
    }
  });

  const onKeyDown = (e) => {
    if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement.tagName)) return;

    if (e.key === "1") return setStage("remastered");
    if (e.key === "2") return setStage("crisp");
    if (e.key === "3") return setStage("raw");

    const idx = filtered.findIndex((c) => c.id === store.selectedId);
    if (idx === -1) return;

    let next = idx;
    if (e.key === "ArrowRight") next = Math.min(filtered.length - 1, idx + 1);
    else if (e.key === "ArrowLeft") next = Math.max(0, idx - 1);
    else if (e.key === "ArrowDown") next = Math.min(filtered.length - 1, idx + 4);
    else if (e.key === "ArrowUp") next = Math.max(0, idx - 4);
    else return;

    if (next !== idx) {
      e.preventDefault();
      selectCreature(filtered[next].id, true);
    }
  };
  document.addEventListener("keydown", onKeyDown);

  try {
    await loadCreatures();
    if (requestedId && store.creatures.some((c) => c.id === requestedId)) {
      store.selectedId = requestedId;
      if (store.typeFilter !== "all") {
        const picked = store.creatures.find((c) => c.id === requestedId);
        if (picked && picked.type !== store.typeFilter) {
          store.typeFilter = "all";
        }
      }
    }

    populateTypeFilter();
    filtered = getFiltered();

    const selectedIdx = filtered.findIndex((c) => c.id === store.selectedId);
    if (selectedIdx !== -1) {
      currentPage = Math.floor(selectedIdx / PAGE_SIZE);
    }

    renderShelf();
    selectCreature(store.selectedId, false);
  } catch (err) {
    console.error("Failed to load /api/dex:", err);
    els.creatureName.textContent = "Server Needed";
    els.creatureDesc.textContent = "Run `uvicorn app.main:app --reload --port 7860` and open http://127.0.0.1:7860.";
  }

  return () => {
    document.removeEventListener("keydown", onKeyDown);
  };
}
