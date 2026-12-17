import {addRegisteredCreature} from "./store.js";

const STAGE_CAPTIONS = {
  remastered: "",
  crisp: "Deterministic 16-color pixel shader",
  raw: "Raw 32×32 QPU decode",
};

const HABITAT_NAMES = {
  "frost-peak": "Frost Peak",
  "whispering-canopy": "Whispering Canopy",
  "ember-highlands": "Ember Highlands",
  "starlight-meadow": "Starlight Meadow",
  "crystal-cavern": "Crystal Cavern",
};

const CAST_STEPS = [
  "Measuring 8-qubit amplitudes…",
  "Decoding 32×32 Conv-VAE silhouette…",
  "Running Nano Banana remaster…",
  "Writing Q-Dex entry with Vision AI…",
];

export async function mountTrainers(root) {
  const els = {
    apiStatus: root.querySelector("#api-status"),
    apiStatusText: root.querySelector("#api-status-text"),
    form: root.querySelector("#fish-form"),
    seedInput: root.querySelector("#fish-seed"),
    submitBtn: root.querySelector("#fish-submit"),
    progress: root.querySelector("#fish-progress"),
    progressText: root.querySelector("#fish-progress-text"),
    errorBox: root.querySelector("#fish-error"),

    catchCard: root.querySelector("#catch-card"),
    typeBadge: root.querySelector("#catch-type-badge"),
    typeLabel: root.querySelector("#catch-type-label"),
    stageToggle: root.querySelector("#catch-stage-toggle"),
    stageButtons: root.querySelectorAll("#catch-stage-toggle .stage-btn"),
    placeholder: root.querySelector("#catch-placeholder"),
    placeholderText: root.querySelector("#catch-placeholder-text"),
    shadow: root.querySelector("#catch-shadow"),
    sprite: root.querySelector("#catch-sprite"),
    stageCaption: root.querySelector("#catch-stage-caption"),

    numberPill: root.querySelector("#catch-number"),
    namePill: root.querySelector("#catch-name"),
    descText: root.querySelector("#catch-desc"),
    habitatPill: root.querySelector("#catch-habitat-pill"),

    actionsRow: root.querySelector("#catch-actions"),
    registerBtn: root.querySelector("#register-btn"),
    registeredBadge: root.querySelector("#registered-badge"),
    viewDexLink: root.querySelector("#view-dex-link"),
    visitHabitatLink: root.querySelector("#visit-habitat-link"),
  };

  const controller = new AbortController();
  let stepTimer = null;
  let currentCatch = null;
  let currentStage = "remastered";
  let isBusy = false;

  const setApiState = (mode, text) => {
    els.apiStatus.classList.remove("is-waking", "is-online", "is-offline");
    els.apiStatus.classList.add(`is-${mode}`);
    els.apiStatusText.textContent = text;
  };

  const showError = (msg) => {
    els.errorBox.textContent = msg;
    els.errorBox.hidden = !msg;
  };

  const stopStepCycle = () => {
    if (stepTimer) {
      clearInterval(stepTimer);
      stepTimer = null;
    }
  };

  const startStepCycle = () => {
    stopStepCycle();
    let idx = 0;
    els.progressText.textContent = CAST_STEPS[0];
    stepTimer = setInterval(() => {
      idx = Math.min(idx + 1, CAST_STEPS.length - 1);
      els.progressText.textContent = CAST_STEPS[idx];
    }, 3200);
  };

  const updateStageSprite = (animate = false) => {
    if (!currentCatch) return;
    const url =
      currentCatch.sprites?.[currentStage] ||
      currentCatch.sprites?.crisp ||
      currentCatch.sprites?.raw ||
      "";

    els.sprite.src = url;
    els.sprite.alt = `${currentCatch.name} (${currentStage} sprite)`;
    els.sprite.classList.toggle("is-pixelated", currentStage !== "remastered");

    const caption = STAGE_CAPTIONS[currentStage] || "";
    els.stageCaption.textContent = caption;
    els.stageCaption.hidden = !caption;

    els.stageButtons.forEach((btn) => {
      btn.classList.toggle("is-active", btn.dataset.stage === currentStage);
    });

    if (animate) {
      els.sprite.classList.remove("is-switching");
      void els.sprite.offsetWidth;
      els.sprite.classList.add("is-switching");
      els.sprite.addEventListener("animationend", () => els.sprite.classList.remove("is-switching"), { once: true });
    }
  };

  const renderCatch = (data) => {
    currentCatch = data;
    currentStage = data.sprites?.remastered ? "remastered" : "crisp";

    els.catchCard.dataset.type = data.type || "Water";
    els.typeLabel.textContent = `${data.type} type`;
    els.typeBadge.hidden = false;
    els.stageToggle.hidden = false;

    els.placeholder.hidden = true;
    els.shadow.hidden = false;
    els.sprite.hidden = false;
    updateStageSprite(true);

    els.numberPill.textContent = data.dex_id ? `No. ${data.dex_id}` : "No. ???";
    els.namePill.textContent = data.name;
    els.descText.textContent = data.description;

    const habitatLabel = HABITAT_NAMES[data.habitat] || data.habitat;
    els.habitatPill.textContent = `Habitat: ${habitatLabel}`;
    els.habitatPill.hidden = false;

    els.actionsRow.hidden = false;
    if (data.registered && data.dex_id) {
      els.registerBtn.hidden = true;
      els.registeredBadge.textContent = `In Q-Dex (#${data.dex_id})`;
      els.registeredBadge.hidden = false;
      els.viewDexLink.href = `#dex/${data.dex_id}`;
      els.viewDexLink.hidden = false;
      els.visitHabitatLink.href = `#habitats/${data.habitat}`;
      els.visitHabitatLink.hidden = false;
    } else {
      els.registerBtn.hidden = false;
      els.registerBtn.disabled = false;
      els.registerBtn.textContent = "Register to Q-Dex";
      els.registeredBadge.hidden = true;
      els.viewDexLink.hidden = true;
      els.visitHabitatLink.hidden = true;
    }
  };

  const setFishingUI = (active) => {
    isBusy = active;
    els.submitBtn.disabled = active;
    els.seedInput.disabled = active;
    els.progress.hidden = !active;
    els.catchCard.classList.toggle("is-fishing", active);

    if (active) {
      els.submitBtn.textContent = "Reeling in…";
      startStepCycle();
      if (!currentCatch) {
        els.placeholderText.textContent = "Something is tugging on the quantum line…";
      }
    } else {
      els.submitBtn.textContent = "Cast Quantum Line";
      stopStepCycle();
    }
  };

  const castLine = async (seedOverride = undefined) => {
    if (isBusy) return;
    showError("");
    setFishingUI(true);

    const rawSeed = seedOverride !== undefined ? seedOverride : els.seedInput.value.trim();

    try {
      const resp = await fetch(`/api/fish`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ seed: rawSeed || null, remaster: true }),
        signal: controller.signal,
      });

      const body = await resp.json().catch(() => ({}));
      if (!resp.ok) {
        throw new Error(body.detail || `Quantum Sea returned HTTP ${resp.status}`);
      }

      setApiState("online", "Quantum Sea Online");
      renderCatch(body);
    } catch (err) {
      if (err.name === "AbortError") return;
      showError(err.message || "Could not reach the Quantum Sea API. Please try again.");
      if (!currentCatch) {
        els.placeholderText.textContent = "Your catch will surface here!";
      }
    } finally {
      setFishingUI(false);
    }
  };

  els.form.addEventListener("submit", (e) => {
    e.preventDefault();
    castLine();
  });

  els.stageButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      if (!currentCatch) return;
      currentStage = btn.dataset.stage;
      updateStageSprite(false);
    });
  });

  els.registerBtn.addEventListener("click", async () => {
    if (!currentCatch?.catch_token || els.registerBtn.disabled) return;
    showError("");
    els.registerBtn.disabled = true;
    els.registerBtn.textContent = "Registering…";

    try {
      const resp = await fetch(`/api/register`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ catch_token: currentCatch.catch_token }),
        signal: controller.signal,
      });

      const body = await resp.json().catch(() => ({}));
      if (!resp.ok) {
        throw new Error(body.detail || `Registration failed (HTTP ${resp.status})`);
      }

      addRegisteredCreature(body);
      renderCatch({
        ...body,
        catch_token: null,
        registered: true,
      });
    } catch (err) {
      if (err.name === "AbortError") return;
      showError(err.message || "Could not register this catch right now.");
      els.registerBtn.disabled = false;
      els.registerBtn.textContent = "Register to Q-Dex";
    }
  });

  const onKeyDown = (e) => {
    if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement.tagName)) return;
    if (!currentCatch) return;
    if (e.key === "1") { currentStage = "remastered"; updateStageSprite(false); }
    else if (e.key === "2") { currentStage = "crisp"; updateStageSprite(false); }
    else if (e.key === "3") { currentStage = "raw"; updateStageSprite(false); }
  };
  document.addEventListener("keydown", onKeyDown);

  // Silent health check on mount wakes the Modal container while the user types
  fetch(`/health`, { signal: controller.signal })
    .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`HTTP ${r.status}`))))
    .then((info) => {
      if (info.ready) setApiState("online", "Quantum Sea Online");
      else setApiState("waking", "Warming up…");
    })
    .catch((err) => {
      if (err.name !== "AbortError") setApiState("offline", "API Sleeping / Offline");
    });

  return () => {
    controller.abort();
    stopStepCycle();
    document.removeEventListener("keydown", onKeyDown);
  };
}
