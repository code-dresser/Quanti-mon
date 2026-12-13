import { mountHome } from "./home.js";
import { mountDex } from "./dex.js";
import { loadCreatures } from "./store.js";
import { mountAbout } from "./about.js";
import { mountHabitats } from "./habitats.js";
const ROUTES = {
  home:     { file: "views/home.html",     title: "Quanti-mons — Creature Dex", centered: true,  mount: mountHome },
  dex:      { file: "views/dex.html",      title: "Q-Dex — Quanti-mons",        centered: false, mount: mountDex },
  habitats: { file: "views/habitats.html", title: "Habitats — Quanti-mons",     centered: true,  mount: mountHabitats },
  trainers: { file: "views/trainers.html", title: "Trainers — Quanti-mons",     centered: true },
  about:    { file: "views/about.html",    title: "About — Quanti-mons",        centered: true,  mount: mountAbout},
};

const appView = document.getElementById("app-view");
const navPills = document.querySelectorAll(".nav-pill[data-route]");
const viewCache = new Map();

let activeCleanup = null;
let navToken = 0;

function parseHash() {
  const cleaned = window.location.hash.replace(/^#\/?/, "");
  const [rawRoute, param] = cleaned.split("/");
  const route = ROUTES[rawRoute] ? rawRoute : "home";
  return { route, param: param ? decodeURIComponent(param) : null };
}

async function fetchView(route) {
  if (viewCache.has(route)) return viewCache.get(route);
  const resp = await fetch(ROUTES[route].file);
  if (!resp.ok) throw new Error(`Failed to load ${ROUTES[route].file}`);
  const html = await resp.text();
  viewCache.set(route, html);
  return html;
}

async function navigate() {
  const token = ++navToken;
  const { route, param } = parseHash();
  const cfg = ROUTES[route];

  if (typeof activeCleanup === "function") {
    activeCleanup();
    activeCleanup = null;
  }

  // Sync body layout classes, title, and active nav pill immediately
  document.body.classList.toggle("page-home", route === "home");
  document.body.classList.toggle("is-centered-view", Boolean(cfg.centered));
  document.title = cfg.title;

  navPills.forEach((pill) => {
    const isActive = pill.dataset.route === route;
    pill.classList.toggle("is-active", isActive);
    if (isActive) pill.setAttribute("aria-current", "page");
    else pill.removeAttribute("aria-current");
  });

  try {
    const html = await fetchView(route);
    if (token !== navToken) return; // superseded by a newer click

    appView.innerHTML = html;
    window.scrollTo(0, 0);

    if (typeof cfg.mount === "function") {
      const maybeCleanup = await cfg.mount(appView, param);
      if (token === navToken && typeof maybeCleanup === "function") {
        activeCleanup = maybeCleanup;
      }
    }
  } catch (err) {
    console.error("Navigation error:", err);
    appView.innerHTML = `<section class="placeholder-card"><h1>Oops!</h1><p>Could not load view.</p></section>`;
  }
}

window.addEventListener("hashchange", navigate);

// Render initial route, then prefetch the remaining HTML partials & JSON in the background
navigate().then(() => {
  loadCreatures().catch(() => {});
  Object.keys(ROUTES).forEach((r) => fetchView(r).catch(() => {}));
});