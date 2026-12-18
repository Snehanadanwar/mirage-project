// App shell: sidebar, mobile top bar, hash router, model-status polling.
import { api } from "./api.js";
import { store } from "./store.js";
import { clear, h, icon } from "./ui.js";
import * as overview from "./pages/overview.js";
import * as analyze from "./pages/analyze.js";
import * as results from "./pages/results.js";
import * as historyPage from "./pages/history.js";
import * as about from "./pages/about.js";
import * as settings from "./pages/settings.js";

const NAV = [
  { id: "overview", label: "Overview", icon: "layout-dashboard", href: "#/overview" },
  { id: "analyze", label: "Analyze Content", icon: "scan-search", href: "#/analyze" },
  { id: "history", label: "Analysis History", icon: "history", href: "#/history" },
  { id: "about", label: "About MIRAGE", icon: "info", href: "#/about" },
];
const ROUTES = { overview, analyze, results, history: historyPage, about, settings };
const TITLES = { overview: "Overview", analyze: "Analyze", results: "Results", history: "History", about: "About", settings: "Settings" };

const shell = document.getElementById("shell");
const main = document.getElementById("main");
let cleanup = null;

function brand() {
  return h("a", { class: "brand", href: "#/overview", "aria-label": "MIRAGE home" },
    h("span", { class: "brand-mark" }, icon("scan-eye", 19)),
    h("span", {}, h("div", { class: "brand-name" }, "MIRAGE"), h("div", { class: "brand-sub" }, "Content forensics")));
}

function navLink(item) {
  return h("a", { class: "nav-item", href: item.href, dataset: { nav: item.id } }, icon(item.icon, 18), item.label);
}

const statusChip = h("div", { class: "status-chip", "aria-live": "polite" });
function renderStatus(s) {
  clear(statusChip);
  if (!s) return statusChip.append(h("span", { class: "dot wait" }), "Connecting…");
  if (s.state === "ready") {
    const n = Object.values(s.available).filter(Boolean).length;
    statusChip.append(h("span", { class: "dot ok" }), h("span", {}, `Detectors ready · ${s.lite ? "lite mode" : "full mode"}`));
    statusChip.title = `${n} content types available, running offline on this computer`;
  } else if (s.state === "loading") {
    statusChip.append(h("span", { class: "dot wait" }), "Loading detectors…");
  } else {
    statusChip.append(h("span", { class: "dot err" }), "Detectors failed to load");
    statusChip.title = s.error || "";
  }
}

function buildShell() {
  const side = document.getElementById("sidebar");
  side.append(brand(), h("nav", { class: "nav" }, NAV.map(navLink)),
    h("div", { class: "sidebar-foot" }, statusChip,
      navLink({ id: "settings", label: "Settings", icon: "settings", href: "#/settings" })));
  const top = document.getElementById("topbar");
  top.append(
    h("button", { class: "btn ghost icon-only", "aria-label": "Open menu", onclick: () => shell.classList.add("nav-open") }, icon("menu", 20)),
    h("a", { href: "#/overview", style: { display: "flex", alignItems: "center", gap: "8px", fontWeight: 700, letterSpacing: ".12em" } },
      h("span", { class: "brand-mark", style: { width: "28px", height: "28px" } }, icon("scan-eye", 16)), "MIRAGE"));
  document.getElementById("scrim").addEventListener("click", () => shell.classList.remove("nav-open"));
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") shell.classList.remove("nav-open"); });
  renderStatus(null);
  store.onStatus(renderStatus);
}

function parse() {
  const parts = (location.hash.replace(/^#\/?/, "") || "overview").split("/").filter(Boolean);
  return { page: ROUTES[parts[0]] ? parts[0] : "overview", params: parts.slice(1).map(decodeURIComponent) };
}

async function route() {
  const { page, params } = parse();
  shell.classList.remove("nav-open");
  document.querySelectorAll(".nav-item").forEach((a) =>
    a.classList.toggle("active", a.dataset.nav === (page === "results" ? "analyze" : page)));
  if (cleanup) { try { cleanup(); } catch { /* ignore */ } cleanup = null; }
  clear(main);
  const root = h("div", { class: "page" });
  main.append(root);
  document.title = `${TITLES[page]} · MIRAGE`;
  window.scrollTo(0, 0);
  try { cleanup = (await ROUTES[page].render(root, params)) || null; }
  catch (e) { console.error(e); root.append(h("div", { class: "notice err" }, icon("circle-x", 16), `Something went wrong: ${e.message}`)); }
}

async function poll() {
  try {
    const s = await api.status();
    store.setStatus(s);
    if (s.state === "loading") setTimeout(poll, 1500);
  } catch {
    store.setStatus({ state: "error", error: "Server not reachable", available: {}, models: {} });
    setTimeout(poll, 4000);
  }
}

buildShell();
window.addEventListener("hashchange", route);
route();
poll();
