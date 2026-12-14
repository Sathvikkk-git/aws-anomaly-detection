// Entry point: loads settings from the API, routes between pages, theme switch.
import { api, store } from "./util.js";
import { initLive, enterLive, leaveLive } from "./live.js";
import { initForecast, enterForecast, leaveForecast } from "./forecast.js";
import { initBreak } from "./break.js";
import { initIncidents } from "./incidents.js";
import { initResults } from "./results.js";
import { initNeighbours } from "./neighbours.js";

const PAGES = { live: initLive, forecast: initForecast, break: initBreak, incidents: initIncidents, results: initResults, neighbours: initNeighbours };
const started = new Set();

function route() {
  const name = (location.hash.replace("#/", "") || "live").split("?")[0];
  const page = PAGES[name] ? name : "live";
  document.querySelectorAll(".page").forEach((p) => (p.hidden = p.id !== `page-${page}`));
  document.querySelectorAll(".tabs a").forEach((a) => {
    if (a.getAttribute("href") === `#/${page}`) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  });
  if (page !== "live") leaveLive();
  if (page !== "forecast") leaveForecast();
  if (!started.has(page)) { started.add(page); PAGES[page](); }
  else if (page === "live") enterLive();
  else if (page === "forecast") enterForecast();
}

function theme() {
  const btn = document.getElementById("themeBtn");
  let t = null;
  try { t = localStorage.getItem("aws-theme"); } catch (_) { /* storage blocked */ }
  if (!t) t = matchMedia("(prefers-color-scheme: dark)").matches ? "night" : "day";
  const apply = (v) => {
    document.documentElement.dataset.theme = v;
    btn.textContent = v === "night" ? "Day" : "Night";
    try { localStorage.setItem("aws-theme", v); } catch (_) { /* ignore */ }
  };
  apply(t);
  btn.addEventListener("click", () => apply(document.documentElement.dataset.theme === "night" ? "day" : "night"));
}

async function boot() {
  theme();
  try { store.meta = await api("/api/meta"); } catch (e) { return; }
  window.addEventListener("hashchange", route);
  route();
}
boot();
