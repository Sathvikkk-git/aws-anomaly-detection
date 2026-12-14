// Incidents page: every incident of the test period, with an explanation on click.
import { api, store, esc, pct, fmtWhen, segmented } from "./util.js";
import { renderExplanation } from "./explain.js";

const $ = (id) => document.getElementById(id);
const S = { sensor: "temperature", filter: "all", data: null, selected: -1 };

export function initIncidents() {
  segmented($("incSensor"), store.meta.sensors.map((s) => [s.key, s.name]), S.sensor, (v) => { S.sensor = v; load(); });
  segmented($("incFilter"), null, "all", (v) => { S.filter = v; render(); });
  load();
}

async function load() {
  S.data = await api(`/api/incidents?sensor=${S.sensor}`);
  S.selected = -1; $("incExplain").hidden = true;
  render();
}

function render() {
  const d = S.data;
  const rows = d.incidents.map((r, i) => ({ ...r, i })).filter((r) =>
    S.filter === "all" ? true : S.filter === "false" ? r.injected === "none"
      : r.injected !== "none" && r.injected !== r.predicted);
  $("incSummary").textContent = `${d.total} incidents: ${d.real_faults} real faults (${d.type_correct} with the right type), ${d.total - d.real_faults} false alarms.`;
  const body = rows.map((r) => {
    const verdict = r.injected === "none" ? `<span class="miss">false alarm</span>`
      : r.injected === r.predicted ? `<span class="hit">right type</span>` : `<span class="miss">wrong type</span>`;
    return `<tr class="clickable" data-i="${r.i}" tabindex="0" aria-selected="${S.selected === r.i}">
      <td>${fmtWhen(r.start)}</td><td class="num">${r.hours}</td><td>${esc(r.predicted)}</td>
      <td class="num">${pct(r.confidence)}</td><td>${r.injected === "none" ? "nothing" : esc(r.injected)}</td><td>${verdict}</td></tr>`;
  }).join("");
  const t = $("incTable");
  t.innerHTML = `<thead><tr><th>Start</th><th class="num">Hours</th><th>System said</th><th class="num">Confidence</th><th>Injected</th><th>Verdict</th></tr></thead>
    <tbody>${body || `<tr><td colspan="6" class="muted">No incidents match this filter.</td></tr>`}</tbody>`;
  t.querySelectorAll("tr.clickable").forEach((tr) => {
    const go = () => explain(+tr.dataset.i);
    tr.addEventListener("click", go);
    tr.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); go(); } });
  });
}

async function explain(i) {
  S.selected = i; render();
  const r = S.data.incidents[i], box = $("incExplain");
  box.hidden = false; box.innerHTML = `<p class="muted">Working out why…</p>`;
  renderExplanation(box, await api("/api/explain", { sensor: S.sensor, t: r.peak }));
}
