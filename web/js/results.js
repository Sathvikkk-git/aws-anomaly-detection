// Results page: evaluation tables from GET /api/results.
import { api, store, esc, pct, fix } from "./util.js";
import { hbars, onResize } from "./chart.js";

const $ = (id) => document.getElementById(id);
// First version of the project (rules + regression / rules only), MODELING_RESULTS.md
const FIRST_F1 = { temperature: 0.509, relative_humidity: 0.596, atmospheric_pressure: 0.524 };
const ORDER = ["rules", "iforest", "autoenc", "xreg", "lstm_ae", "transformer", "spatial", "ensemble", "hybrid"];
let R = null;

const name = (k) => ({ rules: "QC rules", hybrid: "Final: rules + neighbours" }[k] || R.model_names[k] || k);

export async function initResults() {
  R = await api("/api/results");
  headline(); bars(); types(); diag(); health(); fixing(); forecasting(); robust(); all();
  onResize(bars);
}

const det = (sensor, model) => R.detection.find((r) => r.sensor === sensor && r.model === model);

function headline() {
  $("resHeadline").innerHTML = store.meta.sensors.map((s) => {
    const h = det(s.key, "hybrid");
    return `<div><div class="name">${esc(s.name)}</div><div class="f1">${fix(h.f1, 2)}</div>
      <div class="was">F1, up from ${fix(FIRST_F1[s.key], 2)} in the first version</div>
      <div class="small">${pct(h.event_recall)} of fault events caught, false alarms on ${fix(h.false_alarms_per_1000h / 10, 1)}% of normal hours</div></div>`;
  }).join("");
}

function bars() {
  const box = $("resBars");
  box.innerHTML = `<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:18px">${store.meta.sensors
    .map((s) => `<div><h3 style="font-size:.95rem">${esc(s.name)}</h3><div class="bars" data-s="${s.key}"></div></div>`).join("")}</div>`;
  store.meta.sensors.forEach((s) => {
    hbars(box.querySelector(`[data-s="${s.key}"]`), ORDER.filter((m) => det(s.key, m)).map((m) => ({
      label: name(m), value: det(s.key, m).f1, text: fix(det(s.key, m).f1, 2),
      color: m === "hybrid" ? "var(--ink)" : m === "rules" ? "var(--slate-3)" : "var(--ink-soft)" })),
      { domain: [0, 1], labelW: 150, rowH: 26 });
  });
}

function types() {
  const by = (m, s, f) => R.by_type.find((r) => r.model === m && r.sensor === s && r.fault_type === f)?.event_recall;
  const faults = store.meta.fault_types;
  const cell = (v, r) => {
    const a = v == null ? 0 : 0.04 + v * 0.24;
    return `<td class="cell" style="background:color-mix(in srgb, var(--ink) ${Math.round(a * 100)}%, transparent)">${pct(v)}<div class="small" style="font-weight:400;color:var(--slate-2)">rules alone ${pct(r)}</div></td>`;
  };
  $("resTypes").innerHTML = `<thead><tr><th>Fault</th>${store.meta.sensors.map((s) => `<th style="text-align:center">${esc(s.name)}</th>`).join("")}</tr></thead>
    <tbody>${faults.map((f) => `<tr><td>${f}</td>${store.meta.sensors.map((s) => cell(by("hybrid", s.key, f), by("rules", s.key, f))).join("")}</tr>`).join("")}</tbody>`;
}

function diag() {
  $("resDiag").innerHTML = `<thead><tr><th>Sensor</th><th class="num">Right type, truly faulty hours</th><th class="num">Right type, per detected event</th><th class="num">Events</th></tr></thead>
    <tbody>${R.diagnosis.map((r) => `<tr><td>${esc(store.meta.sensors.find((s) => s.key === r.sensor).name)}</td>
      <td class="num">${pct(r.A_accuracy)}</td><td class="num">${pct(r.C_event_accuracy)}</td><td class="num">${r.C_events_flagged}</td></tr>`).join("")}</tbody>`;
}

function health() {
  $("resHealth").innerHTML = `<thead><tr><th>Sensor</th><th class="num">Follows the truth (Spearman r)</th><th class="num">Truly unhealthy days</th><th class="num">Caught</th><th class="num">False-warning days</th><th class="num">Status agreement</th></tr></thead>
    <tbody>${R.health.map((r) => `<tr><td>${esc(store.meta.sensors.find((s) => s.key === r.sensor).name)}</td>
      <td class="num">${fix(r.spearman_r, 2)}</td><td class="num">${r.true_unhealthy_days}</td><td class="num">${pct(r.unhealthy_days_caught)}</td>
      <td class="num">${r.false_warning_days}</td><td class="num">${pct(r.status_agreement)}</td></tr>`).join("")}</tbody>`;
}

function robust() {
  const hy = R.robustness.filter((r) => r.model === "hybrid");
  const seeds = [...new Set(hy.map((r) => r.seed))];
  $("resRobust").innerHTML = `<thead><tr><th>Fault set</th>${store.meta.sensors.map((s) => `<th class="num">${esc(s.name)} F1</th>`).join("")}</tr></thead>
    <tbody>${seeds.map((sd) => `<tr><td>seed ${sd}${sd === 2024 ? " (main)" : ""}</td>${store.meta.sensors.map((s) => {
      const r = hy.find((x) => x.seed === sd && x.sensor === s.key);
      return `<td class="num">${fix(r?.f1, 2)}</td>`; }).join("")}</tr>`).join("")}</tbody>`;
}

function all() {
  const rows = [...R.detection].sort((a, b) => a.sensor.localeCompare(b.sensor) || ORDER.indexOf(a.model) - ORDER.indexOf(b.model));
  $("resAll").innerHTML = `<thead><tr><th>Sensor</th><th>Detector</th><th class="num">Precision</th><th class="num">Recall</th><th class="num">F1</th><th class="num">PR-AUC</th><th class="num">False alarms /1000 h</th><th class="num">Events caught</th></tr></thead>
    <tbody>${rows.map((r) => `<tr><td>${esc(store.meta.sensors.find((s) => s.key === r.sensor).name)}</td><td>${esc(name(r.model))}</td>
      <td class="num">${fix(r.precision, 2)}</td><td class="num">${fix(r.recall, 2)}</td><td class="num">${fix(r.f1, 2)}</td>
      <td class="num">${fix(r.pr_auc, 2)}</td><td class="num">${fix(r.false_alarms_per_1000h, 1)}</td><td class="num">${pct(r.event_recall)}</td></tr>`).join("")}</tbody>`;
}

const sname = (k) => store.meta.sensors.find((s) => s.key === k).name;
const sunit = (k) => store.meta.sensors.find((s) => s.key === k).unit;

function fixing() {
  const row = (sensor, group) => R.correction.find((r) => r.sensor === sensor && r.group === group);
  const reduce = (r) => (r && r.raw_mae ? `${Math.round((1 - r.corrected_mae / r.raw_mae) * 100)}% lower` : "–");
  $("resFix").innerHTML = `<thead><tr><th>Sensor</th><th class="num">Error on faulty hours, as sent</th><th class="num">After repair</th><th class="num">Change</th><th class="num">Cost on false alarms</th></tr></thead>
    <tbody>${store.meta.sensors.map((s) => {
      const f = row(s.key, "hours with a fault"), fa = row(s.key, "false-alarm hours (flagged, no fault)");
      return `<tr><td>${esc(s.name)}</td><td class="num">${fix(f.raw_mae, 2)} ${esc(s.unit)}</td><td class="num">${fix(f.corrected_mae, 2)} ${esc(s.unit)}</td>
        <td class="num hit">${reduce(f)}</td><td class="num">${fa ? `${fix(fa.corrected_mae, 2)} ${esc(s.unit)} on ${fa.hours} hours` : "–"}</td></tr>`; }).join("")}</tbody>`;
  const faults = store.meta.fault_types;
  const cell = (r, s) => {
    if (!r) return `<td class="num">–</td>`;
    const raw = r.raw_mae == null ? "no reading" : `${fix(r.raw_mae, 1)}`;
    return `<td class="num">${raw} → <b>${fix(r.corrected_mae, 1)}</b><div class="small muted">${pct(r.flagged_share)} flagged</div></td>`;
  };
  $("resFixTypes").innerHTML = `<thead><tr><th>Fault</th>${store.meta.sensors.map((s) => `<th class="num">${esc(s.name)} (${esc(s.unit)})</th>`).join("")}</tr></thead>
    <tbody>${faults.map((f) => `<tr><td>${f}</td>${store.meta.sensors.map((s) => cell(row(s.key, `fault: ${f}`), s)).join("")}</tr>`).join("")}</tbody>`;
}

function forecasting() {
  const hs = [1, 6, 24];
  const get = (s, h, m) => R.forecast.find((r) => r.sensor === s && r.horizon_h === h && r.input === m);
  $("resFc").innerHTML = `<thead><tr><th>Sensor</th>${hs.map((h) => `<th class="num">${h} h ahead: forecast / best simple guess</th>`).join("")}</tr></thead>
    <tbody>${store.meta.sensors.map((s) => `<tr><td>${esc(s.name)}</td>${hs.map((h) => {
      const m = get(s.key, h, "model");
      const base = R.forecast.filter((r) => r.sensor === s.key && r.horizon_h === h && r.input !== "model").sort((a, b) => a.mae - b.mae)[0];
      return `<td class="num"><b>${fix(m.mae, 2)}</b> / ${fix(base.mae, 2)} ${esc(s.unit)}<div class="small muted">${pct(m.skill_vs_best_baseline)} better than ${esc(base.input)}</div></td>`; }).join("")}</tr>`).join("")}</tbody>`;
  const g = (s, input) => R.forecast_faulted.find((r) => r.sensor === s && r.horizon_h === 6 && r.input === input);
  const inputs = ["persistence on raw readings", "faulted, raw readings", "faulted, corrected readings", "clean readings"];
  $("resFcFault").innerHTML = `<thead><tr><th>Sensor</th><th class="num">"Same as now"</th><th class="num">Forecast, raw</th><th class="num">Forecast, repaired</th><th class="num">Forecast, clean readings</th></tr></thead>
    <tbody>${store.meta.sensors.map((s) => `<tr><td>${esc(s.name)}</td>${inputs.map((i) => `<td class="num">${fix(g(s.key, i)?.mae, 2)} ${esc(s.unit)}</td>`).join("")}</tr>`).join("")}</tbody>`;
}
