// Break a sensor: inject one fault into ten clean days and run the full system on it.
import { api, store, esc, pct, fix, fmtWhen, segmented, runs } from "./util.js";
import { panelsChart, glyph, onResize } from "./chart.js";
import { renderExplanation } from "./explain.js";

const $ = (id) => document.getElementById(id);
const F = { sensor: "temperature", fault: "spike" };
let last = null, revealed = false;

const LABEL = { spike: "Jump size", drift: "Drift by the end", offset: "Shift", noise: "Noise level" };

export function initBreak() {
  const m = store.meta;
  const day = $("bkDay");
  day.min = m.playground.start; day.max = m.playground.end; day.value = m.playground.default;
  segmented($("bkSensor"), m.sensors.map((s) => [s.key, s.name]), F.sensor, (v) => { F.sensor = v; syncControls(true); });
  $("bkFault").innerHTML = m.fault_types.map((f) => `<button type="button" data-v="${f}">${glyph(f)}${f}</button>`).join("");
  segmented($("bkFault"), null, F.fault, (v) => { F.fault = v; syncControls(true); });
  ["bkStart", "bkDur", "bkMag"].forEach((id) => $(id).addEventListener("input", syncOutputs));
  $("breakForm").addEventListener("submit", (e) => { e.preventDefault(); run(false); });
  $("bkSurprise").addEventListener("click", () => run(true));
  onResize(() => last && draw(last));
  syncControls(true);
}

function syncControls(resetValues) {
  const m = store.meta, f = F.fault;
  const [lo, hi] = m.durations[f];
  const dur = $("bkDur");
  $("bkDurField").hidden = f === "spike";
  dur.min = lo; dur.max = hi;
  if (resetValues) dur.value = Math.round((lo + hi) / 2);
  const dflt = m.fault_defaults[F.sensor][f];
  $("bkMagField").hidden = dflt == null;
  if (dflt != null) {
    const mag = $("bkMag");
    mag.min = f === "noise" ? (dflt / 10).toFixed(2) : (-3 * dflt).toFixed(2);
    mag.max = (3 * dflt).toFixed(2);
    mag.step = (dflt / 10).toFixed(2);
    if (resetValues) mag.value = dflt;
    $("bkMagLabel").textContent = LABEL[f] || "Size";
  }
  syncOutputs();
}

function syncOutputs() {
  const unit = store.meta.sensors.find((s) => s.key === F.sensor).unit;
  const st = +$("bkStart").value;
  $("bkStartOut").textContent = `${st} h (day ${Math.floor(st / 24) + 1})`;
  $("bkDurOut").textContent = `${$("bkDur").value} h`;
  const v = +$("bkMag").value;
  $("bkMagOut").textContent = `${F.fault === "noise" ? "" : v > 0 ? "+" : ""}${v.toFixed(1)} ${unit}`;
}

async function run(surprise) {
  const go = $("bkGo"), sp = $("bkSurprise");
  go.disabled = sp.disabled = true;
  $("bkResult").innerHTML = `<div class="placeholder">Running detection, diagnosis and health on ten days…</div>`;
  const body = surprise ? { surprise: true, day: $("bkDay").value } : {
    day: $("bkDay").value, sensor: F.sensor, fault_type: F.fault, start_h: +$("bkStart").value,
    duration_h: +$("bkDur").value,
    magnitude: $("bkMagField").hidden ? null : +$("bkMag").value };
  try {
    last = await api("/api/break", body);
    revealed = !surprise;
    render(last);
  } catch (e) {
    $("bkResult").innerHTML = `<div class="placeholder">That did not work. Check the message above and try again.</div>`;
  } finally { go.disabled = sp.disabled = false; }
}

function render(d) {
  const r = d.result, inj = d.injected;
  const found = r.detected ? "Yes" : r.share_flagged > 0 ? "Partly" : "No";
  const foundCls = r.detected ? "st-Healthy" : r.share_flagged > 0 ? "st-Watch" : "st-Faulty";
  const diag = r.predicted ? `${r.predicted}` : "nothing flagged";
  const diagNote = !revealed ? `${pct(r.confidence)} confidence. Fault hidden until you reveal it.`
    : r.predicted ? `${pct(r.confidence)} confidence, ${r.correct ? "correct" : `injected was ${inj.fault_type}`}` : "";
  const diagCls = revealed && r.predicted ? (r.correct ? "st-Healthy" : "st-Faulty") : "";
  $("bkResult").innerHTML = `
    <div class="verdict">
      <div><div class="k">Found it?</div><div class="v ${foundCls}">${found}</div><div class="d">${pct(r.share_flagged)} of the faulty hours flagged</div></div>
      <div><div class="k">First flag</div><div class="v">${r.delay_h == null ? "–" : fix(r.delay_h, 0) + " h"}</div><div class="d">after the fault started</div></div>
      <div><div class="k">Diagnosis</div><div class="v ${diagCls}">${esc(diag)}</div><div class="d">${diagNote}</div></div>
      <div><div class="k">Health over ten days</div><div class="v">${fix(r.health_after, 0)}</div><div class="d">${fix(r.health_before, 0)} without the fault, ${r.flags_outside} flagged hours outside it</div></div>
      <div><div class="k">Repaired readings</div><div class="v st-Healthy">${r.error_corrected == null ? "–" : fix(r.error_corrected, 1)}<small> ${esc(inj.unit)}</small></div><div class="d">average error on the faulty hours, ${r.error_raw == null ? "no readings arrived" : `down from ${fix(r.error_raw, 1)} ${esc(inj.unit)}`}</div></div>
    </div>
    <div class="recorder">
      <div class="legend"><span><i class="lg-dash"></i>true value</span><span><i class="lg-line"></i>what the sensor sent</span>
        <span><i class="lg-dot"></i>flagged</span><span><i class="lg-fix"></i>repaired estimate</span>${revealed ? `<span><i class="lg-band"></i>injected fault</span>` : ""}</div>
      <div class="chart" id="bkChart"></div><div class="tooltip" id="bkTip" hidden></div>
    </div>
    <div class="reveal" id="bkReveal"></div>
    <div class="explain" id="bkExplain" hidden></div>`;
  draw(d);
  const rv = $("bkReveal");
  if (d.surprise && !revealed) {
    rv.innerHTML = `<span class="muted">Guess the fault from the chart, then check.</span><button class="btn" type="button">Reveal the fault</button>`;
    rv.querySelector("button").addEventListener("click", () => { revealed = true; render(d); });
  } else if (d.surprise) {
    const mag = inj.magnitude == null ? "" : `, size ${inj.magnitude > 0 ? "+" : ""}${inj.magnitude.toFixed(1)} ${inj.unit}`;
    rv.innerHTML = `<span>Injected: <b>${esc(inj.fault_type)}</b> on ${esc(inj.name)}, from ${fmtWhen(inj.start)} for ${inj.duration_h} h${esc(mag)}.</span>`;
  }
  renderExplanation($("bkExplain"), d.explanation, { title: "Why: the strongest flag inside the fault" });
}

function draw(d) {
  const s = d.series, inj = d.injected;
  const marks = s.flag.map((f, i) => f ? { i, y: s.sent[i] ?? s.clean[i] } : null).filter(Boolean);
  s.corrected.forEach((v, i) => { if (v != null) marks.push({ i, y: v, fix: true }); });
  panelsChart($("bkChart"), {
    ts: s.ts, panelHeight: 280, tooltip: $("bkTip"), aria: "Sensor readings with the injected fault",
    panels: [{ label: inj.name, unit: inj.unit, tipLabel: "sent",
      lines: [{ y: s.sent, color: "var(--ink)", width: 2 }, { y: s.clean, color: "var(--slate-3)", width: 1.5, dash: "4 4" },
        { y: s.corrected, color: "var(--good)", width: 2.2 }],
      marks, bands: revealed ? runs(s.truth) : [],
      tip: (i) => `<br>true value: ${s.clean[i] == null ? "–" : s.clean[i].toFixed(1)}${s.flag[i] ? ` <span style="color:#ff9fae">flag: ${s.fault[i]} ${pct(s.conf[i])}</span>` : ""}${s.corrected[i] != null ? `<br>repaired estimate: ${s.corrected[i].toFixed(1)}` : ""}` }],
  });
}
