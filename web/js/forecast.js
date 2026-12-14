// Forecast page: the next 24 hours of each sensor, made from the readings received so far.
// The same forecaster can be fed the raw readings or the repaired ones; the clean future is
// drawn only so the forecast can be scored.
import { api, store, clock, esc, fix, addHours, fmtWhen, segmented } from "./util.js";
import { panelsChart, onResize } from "./chart.js";

const $ = (id) => document.getElementById(id);
// autoResume works as on the Live page: the forecast walks forward by itself, and only
// Pause or picking a particular moment stops it for good.
const S = { t: null, source: "corrected", data: null, busy: false, again: false,
            playing: false, autoResume: true, timer: null };
const pad = (v) => String(v).padStart(2, "0");
const STEP_H = 3;             // station hours per tick, the same pace as the Live page
const TICK_MS = 1500;         // a forecast takes ~2 s to compute; the loop waits for it
const START_DELAY_MS = 900;

export function initForecast() {
  const m = store.meta, fc = m.forecast;
  S.t = inRange(clock.now) ? clock.now : fc.default;
  $("fcDay").min = m.replay.start.slice(0, 10);
  $("fcDay").max = fc.end.slice(0, 10);
  $("fcHour").innerHTML = Array.from({ length: 24 }, (_, h) => `<option value="${pad(h)}">${pad(h)}:00</option>`).join("");
  syncInputs();
  $("fcDay").addEventListener("change", () => { hold(); fromInputs(); });
  $("fcHour").addEventListener("change", () => { hold(); fromInputs(); });
  segmented($("fcSource"), [["corrected", "Repaired readings"], ["raw", "Raw readings"]], S.source,
    (v) => { S.source = v; load(); });
  $("fcExample").innerHTML = `<option value="">Pick a moment with a broken sensor…</option>` +
    fc.examples.map((e) => `<option value="${e.t}">${esc(e.label)}</option>`).join("");
  $("fcExample").addEventListener("change", (e) => {
    if (e.target.value) { hold(); S.t = e.target.value; clock.now = S.t; syncInputs(); load(); }
  });
  $("fcBack").addEventListener("click", () => { hold(); nudge(-6); });
  $("fcFwd").addEventListener("click", () => { hold(); nudge(6); });
  $("fcPlay").addEventListener("click", () => {
    S.autoResume = !S.playing;          // pressing Pause stops the walk for good
    S.playing ? pause() : play();
  });
  onResize(() => S.data && draw());
  document.addEventListener("visibilitychange", () => (document.hidden ? pause() : scheduleAuto()));
  load().then(scheduleAuto);
}

export function enterForecast() {
  // the live page may have moved the station clock on while we were away
  if (inRange(clock.now) && clock.now !== S.t) {
    S.t = clock.now; syncInputs(); load().then(scheduleAuto); return;
  }
  scheduleAuto();
}

export function leaveForecast() { pause(); }

function inRange(t) {
  const m = store.meta;
  return !!t && t >= m.replay.start && t <= m.forecast.end;
}

// A deliberate choice of moment stops the walk, so the chosen forecast stays on screen.
function hold() { S.autoResume = false; pause(); }

function scheduleAuto() {
  clearTimeout(S.timer);
  if (!S.autoResume || S.playing || document.hidden || $("page-forecast").hidden) return;
  S.timer = setTimeout(play, START_DELAY_MS);
}

function play() {
  clearTimeout(S.timer);
  S.playing = true; setLabel("Pause");
  const loop = async () => {
    if (!S.playing) return;
    const t0 = performance.now();
    if (S.busy) { S.timer = setTimeout(loop, 200); return; }   // a request is still running
    const t = addHours(S.t, STEP_H);
    if (t > store.meta.forecast.end) { pause(); return; }
    S.t = t; clock.now = t; syncInputs();
    await load();
    if (!S.playing) return;
    S.timer = setTimeout(loop, Math.max(0, TICK_MS - (performance.now() - t0)));
  };
  loop();
}

function pause() { S.playing = false; clearTimeout(S.timer); setLabel("Play"); }
function setLabel(v) { const b = $("fcPlay"); if (b) b.textContent = v; }

function syncInputs() { $("fcDay").value = S.t.slice(0, 10); $("fcHour").value = S.t.slice(11, 13); }
function fromInputs() { if (!$("fcDay").value) return; S.t = `${$("fcDay").value}T${$("fcHour").value}:00`; load(); }
function nudge(h) {
  const t = addHours(S.t, h), fc = store.meta.forecast;
  if (t < store.meta.replay.start || t > fc.end) return;
  S.t = t; clock.now = t; syncInputs(); load();
}

async function load() {
  if (S.busy) { S.again = true; return; }
  S.busy = true;
  $("fcNote").textContent = "Running the models…";
  try {
    S.data = await api(`/api/forecast?t=${S.t}&source=${S.source}`);
    draw(); scores();
  } catch (e) { $("fcNote").textContent = "That time could not be forecast."; }
  finally {
    S.busy = false;
    if (S.again) { S.again = false; load(); }
  }
}

function draw() {
  const d = S.data, sensors = store.meta.sensors;
  const first = d.sensors[sensors[0].key];
  const nh = first.hist_ts.length, nf = first.future_ts.length;
  const ts = first.hist_ts.concat(first.future_ts);
  const padF = (a) => a.concat(Array(nf).fill(null));
  const padH = (a) => Array(nh).fill(null).concat(a);
  $("fcNote").textContent = `Forecast made at ${fmtWhen(d.now)} from ${d.source === "corrected" ? "repaired" : "raw"} readings.`;
  const panels = sensors.map((s) => {
    const x = d.sensors[s.key];
    const joint = (a) => { const out = padH(a); out[nh - 1] = x.hist_used[nh - 1]; return out; };   // start at "now"
    const used = x.hist_used.map((v, i) => (d.source === "corrected" && x.flag[i] ? v : null));
    const marks = [];
    x.flag.forEach((f, i) => { if (f) marks.push({ i, y: x.hist_sent[i] ?? x.hist_used[i] }); });
    used.forEach((v, i) => { if (v != null) marks.push({ i, y: v, fix: true }); });
    const lines = [
      { y: padF(x.hist_sent), color: "var(--ink)", width: 2 },
      { y: padF(used), color: "var(--good)", width: 2.2 },
      { y: padH(x.persistence), color: "var(--slate-3)", width: 1.3, dash: "2 4" },
      { y: padH(x.actual), color: "var(--good)", width: 2, dash: "1 4" },
      { y: joint(x.mean), color: "var(--ink)", width: 2.6, dash: "7 4" },
    ];
    return { label: s.name, unit: s.unit, lines, marks, area: { lo: padH(x.lo), hi: padH(x.hi), color: "var(--ink)" },
      tipHtml: (i) => {
        const u = esc(s.unit), f1 = (v) => (v == null ? "–" : (+v).toFixed(1));
        if (i < nh) return `<br>${esc(s.name)}: ${f1(x.hist_sent[i])} ${u}${x.flag[i] ? ` <span style="color:#ff9fae">flagged</span>` : ""}`
          + (d.source === "corrected" && x.flag[i] ? `<br>used: ${f1(x.hist_used[i])} ${u}` : "");
        const k = i - nh;
        return `<br>${esc(s.name)} forecast: ${f1(x.mean[k])} ${u} (${f1(x.lo[k])} to ${f1(x.hi[k])})<br>what happened: ${f1(x.actual[k])} ${u}`;
      } };
  });
  panelsChart($("fcChart"), { ts, panels, panelHeight: 150, divider: nh - 1, tooltip: $("fcTip"),
    aria: "Last three days and the next 24 hours of temperature, humidity and pressure" });
}

function scores() {
  const d = S.data;
  $("fcScore").innerHTML = store.meta.sensors.map((s) => {
    const x = d.sensors[s.key], m = x.mae, u = esc(s.unit);
    const best = Math.min(m.model, m.persistence, m.yesterday);
    const row = (label, v) => `<div class="row${v === best ? " best" : ""}"><span>${label}</span><b>${fix(v, 1)} ${u}</b></div>`;
    const note = x.recent_fault ? `<div class="note">This sensor sent faulty data in the last 24 h${d.source === "raw" ? ", and the forecast used it as it came." : "; the forecast used the repaired values."}</div>` : "";
    return `<div><div class="name">${esc(s.name)}</div><div class="small muted">average error over the next 24 h</div>
      ${row("Forecast", m.model)}${row("Same as now", m.persistence)}${row("Same hour yesterday", m.yesterday)}${note}</div>`;
  }).join("");
}
