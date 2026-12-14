// Live page: replays the station hour by hour. Each step asks the API to run every
// saved model on the readings received so far; the alert log lives here in the browser.
import { api, store, clock, addHours, hoursBetween, fmtDay, fmtTime, fmtWhen, pct, esc, segmented, runs } from "./util.js";
import { panelsChart, dial, onResize } from "./chart.js";
import { renderExplanation } from "./explain.js";

let sweepOn = false, uidN = 0;
const prevHealth = {}; const seen = new Set();
// autoResume: the replay runs on its own. Only Pause or Step turns that off; leaving the
// page or hiding the tab just parks it, and it picks up again on return.
const S = { t: null, playing: false, speed: 3, truth: false, alerts: [], last: null, busy: false,
            selected: null, timer: null, nextId: 1, autoResume: true };
const $ = (id) => document.getElementById(id);
const TICK_MS = 1100;
const START_DELAY_MS = 900;   // let the first frame draw and the needles settle before moving

export function initLive() {
  const m = store.meta;
  document.querySelectorAll("#page-live .delay").forEach((e) => (e.textContent = m.alert_delay_h));
  document.querySelectorAll("#page-live .confirm").forEach((e) => (e.textContent = m.confirm_h));
  const start = $("liveStart");
  start.min = m.replay.start.slice(0, 10);
  start.max = m.replay.end.slice(0, 10);
  S.t = clock.now && clock.now >= m.replay.start && clock.now <= m.replay.end ? clock.now : m.replay.default;
  clock.now = S.t;
  start.value = S.t.slice(0, 10);
  start.addEventListener("change", () => { if (!start.value) return; reset(start.value + "T00:00"); });
  segmented($("liveSpeed"), null, 3, (v) => (S.speed = +v));
  $("livePlay").addEventListener("click", () => {
    S.autoResume = !S.playing;        // pressing Pause stops the automatic replay for good
    S.playing ? pause() : play();
  });
  $("liveStep").addEventListener("click", async () => { S.autoResume = false; pause(); await step(S.speed); });
  $("liveTruth").addEventListener("change", (e) => { S.truth = e.target.checked; $("lgTruth").hidden = !S.truth; step(0); });
  onResize(() => S.last && drawChart(S.last));
  document.addEventListener("visibilitychange", () => (document.hidden ? pause() : scheduleAuto()));
  step(0).then(scheduleAuto);
}

export function enterLive() {
  // the forecast page may have moved the station clock on while we were away
  if (clock.now && clock.now !== S.t) {
    // a jump past the 7-day view (picking a forecast example, say) leaves the old alerts
    // describing hours that are no longer on screen, so start the log again
    if (Math.abs(hoursBetween(S.t, clock.now)) > 168) {
      S.alerts = []; S.selected = null; $("liveExplain").hidden = true; renderLog();
    }
    S.t = clock.now; step(0).then(scheduleAuto); return;
  }
  scheduleAuto();
}

export function leaveLive() { pause(); }

function reset(t) { pause(); S.t = t; S.alerts = []; S.selected = null; $("liveExplain").hidden = true; renderLog(); step(0).then(scheduleAuto); }

// Start the replay by itself, unless the user paused it or the page is not in front.
function scheduleAuto() {
  clearTimeout(S.timer);
  if (!S.autoResume || S.playing || document.hidden || $("page-live").hidden) return;
  S.timer = setTimeout(play, START_DELAY_MS);
}

function play() {
  clearTimeout(S.timer);
  S.playing = true; $("livePlay").textContent = "Pause"; document.body.classList.add("is-live");
  const loop = async () => {
    if (!S.playing) return;
    const t0 = performance.now();
    await step(S.speed);
    if (S.t >= store.meta.replay.end) { pause(); return; }
    S.timer = setTimeout(loop, Math.max(0, TICK_MS - (performance.now() - t0)));
  };
  loop();
}

function pause() {
  document.body.classList.remove("is-live"); S.playing = false; clearTimeout(S.timer);
  const b = $("livePlay"); if (b) b.textContent = "Play";
}

async function step(hours) {
  if (S.busy) return;
  S.busy = true;
  try {
    let t = addHours(S.t, hours);
    if (t > store.meta.replay.end) t = store.meta.replay.end;
    const d = await api(`/api/live?t=${t}&truth=${S.truth}`);
    S.t = t; clock.now = t; S.last = d; sweepOn = hours > 0;
    const before = S.alerts.length;
    mergeAlerts(d);
    if (hours > 0) S.alerts.slice(before).forEach(toast);
    renderClock(d); renderGauges(d); drawChart(d); sweepOn = false; renderLog();
  } catch (e) { pause(); }
  finally { S.busy = false; }
}

function renderClock(d) {
  $("clkDate").textContent = fmtDay(d.now);
  $("clkTime").textContent = fmtTime(d.now);
  $("clkSub").textContent = `All models ran on the three sensors in ${d.analysed_ms} ms.`;
}

let tweenId = 0;
function renderGauges(d) {
  const sensors = store.meta.sensors;
  const worst = sensors.map((s) => d.sensors[s.key]).reduce((a, b) => (b.health < a.health ? b : a));
  const live = S.alerts.filter((a) => a.status !== "withdrawn").length;
  const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const from = {}, to = {};
  sensors.forEach((s) => { to[s.key] = d.sensors[s.key].health; from[s.key] = prevHealth[s.key] ?? 40; });
  from.station = prevHealth.station ?? 40; to.station = worst.health;
  const draw = (k) => {   // k: 0..1 progress of the needle / number tween
    const v = (key) => from[key] + (to[key] - from[key]) * k;
    const html = sensors.map((s) => {
      const x = d.sensors[s.key];
      const val = x.current == null ? "no reading" : `${(x.current * k + (prevCur[s.key] ?? x.current) * (1 - k)).toFixed(1)}<small>${esc(s.unit)}</small>`;
      return `<div class="gauge g-${x.status}">${dial(v(s.key), x.status)}<div><div class="name">${esc(s.name)}</div>
        <div class="reading">${val}</div><div class="state"><span class="st-${x.status}">${x.status}</span> over the last day</div></div></div>`;
    }).join("");
    $("gauges").innerHTML = html + `<div class="gauge station g-${worst.status}">${dial(v("station"), worst.status)}<div>
      <div class="name">Station</div><div class="reading st-${worst.status}">${worst.status}</div>
      <div class="state">set by the weakest sensor. ${live} alert${live === 1 ? "" : "s"} so far</div></div></div>`;
  };
  $("gauges").className = `strip s-${worst.status}`;
  const prevCur = { ...curVals };
  sensors.forEach((s) => (curVals[s.key] = d.sensors[s.key].current));
  Object.assign(prevHealth, to);
  const id = ++tweenId, t0 = performance.now(), dur = 700;
  if (calm) return draw(1);
  draw(0);                     // show the strip at once; the tween only animates it
  // A window that is not being painted never runs requestAnimationFrame, which would
  // leave the gauges on their opening frame for ever. setTimeout still fires there, so
  // it lands them on the real values if no frame ever arrives.
  const settle = setTimeout(() => { if (id === tweenId) draw(1); }, dur + 300);
  const tick = (now) => {
    if (id !== tweenId) return clearTimeout(settle);
    const k = Math.min(1, (now - t0) / dur), e = 1 - (1 - k) ** 3;
    draw(e);
    if (k < 1) requestAnimationFrame(tick);
    else clearTimeout(settle);
  };
  requestAnimationFrame(tick);
}
const curVals = {};

// pop-up when a new alert is raised
function toast(a) {
  const s = store.meta.sensors.find((x) => x.sensor === a.sensor || x.key === a.sensor);
  let box = document.getElementById("toasts");
  if (!box) { box = document.createElement("div"); box.id = "toasts"; box.setAttribute("aria-live", "polite"); document.body.append(box); }
  const el = document.createElement("div");
  el.className = "toast";
  el.innerHTML = `<span class="ping"></span><div><b>New alert: ${esc(s.name)}</b><br>
    <span>${esc(a.fault_type)} suspected, ${pct(a.confidence)} confident, ${a.hours} h flagged</span></div>`;
  box.prepend(el);
  while (box.children.length > 3) box.lastChild.remove();
  setTimeout(() => { el.classList.add("out"); setTimeout(() => el.remove(), 400); }, 4500);
}

function drawChart(d) {
  const sensors = store.meta.sensors;
  const ts = d.sensors[sensors[0].key].ts;
  const settled = addHours(d.now, -store.meta.alert_delay_h);
  const settleFrom = ts.findIndex((t) => t > settled);
  const panels = sensors.map((s) => {
    const x = d.sensors[s.key];
    const fill = (i) => x.value[i] ?? nearest(x.value, i);
    const freshFrom = sweepOn ? ts.length - 1 - S.speed : ts.length;
    const marks = x.flag.map((f, i) => f ? { i, y: fill(i), hollow: ts[i] > settled, fresh: i > freshFrom } : null).filter(Boolean);
    x.corrected.forEach((v, i) => { if (v != null) marks.push({ i, y: v, fix: true }); });
    return { label: s.name, unit: s.unit,
      lines: [{ y: x.value, color: "var(--ink)", width: 2 }, { y: x.corrected, color: "var(--good)", width: 2.2 }], marks,
      bands: S.truth && x.truth ? runs(x.truth) : [],
      tip: (i) => x.flag[i] ? ` <span style="color:#ff9fae">flag: ${x.fault[i]} ${pct(x.conf[i])}</span>` +
        (x.corrected[i] != null ? `<br>repaired estimate: ${x.corrected[i].toFixed(1)} ${s.unit}` : "") : "" };
  });
  panelsChart($("liveChart"), { ts, panels, panelHeight: 150, pen: true, uid: ++uidN, sweepFrom: sweepOn ? ts.length - 1 - S.speed : null, settleFrom: settleFrom < 0 ? null : settleFrom,
    tooltip: $("liveTip"), aria: "Last 7 days of temperature, humidity and pressure with flagged hours" });
}

function nearest(arr, i) {
  for (let k = 1; k < arr.length; k++) {
    if (arr[i - k] != null) return arr[i - k];
    if (arr[i + k] != null) return arr[i + k];
  }
  return null;
}

// ---- alert log: raised at 6 h, confirmed at 36 h, withdrawn if the flags disappear
function overlaps(a, b) { return a.sensor === b.sensor && hoursBetween(b.end, a.start) <= 2 && hoursBetween(a.end, b.start) <= 2; }

function mergeAlerts(d) {
  const m = store.meta;
  const settled = addHours(d.now, -m.alert_delay_h);
  const confirmBefore = addHours(d.now, -m.confirm_h);
  for (const s of m.sensors) {
    const x = d.sensors[s.key];
    for (const inc of x.incidents) {
      const item = { sensor: s.key, ...inc };
      const old = S.alerts.find((a) => overlaps(a, item));
      if (!old) { S.alerts.push({ id: S.nextId++, status: "raised", ...item }); continue; }
      old.start = old.start < inc.start ? old.start : inc.start;
      old.end = old.end > inc.end ? old.end : inc.end;
      Object.assign(old, { hours: Math.max(old.hours, inc.hours), fault_type: inc.fault_type,
                           confidence: inc.confidence, peak: inc.peak });
      if (inc.truth) old.truth = inc.truth;
      if (old.status === "withdrawn") old.status = "raised";
    }
    const first = x.ts[0];
    for (const a of S.alerts) {
      if (a.sensor !== s.key || a.status === "confirmed" || a.end < first) continue;
      const idx = x.ts.map((t, i) => (t >= a.start && t <= a.end && t <= settled ? i : -1)).filter((i) => i >= 0);
      if (idx.length && !idx.some((i) => x.flag[i])) a.status = "withdrawn";
      else if (a.end < confirmBefore && a.status !== "withdrawn") a.status = "confirmed";
    }
  }
}

function renderLog() {
  const list = $("logList");
  const items = [...S.alerts].sort((a, b) => (a.start < b.start ? 1 : -1)).slice(0, 80);
  $("logEmpty").hidden = items.length > 0;
  const live = S.alerts.filter((a) => a.status !== "withdrawn").length;
  $("logCount").textContent = S.alerts.length ? `${live} active, ${S.alerts.length - live} withdrawn` : "";
  list.innerHTML = "";
  for (const a of items) {
    const s = store.meta.sensors.find((x) => x.key === a.sensor);
    const truth = S.truth && a.truth ? `, injected: ${a.truth === "none" ? "nothing" : a.truth}` : "";
    const li = document.createElement("li");
    li.className = a.status + (seen.has(a.id) ? "" : " new"); seen.add(a.id);
    li.innerHTML = `<button type="button" aria-pressed="${S.selected === a.id}">
      <span class="bar"></span>
      <span><span class="what">${esc(s.name)}: ${esc(a.fault_type)}</span>
      <span class="when"><br>${fmtWhen(a.start)}, ${a.hours} h flagged, ${pct(a.confidence)}${esc(truth)}</span></span>
      <span class="tag">${a.status}</span></button>`;
    li.querySelector("button").addEventListener("click", () => explain(a));
    list.append(li);
  }
  const box = $("logScore");
  const done = S.alerts.filter((a) => a.status === "confirmed" && a.truth);
  box.hidden = !(S.truth && done.length);
  if (!box.hidden) {
    const real = done.filter((a) => a.truth !== "none").length;
    const right = done.filter((a) => a.truth === a.fault_type).length;
    box.textContent = `Answer key: of ${done.length} confirmed alerts, ${real} were real faults and ${right} had the right fault type.`;
  }
}

async function explain(a) {
  S.selected = a.id; renderLog();
  const box = $("liveExplain");
  box.hidden = false; box.innerHTML = `<p class="muted">Working out why…</p>`;
  try {
    const ex = await api("/api/explain", { sensor: a.sensor, t: a.peak, until: S.t });
    renderExplanation(box, ex);
    box.scrollIntoView({ behavior: "smooth", block: "nearest" });
  } catch (e) { box.hidden = true; }
}
