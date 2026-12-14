// Shared helpers: API calls, time handling, formatting, small DOM utilities.

export const store = { meta: null };

// One station clock, shared by the pages that replay time (Live and Forecast), so the
// moment you are looking at carries over when you switch between them. Only the page in
// front moves it; the others are parked.
export const clock = { now: null };

const errBox = () => document.getElementById("globalError");

export async function api(path, body) {
  const opts = body ? { method: "POST", headers: { "Content-Type": "application/json" },
                        body: JSON.stringify(body) } : {};
  let res;
  try {
    res = await fetch(path, opts);
  } catch (e) {
    showError("The Python API is not reachable. Start it with: python server/api.py");
    throw e;
  }
  if (!res.ok) {
    let msg = `Request failed (${res.status}).`;
    try { msg = (await res.json()).detail || msg; } catch (_) { /* keep default */ }
    showError(msg);
    throw new Error(msg);
  }
  hideError();
  return res.json();
}

export function showError(msg) { const b = errBox(); b.textContent = msg; b.hidden = false; }
export function hideError() { const b = errBox(); if (b) b.hidden = true; }

// Times are station-local ("YYYY-MM-DDTHH:MM"); computed in UTC to avoid DST effects.
export const toDate = (s) => new Date(s.length === 10 ? s + "T00:00Z" : s + "Z");
export const toIso = (d) => d.toISOString().slice(0, 16);
export const addHours = (s, h) => toIso(new Date(toDate(s).getTime() + h * 3600e3));
export const hoursBetween = (a, b) => (toDate(b) - toDate(a)) / 3600e3;

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
export function fmtDay(s) { const d = toDate(s); return `${d.getUTCDate()} ${MONTHS[d.getUTCMonth()]} ${d.getUTCFullYear()}`; }
export function fmtShort(s) { const d = toDate(s); return `${d.getUTCDate()} ${MONTHS[d.getUTCMonth()]}`; }
export function fmtTime(s) { return s.slice(11, 16); }
export function fmtWhen(s) { return `${fmtShort(s)}, ${fmtTime(s)}`; }
export const pct = (v, d = 0) => (v == null ? "–" : `${(v * 100).toFixed(d)}%`);
export const fix = (v, d = 1) => (v == null ? "–" : Number(v).toFixed(d));

export function sensorMeta(key) { return store.meta.sensors.find((s) => s.key === key); }

export function h(tag, attrs = {}, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k === "class") el.className = v;
    else if (k === "html") el.innerHTML = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat()) if (kid != null) el.append(kid);
  return el;
}

export const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

// A segmented control: buttons with data-v; calls onChange(value).
export function segmented(el, items, value, onChange) {
  if (items) el.innerHTML = items.map(([v, label]) => `<button type="button" data-v="${v}">${esc(label)}</button>`).join("");
  const set = (v) => el.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.v === String(v))));
  set(value);
  el.addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    set(b.dataset.v); onChange(b.dataset.v);
  });
  return set;
}

// Turn a 0/1 array into [start, end] index runs.
export function runs(mask) {
  const out = []; let s = -1;
  mask.forEach((m, i) => { if (m && s < 0) s = i; if (!m && s >= 0) { out.push([s, i - 1]); s = -1; } });
  if (s >= 0) out.push([s, mask.length - 1]);
  return out;
}
