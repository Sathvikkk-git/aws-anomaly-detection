// Hand-written SVG charts (no chart library): recorder-style time-series panels,
// health dial, horizontal bars and fault-shape icons.
import { toDate, fmtShort, fmtWhen, esc, runs } from "./util.js";

const NS = "http://www.w3.org/2000/svg";
const LEFT = 52, RIGHT = 18, GAP = 26, TOP = 22, BOTTOM = 26;

function niceDomain(vals, padFrac = 0.08) {
  const v = vals.filter((x) => x != null && Number.isFinite(x));
  if (!v.length) return [0, 1];
  let lo = Math.min(...v), hi = Math.max(...v);
  if (hi - lo < 1e-9) { lo -= 1; hi += 1; }
  const pad = (hi - lo) * padFrac;
  return [lo - pad, hi + pad];
}

function niceTicks(lo, hi, n = 4) {
  const span = hi - lo, raw = span / n, mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw) || raw;
  const out = [];
  for (let t = Math.ceil(lo / step) * step; t <= hi + 1e-9; t += step) out.push(+t.toFixed(6));
  return out;
}

function pathFor(ys, x, y) {
  let d = "", pen = false;
  ys.forEach((v, i) => {
    if (v == null) { pen = false; return; }
    d += `${pen ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`;
    pen = true;
  });
  return d;
}

function dayTicks(ts) {
  // one label per day for short spans, fewer for long ones
  const days = ts.length / 24;
  const every = days <= 9 ? 1 : days <= 22 ? 3 : days <= 70 ? 7 : 30;
  const out = [];
  let count = 0;
  ts.forEach((s, i) => { if (s.endsWith("T00:00")) { if (count % every === 0) out.push(i); count++; } });
  return out;
}

/**
 * Multi-panel time-series chart in recorder style.
 * opts: { ts, panels: [{label, unit, lines: [{y, color, width, dash, name}],
 *         marks: [{i, y, hollow, text}], bands: [[i0, i1]]}],
 *         panelHeight, pen, settleFrom, tooltip, tipExtra(i) }
 */
export function panelsChart(container, opts) {
  const { ts, panels } = opts;
  const W = Math.max(320, container.clientWidth || 800);
  const PH = opts.panelHeight || 150;
  const H = TOP + panels.length * PH + (panels.length - 1) * GAP + BOTTOM;
  const n = ts.length;
  const x = (i) => LEFT + (n <= 1 ? 0 : (i / (n - 1)) * (W - LEFT - RIGHT));
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(opts.aria || "Time series chart")}">`;
  const sweep = opts.sweepFrom != null && !matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (sweep) {   // new data is revealed left to right by an animated clip
    const x0 = x(Math.max(0, opts.sweepFrom));
    s += `<defs><clipPath id="sw${opts.uid || 0}"><rect x="0" y="0" height="${H}" width="${x0}"><animate attributeName="width" from="${x0}" to="${W}" dur="${opts.sweepMs || 900}ms" fill="freeze" calcMode="spline" keyTimes="0;1" keySplines=".3 .6 .3 1"/></rect></clipPath></defs>`;
  }
  const scales = [];
  panels.forEach((p, k) => {
    const top = TOP + k * (PH + GAP), bot = top + PH;
    const all = p.lines.flatMap((l) => l.y);
    const [lo, hi] = p.domain || niceDomain(all);
    const y = (v) => bot - ((v - lo) / (hi - lo)) * PH;
    scales.push({ y, top, bot });
    s += `<rect class="paper" x="${LEFT}" y="${top}" width="${W - LEFT - RIGHT}" height="${PH}"/>`;
    // chart-paper grid: hourly-ish minor verticals every 6 h, major at midnight
    if (n <= 24 * 22) {
      for (let i = 0; i < n; i += 6) {
        const major = ts[i].endsWith("T00:00");
        s += `<line class="gridline${major ? " major" : ""}" x1="${x(i)}" x2="${x(i)}" y1="${top}" y2="${bot}"/>`;
      }
    } else {
      dayTicks(ts).forEach((i) => { s += `<line class="gridline major" x1="${x(i)}" x2="${x(i)}" y1="${top}" y2="${bot}"/>`; });
    }
    niceTicks(lo, hi).forEach((t) => {
      s += `<line class="gridline" x1="${LEFT}" x2="${W - RIGHT}" y1="${y(t)}" y2="${y(t)}"/>`;
      s += `<text class="tick" x="${LEFT - 6}" y="${y(t) + 4}" text-anchor="end">${+t.toFixed(2)}</text>`;
    });
    (p.bands || []).forEach(([a, b]) => {
      const x0 = Math.max(LEFT, x(a - 0.5)), x1 = Math.min(W - RIGHT, x(b + 0.5));
      s += `<rect x="${x0}" y="${top}" width="${Math.max(2, x1 - x0)}" height="${PH}" style="fill:var(--truth)"/>`;
    });
    if (opts.settleFrom != null && opts.settleFrom < n) {
      const x0 = x(Math.max(0, opts.settleFrom - 0.5));
      s += `<rect class="settling" x="${x0}" y="${top}" width="${W - RIGHT - x0}" height="${PH}"/>`;
    }
    s += `<text class="panel-label" x="${LEFT}" y="${top - 7}">${esc(p.label)}${p.unit ? ` (${esc(p.unit)})` : ""}</text>`;
    if (p.area) {   // shaded range between two series (forecast band)
      const pts = [];
      p.area.hi.forEach((v, i) => { if (v != null && p.area.lo[i] != null) pts.push(i); });
      if (pts.length > 1) {
        const top = pts.map((i) => `${x(i).toFixed(1)},${y(p.area.hi[i]).toFixed(1)}`);
        const bottom = [...pts].reverse().map((i) => `${x(i).toFixed(1)},${y(p.area.lo[i]).toFixed(1)}`);
        s += `<polygon points="${top.concat(bottom).join(" ")}" style="fill:${p.area.color || "var(--ink)"};opacity:.16"/>`;
      }
    }
    if (sweep) s += `<g clip-path="url(#sw${opts.uid || 0})">`;
    p.lines.forEach((l) => {
      s += `<path d="${pathFor(l.y, x, y)}" fill="none" style="stroke:${l.color || "var(--ink)"};stroke-width:${l.width || 2};${l.dash ? `stroke-dasharray:${l.dash};` : ""}" stroke-linejoin="round" stroke-linecap="round"/>`;
    });
    (p.marks || []).forEach((m) => {
      if (m.y == null) return;
      if (m.fix) { s += `<circle cx="${x(m.i)}" cy="${y(m.y)}" r="3.4" style="fill:var(--good);stroke:var(--sheet);stroke-width:1.2"/>`; return; }
      if (m.fresh) s += `<circle class="pulse" cx="${x(m.i)}" cy="${y(m.y)}" r="4"/>`;
      s += m.hollow
        ? `<circle cx="${x(m.i)}" cy="${y(m.y)}" r="4" style="fill:var(--sheet);stroke:var(--fault);stroke-width:2"/>`
        : `<circle cx="${x(m.i)}" cy="${y(m.y)}" r="4.2" style="fill:var(--fault);stroke:var(--sheet);stroke-width:1.5"/>`;
    });
    if (sweep) s += `</g>`;
    if (opts.pen && p.lines[0]) {
      const ys = p.lines[0].y; let j = ys.length - 1;
      while (j > 0 && ys[j] == null) j--;
      if (ys[j] != null) s += `<circle class="pen-glow" cx="${x(j)}" cy="${y(ys[j])}" r="6"/><circle class="pen" cx="${x(j)}" cy="${y(ys[j])}" r="5.5"/>`;
    }
  });
  if (opts.divider != null) {   // "now": everything to the right is forecast
    const dx = x(opts.divider);
    s += `<rect x="${dx}" y="${TOP}" width="${W - RIGHT - dx}" height="${H - TOP - BOTTOM}" class="future"/>`;
    s += `<line class="now-line" x1="${dx}" x2="${dx}" y1="${TOP - 4}" y2="${H - BOTTOM}"/>`;
    s += `<text class="tick" x="${dx - 5}" y="${TOP - 8}" text-anchor="end">now</text><text class="tick" x="${dx + 5}" y="${TOP - 8}">forecast</text>`;
  }
  if (opts.pen) s += `<line class="pen-arm" x1="${x(n - 1)}" x2="${x(n - 1)}" y1="${TOP - 4}" y2="${H - BOTTOM}"/>`;
  let lastX = -1e9;   // skip date labels that would collide on narrow screens
  dayTicks(ts).forEach((i) => {
    if (x(i) - lastX < 54) return;
    lastX = x(i);
    s += `<text class="tick" x="${x(i)}" y="${H - 7}" text-anchor="middle">${fmtShort(ts[i])}</text>`;
  });
  s += `<line class="hover-line" id="hl" x1="0" x2="0" y1="${TOP}" y2="${H - BOTTOM}" visibility="hidden"/>`;
  s += `<rect x="${LEFT}" y="${TOP}" width="${W - LEFT - RIGHT}" height="${H - TOP - BOTTOM}" fill="transparent" class="hit"/></svg>`;
  container.innerHTML = s;

  const tip = opts.tooltip;
  if (!tip) return;
  const svg = container.querySelector("svg"), hl = svg.querySelector("#hl"), hit = svg.querySelector(".hit");
  const move = (ev) => {
    const r = svg.getBoundingClientRect();
    const px = ((ev.clientX - r.left) / r.width) * W;
    const i = Math.max(0, Math.min(n - 1, Math.round(((px - LEFT) / (W - LEFT - RIGHT)) * (n - 1))));
    hl.setAttribute("x1", x(i)); hl.setAttribute("x2", x(i)); hl.setAttribute("visibility", "visible");
    let html = `<b>${fmtWhen(ts[i])}</b>`;
    panels.forEach((p) => {
      if (p.tipHtml) { html += p.tipHtml(i); return; }
      const v = p.lines[0]?.y[i];
      html += `<br>${esc(p.tipLabel || p.label)}: ${v == null ? "no reading" : (+v).toFixed(1) + " " + (p.unit || "")}`;
      if (p.tip) html += p.tip(i);
    });
    if (opts.tipExtra) html += opts.tipExtra(i);
    tip.innerHTML = html;
    tip.hidden = false;
    const host = tip.offsetParent.getBoundingClientRect();
    tip.style.left = `${Math.min(Math.max(ev.clientX - host.left, 90), host.width - 90)}px`;
    tip.style.top = `${ev.clientY - host.top - 12}px`;
  };
  hit.addEventListener("pointermove", move);
  hit.addEventListener("pointerleave", () => { tip.hidden = true; hl.setAttribute("visibility", "hidden"); });
}

export const bandsFrom = (mask) => runs(mask);

// Health dial: 240° sweep over 40-100, coloured bands Faulty < 70 <= Watch < 90 <= Healthy.
export function dial(value, status, size = 64) {
  const cx = size / 2, cy = size / 2 + 4, r = size / 2 - 6;
  const ang = (v) => (-210 + ((Math.max(40, Math.min(100, v)) - 40) / 60) * 240) * Math.PI / 180;
  const pt = (v, rr = r) => [cx + rr * Math.cos(ang(v)), cy + rr * Math.sin(ang(v))];
  const arc = (a, b, color) => {
    const [x0, y0] = pt(a), [x1, y1] = pt(b), large = (b - a) / 60 * 240 > 180 ? 1 : 0;
    return `<path d="M${x0},${y0} A${r},${r} 0 ${large} 1 ${x1},${y1}" fill="none" style="stroke:${color};stroke-width:5"/>`;
  };
  const [nx, ny] = pt(value, r - 9);
  return `<svg width="${size}" height="${size}" viewBox="0 0 ${size} ${size}" aria-hidden="true">
    ${arc(40, 69.6, "var(--fault)")}${arc(70.4, 89.6, "var(--watch)")}${arc(90.4, 100, "var(--good)")}
    <line x1="${cx}" y1="${cy}" x2="${nx}" y2="${ny}" style="stroke:var(--slate);stroke-width:2.2" stroke-linecap="round"/>
    <circle cx="${cx}" cy="${cy}" r="3.5" style="fill:var(--slate)"/>
    <text x="${cx}" y="${size - 2}" text-anchor="middle" style="font:600 13px var(--font-cond);fill:var(--slate)">${Math.round(value)}</text>
  </svg>`;
}

/** Horizontal bars. items: [{label, value, color, text}], domain [lo, hi] (lo < 0 for diverging). */
export function hbars(container, items, { domain = [0, 1], rowH = 24, labelW = 150, fmt = (v) => v } = {}) {
  const W = Math.max(280, container.clientWidth || 400);
  const H = items.length * rowH + 6;
  const [lo, hi] = domain;
  const valueW = lo < 0 ? 84 : 52;   // diverging: values in their own right-hand column
  const x = (v) => labelW + ((v - lo) / (hi - lo)) * (W - labelW - valueW);
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Bar chart">`;
  if (lo < 0) s += `<line x1="${x(0)}" x2="${x(0)}" y1="0" y2="${H}" style="stroke:var(--grid-strong)"/>`;
  items.forEach((it, k) => {
    const y = k * rowH + 3, x0 = x(Math.min(0, it.value)), x1 = x(Math.max(0, it.value));
    s += `<text x="${labelW - 8}" y="${y + rowH / 2 + 4}" text-anchor="end">${esc(it.label)}</text>`;
    s += `<rect x="${x0}" y="${y + 4}" width="${Math.max(1.5, x1 - x0)}" height="${rowH - 10}" rx="2" style="fill:${it.color || "var(--ink)"}"/>`;
    const tx = lo < 0 ? W - 4 : x1 + 6;
    s += `<text x="${tx}" y="${y + rowH / 2 + 4}" text-anchor="${lo < 0 ? "end" : "start"}" style="fill:var(--slate)">${esc(it.text ?? fmt(it.value))}</text>`;
  });
  container.innerHTML = s + "</svg>";
}

// Small icons that draw the shape of each fault type.
const GLYPH = {
  spike:   "M2 15 L10 13 L16 14 L20 13 L22 2 L24 14 L30 13 L42 14",
  stuck:   "M2 14 L6 10 L10 15 L14 9 L18 12 L42 12",
  drift:   "M2 16 L6 13 L10 16 L14 12 L18 14 L24 9 L30 10 L36 5 L42 4",
  offset:  "M2 16 L6 13 L10 16 L14 13 L16 14 L16 6 L20 4 L26 7 L32 4 L38 6 L42 4",
  noise:   "M2 12 L5 5 L8 18 L11 7 L14 17 L17 4 L20 16 L23 8 L26 18 L29 6 L32 15 L35 9 L38 17 L42 10",
  dropout: "M2 14 L6 10 L10 15 L13 11 M27 13 L31 10 L36 15 L42 11",
};
export function glyph(type) {
  return `<svg width="44" height="20" viewBox="0 0 44 20" aria-hidden="true"><path d="${GLYPH[type]}" fill="none" stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round"/></svg>`;
}

export function onResize(fn) {
  let t; window.addEventListener("resize", () => { clearTimeout(t); t = setTimeout(fn, 150); });
}

export { toDate };
