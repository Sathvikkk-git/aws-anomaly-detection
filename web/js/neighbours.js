// Neighbours page: drawn map (works offline) and station vs its neighbours.
import { api, store, esc, segmented, runs } from "./util.js";
import { panelsChart, onResize } from "./chart.js";

const $ = (id) => document.getElementById(id);
const S = { sensor: "temperature", data: null };

function km(a, b) {
  const R = 6371, rad = Math.PI / 180;
  const dLat = (b.lat - a.lat) * rad, dLon = (b.lon - a.lon) * rad;
  const h = Math.sin(dLat / 2) ** 2 + Math.cos(a.lat * rad) * Math.cos(b.lat * rad) * Math.sin(dLon / 2) ** 2;
  return 2 * R * Math.asin(Math.sqrt(h));
}

export function initNeighbours() {
  const m = store.meta;
  const nb = m.neighbours.map((n) => ({ name: n.name, lat: n.req_lat, lon: n.req_lon, elev: n.elevation_m,
                                        d: km(m.station, { lat: n.req_lat, lon: n.req_lon }) }));
  drawMap(nb);
  $("nbTable").innerHTML = `<thead><tr><th>Town</th><th class="num">Distance</th><th class="num">Elevation</th></tr></thead>
    <tbody>${[...nb].sort((a, b) => a.d - b.d).map((n) => `<tr><td>${esc(title(n.name))}</td><td class="num">${Math.round(n.d)} km</td>
      <td class="num">${n.elev == null ? "not recorded" : Math.round(n.elev) + " m"}</td></tr>`).join("")}</tbody>`;
  segmented($("nbSensor"), m.sensors.map((s) => [s.key, s.name]), S.sensor, (v) => { S.sensor = v; load(); });
  const st = $("nbStart"); st.value = "2019-04-01"; st.min = "2019-01-01"; st.max = "2020-05-15";
  st.addEventListener("change", load);
  $("nbChart").parentElement.style.position = "relative";
  onResize(() => { drawMap(nb); if (S.data) draw(); });
  load();
}

const title = (s) => s[0].toUpperCase() + s.slice(1);

function drawMap(nb) {
  const box = $("nbMap"), st = store.meta.station;
  const W = Math.max(280, box.clientWidth || 400), H = Math.round(W * 0.95);
  const lons = [73.3, 74.1], lats = [17.3, 18.2];
  const k = Math.cos(17.9 * Math.PI / 180);
  const sx = (W - 40) / ((lons[1] - lons[0]) * k), sy = (H - 40) / (lats[1] - lats[0]), sc = Math.min(sx, sy);
  const X = (lon) => 20 + (lon - lons[0]) * k * sc, Y = (lat) => H - 20 - (lat - lats[0]) * sc;
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Map of the station and its six neighbours">`;
  for (let r = 10; r <= 60; r += 10) {   // range rings every 10 km
    const px = (r / 111) * sc;
    s += `<circle cx="${X(st.lon)}" cy="${Y(st.lat)}" r="${px}" fill="none" style="stroke:var(--grid);stroke-width:1"/>`;
    if (r % 20 === 0) s += `<text class="dist" x="${X(st.lon)}" y="${Y(st.lat) + px - 4}" text-anchor="middle">${r} km</text>`;
  }
  nb.forEach((n) => { s += `<line x1="${X(st.lon)}" y1="${Y(st.lat)}" x2="${X(n.lon)}" y2="${Y(n.lat)}" style="stroke:var(--grid-strong);stroke-width:1.2"/>`; });
  nb.forEach((n) => {
    s += `<circle cx="${X(n.lon)}" cy="${Y(n.lat)}" r="6" style="fill:var(--ink);stroke:var(--sheet);stroke-width:2"/>`;
    const east = n.lon > st.lon;   // label away from the station so names do not collide
    s += `<text x="${X(n.lon) + (east ? 10 : -10)}" y="${Y(n.lat) + (n.lat > st.lat + 0.01 ? -6 : 16)}" text-anchor="${east ? "start" : "end"}">${esc(title(n.name))}</text>`;
  });
  s += `<rect x="${X(st.lon) - 7}" y="${Y(st.lat) - 7}" width="14" height="14" transform="rotate(45 ${X(st.lon)} ${Y(st.lat)})" style="fill:var(--fault);stroke:var(--sheet);stroke-width:2"/>`;
  s += `<text x="${X(st.lon) - 12}" y="${Y(st.lat) + 22}" text-anchor="end" style="font-weight:600">Mahabaleshwar</text></svg>`;
  box.innerHTML = s;
}

async function load() {
  S.data = await api(`/api/neighbours?sensor=${S.sensor}&start=${$("nbStart").value || "2019-04-01"}`);
  draw();
}

function draw() {
  const d = S.data, s = store.meta.sensors.find((x) => x.key === S.sensor);
  const lines = Object.values(d.neighbours).map((y) => ({ y, color: "var(--grid-strong)", width: 1 }));
  lines.unshift({ y: d.station, color: "var(--ink)", width: 2 });
  lines.splice(1, 0, { y: d.expected, color: "var(--slate-2)", width: 1.6, dash: "4 3" });
  // draw neighbours first so the station sits on top
  const ordered = [...lines.slice(2), lines[1], lines[0]];
  panelsChart($("nbChart"), { ts: d.ts, panelHeight: 330, tooltip: $("nbTip"), aria: "Station against its neighbours",
    panels: [{ label: s.name, unit: s.unit, tipLabel: "this station", lines: ordered, bands: runs(d.truth),
      tip: (i) => `<br>expected: ${d.expected[i] == null ? "–" : d.expected[i].toFixed(1)}` }] });
}
