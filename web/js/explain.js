// Renders an explanation from POST /api/explain (or the explanation inside /api/break).
import { esc, fmtWhen, pct } from "./util.js";
import { hbars } from "./chart.js";

export function renderExplanation(box, ex, { title } = {}) {
  box.hidden = false;
  if (!ex) {
    box.innerHTML = `<p class="muted">The system did not flag any hour inside the fault, so there is nothing to explain.</p>`;
    return;
  }
  const u = ex.unit;
  const head = ex.flagged
    ? `${esc(ex.name)}, ${fmtWhen(ex.time)}: reading <b>${ex.value == null ? "missing" : ex.value.toFixed(1) + " " + u}</b>. Probable fault <strong>${esc(ex.fault_type)}</strong> (${pct(ex.confidence)} confidence). Detector: ${esc(ex.detector)}.`
    : `${esc(ex.name)}, ${fmtWhen(ex.time)}: not flagged.`;
  const reasons = ex.reasons.length
    ? ex.reasons.map((r) => `<p class="reason"><span class="kind">${r.kind === "rule" ? "Quality-control rule" : "Model"}</span>${esc(r.text)}</p>`).join("")
    : `<p class="muted">No rule or model fired for this hour.</p>`;
  const evidence = ex.evidence.length
    ? `<p class="small muted" style="margin:14px 0 0">What pushed the diagnosis towards ${esc(ex.fault_type)} (SHAP):</p><ul class="evidence">${ex.evidence.map((e) =>
        `<li>${esc(e.feature)}: <b>${e.unit === "h" ? Math.round(e.value) : (e.value >= 0 ? "+" : "") + e.value.toFixed(2)} ${esc(e.unit)}</b>, more extreme than ${Math.round(e.unusual_pct)}% of normal hours</li>`).join("")}</ul>`
    : "";
  box.innerHTML = `
    ${title ? `<h3>${esc(title)}</h3>` : ""}
    <div class="head">${head}</div>
    <div class="explain-grid">
      <div>
        <h3>Why it was flagged</h3>${reasons}
        <h3 style="margin-top:16px">What the other sensors imply</h3>
        <p class="small muted" style="margin:-4px 0 6px">The cross-sensor model expects ${ex.expected_xreg.toFixed(1)} ${esc(u)}. Starting from the average ${ex.drivers.base.toFixed(1)} ${esc(u)}, these inputs moved it most:</p>
        <div class="bars" data-k="drivers"></div>
      </div>
      <div>
        <h3>Which fault, and why</h3>
        <div class="bars" data-k="types"></div>
        ${evidence}
      </div>
    </div>`;
  const drivers = ex.drivers.items.map((d) => ({ label: d.name, value: d.value,
    color: d.value >= 0 ? "var(--ink)" : "#1f8a8a", text: `${d.value >= 0 ? "+" : ""}${d.value.toFixed(2)} ${u}` }));
  const m = Math.max(0.5, ...drivers.map((d) => Math.abs(d.value)));
  hbars(box.querySelector('[data-k="drivers"]'), drivers, { domain: [-m * 1.15, m * 1.15], labelW: 160 });
  hbars(box.querySelector('[data-k="types"]'), ex.type_probabilities.map((t) => ({
    label: t.type, value: t.p, text: pct(t.p),
    color: t.type === ex.fault_type && ex.flagged ? "var(--fault)" : "var(--grid-strong)" })),
    { domain: [0, 1], labelW: 70 });
}
