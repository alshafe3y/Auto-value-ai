const $ = id => document.getElementById(id);
const num = n => Math.round(n).toLocaleString("en");
let catalog = {};
const bars = (id, rows, show) => {
  const max = Math.max(...rows.map(r => r[1]));
  $(id).innerHTML = rows.map(([k, v]) => `<div class="row"><span>${k}</span><i><em style="width:${100 * v / max}%"></em></i><b>${show(v)}</b></div>`).join("");
};
function charts(d) {
  const best = d.models[d.models.length - 1];
  const kpi = [["Listings after cleaning", num(d.rows)], ["Test cars", num(d.test)], ["Average error", "€" + num(best.MAE)], ["R²", best.R2.toFixed(3)]];
  $("kpis").innerHTML = kpi.map(([k, v]) => `<div class="card kpi"><small>${k}</small><b>${v}</b></div>`).join("");
  $("stats").innerHTML = kpi.map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join("");
  bars("cleaning", d.cleaning, num);
  bars("depth", d.depth_search.map(([k, v]) => ["Depth " + k, v]), num);
  bars("importance", Object.entries(d.importance), v => (100 * v).toFixed(1) + "%");
  bars("brands", Object.entries(d.brand_price), num);
  const max = Math.max(...d.actual_vs_predicted.flat()), x = v => 50 + 530 * v / max, y = v => 320 - 300 * v / max;
  $("scatter").innerHTML = `<svg viewBox="0 0 600 360" role="img" aria-label="Actual against predicted price">
    <line x1="${x(0)}" y1="${y(0)}" x2="${x(max)}" y2="${y(max)}" stroke="#c2570c"/>
    ${d.actual_vs_predicted.map(([a, p]) => `<circle cx="${x(a)}" cy="${y(p)}" r="2.5" fill="#3a2fa6" opacity=".5"/>`).join("")}
    <text x="315" y="352" text-anchor="middle" font-size="12">Actual price, €0 to €${num(max)}</text>
    <text transform="translate(20 170) rotate(-90)" text-anchor="middle" font-size="12">Predicted</text></svg>`;
}
function route() {
  const page = location.hash.slice(2) || "home";
  document.querySelectorAll(".page").forEach(p => p.hidden = p.id !== "page-" + page);
  document.querySelectorAll(".nav a").forEach(a => a.classList.toggle("is-active", a.hash.slice(2) === location.hash.slice(2)));
}
const fill = (id, list) => $(id).replaceChildren(...list.map(v => new Option(v, v)));
const models = () => fill("model", catalog[$("make").value]);
async function load() {
  const d = await (await fetch("/api/overview")).json();
  catalog = d.catalog;
  fill("make", Object.keys(catalog));
  models();
  Object.entries(d.options).forEach(([k, v]) => fill(k, v));
  charts(d);
  $("data-note").textContent = `${num(d.raw_rows)} raw listings, ${num(d.rows)} after cleaning.`;
  $("table").innerHTML = "<tr><th>Model</th><th>MAE (€)</th><th>RMSE (€)</th><th>R²</th></tr>" +
    d.models.map(m => `<tr><td>${m.Model}</td><td>${num(m.MAE)}</td><td>${num(m.RMSE)}</td><td>${m.R2.toFixed(3)}</td></tr>`).join("");
}
$("make").onchange = models;
$("form").onreset = () => { setTimeout(models); $("side").textContent = "Fill in the form to see the verdict."; $("alert").hidden = true; };
$("form").onsubmit = async e => {
  e.preventDefault();
  $("alert").hidden = true;
  try {
    const r = await fetch("/api/predict", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify(Object.fromEntries(new FormData(e.target))) });
    const d = await r.json();
    if (!r.ok) throw new Error(d.error);
    $("side").innerHTML = `<p class="eyebrow">Deal verdict</p><h2 class="result__name">${d.verdict}</h2>
      <p>Fair value: <b>€${num(d.fair)}</b></p><p>Asking price is ${d.diff > 0 ? "+" : ""}${d.diff}% vs fair value.</p><div class="gauge"><i style="left:${Math.max(0, Math.min(100, (d.diff + 30) / 0.6))}%"></i></div>
      <p class="muted small">Green: great deal. Orange: fair (within ±10%). Red: overpriced.</p>`;
  } catch (err) {
    $("alert").textContent = err.message;
    $("alert").hidden = false;
    $("side").textContent = "No estimate.";
  }
};
window.onhashchange = route;
route();
load();
