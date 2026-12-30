// The interface. No framework and no build step: it ships inside the Python package as it is.
//
// Two sources of prices. "service": the page was served by `mcpricer serve`, which prices on its GPU or CPU through
// ./api. "browser": the page is hosted as static files, and the same C++ core prices here, compiled to WebAssembly,
// in worker.js. The service marks the page it serves, so a static host is never asked for an API it does not have.
// Local volatility needs a surface fitted in Python: in the browser its example stays a recorded run, and says so.

const SERVICE = document.querySelector('meta[name="mcpricer-engine"]')?.content === "service";
const PHONE = window.matchMedia("(pointer: coarse)").matches;
// Path-steps (paths x time steps x draws x scenarios). `limit` is refused beyond; examples and grids start smaller.
const WORK = PHONE ? { limit: 1.5e8, example: 2e6, grid: 4e6 } : { limit: 6e8, example: 8e6, grid: 1.6e7 };

const $ = (id) => document.getElementById(id);
const el = (tag, attrs = {}, ...children) => {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else if (value !== false && value != null) node.setAttribute(key, value === true ? "" : value);
  }
  for (const child of children.flat()) node.append(child);
  return node;
};

const int = new Intl.NumberFormat("en-US");
const num = (x, digits = 4) =>
  x == null ? "n/a" : x.toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits });
const sig = (x, digits = 2) => (x == null ? "n/a" : Number(x.toPrecision(digits)).toString());
const pct = (x, digits = 0) => `${x > 0 ? "+" : x < 0 ? "−" : ""}${Math.abs(x * 100).toFixed(digits)}%`;
const seconds = (s) => (s < 1 ? `${(s * 1000).toFixed(0)} ms` : `${s.toFixed(2)} s`);
const list = (text) => text.split(",").map((s) => (s.trim() === "" ? NaN : Number(s)));

// What was typed as a number: "0,2" and "0.2", "1,000", "20%". Anything else is kept as typed, and the engine says
// what is wrong with it.
function typed(text) {
  let s = text.trim();
  if (/^[1-9]\d{0,2}(,\d{3})+(\.\d+)?$/.test(s)) s = s.replaceAll(",", "");
  s = s.replace(",", ".");
  const percent = s.endsWith("%");
  if (percent) s = s.slice(0, -1).trim();
  const x = Number(s);
  if (s === "" || !Number.isFinite(x) || (!percent && Number.isInteger(x) && !Number.isSafeInteger(x))) return text.trim();
  return percent ? Number((x / 100).toPrecision(12)) : x;
}

// ---------------------------------------------------------------------------------------------------------------
// Ticket
// ---------------------------------------------------------------------------------------------------------------

// Defaults and examples live in presets.json, which tools/record_demo.py reads too: one list, two readers.
let DEFAULT = null;
let PRESETS = [];

const options = (pairs) => pairs.map(([value, label]) => ({ value, label }));
const is = (...types) => (t) => types.includes(t.product.type);
const relative = (t) => t.product.type === "autocall" || t.product.underlying !== "single";

const PRODUCT_FIELDS = [
  { key: "type", label: "Type", wide: true, options: options([
    ["european", "European option"], ["digital", "Digital option"], ["barrier", "Barrier option"],
    ["asian", "Asian option"], ["lookback", "Lookback option"], ["autocall", "Autocallable note"],
    ["american", "American option"]]) },
  { key: "underlying", label: "Pays on", wide: true, options: options([
    ["single", "One asset"], ["worst", "The worst of several"], ["best", "The best of several"],
    ["basket", "An equally weighted basket"]]) },
  { key: "kind", label: "Call or put", options: options([["call", "Call"], ["put", "Put"]]), show: (t) => !is("autocall")(t) },
  { key: "strike", label: (t) => (relative(t) ? "Strike (1 = at the money)" : "Strike"), step: "any",
    show: (t) => !is("autocall")(t) && !(is("lookback")(t) && t.product.floating) },
  { key: "maturity", label: "Maturity, years", step: "any" },
  { key: "cash", label: "Cash paid", step: "any", show: is("digital") },
  { key: "barrier", label: "Barrier", step: "any", show: is("barrier") },
  { key: "direction", label: "Barrier type", show: is("barrier"), options: options([
    ["up-and-out", "Up and out"], ["down-and-out", "Down and out"], ["up-and-in", "Up and in"], ["down-and-in", "Down and in"]]) },
  { key: "rebate", label: "Rebate", step: "any", show: is("barrier") },
  { key: "monitoring", label: "Watched", show: is("barrier", "lookback"), options: options([
    ["continuous", "Continuously"], [252, "Daily (252 a year)"], [52, "Weekly"], [12, "Monthly"]]) },
  { key: "observations", label: (t) => (is("asian")(t) ? "Averaging dates" : "Observation dates"), step: 1, show: is("asian", "autocall") },
  { key: "average", label: "Average", show: is("asian"), options: options([["arithmetic", "Arithmetic"], ["geometric", "Geometric"]]) },
  { key: "floating", label: "Floating strike", check: true, show: is("lookback") },
  { key: "first_call", label: "First callable date", step: 1, show: is("autocall") },
  { key: "autocall_barrier", label: "Autocall barrier", step: "any", show: is("autocall") },
  { key: "coupon_barrier", label: "Coupon barrier", step: "any", show: is("autocall") },
  { key: "coupon", label: "Coupon per period", step: "any", show: is("autocall") },
  { key: "ki_barrier", label: "Knock-in barrier", step: "any", show: is("autocall") },
  { key: "ki_monitoring", label: "Knock-in watched", show: is("autocall"), options: options([["maturity", "At maturity"], ["continuous", "Every day"]]) },
  { key: "memory", label: "Missed coupons are paid later", check: true, wide: true, show: is("autocall") },
  { key: "exercise", label: "Exercise dates", step: 1, show: is("american") },
];

const modelIs = (...types) => (t) => types.includes(t.model.type);
const MODEL_FIELDS = [
  { key: "type", label: "Model", wide: true, options: (t) => options([
    ["black_scholes", "Black-Scholes"], ["heston", "Heston stochastic volatility"],
    ...(SERVICE || modelIs("local_vol")(t) ? [["local_vol", "Local volatility (sample surface)"]] : [])]) },
  { key: "spot", label: (t) => (t.product.underlying === "single" ? "Spot" : "Spots, comma separated"), text: true, wide: (t) => t.product.underlying !== "single" },
  { key: "vol", label: (t) => (t.product.underlying === "single" ? "Volatility" : "Volatilities"), text: true, wide: (t) => t.product.underlying !== "single", show: modelIs("black_scholes") },
  { key: "v0", label: "Initial variance", step: "any", show: modelIs("heston") },
  { key: "theta", label: "Long-run variance", step: "any", show: modelIs("heston") },
  { key: "kappa", label: "Mean reversion", step: "any", show: modelIs("heston") },
  { key: "xi", label: "Vol of vol", step: "any", show: modelIs("heston") },
  { key: "rho", label: "Spot-vol correlation", step: "any", show: modelIs("heston") },
  { key: "rate", label: "Rate", step: "any", show: modelIs("black_scholes", "heston") },
  { key: "dividend", label: "Dividend yield", step: "any", show: modelIs("black_scholes", "heston") },
  { key: "correlation", label: "Correlation between assets", step: "any", show: (t) => t.product.underlying !== "single" && !modelIs("local_vol")(t) },
];

const service = () => SERVICE;
const pathChoices = (SERVICE ? [14, 16, 18, 20, 22, 24, 26] : PHONE ? [12, 13, 14, 15, 16, 17, 18, 19, 20] : [12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24]).map((p) => [1 << p, `${int.format(1 << p)}`]);
const SETTINGS_FIELDS = [
  { key: "paths", label: "Paths", options: options(pathChoices) },
  { key: "seed", label: "Seed", step: 1 },
  { key: "device", label: "Device", show: service, options: options([["auto", "Automatic"], ["gpu", "GPU"], ["cpu", "CPU"]]) },
  { key: "precision", label: "Arithmetic", show: service, options: options([["double", "float64"], ["single", "float32"]]) },
  { key: "rng", label: "Random numbers", show: service, options: options([["philox", "Pseudo-random (Philox)"], ["sobol", "Scrambled Sobol"]]) },
  { key: "antithetic", label: "Antithetic pairs", check: true, show: (t) => t.settings.rng === "philox" && !is("american")(t) },
  { key: "greeks", label: "Greeks", check: true, show: (t) => !is("american")(t) },
];

const state = { ticket: null, last: null, grid: null, cell: null, preset: "european", recorded: false, gpu: {} };

const value = (x, t) => (typeof x === "function" ? x(t) : x);

function renderFields(group, fields, host) {
  const t = state.ticket;
  const shown = fields.filter((f) => !f.show || f.show(t));
  // The same fields again: refresh their values in place, so that the keyboard focus stays where it is.
  const signature = JSON.stringify([state.recorded, shown.map((f) => [f.key, value(f.label, t), value(f.options, t)])]);
  if (host.dataset.signature === signature) {
    for (const f of shown) {
      const input = $(`${group}-${f.key}`);
      if (f.check) input.checked = Boolean(t[group][f.key]);
      else input.value = t[group][f.key];
    }
    return;
  }
  host.dataset.signature = signature;
  const focused = document.activeElement?.id;
  host.replaceChildren(
    ...shown.map((f) => {
      const id = `${group}-${f.key}`;
      const label = value(f.label, t);
      const current = t[group][f.key];
      const wide = value(f.wide, t);
      let input;
      if (f.check) {
        input = el("input", { id, type: "checkbox", checked: Boolean(current), disabled: state.recorded });
        input.addEventListener("change", () => update(group, f.key, input.checked));
        return el("label", { class: `field check${wide ? " wide" : ""}`, for: id }, input, el("span", { text: label }));
      }
      if (f.options) {
        input = el("select", { id, disabled: state.recorded },
          value(f.options, t).map((o) => el("option", { value: o.value, selected: String(o.value) === String(current), text: o.label })));
        input.addEventListener("change", () => {
          const raw = input.value;
          update(group, f.key, raw !== "" && !Number.isNaN(Number(raw)) ? Number(raw) : raw);
        });
      } else {
        // Text inputs, not number inputs: a number input shows 0.03 as "0,03" in some locales, next to lists that
        // use commas as separators.
        const several = f.text && t.product.underlying !== "single";
        input = el("input", { id, type: "text", value: current, readonly: state.recorded, inputmode: several ? "text" : "decimal" });
        input.addEventListener("change", () => update(group, f.key, several ? input.value : f.text ? String(typed(input.value)) : typed(input.value)));
      }
      return el("label", { class: `field${wide ? " wide" : ""}`, for: id }, el("span", { text: label }), input);
    }),
  );
  if (focused && host.querySelector(`#${CSS.escape(focused)}`)) $(focused).focus();
}

function renderTicket() {
  renderFields("product", PRODUCT_FIELDS, $("product-fields"));
  renderFields("model", MODEL_FIELDS, $("model-fields"));
  renderFields("settings", SETTINGS_FIELDS, $("settings-fields"));
}

function update(group, key, value) {
  const t = state.ticket;
  t[group][key] = value;
  if (group === "product" && key === "underlying") {
    // Performances replace prices: move the strike to the matching convention and give several assets to play with.
    if (value === "single") Object.assign(t.model, { spot: "100", vol: "0.2" }), (t.product.strike = 100);
    else {
      if (list(t.model.spot).length < 2) Object.assign(t.model, { spot: "100, 80, 120", vol: "0.25, 0.30, 0.20" });
      if (t.product.strike > 10) t.product.strike = 1;
      if (t.model.type === "local_vol") t.model.type = "black_scholes";
    }
  }
  if (group === "product" && key === "type" && value === "autocall" && t.product.underlying === "single") {
    update("product", "underlying", "worst");
  }
  if (group === "model" && key === "type" && value === "local_vol") update("product", "underlying", "single");
  if (group === "settings" && key === "rng" && value === "sobol") t.settings.antithetic = false;
  if (group === "product" && key === "type" && value === "american") Object.assign(t.settings, { greeks: false, antithetic: false, rng: "philox" });
  if (key !== "paths") state.preset = null;
  renderPresets();
  renderTicket();
  if (!SERVICE) {
    // The engine is on this side of the network: follow the ticket.
    clearTimeout(update.timer);
    update.timer = setTimeout(run, 60);
  }
}

function request() {
  const t = state.ticket;
  const product = { ...t.product };
  const model = { ...t.model, spot: list(String(t.model.spot)), vol: list(String(t.model.vol)) };
  if (product.underlying === "single") { model.spot = model.spot.slice(0, 1); model.vol = model.vol.slice(0, 1); }
  return { product, model, settings: { ...t.settings } };
}

// The ticket as the browser engine reads it: one "group.key=value" per line.
function ticketText(extra) {
  const lines = [];
  for (const [group, fields] of Object.entries(state.ticket)) for (const [key, x] of Object.entries(fields)) lines.push(`${group}.${key}=${x}`);
  return [...lines, ...Object.entries(extra).map(([key, x]) => `${key}=${x}`)].join("\n");
}

function renderPresets() {
  $("presets").replaceChildren(
    ...PRESETS.map((p) => {
      const button = el("button", { class: "demo-button demo-button-quiet", type: "button", "aria-pressed": String(state.preset === p.id), text: SERVICE || !p.recorded ? p.label : `${p.label} (recorded)` });
      button.addEventListener("click", () => choosePreset(p));
      return button;
    }),
  );
}

function choosePreset(preset) {
  const t = structuredClone(DEFAULT);
  for (const group of Object.keys(preset.ticket)) Object.assign(t[group], preset.ticket[group]);
  state.ticket = t;
  state.preset = preset.id;
  state.recorded = !SERVICE && Boolean(preset.recorded);
  clearTimeout(update.timer);
  renderPresets();
  renderTicket();
  run({ example: true });
}

// ---------------------------------------------------------------------------------------------------------------
// Prices, from the service or from the browser engine
// ---------------------------------------------------------------------------------------------------------------

async function post(path, body) {
  const response = await fetch(`api/${path}`, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });
  const data = await response.json();
  if (!response.ok) {
    const detail = Array.isArray(data.detail) ? data.detail.map((d) => `${d.loc.slice(1).join(".")}: ${d.msg}`).join("; ") : data.detail;
    throw new Error(detail || `request failed (${response.status})`);
  }
  return data;
}

class Cancelled extends Error {}

// One worker running one ticket at a time. Asking for another, or cancelling, kills the worker: the run stops at
// once and a fresh worker is ready in a few milliseconds.
class BrowserEngine {
  constructor() { this.spawn(); }
  spawn() {
    this.worker = new Worker("worker.js", { type: "module" });
    this.worker.onerror = (event) => { event.preventDefault(); this.fail(event.message); };
    this.worker.onmessage = ({ data }) => {
      const run = this.pending;
      if (data.type === "progress") return run?.progress(data.share, data.price);
      if (data.type === "broken") return this.fail(data.message);
      this.pending = null;
      if (data.type === "refused") run?.reject(new Error(data.message));
      else run?.resolve(data);
    };
  }
  fail(message) {
    const run = this.pending;
    this.pending = null;
    this.worker.terminate();
    this.worker = null;
    run?.reject(new Error(`The pricer stopped (${message || "it could not be loaded"}). Try fewer paths, or a recent browser: it needs WebAssembly.`));
  }
  cancel() {
    if (!this.pending) return;
    this.pending.reject(new Cancelled());
    this.pending = null;
    this.worker.terminate();
    this.spawn();
  }
  run(ticket, paths, progress) {
    this.cancel();
    if (!this.worker) this.spawn();
    return new Promise((resolve, reject) => {
      this.pending = { resolve, reject, progress };
      this.worker.postMessage({ ticket, paths });
    });
  }
}

const recorded = (name) => fetch(`demo/${name}.json`).then((r) => (r.ok ? r.json() : Promise.reject(new Error("no recorded run"))));
const report = (name) => (SERVICE ? fetch(`api/${name}`).then((r) => (r.ok ? r.json() : Promise.reject(new Error(`no ${name} report`)))) : recorded(name));

const engines = {};
const engine = (name) => (engines[name] ??= new BrowserEngine());

// Shows how far a run is, next to its button, and lets the visitor stop it. Fast runs never show it.
function progressOf(name) {
  const box = $(`${name}-progress`);
  return {
    show(share) { box.hidden = false; box.querySelector("progress").value = share; },
    hide() { box.hidden = true; },
  };
}

function say(id, text = "", error = false) {
  $(id).className = error ? "note error" : "note";
  $(id).textContent = text;
}

// `example`: the run follows from choosing an example, which starts with the paths this device prices quickly.
async function run({ example = false } = {}) {
  const turn = (run.turn = (run.turn || 0) + 1);
  const progress = progressOf("run");
  const seed = state.ticket.settings.seed;
  engines.price?.cancel();
  engines.grid?.cancel();
  progress.hide();
  say("ticket-note", SERVICE ? "Simulating." : "");
  $("result").setAttribute("aria-busy", "true");
  $("run").disabled = SERVICE || state.recorded;
  if (!SERVICE) { state.grid = null; state.cell = null; }
  try {
    let price, paths;
    if (SERVICE) {
      const body = request();
      [price, paths] = await Promise.all([
        post("price", body),
        post("paths", { product: body.product, model: body.model, count: 140, seed }),
      ]);
    } else if (state.recorded) {
      ({ price, paths, grid: state.grid } = await recorded(`preset-${state.preset}`));
    } else {
      const limits = example ? { "limits.work": WORK.example, "limits.fit": 1 } : { "limits.work": WORK.limit };
      ({ price, paths } = await engine("price").run(ticketText(limits), 140, (share, partial) => {
        progress.show(share);
        if (!partial) return;
        renderReadout(partial);
        drawConvergence(partial, state.ticket.settings.paths);
      }));
    }
    if (turn !== run.turn) return;
    if (example && !SERVICE && !state.recorded) {
      state.ticket.settings.paths = price.paths;
      renderTicket();
    }
    state.last = { price, paths };
    renderReadout(price);
    drawConvergence(price);
    drawPaths(paths);
    say("ticket-note", state.recorded ? "A recorded GPU run: this model is not computed in the browser, so the ticket is read-only." : "");
  } catch (error) {
    if (turn !== run.turn) return;
    if (error instanceof Cancelled) say("ticket-note", "Cancelled. The price shown uses the paths simulated until then.");
    else {
      say("ticket-note", error.message, true);
      refuse(error.message);
    }
    example = false;
  }
  $("result").setAttribute("aria-busy", "false");
  progress.hide();
  $("run").disabled = state.recorded;
  if (!SERVICE) {
    $("run-grid").disabled = state.recorded || is("american")(state.ticket);
    say("grid-note", state.recorded ? "Recorded with the run above." : is("american")(state.ticket) ? "Not available for early exercise." : "");
    renderGrid();
    if (example && !state.recorded && !is("american")(state.ticket)) runGrid();
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Readout
// ---------------------------------------------------------------------------------------------------------------

function verdict(r) {
  const ref = r.reference;
  if (!ref) return el("p", { class: "verdict" }, "No closed form is available for this ticket. The interval above is the evidence, together with the checks of this product family in the validation table further down.");
  const distance = ref.z == null ? "every path paid the same" : `${Math.abs(ref.z).toFixed(1)} standard errors away`;
  if (ref.bound === "lower") {
    const gap = (ref.value - r.price) / ref.value;
    return el("p", { class: "verdict" }, `A ${ref.method} gives ${num(ref.value)}. The simulation values an exercise rule it estimated, so it is a lower bound: it sits ${(gap * 100).toFixed(2)}% below.`);
  }
  const what = ref.exact ? `${ref.method} gives ${num(ref.value)} exactly` : `A ${ref.method} gives ${num(ref.value)}`;
  if (ref.z == null && !ref.inside) return el("p", { class: "verdict" }, `${what}. No simulated path reached the payoff, so this run says nothing about its value: use more paths.`);
  if (ref.inside) return el("p", { class: "verdict" }, `${what}: `, el("mark", { text: "inside the interval" }), `, ${distance}.`);
  return el("p", { class: "verdict" }, `${what}: outside the interval, ${distance}. A 95% interval misses the true value one time in twenty; another seed will tell.`);
}

function greeksTable(g, spots) {
  const cell = (e, digits = 4) => el("td", { class: "num" }, num(e.value, digits), el("span", { class: "err", text: ` ± ${sig(e.half_width)}` }));
  const rows = [];
  g.delta.forEach((d, i) => rows.push(el("tr", {}, el("td", { text: g.delta.length > 1 ? `Delta, asset ${i + 1} (spot ${spots[i]})` : "Delta" }), cell(d, 5))));
  g.gamma.forEach((d, i) => rows.push(el("tr", {}, el("td", { text: g.gamma.length > 1 ? `Gamma, asset ${i + 1}` : "Gamma" }), cell(d, 6))));
  rows.push(el("tr", {}, el("td", { text: "Vega, per point of volatility" }), cell({ value: g.vega.value / 100, half_width: g.vega.half_width / 100 }, 5)));
  rows.push(el("tr", {}, el("td", { text: "Rho, per basis point" }), cell({ value: g.rho.value / 1e4, half_width: g.rho.half_width / 1e4 }, 6)));
  const table = el("table", {}, el("thead", {}, el("tr", {}, el("th", { text: "Sensitivity" }), el("th", { class: "num", text: "Value ± 95% interval" }))), el("tbody", {}, rows));
  return el("div", { class: "scroll-x", tabindex: "0", "aria-label": "Sensitivities" }, table);
}

// A ticket that cannot be priced: the previous price must not pass for its answer.
function refuse(message) {
  state.last = null;
  $("readout").replaceChildren(el("p", { class: "refusal" }, el("strong", { text: "No price." }), ` ${message}`));
  for (const id of ["convergence", "paths"]) surface($(id));
  $("conv-note").textContent = "";
  $("quick").replaceChildren(el("span", { class: "error", text: message }));
}

function renderReadout(r) {
  const host = $("readout");
  const meta = r.meta;
  const where = r.device === "browser" ? "in this browser" : r.device === "gpu" ? `on the ${r.gpu || "GPU"}` : "on the CPU";
  const parts = [`${int.format(r.paths)} paths`, `${int.format(meta.steps)} time step${meta.steps > 1 ? "s" : ""}`];
  if (meta.scenarios > 1) parts.push(`${meta.scenarios} scenarios`);
  const extras = [];
  if (meta.antithetic) extras.push("antithetic pairs");
  if (meta.rng === "sobol") extras.push(`scrambled Sobol points, ${meta.randomisations} randomisations`);
  if (meta.control) extras.push(`geometric-average control variate, which leaves ${(meta.control.variance_kept * 100).toFixed(2)}% of the variance`);
  if (meta.barrier_bridge) extras.push("crossings between dates accounted for exactly");
  if (meta.monitoring_is_discretised) extras.push("continuous monitoring approximated at each step");
  if (meta.precision === "single") extras.push("float32 path arithmetic");
  const children = [
    state.recorded ? el("p", { class: "badge", text: "Recorded GPU run, not computed here" }) : [],
    el("div", { class: "price tabular" }, num(r.price), el("small", { text: `± ${sig(r.half_width)}` })),
    el("p", { class: "how", text: `95% interval ${num(r.price - r.half_width)} to ${num(r.price + r.half_width)}.` }),
    verdict(r),
    el("p", { class: "how", text: `${parts.join(", ")}, in ${seconds(r.seconds)} ${where}${extras.length ? `. Used ${extras.join("; ")}.` : "."}` }),
  ].flat();
  const gpu = state.gpu[state.preset];
  if (r.device === "browser" && gpu) {
    const same = gpu.paths === r.paths && num(gpu.price) === num(r.price);
    children.push(el("p", { class: "how", text: `The same ticket recorded on the ${gpu.gpu}: ${num(gpu.price)} ± ${sig(gpu.half_width)} with ${int.format(gpu.paths)} paths${gpu.seconds ? `, in ${seconds(gpu.seconds)}` : ""}.${same ? " Same seed, same paths, same price." : ""}` }));
  }
  if (r.greeks) children.push(greeksTable(r.greeks, request().model.spot));
  const d = r.diagnostics || {};
  if (d.autocall_probability) {
    const top = Math.max(...d.autocall_probability, 1e-9);
    children.push(
      el("p", { class: "subhead", text: `Called early with probability ${(d.autocall_probability.reduce((a, b) => a + b, 0) * 100).toFixed(1)}%, expected life ${d.expected_life.toFixed(2)} years, capital loss at maturity with probability ${(d.knock_in_loss_probability * 100).toFixed(1)}%. Probability of being called on each date:` }),
      el("div", { class: "bars", style: `grid-template-columns:repeat(${d.autocall_probability.length},1fr)` }, d.autocall_probability.map((p) => el("div", { style: `height:${(p / top) * 100}%` }, el("span", { text: p > 0 ? `${(p * 100).toFixed(1)}` : "" })))),
      el("div", { class: "bars-axis", style: `grid-template-columns:repeat(${d.autocall_probability.length},1fr)` }, d.autocall_probability.map((_, k) => el("span", { text: `${k + 1}` }))),
    );
  } else if (d.early_exercise_probability != null) {
    children.push(el("p", { class: "subhead", text: `Exercised before maturity on ${(d.early_exercise_probability * 100).toFixed(1)}% of paths. The European option on the same paths is worth ${num(d.european_value_same_paths)}.` }));
  } else if (d.barrier_touch_probability != null) {
    children.push(el("p", { class: "subhead", text: `The barrier is touched with probability ${(d.barrier_touch_probability * 100).toFixed(1)}%; the option finishes in the money with probability ${(d.in_the_money_probability * 100).toFixed(1)}%.` }));
  } else if (d.in_the_money_probability != null) {
    children.push(el("p", { class: "subhead", text: `Finishes in the money with probability ${(d.in_the_money_probability * 100).toFixed(1)}%.` }));
  }
  host.replaceChildren(...children);
  $("quick").replaceChildren(el("strong", { text: num(r.price) }), ` ± ${sig(r.half_width)}`, el("span", { text: r.reference ? `reference ${num(r.reference.value)}` : "95% interval" }));
}

// ---------------------------------------------------------------------------------------------------------------
// Canvas instruments
// ---------------------------------------------------------------------------------------------------------------

function surface(canvas) {
  const css = getComputedStyle(document.documentElement);
  const color = (name) => css.getPropertyValue(name).trim();
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth;
  // The height attribute is rewritten below in device pixels: remember the height it was authored with.
  canvas.dataset.height ??= canvas.getAttribute("height");
  const h = Number(canvas.dataset.height);
  canvas.style.height = `${h}px`;
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  ctx.font = `11px ${color("--font-mono")}`;
  ctx.lineWidth = 1;
  return { ctx, w, h, color };
}

function ticks(lo, hi, count) {
  const raw = (hi - lo) / count;
  const magnitude = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((m) => m * magnitude).find((s) => s >= raw);
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-12; v += step) out.push(Number(v.toPrecision(12)));
  return { values: out, digits: Math.max(0, -Math.floor(Math.log10(step))) };
}

function drawConvergence(r, total = 0) {
  const { ctx, w, h, color } = surface($("convergence"));
  const points = r.convergence || [];
  $("conv-note").textContent = "";
  if (points.length < 2) {
    ctx.fillStyle = color("--muted");
    ctx.fillText("The service values a fitted rule in one pass: there is no running estimate to show.", 8, 24);
    return;
  }
  if (r.meta.rng === "sobol") $("conv-note").textContent = "Each point adds one independent scrambling of the Sobol set.";
  const pad = { l: 62, r: 14, t: 10, b: 26 };
  const tail = points.slice(Math.floor(points.length * 0.12));
  let lo = Math.min(...tail.map((p) => p.price - (p.half_width || 0)));
  let hi = Math.max(...tail.map((p) => p.price + (p.half_width || 0)));
  if (r.reference) { lo = Math.min(lo, r.reference.value); hi = Math.max(hi, r.reference.value); }
  const margin = (hi - lo) * 0.08 || Math.abs(hi) * 0.01 || 1;
  lo -= margin; hi += margin;
  const n = Math.max(total, points[points.length - 1].paths);
  const x = (p) => pad.l + (p / n) * (w - pad.l - pad.r);
  const y = (v) => pad.t + (1 - (v - lo) / (hi - lo)) * (h - pad.t - pad.b);
  const clampY = (v) => Math.max(pad.t, Math.min(h - pad.b, y(v)));

  const yt = ticks(lo, hi, 4);
  ctx.fillStyle = color("--muted");
  ctx.strokeStyle = color("--line");
  ctx.textAlign = "right";
  for (const v of yt.values) {
    ctx.beginPath(); ctx.moveTo(pad.l, y(v)); ctx.lineTo(w - pad.r, y(v)); ctx.stroke();
    ctx.fillText(v.toFixed(Math.min(yt.digits, 6)), pad.l - 8, y(v) + 4);
  }
  ctx.textAlign = "center";
  for (const f of w < 480 ? [0.5] : [0.25, 0.5, 0.75]) ctx.fillText(int.format(Math.round(n * f)), x(n * f), h - 8);
  ctx.textAlign = "right";
  ctx.fillText(int.format(n), w - 2, h - 8);

  ctx.fillStyle = color("--sunken");
  ctx.beginPath();
  points.forEach((p, i) => ctx[i ? "lineTo" : "moveTo"](x(p.paths), clampY(p.price + (p.half_width || 0))));
  [...points].reverse().forEach((p) => ctx.lineTo(x(p.paths), clampY(p.price - (p.half_width || 0))));
  ctx.fill();

  if (r.reference) {
    ctx.strokeStyle = color("--ink-2");
    ctx.setLineDash([5, 4]);
    ctx.beginPath(); ctx.moveTo(pad.l, y(r.reference.value)); ctx.lineTo(w - pad.r, y(r.reference.value)); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = color("--ink-2");
    ctx.textAlign = "left";
    ctx.fillText("reference", pad.l + 6, y(r.reference.value) - 5);
  }
  ctx.strokeStyle = color("--ink");
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  points.forEach((p, i) => ctx[i ? "lineTo" : "moveTo"](x(p.paths), clampY(p.price)));
  ctx.stroke();
  const last = points[points.length - 1];
  ctx.fillStyle = color("--accent");
  ctx.strokeStyle = color("--ink");
  ctx.lineWidth = 1;
  ctx.fillRect(x(last.paths) - 5, y(last.price) - 5, 10, 10);
  ctx.strokeRect(x(last.paths) - 5, y(last.price) - 5, 10, 10);
}

function drawPaths(data) {
  const { ctx, w, h, color } = surface($("paths"));
  const { times, levels, marks } = data;
  const histW = Math.min(110, w * 0.16);
  const pad = { l: 62, r: histW + 14, t: 10, b: 26 };
  const flat = levels.flat();
  const sorted = [...flat].sort((a, b) => a - b);
  let lo = sorted[Math.floor(sorted.length * 0.002)];
  let hi = sorted[Math.ceil(sorted.length * 0.998) - 1];
  const lines = [];
  const add = (value, label, dash) => { if (value != null && value > 0) lines.push({ value, label, dash }); };
  if (!marks.autocall_barrier) add(marks.strike, "strike", [5, 4]);
  add(marks.barrier, "barrier");
  if (marks.autocall_barrier) add(marks.autocall_barrier.find((b) => b != null), "autocall");
  if (marks.coupon_barrier) add(marks.coupon_barrier[0], "coupon", [2, 3]);
  add(marks.ki_barrier, "knock-in");
  for (const line of lines) { lo = Math.min(lo, line.value); hi = Math.max(hi, line.value); }
  const margin = (hi - lo) * 0.06;
  lo -= margin; hi += margin;
  const T = times[times.length - 1];
  const x = (t) => pad.l + (t / T) * (w - pad.l - pad.r);
  const y = (v) => pad.t + (1 - (v - lo) / (hi - lo)) * (h - pad.t - pad.b);

  const yt = ticks(lo, hi, 5);
  ctx.textAlign = "right";
  ctx.fillStyle = color("--muted");
  for (const v of yt.values) ctx.fillText(v.toFixed(Math.min(yt.digits, 4)), pad.l - 8, y(v) + 4);
  ctx.textAlign = "center";
  const xt = ticks(0, T, 5);
  for (const t of xt.values) ctx.fillText(`${t.toFixed(Math.min(xt.digits, 2))}y`, x(t), h - 8);

  ctx.strokeStyle = color("--line");
  for (const t of marks.observation_times || []) { ctx.beginPath(); ctx.moveTo(x(t), pad.t); ctx.lineTo(x(t), h - pad.b); ctx.stroke(); }

  const pivot = marks.strike ?? levels[0][0];
  for (const path of levels) {
    const above = path[path.length - 1] > pivot;
    ctx.strokeStyle = above ? color("--ink") : color("--line-2");
    ctx.globalAlpha = above ? 0.3 : 0.6;
    ctx.beginPath();
    path.forEach((v, j) => ctx[j ? "lineTo" : "moveTo"](x(times[j]), y(v)));
    ctx.stroke();
  }
  ctx.globalAlpha = 1;

  ctx.textAlign = "left";
  lines.forEach((line, index) => {
    ctx.strokeStyle = color("--ink");
    ctx.setLineDash(line.dash || []);
    ctx.beginPath(); ctx.moveTo(pad.l, y(line.value)); ctx.lineTo(w - pad.r, y(line.value)); ctx.stroke();
    ctx.setLineDash([]);
    const text = `${line.label} ${sig(line.value, 4)}`;
    const tw = ctx.measureText(text).width;
    ctx.fillStyle = color("--sheet");
    // Labels step to the right so that two close levels do not print on top of each other.
    const left = Math.min(pad.l + 6 + index * 96, w - pad.r - tw - 8);
    ctx.fillRect(left, y(line.value) - 14, tw + 8, 13);
    ctx.fillStyle = color("--ink");
    ctx.fillText(text, left + 4, y(line.value) - 4);
  });

  // Distribution of the final level, drawn sideways against the right edge of the plot.
  const bins = 28;
  const counts = new Array(bins).fill(0);
  for (const path of levels) {
    const b = Math.floor(((path[path.length - 1] - lo) / (hi - lo)) * bins);
    if (b >= 0 && b < bins) counts[b] += 1;
  }
  const top = Math.max(...counts);
  const x0 = w - histW - 4;
  ctx.fillStyle = color("--ink");
  counts.forEach((count, b) => {
    const y1 = y(lo + ((b + 1) / bins) * (hi - lo));
    const barH = (h - pad.t - pad.b) / bins - 1;
    ctx.fillRect(x0, y1, (count / top) * histW, Math.max(barH, 1));
  });
  $("paths-note").textContent = `${levels.length} simulated ${marks.ki_barrier != null || (marks.strike != null && marks.strike < 10 && levels[0][0] === 1) ? "performances" : "levels"} of the underlying. Darker paths finish above the ${marks.strike != null ? "strike" : "start"}; the bars on the right count where they end.`;
}

// ---------------------------------------------------------------------------------------------------------------
// Risk grid
// ---------------------------------------------------------------------------------------------------------------

const SPOT_MOVES = [-0.3, -0.25, -0.2, -0.15, -0.1, -0.05, 0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3];
const VOL_MOVES = [0.1, 0.075, 0.05, 0.025, 0, -0.025, -0.05, -0.075, -0.1];

async function runGrid() {
  const progress = progressOf("grid");
  say("grid-note", "Repricing every cell.");
  $("run-grid").disabled = true;
  try {
    const body = request();
    body.settings = { ...body.settings, greeks: false, rng: "philox", paths: Math.min(body.settings.paths, 1 << 18) };
    delete body.settings.greeks;
    const vols = body.model.type === "black_scholes" ? VOL_MOVES.filter((v) => Math.min(...body.model.vol) + v > 0.02) : VOL_MOVES.filter((v) => v > -0.1);
    if (SERVICE) state.grid = await post("risk-grid", { ...body, spot_moves: SPOT_MOVES, vol_moves: vols });
    else {
      const extra = { "settings.greeks": false, "grid.spot_moves": SPOT_MOVES, "grid.vol_moves": vols, "limits.work": WORK.grid, "limits.fit": 1 };
      state.grid = (await engine("grid").run(ticketText(extra), 0, progress.show)).price.grid;
    }
    state.cell = null;
    renderGrid();
    say("grid-note");
  } catch (error) {
    // Cancelled by a new ticket, `run` has already said what the grid shows.
    if (error instanceof Cancelled) { if (!state.recorded && $("grid-note").textContent === "Repricing every cell.") say("grid-note", "Cancelled."); }
    else say("grid-note", error.message, true);
  }
  progress.hide();
  $("run-grid").disabled = state.recorded || is("american")(state.ticket);
}

function gridGeometry(w, h, g) {
  const pad = { l: 96, r: 8, t: 8, b: 40 };
  const cw = (w - pad.l - pad.r) / g.spot_moves.length;
  const ch = (h - pad.t - pad.b) / g.vol_moves.length;
  return { pad, cw, ch };
}

function renderGrid() {
  const g = state.grid;
  const canvas = $("grid");
  const { ctx, w, h, color } = surface(canvas);
  if (!g) {
    ctx.fillStyle = color("--muted");
    ctx.fillText(is("american")(state.ticket) ? "The grid is not available for early exercise." : "Not run for this ticket yet.", 8, 24);
    return;
  }
  const { pad, cw, ch } = gridGeometry(w, h, g);
  const top = Math.max(...g.pnl.flat().map(Math.abs), 1e-12);
  const digits = Math.max(0, 2 - Math.floor(Math.log10(top)));
  g.spot_moves.forEach((s, i) => g.vol_moves.forEach((v, j) => {
    const value = g.pnl[i][j];
    const x = pad.l + i * cw, y = pad.t + j * ch;
    ctx.fillStyle = color("--sheet");
    ctx.fillRect(x, y, cw - 1, ch - 1);
    ctx.globalAlpha = Math.min(0.85, 0.06 + 0.8 * Math.abs(value) / top);
    ctx.fillStyle = value >= 0 ? color("--bid") : color("--ask");
    if (Math.abs(value) > 0) ctx.fillRect(x, y, cw - 1, ch - 1);
    ctx.globalAlpha = 1;
    if (cw > 50) {
      ctx.fillStyle = Math.abs(value) / top > 0.55 ? color("--sheet") : color("--ink");
      ctx.textAlign = "center";
      ctx.fillText(value.toFixed(Math.min(digits, 5)), x + cw / 2, y + ch / 2 + 4);
    }
    if (state.cell && state.cell[0] === i && state.cell[1] === j) {
      ctx.strokeStyle = color("--ink");
      ctx.lineWidth = 2;
      ctx.strokeRect(x + 1, y + 1, cw - 3, ch - 3);
      ctx.lineWidth = 1;
    }
    if (s === 0 && v === 0) { ctx.fillStyle = color("--accent"); ctx.fillRect(x, y + ch - 5, cw - 1, 4); }
  }));
  ctx.fillStyle = color("--muted");
  ctx.textAlign = "center";
  // Narrow columns: one label in three, which keeps the unmoved market labelled.
  g.spot_moves.forEach((s, i) => { if (cw > 44 || i % 3 === 0) ctx.fillText(pct(s), pad.l + (i + 0.5) * cw, h - pad.b + 16); });
  ctx.fillText("spot move", pad.l + (w - pad.l - pad.r) / 2, h - 6);
  ctx.textAlign = "right";
  g.vol_moves.forEach((v, j) => ctx.fillText(`${v > 0 ? "+" : v < 0 ? "−" : ""}${Math.abs(v * 100).toFixed(1)} pts`, pad.l - 10, pad.t + (j + 0.5) * ch + 4));
  $("grid-caption").textContent = `Profit and loss against the unmoved market (base price ${num(g.base)}). ${g.scenarios} scenarios on ${int.format(g.paths)} common paths in ${seconds(g.seconds)} ${g.device === "browser" ? "in this browser" : `on the ${g.device.toUpperCase()}`}. Hover, tap or use the arrow keys to read a cell.`;
  readCell();
}

function readCell() {
  const g = state.grid, c = state.cell;
  if (!g || !c) { $("grid-readout").innerHTML = "&nbsp;"; return; }
  const [i, j] = c;
  $("grid-readout").textContent = `Spot ${pct(g.spot_moves[i])}, volatility ${g.vol_moves[j] >= 0 ? "+" : "−"}${Math.abs(g.vol_moves[j] * 100).toFixed(1)} points: P&L ${num(g.pnl[i][j], 5)} ± ${sig(1.96 * g.pnl_error[i][j])}, price ${num(g.price[i][j], 5)}.`;
}

function wireGrid() {
  const canvas = $("grid");
  canvas.addEventListener("mousemove", (event) => {
    const g = state.grid;
    if (!g) return;
    const box = canvas.getBoundingClientRect();
    const { pad, cw, ch } = gridGeometry(box.width, box.height, g);
    const i = Math.floor((event.clientX - box.left - pad.l) / cw), j = Math.floor((event.clientY - box.top - pad.t) / ch);
    const inside = i >= 0 && j >= 0 && i < g.spot_moves.length && j < g.vol_moves.length;
    const next = inside ? [i, j] : null;
    if (String(next) !== String(state.cell)) { state.cell = next; renderGrid(); }
  });
  canvas.addEventListener("keydown", (event) => {
    const g = state.grid;
    const move = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[event.key];
    if (!g || !move) return;
    event.preventDefault();
    const [i, j] = state.cell || [g.spot_moves.indexOf(0), g.vol_moves.indexOf(0)];
    state.cell = [Math.max(0, Math.min(g.spot_moves.length - 1, i + move[0])), Math.max(0, Math.min(g.vol_moves.length - 1, j + move[1]))];
    renderGrid();
  });
}

// ---------------------------------------------------------------------------------------------------------------
// Calibration, validation, benchmarks
// ---------------------------------------------------------------------------------------------------------------

function drawSmile(canvas, slice) {
  const { ctx, w, h, color } = surface(canvas);
  const pad = { l: 34, r: 6, t: 8, b: 20 };
  const vols = [...slice.heston, ...slice.svi, ...slice.quotes.flatMap((q) => [q.vol - q.half_spread, q.vol + q.half_spread])];
  const lo = Math.min(...vols) - 0.005, hi = Math.max(...vols) + 0.005;
  const k0 = slice.strikes[0], k1 = slice.strikes[slice.strikes.length - 1];
  const x = (k) => pad.l + ((k - k0) / (k1 - k0)) * (w - pad.l - pad.r);
  const y = (v) => pad.t + (1 - (v - lo) / (hi - lo)) * (h - pad.t - pad.b);
  ctx.fillStyle = color("--muted");
  ctx.textAlign = "right";
  for (const v of ticks(lo, hi, 3).values) ctx.fillText(`${(v * 100).toFixed(0)}%`, pad.l - 5, y(v) + 4);
  ctx.textAlign = "center";
  for (const k of ticks(k0, k1, 3).values) ctx.fillText(k.toFixed(0), x(k), h - 5);
  const curve = (values, dash, stroke) => {
    ctx.strokeStyle = stroke; ctx.setLineDash(dash);
    ctx.beginPath();
    values.forEach((v, i) => ctx[i ? "lineTo" : "moveTo"](x(slice.strikes[i]), y(v)));
    ctx.stroke(); ctx.setLineDash([]);
  };
  curve(slice.svi, [4, 3], color("--muted"));
  ctx.lineWidth = 1.5; curve(slice.heston, [], color("--ink")); ctx.lineWidth = 1;
  ctx.strokeStyle = color("--ink-2");
  for (const q of slice.quotes) {
    ctx.beginPath(); ctx.moveTo(x(q.strike), y(q.vol - q.half_spread)); ctx.lineTo(x(q.strike), y(q.vol + q.half_spread)); ctx.stroke();
    ctx.fillStyle = color("--accent"); ctx.fillRect(x(q.strike) - 2.5, y(q.vol) - 2.5, 5, 5);
    ctx.strokeRect(x(q.strike) - 2.5, y(q.vol) - 2.5, 5, 5);
  }
}

async function loadCalibration() {
  try {
    const c = await report("calibration");
    const host = $("smiles");
    host.replaceChildren(...c.slices.map((slice) => {
      const canvas = el("canvas", { height: 170, role: "img", "aria-label": `Volatility smile at ${slice.maturity} years: quotes, Heston fit and SVI fit` });
      return el("figure", { class: "sheet" }, el("figcaption", { text: `${slice.maturity < 1 ? `${slice.maturity * 12} months` : `${slice.maturity} year${slice.maturity > 1 ? "s" : ""}`}` }), canvas);
    }));
    host.before(el("p", { class: "legend" },
      el("span", {}, el("i", { class: "bar" }), "quoted volatility with its bid-ask"),
      el("span", {}, el("i", {}), "Heston, five parameters for the whole surface"),
      el("span", {}, el("i", { class: "dash" }), "SVI, five parameters per maturity")));
    const redraw = () => c.slices.forEach((slice, i) => drawSmile(host.children[i].querySelector("canvas"), slice));
    redraw();
    window.addEventListener("resize", redraw);
    const names = { v0: "Initial variance", kappa: "Mean reversion", theta: "Long-run variance", xi: "Vol of vol", rho: "Spot-vol correlation" };
    $("calibration-table").replaceChildren(
      el("thead", {}, el("tr", {}, el("th", { text: "Parameter" }), el("th", { class: "num", text: "Used to generate the quotes" }), el("th", { class: "num", text: "Found by the calibration" }), el("th", { class: "num", text: "Difference" }))),
      el("tbody", {}, Object.keys(names).map((key) => el("tr", {}, el("td", { text: names[key] }), el("td", { class: "num", text: num(c.truth[key]) }), el("td", { class: "num", text: num(c.fitted[key]) }), el("td", { class: "num", text: pct(c.fitted[key] / c.truth[key] - 1, 1) })))),
    );
    $("calibration-intro").append(` The Heston fit took ${seconds(c.seconds)}, reprices ${(c.inside_spread * 100).toFixed(0)}% of the ${c.quotes} quotes inside their bid-ask, and is off by ${(c.rmse * 1e4).toFixed(0)} basis points of volatility on average (root mean square). Its Feller ratio is ${c.feller.toFixed(2)}: below 1, the variance touches zero, which the simulation scheme handles.`);
  } catch (error) {
    $("calibration-intro").append(` (${error.message}.)`);
  }
}

async function loadValidation() {
  try {
    const v = await report("validation");
    const head = ["Product", "Model", "Reference", "Device", "Simulated ± 95%", "Reference value", "Distance, std errors", "Verdict"];
    $("validation-table").replaceChildren(
      el("thead", {}, el("tr", {}, head.map((text, i) => el("th", { class: i >= 4 && i <= 6 ? "num" : "", text })))),
      el("tbody", {}, v.rows.map((r) => el("tr", {},
        el("td", { text: r.product }), el("td", { text: r.model }), el("td", { text: r.reference }), el("td", { text: r.device.toUpperCase() }),
        el("td", { class: "num" }, num(r.price, 5), el("span", { class: "err", text: ` ± ${sig(r.half_width)}` })),
        el("td", { class: "num", text: num(r.reference_value, 5) }), el("td", { class: "num", text: r.z == null ? "n/a" : r.z.toFixed(2) }),
        el("td", { class: r.pass ? "ok" : "", text: r.verdict })))),
    );
    const passed = v.rows.filter((r) => r.pass).length;
    $("validation-intro").textContent = `Each product is priced by simulation and compared with a reference that shares no code with it: a closed form, a Fourier inversion, a tree, or a separate NumPy simulation. Recorded on ${v.date.slice(0, 10)} on ${v.machine.gpu || v.machine.cpu}: ${passed} of ${v.rows.length} checks pass. A check passes when the two values are within ${v.threshold} standard errors, or within the stated tolerance when the reference or the scheme has a known bias.`;
  } catch (error) {
    $("validation-intro").append(` No validation report is available here (${error.message}).`);
  }
}

async function loadBenchmarks() {
  try {
    const b = await report("benchmarks");
    const head = ["Case", "Device", "Arithmetic", "Paths", "Steps", "Best time", "Per path", "Asset-steps per second", "Against the CPU"];
    $("benchmarks-table").replaceChildren(
      el("thead", {}, el("tr", {}, head.map((text, i) => el("th", { class: i >= 3 ? "num" : "", text })))),
      el("tbody", {}, b.rows.map((r) => el("tr", {},
        el("td", { text: r.case }), el("td", { text: r.device.toUpperCase() }), el("td", { text: r.precision === "double" ? "float64" : "float32" }),
        el("td", { class: "num", text: int.format(r.paths) }), el("td", { class: "num", text: int.format(r.steps) }),
        el("td", { class: "num", text: seconds(r.best_seconds) }), el("td", { class: "num", text: `${r.ns_per_path.toFixed(r.ns_per_path < 10 ? 2 : 0)} ns` }),
        el("td", { class: "num", text: `${(r.asset_steps_per_second / 1e6).toFixed(0)} M` }),
        el("td", { class: "num", text: r.speedup_vs_cpu == null ? "" : `${r.speedup_vs_cpu.toFixed(1)}×` })))),
    );
    $("benchmarks-intro").textContent = `Recorded on ${b.date.slice(0, 10)}: ${b.machine.gpu || "no GPU"}, ${b.machine.cpu} (${b.machine.cpu_threads} threads), ${b.machine.os}. Best of ${b.repeats} runs after a warm-up, compilation excluded. The CPU rows run the same C++ core on every hardware thread, without hand-written vector instructions; the GPU was shared with the desktop.`;
  } catch (error) {
    $("benchmarks-intro").textContent = `No benchmark report is available here (${error.message}).`;
  }
}

// ---------------------------------------------------------------------------------------------------------------

async function start() {
  ({ default: DEFAULT, presets: PRESETS } = await fetch("presets.json").then((r) => r.json()));
  state.ticket = structuredClone(DEFAULT);
  if (SERVICE) {
    try {
      const h = await fetch("api/health").then((r) => r.json());
      $("status").replaceChildren(h.gpu ? "Connected. Simulations run on the " : "Connected. No GPU found: simulations run on the ", h.gpu ? el("mark", { text: h.gpu }) : "CPU", `. mcpricer ${h.version}.`);
    } catch {
      $("status").textContent = "The pricing service does not answer. Is `mcpricer serve` still running?";
    }
  } else {
    engine("price");
    state.gpu = await recorded("gpu").catch(() => ({}));
    $("status").replaceChildren(el("mark", { text: "Live" }), " Change any field: the price is computed again on your own device, by the project's C++ core compiled to WebAssembly.");
  }
  renderPresets();
  renderTicket();
  wireGrid();
  $("ticket").addEventListener("submit", (event) => { event.preventDefault(); if (!state.recorded) { clearTimeout(update.timer); run(); } });
  $("run-grid").addEventListener("click", runGrid);
  $("run-progress").querySelector("button").addEventListener("click", () => engines.price.cancel());
  $("grid-progress").querySelector("button").addEventListener("click", () => engines.grid.cancel());
  renderGrid();
  loadCalibration();
  loadValidation();
  loadBenchmarks();
  let timer;
  window.addEventListener("resize", () => {
    clearTimeout(timer);
    timer = setTimeout(() => {
      if (state.last) { drawConvergence(state.last.price); drawPaths(state.last.paths); }
      renderGrid();
    }, 120);
  });
  await run({ example: true });
}

start();
