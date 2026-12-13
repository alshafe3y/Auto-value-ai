/* AutoValueAI — front-end logic.
   Every number on the page comes from the Flask API, which reads it from the
   trained artifacts: /api/overview for the catalogue and the model figures,
   POST /api/predict for the valuation itself. Nothing is hardcoded here. */

(function () {
  "use strict";

  // Filled from /api/overview at boot.
  const state = {
    catalog: {},              // { "Volkswagen": ["Golf", "Polo", ...], ... }
    options: { fuel: [], transmission: [], body: [] },
    metrics: { listings: null, mae: null, model: "Random Forest", yearRange: [1990, 2026] },
    ready: false
  };

  const LIMITS = { year: [1990, 2026], km: [0, 400000], hp: [40, 700] };

  // ---------------------------------------------------------------- formatting
  const group = (n) => Math.round(n).toLocaleString("en-US");
  const euro = (n) => "\u20AC" + group(n);
  const signed = (d) => (d > 0 ? "+" : "") + d.toFixed(1) + "%";
  const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

  // ---------------------------------------------------------------- elements
  const $ = (id) => document.getElementById(id);
  const els = {
    brand: $("brand"), model: $("model"), year: $("year"), km: $("km"),
    hp: $("hp"), fuel: $("fuel"), transmission: $("transmission"),
    body: $("body"), ask: $("ask"),
    form: $("car-form"), submit: $("estimate-btn"), reset: $("reset-btn"),
    formError: $("form-error"),
    pill: $("verdict-pill"), summary: $("car-summary"), value: $("value"),
    askLine: $("ask-line"), marker: $("meter-marker"), note: $("verdict-text"),
    status: $("model-status")
  };

  const EMPTY = {
    summary: "Enter the car's details to see its fair value.",
    value: "\u20AC\u2014",
    askLine: "Asking price and difference appear here.",
    note: "The verdict compares the seller's asking price with the model's fair value for this car."
  };

  // ---------------------------------------------------------------- selects
  function fillSelect(select, values, placeholder) {
    select.innerHTML = "";
    const first = document.createElement("option");
    first.value = "";
    first.textContent = placeholder;
    select.appendChild(first);
    values.forEach(function (v) {
      const opt = document.createElement("option");
      opt.value = v;
      opt.textContent = v;
      select.appendChild(opt);
    });
  }

  function fillModels(brand, keep) {
    const models = brand && state.catalog[brand] ? state.catalog[brand] : [];
    fillSelect(els.model, models, brand ? "Select model" : "Select a brand first");
    els.model.disabled = !brand;
    if (brand && models.length) {
      els.model.value = models.indexOf(keep) >= 0 ? keep : models[0];
    }
  }

  function buildOptions() {
    fillSelect(els.brand, Object.keys(state.catalog), "Select a brand");
    fillModels("", "");
    fillSelect(els.fuel, state.options.fuel, "Select fuel type");
    fillSelect(els.transmission, state.options.transmission, "Select transmission");
    fillSelect(els.body, state.options.body, "Select body type");
  }

  els.brand.addEventListener("change", function () {
    fillModels(els.brand.value, els.model.value);
    clearInvalid(els.brand);
    if (els.brand.value) clearInvalid(els.model);
  });

  // ---------------------------------------------------------------- boot data
  function applyOverview(data) {
    state.catalog = data.catalog || {};
    state.options = data.options || { fuel: [], transmission: [], body: [] };
    state.metrics = {
      listings: data.listings,
      mae: data.mae,
      model: data.model || "Random Forest",
      yearRange: data.yearRange || LIMITS.year
    };
    LIMITS.year = state.metrics.yearRange;

    document.querySelectorAll("[data-listings]").forEach(function (el) {
      el.textContent = group(state.metrics.listings);
    });
    document.querySelectorAll("[data-model-name]").forEach(function (el) {
      el.textContent = state.metrics.model;
    });
    if (els.status) {
      els.status.textContent = state.metrics.model + " model ready";
    }
    const yearInput = els.year;
    yearInput.min = String(LIMITS.year[0]);
    yearInput.max = String(LIMITS.year[1]);

    buildOptions();
    state.ready = true;
  }

  function boot() {
    fetch("api/overview")
      .then(function (r) {
        if (!r.ok) throw new Error("overview " + r.status);
        return r.json();
      })
      .then(applyOverview)
      .catch(function () {
        // The page still works as a form; the API error surfaces on submit.
        buildOptions();
        if (els.status) els.status.textContent = "Model unavailable";
      })
      .then(function () {
        renderEmpty();
        show(location.hash.replace("#", "") || "home");
      });
  }

  // ---------------------------------------------------------------- validation
  function fieldOf(input) { return input.closest(".field"); }
  function markInvalid(input) { fieldOf(input).classList.add("is-invalid"); }
  function clearInvalid(input) { fieldOf(input).classList.remove("is-invalid"); }

  function readCar() {
    const car = {
      brand: els.brand.value,
      model: els.model.value,
      year: Number(els.year.value),
      km: Number(els.km.value),
      hp: Number(els.hp.value),
      fuel: els.fuel.value,
      transmission: els.transmission.value,
      body: els.body.value,
      ask: Number(els.ask.value)
    };
    const bad = [];
    const empty = (v) => v === "" || v === null || v === undefined;

    if (!car.brand) bad.push(els.brand);
    if (!car.model) bad.push(els.model);
    if (empty(els.year.value) || !(car.year >= LIMITS.year[0] && car.year <= LIMITS.year[1])) bad.push(els.year);
    if (empty(els.km.value) || !(car.km >= LIMITS.km[0] && car.km <= LIMITS.km[1])) bad.push(els.km);
    if (empty(els.hp.value) || !(car.hp >= LIMITS.hp[0] && car.hp <= LIMITS.hp[1])) bad.push(els.hp);
    if (!car.fuel) bad.push(els.fuel);
    if (!car.transmission) bad.push(els.transmission);
    if (!car.body) bad.push(els.body);
    if (empty(els.ask.value) || !(car.ask > 0)) bad.push(els.ask);

    [els.brand, els.model, els.year, els.km, els.hp, els.fuel, els.transmission, els.body, els.ask]
      .forEach(clearInvalid);
    bad.forEach(markInvalid);

    return { car: car, bad: bad };
  }

  // ---------------------------------------------------------------- render
  function renderEmpty() {
    els.pill.textContent = "No estimate";
    els.pill.className = "pill is-empty";
    els.summary.textContent = EMPTY.summary;
    els.value.textContent = EMPTY.value;
    els.value.classList.add("is-empty");
    els.askLine.textContent = EMPTY.askLine;
    els.note.textContent = EMPTY.note;
    els.marker.classList.add("is-hidden");
    els.marker.style.left = "50%";
  }

  function renderResult(car, fair, ask, diff, verdict) {
    const tone = verdict === "Great Deal" ? "great" : verdict === "Overpriced" ? "over" : "fair";
    const phrase = verdict.toLowerCase();

    els.pill.textContent = verdict;
    els.pill.className = "pill is-" + tone;

    els.summary.textContent =
      car.brand + " " + car.model + " \u00B7 " + car.year + " \u00B7 " +
      group(car.km) + " km \u00B7 " + car.fuel + " \u00B7 " + car.transmission;

    els.value.textContent = euro(fair);
    els.value.classList.remove("is-empty");

    els.askLine.innerHTML =
      "Asking <strong>" + euro(ask) + "</strong> \u00B7 " +
      "<strong>" + signed(diff) + "</strong> vs fair value";

    els.marker.classList.remove("is-hidden");
    els.marker.style.left = ((clamp(diff, -30, 30) + 30) / 60) * 100 + "%";

    els.note.innerHTML =
      "The model estimates this car is worth about <span class=\"num\">" + euro(fair) + "</span>. " +
      "The asking price is <span class=\"num\">" + signed(diff) + "</span> compared to that estimate, " +
      "so it is a <strong>" + phrase + "</strong>. Verdicts: more than 10% below fair value = Great Deal, " +
      "within \u00B110% = Fair Price, more than 10% above = Overpriced. " +
      "Average model error on unseen cars: \u00B1" + euro(state.metrics.mae || 0) + ".";
  }

  function showError(message) {
    els.formError.textContent = message;
    els.formError.hidden = false;
  }

  // ---------------------------------------------------------------- actions
  let busy = false;

  function setBusy(on) {
    busy = on;
    els.submit.classList.toggle("is-busy", on);
    els.submit.querySelector("span").textContent = on ? "Estimating\u2026" : "Estimate value";
  }

  els.form.addEventListener("submit", function (event) {
    event.preventDefault();
    if (busy) return;

    const check = readCar();
    els.formError.hidden = true;
    els.formError.textContent = "Check the highlighted fields and try again.";
    if (check.bad.length) {
      showError("Check the highlighted fields and try again.");
      check.bad[0].focus();
      return;
    }

    const car = check.car;
    setBusy(true);

    fetch("api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        make: car.brand,
        model: car.model,
        year: car.year,
        km: car.km,
        hp: car.hp,
        fuel: car.fuel,
        transmission: car.transmission,
        body: car.body,
        ask: car.ask
      })
    })
      .then(function (r) {
        return r.json().then(function (body) { return { ok: r.ok, body: body }; });
      })
      .then(function (res) {
        if (!res.ok) {
          throw new Error(res.body && res.body.message ? res.body.message : "The model could not value this car.");
        }
        renderResult(car, res.body.fair, car.ask, res.body.diff, res.body.verdict);
      })
      .catch(function (err) {
        showError(err.message || "The server did not answer. Try again.");
      })
      .then(function () { setBusy(false); });
  });

  els.reset.addEventListener("click", function () {
    els.form.reset();
    fillModels("", "");
    buildOptions();
    els.formError.hidden = true;
    els.formError.textContent = "Check the highlighted fields and try again.";
    [els.brand, els.model, els.year, els.km, els.hp, els.fuel, els.transmission, els.body, els.ask]
      .forEach(clearInvalid);
    renderEmpty();
    els.brand.focus();
  });

  // ---------------------------------------------------------------- navigation
  const views = { home: $("view-home"), analyze: $("view-analyze") };
  const navItems = Array.prototype.slice.call(document.querySelectorAll(".nav-item"));

  function show(view) {
    if (!views[view]) view = "home";
    Object.keys(views).forEach(function (name) {
      views[name].hidden = name !== view;
    });
    navItems.forEach(function (item) {
      item.classList.toggle("is-active", item.dataset.view === view);
    });
    document.querySelector(".main").scrollTop = 0;
    if (view === "analyze" && !els.brand.value) {
      window.setTimeout(function () { els.brand.focus(); }, 60);
    }
  }

  navItems.forEach(function (item) {
    item.addEventListener("click", function (event) {
      event.preventDefault();
      if (location.hash !== "#" + item.dataset.view) {
        location.hash = item.dataset.view;
      } else {
        show(item.dataset.view);
      }
    });
  });

  document.querySelectorAll("[data-go]").forEach(function (button) {
    button.addEventListener("click", function () {
      location.hash = button.dataset.go;
    });
  });

  window.addEventListener("hashchange", function () {
    show(location.hash.replace("#", ""));
  });

  // ---------------------------------------------------------------- boot
  renderEmpty();
  boot();
})();
