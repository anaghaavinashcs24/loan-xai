// LoanLens front-end helpers (vanilla JS, no dependencies)
(function () {
  "use strict";
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));

  // ---------- Indian number formatting ----------
  const inr = (n) => (isFinite(n) ? "₹" + Math.round(n).toLocaleString("en-IN") : "—");
  const num = (v) => { const x = parseFloat(String(v || "").replace(/[^\d.]/g, "")); return isNaN(x) ? null : x; };
  window.LoanLens = { inr, num };

  $$("input[data-money]").forEach((el) => {
    const fmt = () => {
      const n = num(el.value);
      if (n === null) return;
      el.value = Math.round(n).toLocaleString("en-IN");
    };
    el.addEventListener("blur", fmt);
    el.addEventListener("focus", () => { const n = num(el.value); if (n !== null) el.value = String(Math.round(n)); });
    fmt();
  });

  // ---------- mobile sidebar ----------
  const side = $(".side"), tgl = $("#nav-toggle");
  if (side && tgl) {
    let scrim;
    const close = () => { side.classList.remove("open"); scrim && scrim.remove(); tgl.setAttribute("aria-expanded", "false"); };
    tgl.addEventListener("click", () => {
      side.classList.add("open"); tgl.setAttribute("aria-expanded", "true");
      scrim = document.createElement("div"); scrim.className = "scrim"; scrim.onclick = close; document.body.appendChild(scrim);
    });
    document.addEventListener("keydown", (e) => e.key === "Escape" && close());
  }

  // ---------- tabs ----------
  $$("[role=tablist]").forEach((list) => {
    const tabs = $$("[role=tab]", list);
    const show = (t) => {
      tabs.forEach((x) => { const on = x === t; x.setAttribute("aria-selected", on); x.tabIndex = on ? 0 : -1; $("#" + x.getAttribute("aria-controls")).hidden = !on; });
    };
    tabs.forEach((t, i) => {
      t.addEventListener("click", () => show(t));
      t.addEventListener("keydown", (e) => {
        if (e.key === "ArrowRight" || e.key === "ArrowLeft") { const n = tabs[(i + (e.key === "ArrowRight" ? 1 : tabs.length - 1)) % tabs.length]; show(n); n.focus(); }
      });
    });
  });

  // ---------- chart tooltips ----------
  let tip;
  $$("[data-tip]").forEach((el) => {
    el.addEventListener("mouseenter", () => { tip = document.createElement("div"); tip.className = "tip"; tip.textContent = el.dataset.tip; document.body.appendChild(tip); });
    el.addEventListener("mousemove", (e) => { if (tip) { tip.style.left = Math.min(e.clientX + 14, innerWidth - 300) + "px"; tip.style.top = e.clientY + 14 + "px"; } });
    el.addEventListener("mouseleave", () => { tip && tip.remove(); tip = null; });
  });

  // ---------- loading overlay on long submits ----------
  $$("form[data-loading]").forEach((f) => f.addEventListener("submit", () => {
    const o = $("#overlay"); if (o) o.hidden = false;
    $$("button[type=submit]", f).forEach((b) => (b.disabled = true));
  }));

  // ---------- multi-step assessment ----------
  const form = $("#assess-form");
  if (!form) return;
  const steps = $$(".step", form), dots = $$(".stepper button");
  let cur = 0;
  const firstErr = steps.findIndex((s) => $(".has-err", s));
  if (firstErr >= 0) cur = firstErr;

  const go = (i) => {
    cur = Math.max(0, Math.min(steps.length - 1, i));
    steps.forEach((s, k) => (s.hidden = k !== cur));
    dots.forEach((d, k) => { d.classList.toggle("current", k === cur); d.classList.toggle("done", k < cur); d.setAttribute("aria-current", k === cur ? "step" : "false"); });
    const onReview = cur === steps.length - 1;
    const layout = form.parentElement;
    if (layout) layout.classList.toggle("review-mode", onReview);
    if (onReview) buildReview();
    const h = $("h2", steps[cur]); if (h) { h.tabIndex = -1; h.focus({ preventScroll: true }); }
    window.scrollTo({ top: 0, behavior: "smooth" });
  };
  const valid = (i) => {
    for (const el of $$("input, select, textarea", steps[i])) {
      if (el.closest("[hidden]")) continue;
      if (el.dataset.money) { const n = num(el.value); el.setCustomValidity(el.required && n === null ? "Please enter an amount." : ""); }
      if (!el.checkValidity()) { el.reportValidity(); return false; }
    }
    return true;
  };
  $$("[data-next]", form).forEach((b) => b.addEventListener("click", () => valid(cur) && go(cur + 1)));
  $$("[data-prev]", form).forEach((b) => b.addEventListener("click", () => go(cur - 1)));
  dots.forEach((d, k) => d.addEventListener("click", () => { if (k <= cur || [...Array(k).keys()].every(valid)) go(k); }));
  form.addEventListener("submit", (e) => { for (let i = 0; i < steps.length - 1; i++) if (!valid(i)) { e.preventDefault(); go(i); return; } });

  // secured loans need collateral
  const rates = JSON.parse(form.dataset.categories || "{}");
  const collat = $("#collateral-field");
  const syncCat = () => {
    const c = ($("input[name=loan_category]:checked", form) || {}).value;
    const cfg = rates[c] || {};
    if (collat) {
      collat.hidden = !cfg.secured;
      const inp = $("input", collat); inp.required = !!cfg.secured;
      $("label", collat).textContent = cfg.collateral || "Collateral value";
    }
    // home loans use a separate model with three extra questions
    const isHome = c === "home";
    const home = $("#home-fields");
    if (home) {
      home.hidden = !isHome;
      $$("[data-home-required]", home).forEach((el) => (el.required = isHome));
    }
    $$("[data-cat-note]", form).forEach((n) => (n.hidden = (n.dataset.catNote === "home") !== isHome));
    calc();
  };
  $$("input[name=loan_category]", form).forEach((r) => r.addEventListener("change", syncCat));

  // live calculated indicators
  const emi = (p, rate, n) => { const r = rate / 1200; return r ? (p * r * Math.pow(1 + r, n)) / (Math.pow(1 + r, n) - 1) : p / n; };
  const v = (n) => num((form.elements[n] || {}).value);
  function calc() {
    const inc = v("monthly_income"), ex = v("existing_emi") || 0, amt = v("loan_amount"), ten = v("tenure_years");
    const c = ($("input[name=loan_category]:checked", form) || {}).value, rate = (rates[c] || {}).rate;
    const set = (id, t) => { const el = $("#" + id); if (el) el.textContent = t; };
    set("calc-annual", inc ? inr(inc * 12) : "—");
    set("calc-dti", inc ? Math.round((ex / inc) * 100) + "%" : "—");
    if (amt && ten && rate) {
      const e = emi(amt, rate, ten * 12);
      set("calc-emi", inr(e) + " at ~" + rate + "% p.a.");
      set("calc-foir", inc ? Math.round(((ex + e) / inc) * 100) + "%" : "—");
      set("calc-lti", inc ? (amt / (inc * 12)).toFixed(1) + "× annual income" : "—");
    } else { set("calc-emi", "—"); set("calc-foir", "—"); set("calc-lti", "—"); }
    const assets = ["res_assets", "com_assets", "lux_assets", "bank_assets"].reduce((s, n) => s + (v(n) || 0), 0);
    set("calc-assets", inr(assets));
  }
  form.addEventListener("input", calc);

  function buildReview() {
    const out = $("#review-list"); if (!out) return;
    out.innerHTML = "";
    // A node is hidden if it, or an ancestor inside its own step, is hidden.
    // (The step itself is always hidden while the review page is showing.)
    const hiddenIn = (el, step) => { for (let n = el; n && n !== step; n = n.parentElement) if (n.hidden) return true; return false; };
    steps.slice(0, -1).forEach((s) => {
      const h = $("h2", s).textContent;
      const sec = document.createElement("div"); sec.className = "card";
      sec.innerHTML = `<div class="card-head"><h3>${h}</h3><button type="button" class="btn sm ghost" data-goto="${steps.indexOf(s)}">Edit</button></div><dl class="kv"></dl>`;
      const dl = $("dl", sec);
      const row = (label, value) => {
        const dt = document.createElement("dt"), dd = document.createElement("dd");
        dt.textContent = label; dd.textContent = value || "—";
        dl.append(dt, dd);
      };
      $$(".field", s).forEach((f) => {
        if (hiddenIn(f, s)) return;
        if (f.matches("fieldset")) {
          const chk = $("input[type=radio]:checked", f), lg = $("legend", f);
          if (lg) row(lg.textContent.replace("*", "").trim(), chk ? $("b", chk.nextElementSibling).textContent : "");
          return;
        }
        const lab = $("label", f), inp = $("input:not([type=checkbox]):not([type=file]), select, textarea", f);
        if (!lab || !inp) return;
        let val = inp.tagName === "SELECT" ? (inp.value ? inp.options[inp.selectedIndex].text : "") : inp.value.trim();
        if (inp.dataset.money && val) val = inr(num(val));
        row(lab.textContent.replace("*", "").trim(), val);
      });
      $$(".calc-box", s).forEach((box) => {
        if (hiddenIn(box, s)) return;
        $$(".row", box).forEach((r) => {
          const lbl = $("span", r), val = $("b", r);
          if (lbl && val) row(lbl.textContent.trim() + " (calculated)", val.textContent.trim());
        });
      });
      const file = $("input[type=file]", s);
      if (file) {
        row("Bank statement", file.files.length ? file.files[0].name : "Not uploaded");
        const consent = $("input[name=statement_consent]", s);
        if (consent && file.files.length) row("Statement analysis consent", consent.checked ? "Given" : "Not given");
      }
      out.appendChild(sec);
    });
    $$("[data-goto]", out).forEach((b) => b.addEventListener("click", () => go(+b.dataset.goto)));
  }

  syncCat();
  go(cur);
})();
