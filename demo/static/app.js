/* Page logic for the structure-gate demo. No build step, no dependencies. */
(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const el = (tag, cls, text) => {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text != null) n.textContent = text;
    return n;
  };

  const state = {
    config: null,
    mode: "make",          // "make": edit with a model, "score": grade an edit you already have
    original: null,        // Blob
    originalName: "",
    edited: null,          // Blob, score mode only
    editedName: "",
    pasteSlot: null,
    engine: "sim",
    busy: false,
    layers: { decoration: true, overflow: true, edges_lost: true, silhouette: true, allowed: true },
    step: 0,               // open tab of the step-by-step panel, kept across runs
    data: null,            // last result
  };

  const LAYERS = [
    ["decoration", "장식", "var(--deco)"],
    ["overflow", "영역 넘침", "var(--overflow)"],
    ["edges_lost", "사라진 윤곽", "var(--lost)"],
    ["silhouette", "원본 실루엣", "var(--sil)"],
    ["allowed", "허용 영역", "var(--allowed)"],
  ];
  const METHOD = { identity: "변환 없음", orb_ransac: "ORB + RANSAC", template: "템플릿 매칭" };
  const GROUP = { space: "Hugging Face Space", local: "로컬", sim: "로컬" };

  // ------------------------------------------------------------- set-up
  async function init() {
    let cfg;
    try {
      cfg = await (await fetch("/api/config")).json();
    } catch {
      setStatus("서버에 연결할 수 없습니다.", true);
      return;
    }
    state.config = cfg;
    $("guardText").textContent = cfg.guard;
    $("token").value = sessionStorage.getItem("hf_token") || "";

    for (const s of cfg.samples) {
      const b = el("button");
      b.type = "button";
      b.title = s.label;
      b.setAttribute("aria-label", s.label);
      b.setAttribute("aria-pressed", "false");
      b.dataset.kind = s.kind;
      const im = el("img");
      im.src = `/api/sample/${s.kind}`;
      im.alt = "";
      b.append(im);
      b.addEventListener("click", () => pickSample(s.kind, s.label));
      $("samples").append(b);
    }
    for (const ex of cfg.examples) {
      const b = el("button", "", ex.label);
      b.type = "button";
      b.title = ex.text;
      b.addEventListener("click", () => { $("prompt").value = ex.text; $("prompt").focus(); });
      $("examples").append(b);
    }
    for (const d of cfg.defects) {
      const o = el("option", "", d.label);
      o.value = d.key;
      $("defect").append(o);
    }
    renderEngines();
    const first = cfg.engines.find((e) => e.kind === "space" && e.ready);
    selectEngine(first ? first.key : "sim");
    $("prompt").value = cfg.examples[0].text;
    setMode("make");
    await pickSample("house", "집");
  }

  function renderEngines() {
    const box = $("engines");
    box.textContent = "";
    let group = "";
    for (const e of state.config.engines) {
      if (e.kind === "upload") continue;   // grading an existing edit is its own mode
      if (GROUP[e.kind] !== group) { group = GROUP[e.kind]; box.append(el("div", "group-label", group)); }
      const row = el("label", "engine");
      const radio = el("input");
      radio.type = "radio";
      radio.name = "engine";
      radio.value = e.key;
      radio.disabled = !e.ready;
      radio.addEventListener("change", () => selectEngine(e.key));
      const name = el("span", "name", e.name);
      if (e.license) name.append(el("span", "tag", e.license));
      let blurb = e.ready ? e.blurb : e.why;
      if (e.kind === "local" && e.ready) blurb += ` (${e.model})`;
      row.append(radio, name, el("span", "blurb", blurb));
      box.append(row);
    }
  }

  function selectEngine(key) {
    state.engine = key;
    const e = state.config.engines.find((x) => x.key === key);
    const radio = document.querySelector(`input[name="engine"][value="${key}"]`);
    if (radio) radio.checked = true;
    const space = e.kind === "space";
    $("subToken").hidden = !(space && !state.config.token_from_env);
    $("subSent").hidden = !space;
    $("subGuard").hidden = !(space || e.kind === "local");
    $("subDefect").hidden = e.kind !== "sim";
  }

  // ----------------------------------------------------------------- mode
  const goText = () => (state.mode === "score" ? "채점하기" : "생성하기");

  function setMode(mode) {
    state.mode = mode;
    document.querySelectorAll(".mode button").forEach((b) =>
      b.setAttribute("aria-pressed", String(b.dataset.mode === mode)));
    const score = mode === "score";
    $("stepEdited").hidden = !score;
    $("stepPrompt").hidden = score;
    $("stepEngine").hidden = score;
    $("goLabel").textContent = goText();
    $("emptyText").textContent = score
      ? "원본과 편집본을 올리고 채점하기를 누르세요."
      : "원본과 프롬프트를 넣고 생성하기를 누르세요.";
    setStatus("");
  }

  // --------------------------------------------------------------- images
  const SLOTS = {
    original: { img: "origPreview", meta: "origMeta", drop: "drop", input: "file", blob: "original", name: "originalName" },
    edited: { img: "editPreview", meta: "editMeta", drop: "dropEdit", input: "editFile", blob: "edited", name: "editedName" },
  };

  function setImage(slot, blob, name) {
    const c = SLOTS[slot];
    state[c.blob] = blob;
    state[c.name] = name;
    const img = $(c.img);
    if (img.src.startsWith("blob:")) URL.revokeObjectURL(img.src);
    img.onload = () => {
      $(c.meta).textContent = `${name} (${img.naturalWidth}×${img.naturalHeight})`;
    };
    img.onerror = () => {
      $(c.meta).textContent = "이미지를 읽을 수 없습니다. PNG, JPG, WebP만 됩니다.";
      state[c.blob] = null;
    };
    img.src = URL.createObjectURL(blob);
    img.hidden = false;
    $(c.drop).classList.add("has");
  }

  async function pickSample(kind, label) {
    const blob = await (await fetch(`/api/sample/${kind}`)).blob();
    setImage("original", blob, label);
    document.querySelectorAll("#samples button").forEach((b) =>
      b.setAttribute("aria-pressed", String(b.dataset.kind === kind)));
  }

  function takeFile(slot, file) {
    if (!file) return;
    if (!file.type.startsWith("image/")) {
      setStatus("이미지 파일이 아닙니다.", true);
      return;
    }
    setStatus("");
    setImage(slot, file, file.name);
    if (slot === "original") {
      document.querySelectorAll("#samples button").forEach((b) => b.setAttribute("aria-pressed", "false"));
    }
  }

  function swapImages() {
    if (!state.original || !state.edited) return setStatus("원본과 편집본이 둘 다 있어야 합니다.", true);
    const [o, on, e, en] = [state.original, state.originalName, state.edited, state.editedName];
    setImage("original", e, en);
    setImage("edited", o, on);
    document.querySelectorAll("#samples button").forEach((b) => b.setAttribute("aria-pressed", "false"));
    setStatus("");
  }

  // ------------------------------------------------------------------ run
  function setStatus(text, isError) {
    const s = $("status");
    s.textContent = text || "";
    s.classList.toggle("err", !!isError);
  }

  async function run(ev) {
    ev.preventDefault();
    if (state.busy) return;
    const scoring = state.mode === "score";
    const e = state.config.engines.find((x) => (scoring ? x.kind === "upload" : x.key === state.engine));
    const prompt = scoring ? "" : $("prompt").value.trim();
    const token = $("token").value.trim();
    if (!state.original) return setStatus("원본을 먼저 올리세요.", true);
    if (!scoring && !prompt) { $("prompt").focus(); return setStatus("프롬프트를 입력하세요.", true); }
    if (scoring && !state.edited) { $("editFile").focus(); return setStatus("편집본을 올리세요.", true); }
    const names = scoring ? { original: state.originalName, edited: state.editedName } : null;

    const fd = new FormData();
    fd.append("image", state.original, "original.png");
    fd.append("prompt", prompt);
    fd.append("engine", e.key);
    fd.append("guard", $("guard").checked ? "true" : "false");
    fd.append("defect", $("defect").value);
    // ?seed=N in the address fixes the simulator's draw, so a rehearsed run repeats exactly
    const fixed = new URLSearchParams(location.search).get("seed");
    fd.append("seed", /^\d+$/.test(fixed || "") ? fixed : String(Math.floor(Math.random() * 1e6)));
    if (scoring) fd.append("edited", state.edited, "edited.png");
    const headers = {};
    if (token && e.kind === "space") headers["X-HF-Token"] = token;

    const verb = scoring ? "채점 중" : "생성 중";
    const t0 = performance.now();
    state.busy = true;
    $("go").setAttribute("aria-busy", "true");
    $("out").classList.add("stale");
    $("error").hidden = true;
    const tick = () => {
      const s = Math.floor((performance.now() - t0) / 1000);
      $("goLabel").textContent = s >= 2 ? `${verb}… ${s}초` : `${verb}…`;
    };
    tick();
    const timer = setInterval(tick, 500);
    setStatus(e.kind === "space" ? "대기열이 있으면 1~2분 걸립니다."
      : e.kind === "local" ? "첫 실행은 모델 다운로드 때문에 오래 걸립니다." : "");

    try {
      const res = await fetch("/api/edit", { method: "POST", body: fd, headers });
      const data = await res.json().catch(() => ({ detail: `서버 오류 (HTTP ${res.status})` }));
      if (!res.ok) throw new Error(typeof data.detail === "string" ? data.detail : "요청 실패");
      render(data, names);
      setStatus("");
    } catch (err) {
      $("errorTitle").textContent = scoring ? "채점 실패" : "생성 실패";
      $("errorText").textContent = err instanceof TypeError ? "서버에 연결할 수 없습니다." : err.message;
      $("errorNext").hidden = scoring;
      $("error").hidden = false;
      $("empty").hidden = true;
      $("out").hidden = true;
      setStatus("");
    } finally {
      clearInterval(timer);
      state.busy = false;
      $("go").removeAttribute("aria-busy");
      $("out").classList.remove("stale");
      $("goLabel").textContent = goText();
    }
  }

  // --------------------------------------------------------------- render
  function meter(filled, tick, cells = 20) {
    const m = el("div", "meter");
    m.style.setProperty("--tick", String(tick));
    m.setAttribute("aria-hidden", "true");
    for (let i = 0; i < cells; i++) m.append(el("i", i < filled ? "on" : ""));
    return m;
  }

  function row({ name, value, cls, filled, tick, limit, stateText, note, big }) {
    const r = el("div", `row ${cls}${big ? " big" : ""}`);
    const top = el("div", "row-top");
    top.append(el("span", "row-name", name), el("span", "row-val", value));
    const sub = el("div", "row-sub");
    sub.append(el("span", "", limit), el("span", "row-state", stateText));
    r.append(top, meter(filled, tick), sub);
    if (note) r.title = note;
    return r;
  }

  function stamp(node, passed) {
    node.className = "stamp " + (passed ? "ok" : "bad");
    node.textContent = passed ? "통과" : "탈락";
  }

  function facts(dl, pairs) {
    dl.textContent = "";
    for (const [k, v] of pairs) {
      if (v == null || v === "") continue;
      dl.append(el("dt", "", k), el("dd", "", v));
    }
    dl.hidden = !dl.children.length;
  }

  function render(d, names) {
    $("empty").hidden = true;
    $("error").hidden = true;
    $("out").hidden = false;
    const ar = `${d.size.w} / ${d.size.h}`;
    document.querySelectorAll(".view").forEach((v) => v.style.setProperty("--ar", ar));

    $("verdict").dataset.kind = d.compare.kind;
    $("verdictTitle").textContent = d.compare.title;
    $("verdictBody").textContent = d.compare.body;

    // the edit
    const uploaded = d.engine.kind === "upload";
    $("imgEdit").src = d.edited;
    $("imgOrig").src = d.original;
    $("engineTag").textContent = uploaded ? "업로드" : d.engine.name;
    facts($("editFacts"), [
      ["원본", names && names.original],
      ["편집본", names && names.edited],
      ["프롬프트", d.prompt],
      ["모델", d.engine.model],
      ["전송한 프롬프트", d.engine.prompt_sent],
      ["인식한 장식", d.engine.read_as],
      ["결함", d.engine.defect],
      ["출력 크기", d.engine.model_size],
      ["소요 시간", uploaded ? `채점 ${d.engine.score_seconds}초`
        : `생성 ${d.engine.seconds}초, 채점 ${d.engine.score_seconds}초`],
    ]);
    const w = $("warnings");
    w.textContent = "";
    for (const t of d.warnings) w.append(el("li", "", t));

    // SSIM
    const s = d.ssim;
    stamp($("ssimStamp"), s.passed);
    $("imgMap").src = s.map;
    const sr = $("ssimRows");
    sr.textContent = "";
    sr.append(row({
      name: "SSIM", value: s.value.toFixed(2), big: true,
      cls: s.passed ? "ok" : "bad", filled: Math.round(Math.max(0, s.value) * 20), tick: s.threshold,
      limit: `기준 ${s.threshold.toFixed(2)} 이상`, stateText: s.passed ? "통과" : "미달",
      note: "기준값은 합성 dev 세트에서 맞춘 값",
    }));
    sr.append(row({
      name: "마스크 SSIM", value: s.masked.toFixed(2),
      cls: s.masked_passed ? "ok" : "bad", filled: Math.round(Math.max(0, s.masked) * 20), tick: s.masked_threshold,
      limit: `기준 ${s.masked_threshold.toFixed(2)} 이상`, stateText: s.masked_passed ? "통과" : "미달",
      note: "원본 실루엣 안쪽만 평균한 SSIM",
    }));
    const why = el("div", "row na");
    const whyTop = el("div", "row-top");
    whyTop.append(el("span", "row-name", "원인"), el("span", "row-val", "알 수 없음"));
    const whySub = el("div", "row-sub");
    whySub.append(el("span", "", "점수 하나라서 어디가 깨졌는지는 나오지 않습니다."));
    why.append(whyTop, whySub);
    sr.append(why);

    // gate
    const g = d.gate;
    stamp($("gateStamp"), g.passed);
    renderGateView(d);
    const gr = $("gateRows");
    gr.textContent = "";
    for (const c of g.causes) gr.append(causeRow(c));
    facts($("gateFacts"), [
      ["탈락 원인", g.passed ? "" : g.reasons.map((r) => r.label).join(", ")],
      ["조치", g.passed ? "" : g.action],
      ["아트 픽셀", `${g.px}px`],
      ["정렬", METHOD[g.method] + (g.method === "orb_ransac" ? `, 일치점 ${g.orb_inliers}개` : "")],
      ["장식 면적", g.deco_ratio == null ? "" : `본체의 ${Math.round(g.deco_ratio * 100)}%`],
    ]);
    state.data = d;
    renderStepTabs(d.steps);
    showStep(Math.min(state.step, d.steps.length - 1), false);
    if (window.matchMedia("(max-width: 980px)").matches) $("out").scrollIntoView({ behavior: "smooth", block: "start" });
  }

  // one cause of the gate: measured value against its tolerance (the tick sits at severity 1)
  function causeRow(c) {
    const sev = c.severity;
    const cls = sev == null ? "na" : sev > 1 ? "bad" : sev > 0.7 ? "warn" : "ok";
    const filled = sev == null ? 0 : Math.min(20, Math.max(sev > 0.02 ? 1 : 0, Math.round(sev * 10)));
    const stateText = sev == null ? "측정 불가"
      : sev > 1 ? `허용치의 ${sev >= 10 ? Math.round(sev) : sev.toFixed(1)}배`
      : `허용치의 ${Math.round(sev * 100)}%`;
    return row({ name: c.label, value: c.measured, cls, filled, tick: 0.5,
      limit: `허용 ${c.limit}`, stateText, note: c.note });
  }

  // ------------------------------------------------------- step by step
  function renderStepTabs(steps) {
    const tabs = $("stepTabs");
    tabs.textContent = "";
    steps.forEach((s, i) => {
      const b = el("button", "step-tab");
      b.type = "button";
      b.id = `steptab-${s.key}`;
      b.setAttribute("role", "tab");
      b.setAttribute("aria-controls", "stepPanel");
      b.append(el("span", "num", s.num), el("span", "", s.short));
      b.addEventListener("click", () => showStep(i, true));
      tabs.append(b);
    });
  }

  function showStep(i, focus) {
    const steps = state.data.steps;
    const s = steps[i];
    state.step = i;
    $("stepTabs").querySelectorAll('[role="tab"]').forEach((b, j) => {
      b.setAttribute("aria-selected", String(j === i));
      b.tabIndex = j === i ? 0 : -1;
      if (j === i && focus) b.focus();
    });
    $("stepPanel").setAttribute("aria-labelledby", `steptab-${s.key}`);
    $("stepTitle").textContent = `${s.num}. ${s.title}`;
    $("stepTech").textContent = s.tech;
    $("stepCode").textContent = `structgate/gate.py ${s.code}`;
    $("stepText").textContent = s.text;

    const figs = $("stepFigs");
    figs.textContent = "";
    for (const f of s.figs) {
      const fig = el("figure", "step-fig" + (f.wide ? " wide" : ""));
      const well = el("div", "well");
      const im = el("img");
      im.src = f.src;
      im.alt = f.cap;
      well.append(im);
      fig.append(well, el("figcaption", "cap", f.cap));
      figs.append(fig);
    }
    if (s.key === "verdict") figs.append(severityTable(state.data.gate));
    figs.dataset.count = String(s.figs.length);

    facts($("stepFacts"), s.facts);
    const rows = $("stepRows");
    rows.textContent = "";
    if (s.key !== "verdict") {
      for (const c of state.data.gate.causes) if (s.feeds.includes(c.key)) rows.append(causeRow(c));
    }
    rows.hidden = !rows.children.length;
  }

  // step 7: the arithmetic behind the verdict
  function severityTable(g) {
    const t = el("table", "sev-table");
    const head = el("tr");
    for (const h of ["원인", "측정값", "허용치", "심각도 = 측정 ÷ 허용"]) head.append(el("th", "", h));
    t.append(el("thead"), el("tbody"));
    t.tHead.append(head);
    for (const c of g.causes) {
      const tr = el("tr", c.failed ? "bad" : "");
      const sev = c.severity == null ? "측정 안 함" : c.severity.toFixed(2) + (c.failed ? " > 1 탈락" : "");
      tr.append(el("td", "", c.label), el("td", "", c.measured), el("td", "", c.limit), el("td", "num-cell", sev));
      t.tBodies[0].append(tr);
    }
    const wrap = el("div", "sev-wrap");
    const verdict = g.passed ? "모든 심각도가 1 이하라 통과입니다."
      : `대표 원인은 ${g.primary_label}입니다. ${g.action}`;
    wrap.append(t, el("p", "cap", verdict));
    return wrap;
  }

  function stepKeys(e) {
    if (!state.data) return;
    const n = state.data.steps.length;
    const keys = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 };
    if (e.key in keys) showStep((state.step + keys[e.key] + n) % n, true);
    else if (e.key === "Home") showStep(0, true);
    else if (e.key === "End") showStep(n - 1, true);
    else return;
    e.preventDefault();
  }

  function renderGateView(d) {
    const view = $("gateView");
    view.querySelectorAll(".over").forEach((n) => n.remove());
    $("imgGate").src = d.edited;
    for (const [key] of LAYERS) {
      const im = el("img", "over");
      im.src = d.gate.layers[key];
      im.alt = "";
      im.dataset.layer = key;
      im.hidden = !state.layers[key];
      view.append(im);
    }
  }

  function renderLayerToggles() {
    for (const [key, label, color] of LAYERS) {
      const b = el("button", "", label);
      b.type = "button";
      b.style.setProperty("--c", color);
      b.setAttribute("aria-pressed", String(state.layers[key]));
      b.addEventListener("click", () => {
        state.layers[key] = !state.layers[key];
        b.setAttribute("aria-pressed", String(state.layers[key]));
        document.querySelectorAll(`#gateView [data-layer="${key}"]`).forEach((n) => { n.hidden = !state.layers[key]; });
      });
      $("layers").append(b);
    }
  }

  // --------------------------------------------------------------- events
  function wire() {
    $("form").addEventListener("submit", run);
    for (const [slot, c] of Object.entries(SLOTS)) {
      const drop = $(c.drop);
      $(c.input).addEventListener("change", (e) => takeFile(slot, e.target.files[0]));
      ["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("drag"); }));
      ["dragleave", "drop"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("drag"); }));
      drop.addEventListener("drop", (e) => takeFile(slot, e.dataTransfer.files[0]));
      ["pointerenter", "focusin"].forEach((t) => drop.addEventListener(t, () => { state.pasteSlot = slot; }));
    }
    // a pasted image goes to the well last pointed at; in score mode the edit is the usual one
    document.addEventListener("paste", (e) => {
      const f = [...(e.clipboardData?.files || [])].find((x) => x.type.startsWith("image/"));
      if (!f) return;
      takeFile(state.mode === "score" ? (state.pasteSlot || "edited") : "original", f);
    });
    document.querySelectorAll(".mode button").forEach((b) => b.addEventListener("click", () => setMode(b.dataset.mode)));
    $("swap").addEventListener("click", swapImages);
    $("stepTabs").addEventListener("keydown", stepKeys);
    $("errorScore").addEventListener("click", () => {
      setMode("score");
      $("error").hidden = true;
      $("empty").hidden = false;
      $("stepEdited").scrollIntoView({ behavior: "smooth", block: "center" });
      $("editFile").focus({ preventScroll: true });
    });
    $("token").addEventListener("input", () => sessionStorage.setItem("hf_token", $("token").value.trim()));
    $("prompt").addEventListener("keydown", (e) => {
      if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) $("form").requestSubmit();
    });

    // blink comparator: hold to see the original in place of the edit
    const blink = $("blink");
    const show = (on) => { $("imgOrig").hidden = !on; blink.setAttribute("aria-pressed", String(on)); };
    blink.addEventListener("pointerdown", (e) => { blink.setPointerCapture(e.pointerId); show(true); });
    ["pointerup", "pointercancel", "lostpointercapture"].forEach((t) => blink.addEventListener(t, () => show(false)));
    blink.addEventListener("keydown", (e) => { if (e.key === " " || e.key === "Enter") { e.preventDefault(); show(true); } });
    blink.addEventListener("keyup", () => show(false));
    blink.addEventListener("blur", () => show(false));
    renderLayerToggles();
  }

  wire();
  init();
})();
