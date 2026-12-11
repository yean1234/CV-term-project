/* 구조 유지 검사대: page logic. No build step, no dependencies. */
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
  };

  const LAYERS = [
    ["decoration", "새 장식", "var(--deco)"],
    ["overflow", "영역 넘침", "var(--overflow)"],
    ["edges_lost", "사라진 윤곽", "var(--lost)"],
    ["silhouette", "원본 실루엣", "var(--sil)"],
    ["allowed", "장식 허용 영역", "var(--allowed)"],
  ];
  const METHOD = {
    identity: "제자리 (변환 없음)",
    orb_ransac: "ORB 특징점 + RANSAC",
    template: "다중 배율 템플릿 매칭",
  };

  // ------------------------------------------------------------- set-up
  async function init() {
    let cfg;
    try {
      cfg = await (await fetch("/api/config")).json();
    } catch {
      setStatus("데모 서버에 연결하지 못했습니다. python -m demo 가 실행 중인지 확인해 주세요.", true);
      return;
    }
    state.config = cfg;
    $("guardText").textContent = "요청 뒤에 붙는 문장: " + cfg.guard;
    $("token").value = sessionStorage.getItem("hf_token") || "";

    for (const s of cfg.samples) {
      const b = el("button");
      b.type = "button";
      b.title = s.label;
      b.setAttribute("aria-label", s.label + " 예시 쓰기");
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
    const hasToken = cfg.token_from_env || $("token").value;
    const free = cfg.engines.find((e) => e.kind === "space" && e.ready);
    selectEngine(free ? free.key : hasToken ? cfg.engines.find((e) => e.kind === "hosted").key : "sim");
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
      const g = e.kind === "space" ? "무료 · Hugging Face 공개 Space"
        : e.kind === "hosted" ? "유료 · Hugging Face 추론 API" : "이 컴퓨터에서";
      if (g !== group) { box.append(el("div", "group-label", g)); group = g; }
      const row = el("label", "engine");
      const radio = el("input");
      radio.type = "radio";
      radio.name = "engine";
      radio.value = e.key;
      radio.disabled = !e.ready;
      radio.addEventListener("change", () => selectEngine(e.key));
      const name = el("span", "name", e.name);
      if (e.license) name.append(el("span", "tag", e.license));
      if (e.kind === "hosted" && e.needs_token) {
        const t = el("span", "tag need", "토큰 필요");
        t.dataset.needToken = "1";
        name.append(t);
      }
      let blurb = e.ready ? e.blurb : e.why;
      if (e.kind === "local" && e.ready) blurb += ` (${e.model})`;
      row.append(radio, name, el("span", "blurb", blurb));
      box.append(row);
    }
    syncTokenTags();
  }

  function syncTokenTags() {
    const has = !!$("token").value.trim();
    document.querySelectorAll("[data-need-token]").forEach((t) => { t.hidden = has; });
  }

  function selectEngine(key) {
    state.engine = key;
    const e = state.config.engines.find((x) => x.key === key);
    const radio = document.querySelector(`input[name="engine"][value="${key}"]`);
    if (radio) radio.checked = true;
    const remote = e.kind === "hosted" || e.kind === "space";
    $("subToken").hidden = !(remote && !state.config.token_from_env);
    $("tokenLabel").textContent = e.kind === "space" ? "Hugging Face 토큰 (없어도 됩니다)" : "Hugging Face 토큰";
    $("tokenHint").textContent = e.kind === "space"
      ? "토큰 없이는 네트워크(IP)마다 하루 GPU 2분, 무료 계정 토큰을 넣으면 하루 5분까지 무료입니다."
      : "추론 API는 사용량만큼 과금됩니다. 무료 계정에는 포함된 크레딧이 없습니다.";
    $("subHosted").hidden = !remote;
    $("subGuard").hidden = !(remote || e.kind === "local");
    $("subDefect").hidden = e.kind !== "sim";
  }

  // ----------------------------------------------------------------- mode
  const goText = () => (state.mode === "score" ? "채점하기" : "장식 입히기");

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
      ? "원본 에셋과 이미 장식을 입힌 편집본을 올리고 채점하기를 누르면, 두 채점기의 판정이 여기에 나란히 놓입니다. 모델을 부르지 않으므로 횟수 제한이 없습니다."
      : "왼쪽에서 에셋과 테마를 정하고 장식 입히기를 누르면, 편집본과 두 채점기의 판정이 여기에 나란히 놓입니다.";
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
      $(c.meta).textContent = `${name} · ${img.naturalWidth}×${img.naturalHeight}px`;
    };
    img.onerror = () => {
      $(c.meta).textContent = "이 파일은 이미지로 읽을 수 없습니다. PNG, JPG, WebP를 올려 주세요.";
      state[c.blob] = null;
    };
    img.src = URL.createObjectURL(blob);
    img.hidden = false;
    $(c.drop).classList.add("has");
  }

  async function pickSample(kind, label) {
    const blob = await (await fetch(`/api/sample/${kind}`)).blob();
    setImage("original", blob, `${label} 예시`);
    document.querySelectorAll("#samples button").forEach((b) =>
      b.setAttribute("aria-pressed", String(b.dataset.kind === kind)));
  }

  function takeFile(slot, file) {
    if (!file) return;
    if (!file.type.startsWith("image/")) {
      setStatus("이미지 파일만 올릴 수 있습니다.", true);
      return;
    }
    setStatus("");
    setImage(slot, file, file.name);
    if (slot === "original") {
      document.querySelectorAll("#samples button").forEach((b) => b.setAttribute("aria-pressed", "false"));
    }
  }

  function swapImages() {
    if (!state.original || !state.edited) return setStatus("원본과 편집본을 모두 올린 뒤에 바꿀 수 있습니다.", true);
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
    if (!state.original) return setStatus("먼저 원본 에셋을 고르세요.", true);
    if (e.kind !== "upload" && !prompt) { $("prompt").focus(); return setStatus("어떤 장식을 입힐지 적어 주세요.", true); }
    if (e.kind === "hosted" && !token && !state.config.token_from_env) {
      $("token").focus();
      return setStatus("추론 API는 Hugging Face 토큰이 필요합니다. 토큰 없이 쓰려면 위의 무료 공개 Space를 고르세요.", true);
    }
    if (scoring && !state.edited) { $("editFile").focus(); return setStatus("채점할 편집본 이미지를 올리세요.", true); }
    const names = scoring ? { original: state.originalName, edited: state.editedName } : null;

    const fd = new FormData();
    fd.append("image", state.original, "original.png");
    fd.append("prompt", prompt);
    fd.append("engine", e.key);
    fd.append("guard", $("guard").checked ? "true" : "false");
    fd.append("defect", $("defect").value);
    fd.append("seed", String(Math.floor(Math.random() * 1e6)));
    if (scoring) fd.append("edited", state.edited, "edited.png");
    const headers = {};
    if (token && (e.kind === "hosted" || e.kind === "space")) headers["X-HF-Token"] = token;

    const verb = scoring ? "채점하는 중" : "장식 입히는 중";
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
    setStatus(e.kind === "space" ? "공개 Space의 대기열을 거칩니다. 10초에서 2분쯤 걸립니다."
      : e.kind === "hosted" ? "모델 서버가 그리는 동안 10~60초쯤 걸립니다."
      : e.kind === "local" ? "처음에는 모델을 내려받고 불러오느라 오래 걸립니다." : "");

    try {
      const res = await fetch("/api/edit", { method: "POST", body: fd, headers });
      const data = await res.json().catch(() => ({ detail: `서버가 알 수 없는 응답을 보냈습니다 (HTTP ${res.status}).` }));
      if (!res.ok) throw new Error(typeof data.detail === "string" ? data.detail : "요청을 처리하지 못했습니다.");
      render(data, names);
      setStatus("");
    } catch (err) {
      const msg = err instanceof TypeError ? "데모 서버에 연결하지 못했습니다. 서버가 실행 중인지 확인해 주세요." : err.message;
      $("errorTitle").textContent = scoring ? "채점하지 못했습니다" : "편집하지 못했습니다";
      $("errorText").textContent = msg;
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

    // how the two graders compare
    $("verdict").dataset.kind = d.compare.kind;
    $("verdictTitle").textContent = d.compare.title;
    $("verdictBody").textContent = d.compare.body;

    // the edit
    $("imgEdit").src = d.edited;
    $("imgOrig").src = d.original;
    $("engineTag").textContent = d.engine.kind === "upload" ? "직접 올린 편집본" : d.engine.name;
    facts($("editFacts"), [
      ["원본 파일", names && names.original],
      ["편집본 파일", names && names.edited],
      ["요청", d.prompt],
      ["모델", d.engine.model],
      ["실행한 곳", d.engine.space ? `Space ${d.engine.space}` : ""],
      ["보낸 지시문", d.engine.prompt_sent],
      ["읽어 낸 장식", d.engine.read_as],
      ["넣은 결함", d.engine.defect],
      ["모델 출력", d.engine.model_size],
      ["걸린 시간", d.engine.kind === "upload" ? `채점 ${d.engine.score_seconds}초`
        : `편집 ${d.engine.seconds}초, 채점 ${d.engine.score_seconds}초`],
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
      name: "전체 SSIM", value: s.value.toFixed(2), big: true,
      cls: s.passed ? "ok" : "bad", filled: Math.round(Math.max(0, s.value) * 20), tick: s.threshold,
      limit: `통과 기준 ${s.threshold.toFixed(2)} 이상`, stateText: s.passed ? "기준 통과" : "기준 미달",
      note: "합성 dev 세트에서 SSIM에 가장 유리하게 맞춘 기준입니다.",
    }));
    sr.append(row({
      name: "실루엣 안쪽만 잰 SSIM", value: s.masked.toFixed(2),
      cls: s.masked_passed ? "ok" : "bad", filled: Math.round(Math.max(0, s.masked) * 20), tick: s.masked_threshold,
      limit: `통과 기준 ${s.masked_threshold.toFixed(2)} 이상`, stateText: s.masked_passed ? "기준 통과" : "기준 미달",
      note: "원본 실루엣 안쪽의 SSIM만 평균한 더 강한 비교 기준입니다.",
    }));
    const why = el("div", "row na");
    const whyTop = el("div", "row-top");
    whyTop.append(el("span", "row-name", "깨진 원인"), el("span", "row-val", "알 수 없음"));
    const whySub = el("div", "row-sub");
    whySub.append(el("span", "", "SSIM은 숫자 하나만 냅니다. 다시 생성할지, 위치만 맞출지는 이 숫자로 정할 수 없습니다."));
    why.append(whyTop, whySub);
    sr.append(why);

    // gate
    const g = d.gate;
    stamp($("gateStamp"), g.passed);
    renderGateView(d);
    const gr = $("gateRows");
    gr.textContent = "";
    for (const c of g.causes) {
      const sev = c.severity;
      const cls = sev == null ? "na" : sev > 1 ? "bad" : sev > 0.7 ? "warn" : "ok";
      const filled = sev == null ? 0 : Math.min(20, Math.max(sev > 0.02 ? 1 : 0, Math.round(sev * 10)));
      const stateText = sev == null ? "잴 수 없음"
        : sev > 1 ? `허용치의 ${sev >= 10 ? Math.round(sev) : sev.toFixed(1)}배`
        : `허용치의 ${Math.round(sev * 100)}%`;
      gr.append(row({ name: c.label, value: c.measured, cls, filled, tick: 0.5,
        limit: `허용: ${c.limit}`, stateText, note: c.note }));
    }
    facts($("gateFacts"), [
      ["탈락 원인", g.passed ? "없음" : g.reasons.map((r) => r.label).join(", ")],
      ["다음 조치", g.passed ? "" : g.action],
      ["아트 픽셀", `화면 ${g.px}px = 아트 1px`],
      ["정렬 방법", METHOD[g.method] + (g.method === "orb_ransac" ? ` (일치점 ${g.orb_inliers}개)` : "")],
      ["장식 면적", g.deco_ratio == null ? "" : `본체의 ${Math.round(g.deco_ratio * 100)}%`],
    ]);
    if (window.matchMedia("(max-width: 980px)").matches) $("out").scrollIntoView({ behavior: "smooth", block: "start" });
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
      const slot = state.mode === "score" ? (state.pasteSlot || "edited") : "original";
      takeFile(slot, f);
    });
    document.querySelectorAll(".mode button").forEach((b) => b.addEventListener("click", () => setMode(b.dataset.mode)));
    $("swap").addEventListener("click", swapImages);
    $("errorScore").addEventListener("click", () => {
      setMode("score");
      $("error").hidden = true;
      $("empty").hidden = false;
      $("stepEdited").scrollIntoView({ behavior: "smooth", block: "center" });
      $("editFile").focus({ preventScroll: true });
    });
    $("token").addEventListener("input", () => {
      sessionStorage.setItem("hf_token", $("token").value.trim());
      syncTokenTags();
    });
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
