/* HowsItGo?: player.
 *   Verovio renders MusicXML -> SVG and gives a timemap (note ids with on/off in quarter notes).
 *   Tone.js plays every part from score.json on a transport measured in ticks, so changing the
 *   speed (transport bpm) keeps everything in sync, and loop points are just bar boundaries.
 */
(() => {
  "use strict";
  const LEVELS = ["beginner", "easy", "medium", "hard", "master"];
  const LEVEL_LABEL = { beginner: "Beginner", easy: "Easy", medium: "Medium", hard: "Hard", master: "Master" };
  const PART_COLORS = { melody: "#8fa8ff", chords: "#e9a6ff", bass: "#4fe3c1", drums: "#ff8a73" };
  const NOTE_NAMES_FLAT = ["C", "D♭", "D", "E♭", "E", "F", "G♭", "G", "A♭", "A", "B♭", "B"];
  const NOTE_NAMES_SHARP = ["C", "C♯", "D", "D♯", "E", "F", "F♯", "G", "G♯", "A", "A♯", "B"];
  const mobileQ = window.matchMedia("(max-width: 820px)");
  const PPQ = 960;
  const $ = (id) => document.getElementById(id);

  const S = {
    pieceId: null, score: null, level: localStorage.getItem("level") || "medium",
    xml: {}, parts: {}, speed: 1, loop: { on: false, from: 1, to: 4 },
    tk: null, spans: [], measures: [], active: new Set(), nowMeasure: -1, anchorBar: null,
    toneParts: [], synths: {}, channels: {}, metro: null, metroLoop: null, renderToken: 0,
    meters: {}, field: null, lastChordKey: null,
  };
  const transport = Tone.getTransport();
  transport.PPQ = PPQ;

  // ------------------------------------------------------------------ helpers
  const toast = (msg, ms = 2600) => {
    const t = $("toast"); t.textContent = msg; t.classList.add("show");
    clearTimeout(toast._h); toast._h = setTimeout(() => t.classList.remove("show"), ms);
  };
  const lv = () => S.score && S.score.levels[S.level];
  const bpb = () => (lv() ? lv().beats_per_bar : 4);
  const baseBpm = () => (S.score ? S.score.bpm : 120);
  const swingOn = () => !!(lv() && lv().swing);
  // notated straight 8ths <-> performed swing 8ths (2:1)
  const perform = (q) => { if (!swingOn()) return q; const b = Math.floor(q), f = q - b; return b + (f <= 0.5 ? f * 4 / 3 : 2 / 3 + (f - 0.5) * 2 / 3); };
  const notate = (q) => { if (!swingOn()) return q; const b = Math.floor(q), f = q - b; return b + (f <= 2 / 3 ? f * 0.75 : 0.5 + (f - 2 / 3) * 1.5); };
  const nowQ = () => notate(transport.getTicksAtTime(Tone.immediate()) / PPQ);
  const barStartTicks = (bar) => Math.round(perform((bar - 1) * bpb()) * PPQ);
  const midiHz = (m) => 440 * Math.pow(2, (m - 69) / 12);
  const api = async (path, opts) => {
    const r = await fetch(path, opts);
    if (r.status === 401) { toast("This receiver is locked: scan the QR code shown on your Mac.", 6000); throw new Error("locked"); }
    if (!r.ok) throw new Error((await r.text()) || r.statusText);
    return r;
  };

  // ------------------------------------------------------------------ audio graph
  function channel(id) {
    if (!S.channels[id]) S.channels[id] = new Tone.Channel({ volume: id === "drums" ? -4 : -6 }).toDestination();
    return S.channels[id];
  }
  function synthFor(id) {
    if (S.synths[id]) return S.synths[id];
    const ch = channel(id);
    let s;
    if (id === "melody") {
      s = new Tone.PolySynth(Tone.Synth, { oscillator: { type: "fattriangle", count: 2, spread: 14 },
        envelope: { attack: 0.012, decay: 0.25, sustain: 0.55, release: 0.25 }, volume: -4 }).connect(ch);
    } else if (id === "chords") {
      s = new Tone.PolySynth(Tone.Synth, { maxPolyphony: 48, oscillator: { type: "triangle" },
        envelope: { attack: 0.004, decay: 1.4, sustain: 0.2, release: 0.9 }, volume: -10 }).connect(ch);
    } else if (id === "bass") {
      s = new Tone.PolySynth(Tone.MonoSynth, { oscillator: { type: "sawtooth" },
        filter: { Q: 1.5, type: "lowpass", rolloff: -24 },
        filterEnvelope: { attack: 0.004, decay: 0.18, sustain: 0.35, baseFrequency: 110, octaves: 2.6 },
        envelope: { attack: 0.004, decay: 0.3, sustain: 0.65, release: 0.15 }, volume: -6 }).connect(ch);
    } else {
      const hpHat = new Tone.Filter(7500, "highpass").connect(ch);
      const hpCrash = new Tone.Filter(4500, "highpass").connect(ch);
      const bpSnare = new Tone.Filter(1800, "bandpass", -12).connect(ch);
      s = {
        kick: new Tone.MembraneSynth({ pitchDecay: 0.035, octaves: 6, envelope: { attack: 0.001, decay: 0.32, sustain: 0 }, volume: 2 }).connect(ch),
        snareBody: new Tone.MembraneSynth({ pitchDecay: 0.01, octaves: 2, envelope: { attack: 0.001, decay: 0.12, sustain: 0 }, volume: -10 }).connect(ch),
        snare: new Tone.NoiseSynth({ noise: { type: "white" }, envelope: { attack: 0.001, decay: 0.16, sustain: 0 }, volume: -2 }).connect(bpSnare),
        hat: new Tone.NoiseSynth({ noise: { type: "white" }, envelope: { attack: 0.001, decay: 0.045, sustain: 0 }, volume: -8 }).connect(hpHat),
        crash: new Tone.NoiseSynth({ noise: { type: "white" }, envelope: { attack: 0.001, decay: 1.3, sustain: 0 }, volume: -12 }).connect(hpCrash),
      };
    }
    S.synths[id] = s;
    return s;
  }
  function playEvent(id, time, ev) {
    const sec = (ev.d * 60) / (baseBpm() * S.speed);
    const vel = Math.max(0.15, Math.min(1, ev.v || 0.7));
    Tone.getDraw().schedule(() => bumpMeter(id, vel), time);
    const s = synthFor(id);
    if (id === "drums") {
      for (const k of ev.k) {
        if (k === "kick") s.kick.triggerAttackRelease(48, 0.2, time, vel);
        else if (k === "snare") { s.snare.triggerAttackRelease(0.12, time, vel); s.snareBody.triggerAttackRelease(190, 0.08, time, vel * 0.7); }
        else if (k === "hat") s.hat.triggerAttackRelease(0.04, time, vel);
        else if (k === "crash") s.crash.triggerAttackRelease(1.0, time, vel);
      }
    } else {
      s.triggerAttackRelease(ev.p.map(midiHz), Math.max(0.05, sec * 0.95), time, vel);
    }
  }
  function buildPlayback() {
    S.toneParts.forEach((p) => p.dispose());
    S.toneParts = [];
    const L = lv();
    if (!L) return;
    for (const part of L.parts) {
      const events = part.events.map((e) => ({ time: `${Math.round(perform(e.t) * PPQ)}i`, ev: e }));
      const tp = new Tone.Part((time, x) => playEvent(part.id, time, x.ev), events);
      tp.start(0);
      S.toneParts.push(tp);
      channel(part.id);
    }
    applyMix();
    applyLoop();
  }
  function applyMix() {
    const anySolo = Object.values(S.parts).some((p) => p.solo);
    for (const [id, st] of Object.entries(S.parts)) {
      const ch = channel(id);
      ch.mute = !st.play || (anySolo && !st.solo);
      ch.volume.value = st.vol;
    }
  }
  function setupMetronome() {
    if (!S.metro) {
      S.metro = new Tone.Synth({ oscillator: { type: "square" }, envelope: { attack: 0.001, decay: 0.04, sustain: 0, release: 0.01 }, volume: -14 }).toDestination();
      S.metroLoop = new Tone.Loop((time) => {
        const beat = Math.round(notate(transport.getTicksAtTime(time) / PPQ));
        const down = beat % bpb() === 0;
        Tone.getDraw().schedule(() => flashLed(down), time);
        if (!$("metro").checked) return;
        S.metro.triggerAttackRelease(down ? 1760 : 1175, 0.03, time);
      }, "4n").start(0);
    }
  }

  // ------------------------------------------------------------------ transport
  function endTicks() { return lv() ? Math.round(perform(lv().n_beats) * PPQ) : 0; }
  function applyLoop() {
    const L = lv();
    if (!L) return;
    const nb = L.n_bars;
    S.loop.from = Math.max(1, Math.min(nb, S.loop.from));
    S.loop.to = Math.max(S.loop.from, Math.min(nb, S.loop.to));
    $("loopFrom").value = S.loop.from; $("loopTo").value = S.loop.to;
    $("loopFrom").max = nb; $("loopTo").max = nb;
    transport.setLoopPoints(`${barStartTicks(S.loop.from)}i`, `${barStartTicks(S.loop.to + 1)}i`);
    transport.loop = S.loop.on;
    paintMeasures();
  }
  let unlockAudio = null;
  function iosAudioUnlock() {
    // iPhones mute Web Audio when the ring/silent switch is on, unless a media element is playing.
    if (navigator.audioSession) { try { navigator.audioSession.type = "playback"; } catch (_) { /* older Safari */ } }
    if (!unlockAudio) {
      const silent = encodeWav([new Float32Array(4410)], 44100);
      unlockAudio = new Audio(URL.createObjectURL(silent));
      unlockAudio.loop = true;
      unlockAudio.setAttribute("playsinline", "");
    }
    unlockAudio.play().catch(() => {});
  }
  async function play() {
    if (!lv()) return;
    iosAudioUnlock();
    await Tone.start();
    setupMetronome();
    if (transport.state === "started") { transport.pause(); setPlaying(false); return; }
    const t = transport.ticks;
    if (S.loop.on && (t < barStartTicks(S.loop.from) || t >= barStartTicks(S.loop.to + 1))) transport.ticks = barStartTicks(S.loop.from);
    if (t >= endTicks()) transport.ticks = 0;
    transport.start("+0.05");
    setPlaying(true);
  }
  function stop() {
    transport.stop();
    transport.ticks = S.loop.on ? barStartTicks(S.loop.from) : 0;
    setPlaying(false);
    tick(true);
  }
  function seekBar(bar) {
    const playing = transport.state === "started";
    if (playing) transport.pause();
    transport.ticks = barStartTicks(bar);
    if (playing) transport.start("+0.03");
    tick(true);
  }
  function setPlaying(on) { $("playBtn").classList.toggle("playing", on); }
  function setSpeed(pct) {
    S.speed = pct / 100;
    $("speed").value = pct;
    transport.bpm.value = baseBpm() * S.speed;
    $("speedLabel").textContent = `${pct}% · ${Math.round(baseBpm() * S.speed)} bpm`;
    $("dialNeedle").style.left = `calc(10px + (100% - 20px) * ${(pct - 25) / 125})`;
  }
  function buildDial() {
    const sc = $("dialScale");
    sc.innerHTML = "";
    for (let v = 25; v <= 150; v += 5) {
      const x = ((v - 25) / 125) * 100;
      const t = document.createElement("i");
      t.className = "tick" + (v % 25 === 0 ? " major" : "");
      t.style.left = `${x}%`;
      sc.appendChild(t);
      if (v % 25 === 0) {
        const n = document.createElement("span");
        n.className = "num"; n.style.left = `${x}%`; n.textContent = v;
        sc.appendChild(n);
      }
    }
  }
  const prettyChord = (n) => n.replace(/(^|\/)([A-G])b/g, "$1$2♭").replace(/(^|\/)([A-G])#/g, "$1$2♯");
  function flashLed(accent) {
    const led = $("metroLed");
    led.classList.toggle("accent", accent);
    led.classList.add("on");
    clearTimeout(flashLed._t);
    flashLed._t = setTimeout(() => led.classList.remove("on"), 90);
  }
  function bumpMeter(id, vel) {
    const m = S.meters[id];
    if (m) m.level = Math.max(m.level, 0.35 + 0.65 * vel);
  }
  function decayMeters() {
    for (const m of Object.values(S.meters)) {
      m.level *= 0.9;
      if (m.level < 0.01) m.level = 0;
      if (m.shown !== m.level) { m.el.style.setProperty("--lvl", m.level.toFixed(3)); m.shown = m.level; }
    }
  }
  transport.on("loop", () => {
    if (!$("rampOn").checked) return;
    const max = +$("rampMax").value || 100, step = +$("rampStep").value || 5;
    const cur = Math.round(S.speed * 100);
    if (cur < max) { setSpeed(Math.min(max, cur + step)); toast(`Speed ${Math.min(max, cur + step)}%`, 1200); }
  });

  // ------------------------------------------------------------------ highlight loop
  function tick(force) {
    if (!S.score) return;
    const q = nowQ();
    if (transport.state === "started" && !S.loop.on && transport.ticks >= endTicks()) stop();
    // notes
    const next = new Set();
    for (const s of S.spans) if (s.on <= q + 1e-3 && q < s.off - 1e-3) next.add(s.id);
    if (force || transport.state === "started" || next.size !== S.active.size) {
      for (const id of S.active) if (!next.has(id)) { const el = document.getElementById(id); el && el.classList.remove("playing"); }
      for (const id of next) if (!S.active.has(id)) { const el = document.getElementById(id); el && el.classList.add("playing"); }
      S.active = next;
    }
    // position
    const bar = Math.floor(q / bpb()) + 1, beat = Math.floor(q % bpb()) + 1;
    $("posBar").textContent = `BAR ${String(Math.max(1, bar)).padStart(3, "0")}`;
    $("posBeat").textContent = `beat ${beat} of ${bpb()}`;
    const c = lv() && lv().chords.find((c) => c.start <= q && q < c.end);
    $("chordNow").textContent = c ? prettyChord(c.name) : "—";
    fieldNow(c);
    const mi = bar - 1;
    if (mi !== S.nowMeasure) {
      S.nowMeasure = mi;
      paintMeasures();
      const m = S.measures[mi];
      if (m && transport.state === "started") {
        const el = document.getElementById(m.id);
        if (el) {
          const r = el.getBoundingClientRect(), w = $("scoreWrap").getBoundingClientRect();
          if (r.top < w.top + 20 || r.bottom > w.bottom - 20) {
            $("scoreWrap").scrollBy({ top: r.top - w.top - 90, behavior: "smooth" });
          }
        }
      }
    }
  }
  function loopFrame() { if (transport.state === "started") tick(false); decayMeters(); requestAnimationFrame(loopFrame); }
  requestAnimationFrame(loopFrame);

  // ------------------------------------------------------------------ score rendering (Verovio)
  function filteredXml(xmlText) {
    const L = lv();
    const doc = new DOMParser().parseFromString(xmlText, "application/xml");
    const scoreParts = [...doc.querySelectorAll("part-list > score-part")];
    const parts = [...doc.querySelectorAll("score-partwise > part")];
    let harmonyKept = false;
    let visible = 0;
    scoreParts.forEach((sp, i) => {
      const info = L.parts[i];
      const show = info && S.parts[info.id] ? S.parts[info.id].show : true;
      const partEl = parts.find((p) => p.getAttribute("id") === sp.getAttribute("id"));
      if (!show) { sp.remove(); partEl && partEl.remove(); return; }
      visible++;
      if (partEl && partEl.querySelector("harmony")) {
        if (harmonyKept) partEl.querySelectorAll("harmony").forEach((h) => h.remove());
        harmonyKept = true;
      }
    });
    if (visible < scoreParts.length) doc.querySelectorAll("part-list > part-group").forEach((g) => g.remove());
    return visible ? new XMLSerializer().serializeToString(doc) : null;
  }
  async function render() {
    const token = ++S.renderToken;
    const L = lv();
    if (!L || !S.tk) return;
    let xml = S.xml[S.level];
    if (!xml) {
      $("score").innerHTML = '<div class="loading">Engraving…</div>';
      xml = await (await api(`/api/pieces/${S.pieceId}/${S.level}.musicxml`)).text();
      S.xml[S.level] = xml;
      if (token !== S.renderToken) return;
    }
    const data = filteredXml(xml);
    if (!data) { $("score").innerHTML = '<div class="loading">All parts are hidden. Use the 👁 buttons to show some.</div>'; S.spans = []; S.measures = []; return; }
    const width = Math.max(300, $("scoreWrap").clientWidth - (mobileQ.matches ? 16 : 30));
    const scale = width < 500 ? 26 : width < 900 ? 33 : 40;
    S.tk.setOptions({
      pageWidth: Math.round((width * 100) / scale), pageHeight: 60000, adjustPageHeight: true, scale,
      breaks: "auto", footer: "none", header: "auto", pageMarginLeft: mobileQ.matches ? 20 : 60,
      pageMarginRight: mobileQ.matches ? 20 : 60, pageMarginTop: 40,
      spacingSystem: 14, justifyVertically: false, mnumInterval: 1,
    });
    S.tk.loadData(data);
    const n = S.tk.getPageCount();
    let html = "";
    for (let i = 1; i <= n; i++) html += S.tk.renderToSVG(i);
    $("score").innerHTML = html;
    const tm = S.tk.renderToTimemap({ includeMeasures: true });
    const open = new Map();
    S.spans = []; S.measures = [];
    for (const e of tm) {
      if (e.measureOn) S.measures.push({ id: e.measureOn, q: e.qstamp });
      for (const id of e.on || []) open.set(id, e.qstamp);
      for (const id of e.off || []) if (open.has(id)) { S.spans.push({ id, on: open.get(id), off: e.qstamp }); open.delete(id); }
    }
    S.active = new Set();
    // clickable bars + background rects for loop / current bar
    S.measures.forEach((m, i) => {
      const g = document.getElementById(m.id);
      if (!g) return;
      try {
        const bb = g.getBBox();
        const r = document.createElementNS("http://www.w3.org/2000/svg", "rect");
        r.setAttribute("x", bb.x); r.setAttribute("y", bb.y - 150);
        r.setAttribute("width", bb.width); r.setAttribute("height", bb.height + 300);
        r.setAttribute("class", "mrect");
        g.insertBefore(r, g.firstChild);
        m.rect = r;
      } catch (_) { /* not laid out */ }
      let pressT = null, longPressed = false;
      g.addEventListener("pointerdown", (ev) => {
        if (ev.pointerType === "mouse") return;
        longPressed = false;
        pressT = setTimeout(() => { longPressed = true; onBarClick(i + 1, { shiftKey: true }); if (navigator.vibrate) navigator.vibrate(15); }, 520);
      });
      ["pointerup", "pointercancel", "pointerleave"].forEach((e) => g.addEventListener(e, () => clearTimeout(pressT)));
      g.addEventListener("click", (ev) => { if (longPressed) { longPressed = false; return; } onBarClick(i + 1, ev); });
      g.addEventListener("contextmenu", (ev) => { if (ev.pointerType !== "mouse") ev.preventDefault(); });
    });
    S.nowMeasure = -1;
    tick(true);
  }
  function paintMeasures() {
    S.measures.forEach((m, i) => {
      if (!m.rect) return;
      const bar = i + 1;
      m.rect.classList.toggle("inloop", S.loop.on && bar >= S.loop.from && bar <= S.loop.to);
      m.rect.classList.toggle("now", i === S.nowMeasure && transport.state === "started");
    });
  }
  function onBarClick(bar, ev) {
    if (ev.shiftKey) {
      const a = S.anchorBar || bar;
      S.loop.from = Math.min(a, bar); S.loop.to = Math.max(a, bar); S.loop.on = true;
      $("loopOn").checked = true;
      applyLoop();
      toast(`Looping bars ${S.loop.from}–${S.loop.to}`);
    } else {
      S.anchorBar = bar;
      seekBar(bar);
    }
  }

  // ------------------------------------------------------------------ side panel
  function renderLevels() {
    $("levels").innerHTML = "";
    for (const l of LEVELS) {
      const b = document.createElement("button");
      b.textContent = LEVEL_LABEL[l];
      b.title = `${LEVEL_LABEL[l]} arrangement`;
      b.className = l === S.level ? "active" : "";
      b.setAttribute("role", "radio"); b.setAttribute("aria-checked", l === S.level);
      b.onclick = () => setLevel(l);
      $("levels").appendChild(b);
    }
  }
  async function setLevel(l) {
    if (!S.score) { S.level = l; renderLevels(); return; }
    const playing = transport.state === "started";
    const q = nowQ();
    if (playing) transport.pause();
    S.level = l; localStorage.setItem("level", l);
    renderLevels();
    buildPlayback();
    renderParts();
    renderPoly();
    buildField();
    $("downloadXml").href = `/api/pieces/${S.pieceId}/${l}.musicxml`;
    transport.ticks = Math.round(perform(q) * PPQ);
    await render();
    if (playing) { transport.start("+0.05"); }
  }
  const ICON = {
    eye: '<svg viewBox="0 0 24 24"><path d="M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7S2 12 2 12z"/><circle cx="12" cy="12" r="3"/></svg>',
    spk: '<svg viewBox="0 0 24 24"><path d="M4 9h4l5-4v14l-5-4H4z"/><path d="M16 9a4 4 0 0 1 0 6M18.5 6.5a8 8 0 0 1 0 11"/></svg>',
  };
  function renderParts() {
    const L = lv();
    const box = $("partsList");
    box.innerHTML = "";
    const ids = ["melody", "chords", "bass", "drums"].filter((id) => S.parts[id]);
    for (const id of ids) {
      const st = S.parts[id];
      const here = L && L.parts.find((p) => p.id === id);
      const div = document.createElement("div");
      div.className = "part" + (here ? "" : " absent");
      div.style.color = PART_COLORS[id];
      div.innerHTML = `<div class="part-top"><span class="swatch" style="background:${PART_COLORS[id]}"></span>
        <span class="part-name" style="color:var(--ink)">${here ? here.name : st.name}</span>
        <button class="ibtn ${st.show ? "" : "off"}" data-a="show" title="Show in score" aria-label="Show ${id} in score" aria-pressed="${st.show}">${ICON.eye}</button>
        <button class="ibtn ${st.play ? "" : "off"}" data-a="play" title="Play" aria-label="Play ${id}" aria-pressed="${st.play}">${ICON.spk}</button>
        <button class="ibtn solo ${st.solo ? "on" : ""}" data-a="solo" title="Solo" aria-label="Solo ${id}" aria-pressed="${st.solo}">S</button></div>
        <div class="meter"><i></i></div>
        <input class="vol" type="range" min="-30" max="6" step="1" value="${st.vol}" aria-label="${id} volume">`;
      S.meters[id] = { el: div.querySelector(".meter"), level: 0, shown: -1 };
      div.querySelector('[data-a="show"]').onclick = () => { st.show = !st.show; renderParts(); render(); };
      div.querySelector('[data-a="play"]').onclick = () => { st.play = !st.play; renderParts(); applyMix(); };
      div.querySelector('[data-a="solo"]').onclick = () => { st.solo = !st.solo; renderParts(); applyMix(); };
      div.querySelector("input").oninput = (e) => { st.vol = +e.target.value; applyMix(); };
      box.appendChild(div);
    }
  }
  function renderPoly() {
    const L = lv();
    const box = $("polyList");
    box.innerHTML = "";
    const items = L ? L.polyrhythms : [];
    if (!items.length) {
      const anyMaster = S.score && S.score.levels.master.polyrhythms.length;
      box.innerHTML = `<p class="hint">${anyMaster && S.level !== "master" && S.level !== "hard"
        ? "None at this level: tuplets are written as straight rhythms here. Switch to Hard or Master to see them."
        : "None detected."}</p>`;
      return;
    }
    for (const p of items) {
      const b = document.createElement("button");
      b.innerHTML = `<span class="ratio">${p.ratio}</span>${p.label.slice(p.ratio.length + 2)}<br><span class="bars">bars ${p.bar_start}${p.bar_end > p.bar_start ? "–" + p.bar_end : ""} · click to loop</span>`;
      b.onclick = () => {
        S.loop = { on: true, from: p.bar_start, to: p.bar_end };
        $("loopOn").checked = true; applyLoop(); seekBar(p.bar_start);
      };
      box.appendChild(b);
    }
  }
  function renderInfo() {
    const sc = S.score;
    const keyNames = NOTE_NAMES_FLAT;
    const rows = [
      ["Tempo", `${Math.round(sc.bpm)} bpm`], ["Meter", `${sc.beats_per_bar}/4`],
      ["Key", `${keyNames[sc.key.tonic]} ${sc.key.mode}`], ["Length", `${Math.floor(sc.duration / 60)}:${String(Math.round(sc.duration % 60)).padStart(2, "0")}`],
      ["Bars", lv() ? lv().n_bars : "–"], ["Swing", lv() && sc.levels.master && (sc.levels.hard.swing) ? "yes" : "no"],
    ];
    for (const [k, v] of Object.entries(sc.engines || {})) rows.push([k[0].toUpperCase() + k.slice(1), v]);
    $("info").innerHTML = rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("");
  }


  // ------------------------------------------------------------------ tonal field (circle of fifths)
  const SVGNS = "http://www.w3.org/2000/svg";
  const fifthIdx = (pc) => (pc * 7) % 12;              // C=0, G=1, D=2 ...
  const MAJ_R = 96, MIN_R = 62;
  const nodePos = (idx, r) => { const a = (-90 + idx * 30) * Math.PI / 180; return [r * Math.cos(a), r * Math.sin(a)]; };
  const hue = (idx) => `hsl(${(idx * 30 + 20) % 360} 80% 66%)`;
  function chordNode(c) {
    if (!c) return null;
    const minor = c.quality === "min" || c.quality === "min7" || c.quality === "dim";
    return minor ? `m${fifthIdx((c.root + 3) % 12)}` : `M${fifthIdx(c.root)}`;
  }
  function el(tag, attrs, parent) {
    const e = document.createElementNS(SVGNS, tag);
    for (const [k, v] of Object.entries(attrs || {})) e.setAttribute(k, v);
    if (parent) parent.appendChild(e);
    return e;
  }
  function buildField() {
    const svg = $("tonalField");
    svg.innerHTML = "";
    const defs = el("defs", {}, svg);
    const f = el("filter", { id: "glow", x: "-80%", y: "-80%", width: "260%", height: "260%" }, defs);
    el("feGaussianBlur", { stdDeviation: "3.2", result: "b" }, f);
    const m = el("feMerge", {}, f); el("feMergeNode", { in: "b" }, m); el("feMergeNode", { in: "SourceGraphic" }, m);
    // radio dial ring with ticks
    el("circle", { r: 120, class: "dial-ring" }, svg);
    for (let i = 0; i < 72; i++) {
      const a = i * 5 * Math.PI / 180, r1 = 120, r2 = i % 6 === 0 ? 113 : 117;
      el("line", { x1: r1 * Math.cos(a), y1: r1 * Math.sin(a), x2: r2 * Math.cos(a), y2: r2 * Math.sin(a), class: "dial-tick" }, svg);
    }
    el("circle", { r: MAJ_R, class: "orbit" }, svg);
    el("circle", { r: MIN_R, class: "orbit" }, svg);
    const sc = S.score;
    const L = lv();
    // time spent on each chord node -> brightness/size ("where this song lives")
    const share = {};
    let total = 0;
    if (L) for (const c of L.chords) { const k = chordNode(c), d = c.end - c.start; share[k] = (share[k] || 0) + d; total += d; }
    const flats = sc ? [5, 10, 3, 8, 1, 6].includes(sc.key.mode === "major" ? sc.key.tonic : (sc.key.tonic + 3) % 12) : true;
    const names = flats ? NOTE_NAMES_FLAT : NOTE_NAMES_SHARP;
    // key region: the tonic, its two fifth-neighbours, and their relative minors
    if (sc) {
      const kIdx = sc.key.mode === "major" ? fifthIdx(sc.key.tonic) : fifthIdx((sc.key.tonic + 3) % 12);
      const a0 = (-90 + (kIdx - 1.5) * 30) * Math.PI / 180, a1 = (-90 + (kIdx + 1.5) * 30) * Math.PI / 180;
      const R1 = MAJ_R + 16, R0 = MIN_R - 14;
      const p = (r, a) => `${(r * Math.cos(a)).toFixed(2)} ${(r * Math.sin(a)).toFixed(2)}`;
      el("path", { class: "key-region", d: `M ${p(R0, a0)} L ${p(R1, a0)} A ${R1} ${R1} 0 0 1 ${p(R1, a1)} L ${p(R0, a1)} A ${R0} ${R0} 0 0 0 ${p(R0, a0)} Z` }, svg);
    }
    el("g", { id: "trails" }, svg);
    const needle = el("line", { x1: 0, y1: 0, x2: 0, y2: -(MAJ_R - 14), class: "needle", id: "fieldNeedle", opacity: 0 }, svg);
    needle.style.transformOrigin = "0px 0px";
    S.field = { nodes: {}, angle: 0 };
    for (let i = 0; i < 12; i++) {
      for (const minor of [false, true]) {
        const key = (minor ? "m" : "M") + i;
        const pc = minor ? ((i * 7) % 12 + 9) % 12 : (i * 7) % 12;
        const [x, y] = nodePos(i, minor ? MIN_R : MAJ_R);
        const sh = total ? Math.sqrt((share[key] || 0) / total) : 0;
        const g = el("g", { class: "node" + (minor ? " minor" : ""), transform: `translate(${x.toFixed(2)} ${y.toFixed(2)})` }, svg);
        const base = minor ? 8 : 10;
        if (sc && ((sc.key.mode === "major" && !minor && pc === sc.key.tonic) || (sc.key.mode === "minor" && minor && pc === sc.key.tonic))) {
          g.classList.add("key");
          el("circle", { r: base + 6 + sh * 8, class: "halo" }, g);
        }
        el("circle", { r: base + sh * 8, class: "dot", fill: hue(i), "fill-opacity": (0.12 + 0.75 * sh).toFixed(3) }, g);
        el("text", {}, g).textContent = names[pc] + (minor ? "m" : "");
        S.field.nodes[key] = { g, x, y, i };
      }
    }
    el("circle", { r: 4, class: "hub" }, svg);
    if (sc) {
      const kt = el("text", { y: -2, class: "center-key" }, svg);
      kt.textContent = names[sc.key.tonic];
      el("text", { y: 11, class: "center-sub" }, svg).textContent = sc.key.mode.toUpperCase();
    }
    S.lastChordKey = null;
  }
  function fieldNow(c) {
    if (!S.field) return;
    const key = chordNode(c);
    if (key === S.lastChordKey) return;
    const prev = S.lastChordKey && S.field.nodes[S.lastChordKey];
    if (prev) prev.g.classList.remove("now");
    const node = key && S.field.nodes[key];
    const needle = document.getElementById("fieldNeedle");
    if (node) {
      node.g.classList.add("now");
      node.g.parentNode.appendChild(node.g);  // draw on top
      // radio needle: turn the short way round
      let target = node.i * 30;
      const cur = S.field.angle;
      while (target - cur > 180) target -= 360;
      while (target - cur < -180) target += 360;
      S.field.angle = target;
      const len = key[0] === "m" ? MIN_R - 12 : MAJ_R - 14;
      needle.setAttribute("y2", -len);
      needle.style.transform = `rotate(${target}deg)`;
      needle.setAttribute("opacity", 1);
      if (prev && transport.state === "started") {
        const t = el("path", { class: "trail", d: `M ${prev.x.toFixed(1)} ${prev.y.toFixed(1)} Q ${((prev.x + node.x) * 0.25).toFixed(1)} ${((prev.y + node.y) * 0.25).toFixed(1)} ${node.x.toFixed(1)} ${node.y.toFixed(1)}` }, document.getElementById("trails"));
        setTimeout(() => t.remove(), 3300);
      }
    } else if (needle) {
      needle.setAttribute("opacity", 0);
    }
    S.lastChordKey = key;
  }

  // ------------------------------------------------------------------ pieces
  async function refreshPieces(selectId) {
    const list = await (await api("/api/pieces")).json();
    const sel = $("pieceSelect");
    sel.innerHTML = list.length ? "" : "<option>No pieces yet</option>";
    for (const p of list) {
      const o = document.createElement("option");
      o.value = p.id;
      o.textContent = p.title + (p.state === "done" ? "" : p.state === "error" ? " (failed)" : " (working…)");
      o.disabled = p.state !== "done";
      sel.appendChild(o);
    }
    const target = selectId || S.pieceId || (list.find((p) => p.state === "done") || {}).id;
    if (target && list.some((p) => p.id === target && p.state === "done")) { sel.value = target; if (target !== S.pieceId) await loadPiece(target); }
    return list;
  }
  async function loadPiece(id) {
    transport.stop(); setPlaying(false); transport.ticks = 0;
    S.pieceId = id; S.xml = {};
    S.score = await (await api(`/api/pieces/${id}/score.json`)).json();
    history.replaceState(null, "", `#${id}`);
    $("empty").classList.add("hidden");
    const keep = S.parts;
    S.parts = {};
    for (const l of LEVELS) for (const p of S.score.levels[l].parts) {
      if (!S.parts[p.id]) S.parts[p.id] = keep[p.id] ? { ...keep[p.id], solo: false } : { name: p.name, show: true, play: true, solo: false, vol: 0 };
    }
    S.loop = { on: false, from: 1, to: Math.min(4, S.score.levels.master.n_bars) };
    $("loopOn").checked = false;
    setSpeed(Math.round(S.speed * 100));
    renderInfo();
    await setLevel(S.level);
  }

  // ------------------------------------------------------------------ new transcription dialog
  let recorded = null;
  function setupDialog() {
    const dlg = $("newDlg");
    $("newBtn").onclick = () => dlg.showModal();
    $("cancelNew").onclick = () => dlg.close();
    document.querySelectorAll(".tab").forEach((t) => t.onclick = () => {
      document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("active", x === t));
      document.querySelectorAll(".tabpane").forEach((p) => p.classList.toggle("hidden", p.dataset.pane !== t.dataset.tab));
    });
    const drop = $("drop");
    ["dragenter", "dragover"].forEach((e) => drop.addEventListener(e, (ev) => { ev.preventDefault(); drop.classList.add("over"); }));
    ["dragleave", "drop"].forEach((e) => drop.addEventListener(e, (ev) => { ev.preventDefault(); drop.classList.remove("over"); }));
    drop.addEventListener("drop", (ev) => { if (ev.dataTransfer.files[0]) { $("fileInput").files = ev.dataTransfer.files; showFile(); } });
    $("fileInput").onchange = showFile;
    function showFile() { const f = $("fileInput").files[0]; $("dropText").textContent = f ? `${f.name} (${(f.size / 1e6).toFixed(1)} MB)` : "Drop an audio file here, or click to choose"; }
    $("recBtn").onclick = toggleRecord;
    $("submitNew").onclick = submit;
  }
  async function submit() {
    const tab = document.querySelector(".tab.active").dataset.tab;
    const fd = new FormData();
    if (tab === "upload") { const f = $("fileInput").files[0]; if (!f) return toast("Choose a file first"); fd.append("file", f); }
    else if (tab === "link") { const u = $("urlInput").value.trim(); if (!u) return toast("Paste a link first"); fd.append("url", u); }
    else { if (!recorded) return toast("Record something first"); fd.append("file", recorded, "Recording.wav"); }
    fd.append("title", $("titleInput").value);
    fd.append("engine", $("engineInput").value);
    fd.append("meter", $("meterInput").value);
    try {
      const { id } = await (await api("/api/pieces", { method: "POST", body: fd })).json();
      $("titleInput").value = ""; $("urlInput").value = ""; $("fileInput").value = ""; recorded = null;
      $("dropText").textContent = "Drop an audio file here, or click to choose";
      watchJob(id);
    } catch (e) { toast("Upload failed: " + e.message, 5000); }
  }
  async function watchJob(id) {
    const row = document.createElement("div");
    row.className = "job";
    $("jobs").prepend(row);
    for (;;) {
      let st;
      try { st = await (await api(`/api/pieces/${id}`)).json(); } catch (e) { row.textContent = "Lost track of job"; return; }
      row.innerHTML = `<b></b><div class="msg"></div><div class="bar"><i style="width:${Math.round((st.progress || 0) * 100)}%"></i></div>`;
      row.querySelector("b").textContent = st.title || "Untitled";
      row.querySelector(".msg").textContent = st.state === "error" ? `couldn't transcribe: ${st.message}` : (st.message || st.state);
      if (st.state === "error") { row.classList.add("error"); await refreshPieces(); return; }
      if (st.state === "done") {
        row.remove();
        $("newDlg").close();
        toast(`“${st.title}” is ready`);
        await refreshPieces(id);
        return;
      }
      await new Promise((r) => setTimeout(r, 1000));
    }
  }
  // microphone -> WAV (no external encoder needed)
  let rec = null;
  async function toggleRecord() {
    if (rec) {
      rec.stop();
      return;
    }
    let stream;
    try { stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false } }); }
    catch (e) { return toast("Microphone not available: " + e.message, 4000); }
    const ctx = new AudioContext();
    const src = ctx.createMediaStreamSource(stream);
    const proc = ctx.createScriptProcessor(4096, 1, 1);
    const chunks = [];
    proc.onaudioprocess = (e) => chunks.push(new Float32Array(e.inputBuffer.getChannelData(0)));
    src.connect(proc); proc.connect(ctx.destination);
    const t0 = Date.now();
    const timer = setInterval(() => { const s = Math.floor((Date.now() - t0) / 1000); $("recTime").textContent = `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`; }, 250);
    $("recBtn").classList.add("on"); $("recBtn").textContent = "■ Stop";
    rec = {
      stop: () => {
        clearInterval(timer); proc.disconnect(); src.disconnect(); stream.getTracks().forEach((t) => t.stop());
        recorded = encodeWav(chunks, ctx.sampleRate); ctx.close(); rec = null;
        $("recBtn").classList.remove("on"); $("recBtn").textContent = "● Record again";
        toast(`Recorded ${$("recTime").textContent}. Press Transcribe.`);
      },
    };
  }
  function encodeWav(chunks, sr) {
    const n = chunks.reduce((a, c) => a + c.length, 0);
    const buf = new ArrayBuffer(44 + n * 2), v = new DataView(buf);
    const w = (o, s) => [...s].forEach((c, i) => v.setUint8(o + i, c.charCodeAt(0)));
    w(0, "RIFF"); v.setUint32(4, 36 + n * 2, true); w(8, "WAVE"); w(12, "fmt ");
    v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
    v.setUint32(24, sr, true); v.setUint32(28, sr * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
    w(36, "data"); v.setUint32(40, n * 2, true);
    let o = 44;
    for (const c of chunks) for (let i = 0; i < c.length; i++, o += 2) v.setInt16(o, Math.max(-1, Math.min(1, c[i])) * 0x7fff, true);
    return new Blob([buf], { type: "audio/wav" });
  }

  // ------------------------------------------------------------------ wiring
  function placeConsoleExtra() {
    const extra = $("consoleExtra");
    if (mobileQ.matches) $("drawerSlot").appendChild(extra);
    else $("console").insertBefore(extra, $("ctlBtn"));
  }
  function setDrawer(open) {
    $("side").classList.toggle("open", open);
    $("scrim").classList.toggle("show", open);
    $("ctlBtn").setAttribute("aria-expanded", open);
  }
  function wire() {
    buildDial();
    placeConsoleExtra();
    mobileQ.addEventListener("change", () => { placeConsoleExtra(); setDrawer(false); render(); });
    $("ctlBtn").onclick = () => setDrawer(!$("side").classList.contains("open"));
    $("scrim").onclick = () => setDrawer(false);
    let y0 = null;
    $("drawerGrip").parentElement.addEventListener("touchstart", (e) => { if ($("side").scrollTop <= 0) y0 = e.touches[0].clientY; }, { passive: true });
    $("drawerGrip").parentElement.addEventListener("touchmove", (e) => { if (y0 !== null && e.touches[0].clientY - y0 > 70) { setDrawer(false); y0 = null; } }, { passive: true });
    if (!window.isSecureContext || !navigator.mediaDevices) {
      $("recBtn").disabled = true;
      $("recHint").textContent = "Recording in the browser needs a secure (https) connection, which phone mode on Wi-Fi doesn't have. Record with Voice Memos instead and upload the file.";
    }
    $("playBtn").onclick = play;
    $("stopBtn").onclick = stop;
    $("speed").oninput = (e) => setSpeed(+e.target.value);
    $("pieceSelect").onchange = (e) => loadPiece(e.target.value);
    $("loopOn").onchange = (e) => { S.loop.on = e.target.checked; applyLoop(); };
    $("loopFrom").onchange = (e) => { S.loop.from = +e.target.value; if (S.loop.to < S.loop.from) S.loop.to = S.loop.from; applyLoop(); };
    $("loopTo").onchange = (e) => { S.loop.to = +e.target.value; if (S.loop.from > S.loop.to) S.loop.from = S.loop.to; applyLoop(); };
    document.addEventListener("keydown", (e) => {
      if (e.target.closest("input, select, textarea, dialog")) return;
      if (e.code === "Space") { e.preventDefault(); play(); }
      else if (e.key === "l" || e.key === "L") { S.loop.on = !S.loop.on; $("loopOn").checked = S.loop.on; applyLoop(); }
      else if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
        const bar = Math.floor(nowQ() / bpb()) + 1 + (e.key === "ArrowRight" ? 1 : -1);
        if (lv()) seekBar(Math.max(1, Math.min(lv().n_bars, bar)));
      } else if (e.key === "+" || e.key === "=") setSpeed(Math.min(150, Math.round(S.speed * 100) + 5));
      else if (e.key === "-") setSpeed(Math.max(25, Math.round(S.speed * 100) - 5));
    });
    let rt;
    window.addEventListener("resize", () => { clearTimeout(rt); rt = setTimeout(render, 250); });
    setupDialog();
    renderLevels();
  }

  wire();
  buildField();
  const start = async () => {
    S.tk = new verovio.toolkit();
    try {
      const list = await refreshPieces(location.hash.slice(1) || null);
      // resume watching unfinished jobs
      list.filter((p) => p.state === "queued" || p.state === "running").forEach((p) => watchJob(p.id));
      if (!list.some((p) => p.state === "done")) $("empty").classList.remove("hidden");
    } catch (e) { toast("Server not reachable: " + e.message, 5000); }
  };
  if (verovio.module.calledRun) start(); else verovio.module.onRuntimeInitialized = start;
  window.__app = S; // for debugging in the console
})();
