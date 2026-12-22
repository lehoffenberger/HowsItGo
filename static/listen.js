/* HowsItGo? Live: find the key and chords of what the microphone hears (or of a recording), on
 * this device, in real time. Nothing is uploaded.
 *
 * Signal path: 1/3-second FFT frames, 10 per second -> spectral peaks (tuning-corrected) folded into
 * a 12-tone chroma, plus a bass chroma from the lowest octaves.
 *   key   : Krumhansl-Schmuckler profiles against the chroma heard so far (slowly forgetting, so a
 *           key change is followed), plus the bass. Confidence = margin over the runner-up.
 *   chords: the recent chroma (~0.3 s) against chord templates (the same 7 qualities the
 *           transcriber uses), the bass note favouring the root, chords of the key slightly favoured;
 *           a new chord must win for 2 frames in a row (no flicker).
 */
(function () {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const { NOTE_NAMES_FLAT, NOTE_NAMES_SHARP } = window.TonalField;

  // ------------------------------------------------------------------ music data (as in harmony.py)
  const KS_MAJOR = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88];
  const KS_MINOR = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17];
  const QUALS = {
    maj: { iv: [0, 4, 7], w: [1, 0.9, 0.8], pen: 0, suf: "" },
    min: { iv: [0, 3, 7], w: [1, 0.9, 0.8], pen: 0, suf: "m" },
    "7": { iv: [0, 4, 7, 10], w: [1, 0.9, 0.7, 0.75], pen: 0.035, suf: "7" },
    maj7: { iv: [0, 4, 7, 11], w: [1, 0.9, 0.7, 0.75], pen: 0.06, suf: "maj7" },
    min7: { iv: [0, 3, 7, 10], w: [1, 0.9, 0.7, 0.75], pen: 0.035, suf: "m7" },
    dim: { iv: [0, 3, 6], w: [1, 0.9, 0.8], pen: 0.08, suf: "dim" },
    sus4: { iv: [0, 5, 7], w: [1, 0.9, 0.8], pen: 0.09, suf: "sus4" },
  };
  const LABELS = [];
  for (const q of Object.keys(QUALS)) for (let r = 0; r < 12; r++) {
    const t = new Float32Array(12);
    QUALS[q].iv.forEach((iv, i) => { t[(r + iv) % 12] = QUALS[q].w[i]; });
    const n = Math.hypot(...t);
    for (let i = 0; i < 12; i++) t[i] /= n;
    LABELS.push({ root: r, quality: q, tpl: t, pen: QUALS[q].pen });
  }
  const HARM = window.__harm !== undefined ? window.__harm : 0.4;    // weight left to an odd partial
  const MAJOR_STEPS = [0, 2, 4, 5, 7, 9, 11], MINOR_STEPS = [0, 2, 3, 5, 7, 8, 10, 11];

  const flatsFor = (key) => !key || TonalField.usesFlats(key);
  const chordName = (c, key) => (flatsFor(key) ? NOTE_NAMES_FLAT : NOTE_NAMES_SHARP)[c.root] + QUALS[c.quality].suf;
  const keyName = (k) => `${(flatsFor(k) ? NOTE_NAMES_FLAT : NOTE_NAMES_SHARP)[k.tonic]} ${k.mode}`;
  /** Roman numeral of chord c in key k (lower case for minor, ° diminished, ♭ for borrowed roots). */
  function roman(c, k) {
    if (!k) return "";
    const NUM = ["I", "♭II", "II", "♭III", "III", "IV", "♯IV", "V", "♭VI", "VI", "♭VII", "VII"];
    const NUM_MIN = ["I", "♭II", "II", "III", "♯III", "IV", "♯IV", "V", "VI", "♯VI", "VII", "♯VII"];
    const iv = (c.root - k.tonic + 12) % 12;
    let s = (k.mode === "major" ? NUM : NUM_MIN)[iv];
    const minor = c.quality === "min" || c.quality === "min7" || c.quality === "dim";
    if (minor) s = s.replace(/[IV]+/, (m) => m.toLowerCase());
    if (c.quality === "dim") s += "°";
    if (c.quality === "7" || c.quality === "min7") s += "7";
    if (c.quality === "maj7") s += "maj7";
    if (c.quality === "sus4") s += "sus4";
    return s;
  }
  function inKey(c, k) {
    const steps = k.mode === "major" ? MAJOR_STEPS : MINOR_STEPS;
    return steps.includes((c.root - k.tonic + 12) % 12);
  }

  // ------------------------------------------------------------------ FFT (radix 2, real input)
  function makeFFT(n) {
    const lev = Math.log2(n) | 0;
    const rev = new Uint32Array(n);
    for (let i = 0; i < n; i++) { let x = i, r = 0; for (let b = 0; b < lev; b++) { r = (r << 1) | (x & 1); x >>= 1; } rev[i] = r; }
    const cos = new Float64Array(n / 2), sin = new Float64Array(n / 2);
    for (let i = 0; i < n / 2; i++) { cos[i] = Math.cos(2 * Math.PI * i / n); sin[i] = -Math.sin(2 * Math.PI * i / n); }
    const re = new Float64Array(n), im = new Float64Array(n), mag = new Float32Array(n / 2);
    return function magnitudes(x) {          // x: windowed Float32Array(n)
      for (let i = 0; i < n; i++) { re[rev[i]] = x[i]; im[rev[i]] = 0; }
      for (let size = 2; size <= n; size <<= 1) {
        const half = size >> 1, step = n / size;
        for (let i = 0; i < n; i += size) {
          for (let j = 0, k = 0; j < half; j++, k += step) {
            const a = i + j, b = a + half;
            const tr = re[b] * cos[k] - im[b] * sin[k], ti = re[b] * sin[k] + im[b] * cos[k];
            re[b] = re[a] - tr; im[b] = im[a] - ti; re[a] += tr; im[a] += ti;
          }
        }
      }
      for (let i = 0; i < n / 2; i++) mag[i] = Math.hypot(re[i], im[i]);
      return mag;
    };
  }

  // ------------------------------------------------------------------ the engine
  class Engine {
    constructor(sr, opts = {}) {
      this.sr = sr;
      this.n = sr > 30000 ? 16384 : 8192;                // ~0.34 s window
      this.fft = makeFFT(this.n);
      this.win = new Float32Array(this.n);
      for (let i = 0; i < this.n; i++) this.win[i] = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / (this.n - 1));
      this.buf = new Float32Array(this.n);
      this.keyHalfLife = opts.keyHalfLife || 40;          // s: older harmony fades (key changes are followed)
      this.reset();
    }
    reset() {
      this.keyAcc = new Float64Array(12); this.bassAcc = new Float64Array(12);
      this.tuneRe = 0; this.tuneIm = 0; this.tuning = 0;  // semitones off A440
      this.smooth = new Float64Array(12); this.smoothBass = new Float64Array(12);
      this.score = new Float64Array(LABELS.length);
      this.cur = null; this.pending = null; this.pendingN = 0; this.quiet = 0;
      this.voiced = 0; this.noise = 1e-3; this.t = 0;
      this.segments = []; this.share = {};
      this.key = null;
    }
    /** One frame: the latest n samples (Float32Array), at time t (s); dt = time since the last frame. */
    process(samples, t, dt) {
      this.t = t;
      const n = this.n, sr = this.sr;
      let e = 0;
      for (let i = 0; i < n; i++) { const v = samples[i]; e += v * v; this.buf[i] = v * this.win[i]; }
      const rms = Math.sqrt(e / n);
      // noise floor: follow quiet passages quickly, loud ones slowly
      this.noise = rms < this.noise ? 0.9 * this.noise + 0.1 * rms : Math.min(this.noise * 1.002, rms);
      const voiced = rms > Math.max(0.0015, 2.5 * this.noise);
      const mag = this.fft(this.buf);
      const chroma = new Float64Array(12), bass = new Float64Array(12);
      if (voiced) {
        const binHz = sr / n;
        const k0 = Math.floor(38 / binHz), k1 = Math.min(mag.length - 2, Math.ceil(2100 / binHz));
        let max = 0;
        for (let k = k0; k <= k1; k++) if (mag[k] > max) max = mag[k];
        // local mean over +-24 bins (prefix sums), for peak picking
        const pre = new Float64Array(k1 - k0 + 50);
        for (let k = k0 - 24, j = 1; j < pre.length; k++, j++) pre[j] = pre[j - 1] + (k >= 0 && k < mag.length ? mag[k] : 0);
        const thrAbs = max * 0.004;
        let tr = 0, ti = 0;
        const peaks = [];
        for (let k = k0 + 1; k < k1; k++) {
          const m = mag[k];
          if (m < thrAbs || m <= mag[k - 1] || m < mag[k + 1]) continue;
          const j = k - k0;                                // pre index of bin k-24 is j, of k+24 is j+48
          const local = (pre[Math.min(pre.length - 1, j + 49)] - pre[j]) / 49;
          if (m < 2.2 * local) continue;
          const a = Math.log(mag[k - 1] + 1e-12), b = Math.log(m + 1e-12), c = Math.log(mag[k + 1] + 1e-12);
          const p = 0.5 * (a - c) / (a - 2 * b + c || 1e-12);
          const f = (k + p) * binHz;
          if (f < 40 || f > 2100) continue;
          peaks.push({ f, m });
        }
        for (const P of peaks) P.w = Math.pow(P.m / max, 0.6);
        const totalW = peaks.reduce((x, P) => x + P.w, 0);
        // One voice or instrument alone (a cappella, a melody line): one harmonic series explains nearly
        // all the peaks. Then only its fundamental counts: a sung C has a strong 3rd partial (a G), which
        // would otherwise pull the key towards the dominant.
        let mono = null, monoFrac = 0;
        for (const C of peaks.filter((P) => P.f >= 70 && P.f <= 1100 && P.w > 0.15).slice(0, 8)) {
          let ex = 0;
          for (const P of peaks) {
            const h = Math.round(P.f / C.f);
            if (h >= 1 && h <= 12 && Math.abs(P.f / C.f - h) < 0.02 * h) ex += P.w;
          }
          const frac = ex / totalW;
          if (frac > monoFrac * 1.05 || (frac >= 0.95 * monoFrac && mono && C.f > mono.f)) { mono = C; monoFrac = Math.max(frac, monoFrac); }
        }
        if (mono && monoFrac > 0.8 && peaks.length >= 2) {
          for (const P of peaks) P.w = P === mono ? totalW : 0;
          this.monoFrames = (this.monoFrames || 0) + 1;
        } else {
          // Several notes: partials on an odd multiple (3, 5, 6, 7) of a comparable lower peak count less.
          for (let i = 0; i < peaks.length; i++) {
            const P = peaks[i];
            for (let j = 0; j < i; j++) {
              const Q = peaks[j];
              if (Q.m < 0.25 * P.m) continue;
              const h = Math.round(P.f / Q.f);
              if (h >= 3 && h <= 7 && h !== 4 && Math.abs(P.f / Q.f - h) < 0.018 * h) { P.w *= HARM; break; }
            }
          }
        }
        for (const { f, w } of peaks) {
          const midi = 69 + 12 * Math.log2(f / 440) - this.tuning;
          const near = Math.round(midi), dev = midi - near;
          tr += w * Math.cos(2 * Math.PI * (dev + this.tuning)); ti += w * Math.sin(2 * Math.PI * (dev + this.tuning));
          if (Math.abs(dev) > 0.35) continue;
          const pc = ((near % 12) + 12) % 12;
          const fw = f <= 600 ? 1 : 600 / f;                // upper partials count less
          if (f >= 60) chroma[pc] += w * fw * (1 - Math.abs(dev) / 0.5);
          if (f < 260) bass[pc] += w * (f < 130 ? 1 : 0.6);
        }
        // slowly learn the tuning (sources are often a little off A440)
        this.tuneRe = 0.98 * this.tuneRe + tr; this.tuneIm = 0.98 * this.tuneIm + ti;
        if (Math.hypot(this.tuneRe, this.tuneIm) > 3) {
          const off = Math.atan2(this.tuneIm, this.tuneRe) / (2 * Math.PI);
          this.tuning = Math.max(-0.5, Math.min(0.5, off));
        }
      }
      const cs = chroma.reduce((x, y) => x + y, 0), bs = bass.reduce((x, y) => x + y, 0);
      // ---- key: forgetting sum of the harmony heard
      const decay = Math.pow(0.5, dt / this.keyHalfLife);
      for (let i = 0; i < 12; i++) { this.keyAcc[i] *= decay; this.bassAcc[i] *= decay; }
      if (voiced && cs > 0) {
        const w = Math.min(1, rms / 0.02) * dt;
        for (let i = 0; i < 12; i++) { this.keyAcc[i] += w * chroma[i] / cs; if (bs > 0) this.bassAcc[i] += 0.5 * w * bass[i] / bs; }
        this.voiced += dt;
      }
      this.key = this.voiced > 1.5 ? this.estimateKey() : null;
      // ---- chord
      const a = Math.min(1, dt / 0.25);
      for (let i = 0; i < 12; i++) {
        this.smooth[i] += a * ((cs > 0 ? chroma[i] / cs : 0) - this.smooth[i]);
        this.smoothBass[i] += a * ((bs > 0 ? bass[i] / bs : 0) - this.smoothBass[i]);
      }
      this.quiet = voiced ? 0 : this.quiet + dt;
      this.updateChord(t, dt);
      return { rms, voiced };
    }
    estimateKey() {
      const v = new Float64Array(12);
      for (let i = 0; i < 12; i++) v[i] = this.keyAcc[i] + this.bassAcc[i];
      const corr = (x, y) => {
        let mx = 0, my = 0; for (let i = 0; i < 12; i++) { mx += x[i]; my += y[i]; }
        mx /= 12; my /= 12;
        let sxy = 0, sx = 0, sy = 0;
        for (let i = 0; i < 12; i++) { const a = x[i] - mx, b = y[i] - my; sxy += a * b; sx += a * a; sy += b * b; }
        return sxy / Math.sqrt(sx * sy || 1e-12);
      };
      const res = [];
      for (let tonic = 0; tonic < 12; tonic++) {
        for (const [mode, prof] of [["major", KS_MAJOR], ["minor", KS_MINOR]]) {
          const rot = new Float64Array(12);
          for (let i = 0; i < 12; i++) rot[(i + tonic) % 12] = prof[i];
          res.push({ tonic, mode, r: corr(v, rot) });
        }
      }
      res.sort((p, q) => q.r - p.r);
      const best = res[0], second = res[1];
      const conf = Math.max(0, Math.min(1, (best.r - second.r) / 0.12)) * Math.min(1, this.voiced / 8) * Math.max(0, Math.min(1, (best.r - 0.3) / 0.4));
      return { tonic: best.tonic, mode: best.mode, r: best.r, conf, alt: { tonic: second.tonic, mode: second.mode, r: second.r } };
    }
    updateChord(t, dt) {
      const S = this.smooth, B = this.smoothBass;
      const norm = Math.hypot(...S);
      let best = -1, bestV = -9;
      if (norm > 0 && this.quiet < 0.4) {
        const bmax = Math.max(...B) || 1;
        const k = this.key && this.key.conf > 0.35 ? this.key : null;
        for (let l = 0; l < LABELS.length; l++) {
          const L = LABELS[l];
          let d = 0;
          for (let i = 0; i < 12; i++) d += S[i] * L.tpl[i];
          let e = d / norm - L.pen + 0.07 * (B[L.root] / bmax);
          if (k && inKey(L, k)) e += 0.03;
          const a = Math.min(1, dt / 0.3);
          this.score[l] += a * (e - this.score[l]);
          if (this.score[l] > bestV) { bestV = this.score[l]; best = l; }
        }
      }
      let next = this.cur;
      if (best < 0 || bestV < 0.55) {
        if (this.quiet > 0.6 || best < 0) next = null;
      } else if (!this.cur || LABELS[best] !== this.cur.label) {
        const curV = this.cur ? this.score[LABELS.indexOf(this.cur.label)] : -9;
        if (bestV > curV + 0.012) {
          if (this.pending === best) this.pendingN++; else { this.pending = best; this.pendingN = 1; }
          if (this.pendingN >= 2) next = { label: LABELS[best], root: LABELS[best].root, quality: LABELS[best].quality };
        } else { this.pending = null; this.pendingN = 0; }
      }
      if (next !== this.cur) {
        const last = this.segments[this.segments.length - 1];
        if (last && last.t1 === null) last.t1 = t;
        if (next) this.segments.push({ root: next.root, quality: next.quality, t0: t, t1: null });
        this.cur = next; this.pending = null; this.pendingN = 0;
      }
      if (this.cur) {
        const k = this.cur.root + ":" + this.cur.quality;
        this.share[k] = (this.share[k] || 0) + dt;
      }
    }
    /** Finished segments plus the running one, short flickers merged into their neighbours. */
    timeline(minDur = 0.35) {
      const out = [];
      for (const s of this.segments) {
        const t1 = s.t1 === null ? this.t : s.t1;
        if (t1 - s.t0 < minDur && out.length) { out[out.length - 1].t1 = t1; continue; }
        const prev = out[out.length - 1];
        if (prev && prev.root === s.root && prev.quality === s.quality) prev.t1 = t1;
        else out.push({ root: s.root, quality: s.quality, t0: s.t0, t1 });
      }
      return out;
    }
  }

  // ------------------------------------------------------------------ UI
  const UI = { engine: null, ctx: null, stream: null, analyser: null, timer: null, mode: null, field: null,
               fieldKey: "", fieldAt: 0, startT: 0 };

  function fmtTime(s) { return `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`; }
  function shownKey() { const k = UI.engine && UI.engine.key; return k && k.conf > 0.2 ? k : null; }

  function draw(level) {
    const E = UI.engine;
    if (!E) return;
    if (level !== undefined) $("lvl").style.setProperty("--lvl", Math.min(1, Math.sqrt(level / 0.1)).toFixed(3));
    const k = E.key, sk = shownKey();
    if (!k) {
      $("keyName").textContent = UI.mode ? "Listening…" : "Not listening yet";
      $("keyAlt").textContent = UI.mode ? "listening for harmony" : "";
      $("keyConf").style.setProperty("--conf", 0);
    } else {
      $("keyName").textContent = keyName(k);
      $("keyAlt").textContent = k.conf < 0.2 ? `not sure yet · or ${keyName(k.alt)}` : `or maybe ${keyName(k.alt)}`;
      $("keyConf").style.setProperty("--conf", k.conf.toFixed(3));
    }
    $("keyName").classList.toggle("waiting", !k);
    $("keyCard").classList.toggle("sure", !!sk && sk.conf > 0.6);
    const c = E.cur;
    $("chordNow").textContent = c ? chordName(c, sk) : "—";
    $("chordRoman").textContent = c && sk ? roman(c, sk) : "";
    // recent chords
    const tl = E.timeline();
    const recent = UI.mode === "file" ? tl : tl.slice(-14);
    $("chordTrail").innerHTML = recent.map((s, i) => {
      const now = UI.mode === "mic" && i === recent.length - 1 && E.cur;
      return `<span class="chip${now ? " now" : ""}" title="${fmtTime(s.t0)}–${fmtTime(s.t1)}"><b>${chordName(s, sk)}</b>${sk ? `<i>${roman(s, sk)}</i>` : ""}${UI.mode === "file" ? `<em>${fmtTime(s.t0)}</em>` : ""}</span>`;
    }).join("") || '<span class="hint">Chords appear here as they are heard.</span>';
    if (UI.mode !== "file") $("chordTrail").scrollLeft = $("chordTrail").scrollWidth;
    // chords heard, by time
    const tot = Object.values(E.share).reduce((a, b) => a + b, 0);
    const top = Object.entries(E.share).sort((a, b) => b[1] - a[1]).slice(0, 8);
    $("chordShare").innerHTML = top.map(([key, d]) => {
      const [r, q] = key.split(":"); const ch = { root: +r, quality: q };
      return `<li><b>${chordName(ch, sk)}</b><span>${sk ? roman(ch, sk) : ""}</span><i style="--w:${(d / tot).toFixed(3)}"></i><em>${Math.round(100 * d / tot)}%</em></li>`;
    }).join("");
    // tonal field: rebuild when the key settles/changes or every few seconds (brightness = time spent)
    const fk = sk ? `${sk.tonic}${sk.mode}` : "";
    const now = performance.now();
    if (fk !== UI.fieldKey || now - UI.fieldAt > 3000) {
      const share = {};
      for (const [key, d] of Object.entries(E.share)) {
        const [r, q] = key.split(":"); const node = TonalField.chordNode({ root: +r, quality: q });
        share[node] = (share[node] || 0) + d;
      }
      UI.field.build({ key: sk ? { tonic: sk.tonic, mode: sk.mode } : null, share });
      UI.fieldKey = fk; UI.fieldAt = now;
    }
    UI.field.now(c ? { root: c.root, quality: c.quality } : null, UI.mode === "mic");
  }

  function setStatus(s) { $("status").textContent = s; }

  async function startMic() {
    if (!window.isSecureContext || !navigator.mediaDevices) {
      setStatus("The microphone needs a secure (https) page. Open the Tailscale https address, or http://127.0.0.1:8000/listen on the Mac. You can still drop a recording here.");
      return;
    }
    stop();
    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false } });
    } catch (e) {
      setStatus("No microphone access: allow it in the browser's site settings and try again.");
      return;
    }
    const ctx = new (window.AudioContext || window.webkitAudioContext)();
    await ctx.resume();
    const src = ctx.createMediaStreamSource(stream);
    const E = new Engine(ctx.sampleRate);
    const an = ctx.createAnalyser();
    an.fftSize = E.n; an.smoothingTimeConstant = 0;
    src.connect(an);
    Object.assign(UI, { engine: E, ctx, stream, analyser: an, mode: "mic", startT: ctx.currentTime, fieldKey: "x" });
    const frame = new Float32Array(E.n);
    let lastT = ctx.currentTime;
    UI.timer = setInterval(() => {
      const t = ctx.currentTime - UI.startT;
      an.getFloatTimeDomainData(frame);
      const { rms } = E.process(frame, t, Math.max(0.02, t - lastT));
      lastT = t;
      draw(rms);
      setStatus(`Listening · ${fmtTime(t)} · ${E.voiced < 1.5 ? "play or sing something" : E.key && E.key.conf > 0.6 ? "key found" : "keep going"}`);
    }, 100);
    $("micBtn").classList.add("on"); $("micBtn").querySelector(".lbl").textContent = "Stop";
    document.body.classList.add("live");
  }

  function stop() {
    if (UI.timer) clearInterval(UI.timer);
    UI.timer = null;
    if (UI.stream) UI.stream.getTracks().forEach((tr) => tr.stop());
    if (UI.ctx) UI.ctx.close().catch(() => null);
    UI.stream = null; UI.ctx = null;
    $("micBtn").classList.remove("on"); $("micBtn").querySelector(".lbl").textContent = "Listen";
    document.body.classList.remove("live");
    if (UI.mode === "mic" && UI.engine) setStatus(`Stopped after ${fmtTime(UI.engine.t)}. Listen again to start fresh.`);
    $("lvl").style.setProperty("--lvl", 0);
  }

  async function analyzeFile(file) {
    stop();
    setStatus(`Reading ${file.name}…`);
    let audio;
    try {
      const ctx = new (window.OfflineAudioContext || window.webkitOfflineAudioContext)(1, 1, 44100);
      audio = await ctx.decodeAudioData(await file.arrayBuffer());
    } catch (e) {
      setStatus("Couldn't read that file. Try an mp3, m4a, wav or ogg recording.");
      return;
    }
    const sr = audio.sampleRate, len = audio.length;
    const mono = new Float32Array(len);
    for (let c = 0; c < audio.numberOfChannels; c++) {
      const d = audio.getChannelData(c);
      for (let i = 0; i < len; i++) mono[i] += d[i] / audio.numberOfChannels;
    }
    const E = new Engine(sr, { keyHalfLife: 1e9 });     // a recording: the whole of it counts for the key
    Object.assign(UI, { engine: E, mode: "file", fieldKey: "x" });
    const hop = 0.1, n = E.n, frame = new Float32Array(n);
    const total = len / sr;
    let t = 0;
    document.body.classList.add("busy");
    while (t < total) {
      const until = performance.now() + 40;
      while (t < total && performance.now() < until) {
        const end = Math.round(t * sr), start = end - n;
        frame.fill(0);
        frame.set(mono.subarray(Math.max(0, start), end), Math.max(0, -start));
        E.process(frame, t, hop);
        t += hop;
      }
      setStatus(`Analysing ${file.name} · ${Math.round(100 * Math.min(1, t / total))}%`);
      await new Promise((r) => setTimeout(r, 0));
    }
    E.process(new Float32Array(n), total + 0.7, 0.7);      // close the last chord
    document.body.classList.remove("busy");
    const k = E.key;
    setStatus(`${file.name} · ${fmtTime(total)}${k ? ` · key ${keyName(k)}${k.conf < 0.4 ? " (not certain)" : ""}` : ""}`);
    draw(0);
    window.__listenResult = { key: k && { tonic: k.tonic, mode: k.mode, conf: k.conf, alt: k.alt },
      profile: [...E.keyAcc].map((x, i) => x + E.bassAcc[i]), tuning: E.tuning, mono: E.monoFrames || 0, chords: E.timeline().map((s) => ({ name: chordName(s, shownKey()), t0: s.t0, t1: s.t1 })) };
  }

  function setupTheme() {
    const themeQ = matchMedia("(prefers-color-scheme: light)");
    const apply = (t) => {
      document.documentElement.dataset.theme = t;
      document.querySelector('meta[name="theme-color"]').setAttribute("content", t === "light" ? "#f3eee2" : "#070a12");
    };
    apply(localStorage.getItem("theme") || (themeQ.matches ? "light" : "dark"));
    $("themeBtn").onclick = () => {
      const t = document.documentElement.dataset.theme === "light" ? "dark" : "light";
      localStorage.setItem("theme", t); apply(t);
    };
  }

  function init() {
    setupTheme();
    UI.field = TonalField.create($("tonalField"));
    UI.field.build({});
    $("micBtn").onclick = () => (UI.timer ? stop() : startMic());
    $("fileIn").onchange = (e) => { const f = e.target.files[0]; if (f) analyzeFile(f); e.target.value = ""; };
    const drop = $("drop");
    ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
    ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
    drop.addEventListener("drop", (e) => { const f = e.dataTransfer.files[0]; if (f) analyzeFile(f); });
    if (!window.isSecureContext || !navigator.mediaDevices) {
      $("micBtn").disabled = true;
      setStatus("The live microphone needs a secure (https) page; open the Tailscale https address, or http://127.0.0.1:8000/listen on the Mac. Recordings work here too.");
    }
    document.addEventListener("keydown", (e) => { if (e.code === "Space" && e.target === document.body) { e.preventDefault(); $("micBtn").click(); } });
  }
  window.HowsItGoListen = { Engine, roman, chordName, keyName };
  document.addEventListener("DOMContentLoaded", init);
})();
