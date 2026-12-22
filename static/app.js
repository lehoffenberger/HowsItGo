/* HowsItGo?: player.
 *   Verovio renders MusicXML -> SVG and gives a timemap (note ids with on/off in quarter notes).
 *   Tone.js plays every part from score.json on a transport measured in ticks, so changing the
 *   speed (transport bpm) keeps everything in sync, and loop points are just bar boundaries.
 */
(() => {
  "use strict";
  const LEVELS = ["easy", "medium", "hard", "master"];
  const LEVEL_LABEL = { easy: "Easy", medium: "Medium", hard: "Hard", master: "Master" };
  // Levels from earlier versions: beginner became Easy; when Master was added, the old Hard became Master.
  if (!localStorage.getItem("levels4")) {
    const old = localStorage.getItem("level");
    if (old === "hard") localStorage.setItem("level", "master");
    else if (old === "beginner") localStorage.setItem("level", "easy");
    localStorage.setItem("levels4", "1");
  }
  const PART_COLORS = { melody: "var(--c-melody)", chords: "var(--c-chords)", bass: "var(--c-bass)", drums: "var(--c-drums)" };
  const NOTE_NAMES_FLAT = ["C", "D♭", "D", "E♭", "E", "F", "G♭", "G", "A♭", "A", "B♭", "B"];
  const NOTE_NAMES_SHARP = ["C", "C♯", "D", "D♯", "E", "F", "F♯", "G", "G♯", "A", "A♯", "B"];
  const mobileQ = window.matchMedia("(max-width: 820px)");
  const PPQ = 960;
  const $ = (id) => document.getElementById(id);

  const S = {
    pieceId: null, score: null, level: localStorage.getItem("level") || "medium", lyricsOn: localStorage.getItem("lyrics") !== "0",
    xml: {}, parts: {}, speed: 1, loop: { on: false, from: 1, to: 4 },
    tk: null, spans: [], measures: [], active: new Set(), nowMeasure: -1, anchorBar: null,
    toneParts: [], synths: {}, channels: {}, metro: null, metroLoop: null, renderToken: 0,
    meters: {}, field: null, lastChordKey: null, bus: null, reverb: null, room: "studio", pdfTk: null,
    view: localStorage.getItem("view") === "lead" ? "lead" : "score", partsKept: {},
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
  const beatUnit = () => (S.score && S.score.beat_unit) || 1;
  const timeSig = () => (S.score && S.score.time_sig) || `${bpb()}/4`;
  const tempoText = (bpm) => (beatUnit() === 1.5 ? `♩. = ${Math.round(bpm)}` : `${Math.round(bpm)} bpm`);
  const baseBpm = () => (S.score ? S.score.bpm : 120);
  const swingOn = () => !!(lv() && lv().swing);
  // notated straight 8ths <-> performed swing 8ths (2:1)
  const perform = (q) => { if (!swingOn()) return q; const b = Math.floor(q), f = q - b; return b + (f <= 0.5 ? f * 4 / 3 : 2 / 3 + (f - 0.5) * 2 / 3); };
  const notate = (q) => { if (!swingOn()) return q; const b = Math.floor(q), f = q - b; return b + (f <= 2 / 3 ? f * 0.75 : 0.5 + (f - 2 / 3) * 1.5); };
  const nowQ = () => notate(transport.getTicksAtTime(Tone.immediate()) / PPQ);
  const barStartTicks = (bar) => Math.round(perform((bar - 1) * bpb()) * PPQ);
  const midiHz = (m) => 440 * Math.pow(2, (m - 69) / 12);
  const ON_MAC = ["127.0.0.1", "localhost", "[::1]"].includes(location.hostname);   // the page is open on the server's Mac
  const api = async (path, opts) => {
    const r = await fetch(path, opts);
    if (r.status === 401) { toast("This receiver is locked: scan the QR code shown on your Mac.", 6000); throw new Error("locked"); }
    if (!r.ok) throw new Error((await r.text()) || r.statusText);
    return r;
  };

  // ------------------------------------------------------------------ sounds
  // Every part can be voiced by several instruments. A voice is { play(time, ev, sec, vel), dispose(), ready }.
  const VOICES = {
    melody: [["lead", "Synth lead"], ["piano", "Grand piano"], ["epiano", "Electric piano"], ["flute", "Flute"], ["strings", "Strings"], ["vibes", "Vibraphone"]],
    chords: [["keys", "Soft keys"], ["piano", "Grand piano"], ["epiano", "Electric piano"], ["organ", "Organ"], ["pad", "Warm pad"], ["guitar", "Strummed guitar"]],
    bass: [["synth", "Synth bass"], ["electric", "Electric bass"], ["upright", "Upright bass"], ["piano", "Grand piano"]],
    drums: [["studio", "Studio kit"], ["e808", "808 machine"], ["brushes", "Brushes"]],
  };
  // level trims (dB) so every sound sits at about the same loudness as the part's default
  // (measured as RMS over the test song's Hard arrangement; plucked/struck sounds sit ~1 dB lower)
  const TRIM = {
    "melody/piano": 8, "melody/epiano": 10, "melody/flute": -6, "melody/strings": 9, "melody/vibes": 9,
    "chords/epiano": 8, "chords/organ": 8, "chords/pad": 1,
    "bass/electric": -3, "bass/piano": 8,
    "drums/e808": -2, "drums/brushes": 5,
  };
  const ROOMS = { dry: { wet: 0, decay: 1 }, studio: { wet: 0.16, decay: 1.3 }, hall: { wet: 0.3, decay: 3.4 } };
  const voiceOf = (id) => (S.parts[id] && S.parts[id].voice) || localStorage.getItem(`voice.${id}`) || (VOICES[id] || VOICES.melody)[0][0];

  // Salamander Grand Piano (Alexander Holm, CC-BY 3.0): one sample every minor third, shared by all parts.
  const PIANO_NOTES = ["C1", "Ds1", "Fs1", "A1", "C2", "Ds2", "Fs2", "A2", "C3", "Ds3", "Fs3", "A3", "C4", "Ds4", "Fs4", "A4", "C5", "Ds5", "Fs5", "A5", "C6", "Ds6", "Fs6", "A6", "C7"];
  let pianoBuffers = null;
  function loadPiano() {
    if (!pianoBuffers) {
      pianoBuffers = Promise.all(PIANO_NOTES.map(async (n) => {
        const data = await (await api(`/static/vendor/piano/${n}.mp3`)).arrayBuffer();
        return [n.replace("s", "#"), await Tone.getContext().decodeAudioData(data)];
      })).then(Object.fromEntries).catch((e) => { pianoBuffers = null; toast("Couldn't load the piano: " + e.message, 5000); throw e; });
    }
    return pianoBuffers;
  }

  function bus() {
    if (!S.bus) {
      S.reverb = new Tone.Reverb({ decay: 1.3, preDelay: 0.012, wet: 0 }).toDestination();
      S.bus = new Tone.Gain(1).connect(S.reverb);
      setRoom(localStorage.getItem("room") || "studio", false);
    }
    return S.bus;
  }
  function setRoom(name, save = true) {
    const r = ROOMS[name] || ROOMS.studio;
    S.room = name in ROOMS ? name : "studio";
    if (save) localStorage.setItem("room", S.room);
    if (S.reverb) {
      if (S.reverb.decay !== r.decay) S.reverb.decay = r.decay;
      S.reverb.wet.rampTo(r.wet, 0.15);
    }
    document.querySelectorAll("#roomSel button").forEach((b) => b.setAttribute("aria-checked", b.dataset.room === S.room));
  }
  function channel(id) {
    if (!S.channels[id]) S.channels[id] = new Tone.Channel({ volume: id === "drums" ? -4 : -6 }).connect(bus());
    return S.channels[id];
  }

  function makeVoice(name, channelNode, part) {
    const nodes = [];
    const keep = (n) => (nodes.push(n), n);
    const ch = keep(new Tone.Volume(TRIM[`${part}/${name}`] || 0).connect(channelNode));
    const voice = { ready: true, dead: false, dispose() { this.dead = true; nodes.forEach((n) => n.dispose()); } };
    const poly = (Voice, options, volume, dest = ch) => {
      const s = keep(new Tone.PolySynth({ voice: Voice, maxPolyphony: 48, options }).connect(dest));
      s.volume.value = volume;
      return s;
    };
    const tonal = (s) => (t, ev, sec, vel) => s.triggerAttackRelease(ev.p.map(midiHz), sec, t, vel);
    const fx = (node) => keep(node).connect(ch);
    switch (name) {
      // ---- melodic
      case "lead":
        voice.play = tonal(poly(Tone.Synth, { oscillator: { type: "fattriangle", count: 2, spread: 14 },
          envelope: { attack: 0.012, decay: 0.25, sustain: 0.55, release: 0.25 } }, -4));
        break;
      case "keys":
        voice.play = tonal(poly(Tone.Synth, { oscillator: { type: "triangle" },
          envelope: { attack: 0.004, decay: 1.4, sustain: 0.2, release: 0.9 } }, -10));
        break;
      case "piano": {
        const s = keep(new Tone.Sampler({ release: 1.1, volume: -2 }).connect(ch));
        voice.ready = false;
        voice.loading = loadPiano().then((bufs) => {
          if (voice.dead) return;
          for (const [n, b] of Object.entries(bufs)) s.add(n, b);
          voice.ready = true;
        });
        voice.play = (t, ev, sec, vel) => { if (voice.ready) s.triggerAttackRelease(ev.p.map(midiHz), sec, t, vel); };
        break;
      }
      case "epiano": {
        const trem = fx(new Tone.Tremolo({ frequency: 4.2, depth: 0.22, spread: 120 }).start());
        voice.play = tonal(poly(Tone.FMSynth, { harmonicity: 1, modulationIndex: 3.4,
          oscillator: { type: "sine" }, modulation: { type: "sine" },
          envelope: { attack: 0.002, decay: 1.8, sustain: 0.22, release: 0.9 },
          modulationEnvelope: { attack: 0.002, decay: 0.45, sustain: 0.12, release: 0.6 } }, -6, trem));
        break;
      }
      case "flute": {
        const vib = fx(new Tone.Vibrato({ frequency: 5.2, depth: 0.05 }));
        voice.play = tonal(poly(Tone.Synth, { oscillator: { type: "custom", partials: [1, 0.3, 0.1, 0.04] },
          envelope: { attack: 0.07, decay: 0.1, sustain: 0.85, release: 0.18 } }, -7, vib));
        break;
      }
      case "strings": {
        const lp = fx(new Tone.Filter(2600, "lowpass", -12));
        voice.play = tonal(poly(Tone.Synth, { oscillator: { type: "fatsawtooth", count: 3, spread: 18 },
          envelope: { attack: 0.16, decay: 0.2, sustain: 0.9, release: 0.5 } }, -17, lp));
        break;
      }
      case "vibes": {
        const trem = fx(new Tone.Tremolo({ frequency: 5.5, depth: 0.35, spread: 0 }).start());
        voice.play = tonal(poly(Tone.FMSynth, { harmonicity: 4, modulationIndex: 1.6,
          oscillator: { type: "sine" }, modulation: { type: "sine" },
          envelope: { attack: 0.001, decay: 2.2, sustain: 0, release: 1.2 },
          modulationEnvelope: { attack: 0.001, decay: 0.12, sustain: 0, release: 0.2 } }, -4, trem));
        break;
      }
      case "organ": {
        const trem = fx(new Tone.Tremolo({ frequency: 6.4, depth: 0.16, spread: 90 }).start());
        voice.play = tonal(poly(Tone.Synth, { oscillator: { type: "custom", partials: [1, 0.7, 0.45, 0.2, 0.25, 0, 0.12, 0.1] },
          envelope: { attack: 0.006, decay: 0.05, sustain: 0.9, release: 0.06 } }, -19, trem));
        break;
      }
      case "pad": {
        const lp = fx(new Tone.Filter(1600, "lowpass", -12));
        voice.play = tonal(poly(Tone.Synth, { oscillator: { type: "fattriangle", count: 3, spread: 30 },
          envelope: { attack: 0.35, decay: 0.4, sustain: 0.85, release: 1.4 } }, -12, lp));
        break;
      }
      case "guitar": {
        // plucked strings can't be pooled by PolySynth: round-robin over a few, strummed low to high
        const hp = fx(new Tone.Filter(90, "highpass"));
        const strings = Array.from({ length: 8 }, () => keep(new Tone.PluckSynth({ attackNoise: 1.1, dampening: 3600, resonance: 0.965, volume: 4 }).connect(hp)));
        let next = 0;
        voice.play = (t, ev, sec, vel) => {
          const notes = [...ev.p].sort((a, b) => a - b).slice(-6);
          notes.forEach((m, i) => { strings[next].triggerAttack(midiHz(m), t + i * 0.014); next = (next + 1) % strings.length; });
        };
        break;
      }
      // ---- bass
      case "synth":
        voice.play = tonal(poly(Tone.MonoSynth, { oscillator: { type: "sawtooth" },
          filter: { Q: 1.5, type: "lowpass", rolloff: -24 },
          filterEnvelope: { attack: 0.004, decay: 0.18, sustain: 0.35, baseFrequency: 110, octaves: 2.6 },
          envelope: { attack: 0.004, decay: 0.3, sustain: 0.65, release: 0.15 } }, -6));
        break;
      case "electric":
        voice.play = tonal(poly(Tone.MonoSynth, { oscillator: { type: "square" },
          filter: { Q: 0.7, type: "lowpass", rolloff: -24 },
          filterEnvelope: { attack: 0.002, decay: 0.12, sustain: 0.3, release: 0.2, baseFrequency: 70, octaves: 2.4 },
          envelope: { attack: 0.003, decay: 0.6, sustain: 0.5, release: 0.08 } }, -5));
        break;
      case "upright": {
        const lp = fx(new Tone.Filter(1100, "lowpass", -12));
        voice.play = tonal(poly(Tone.Synth, { oscillator: { type: "custom", partials: [1, 0.5, 0.14, 0.06] },
          envelope: { attack: 0.008, decay: 0.9, sustain: 0.06, release: 0.25 } }, 0, lp));
        break;
      }
      // ---- drum kits
      case "e808": {
        const bp = fx(new Tone.Filter(1700, "bandpass", -12));
        const kit = {
          kick: keep(new Tone.MembraneSynth({ pitchDecay: 0.08, octaves: 7, envelope: { attack: 0.001, decay: 0.85, sustain: 0, release: 0.2 }, volume: 1 }).connect(ch)),
          clap: keep(new Tone.NoiseSynth({ noise: { type: "white" }, envelope: { attack: 0.001, decay: 0.14, sustain: 0 }, volume: 0 }).connect(bp)),
          hat: keep(new Tone.MetalSynth({ envelope: { attack: 0.001, decay: 0.05, release: 0.01 }, harmonicity: 5.1, modulationIndex: 32, resonance: 5500, octaves: 1.2, volume: -26 }).connect(ch)),
          crash: keep(new Tone.MetalSynth({ envelope: { attack: 0.001, decay: 1.4, release: 0.6 }, harmonicity: 5.1, modulationIndex: 40, resonance: 4200, octaves: 1.5, volume: -28 }).connect(ch)),
        };
        voice.play = (t, ev, sec, vel) => {
          for (const k of ev.k) {
            if (k === "kick") kit.kick.triggerAttackRelease(42, 0.5, t, vel);
            else if (k === "snare") [0, 0.011, 0.022].forEach((o, i) => kit.clap.triggerAttackRelease(i === 2 ? 0.14 : 0.01, t + o, vel));
            else if (k === "hat") kit.hat.triggerAttackRelease(320, 0.03, t, vel);
            else if (k === "crash") kit.crash.triggerAttackRelease(300, 1.0, t, vel);
          }
        };
        break;
      }
      case "brushes": {
        const lp = fx(new Tone.Filter(4500, "lowpass"));
        const hpHat = fx(new Tone.Filter(5000, "highpass"));
        const hpCrash = fx(new Tone.Filter(3500, "highpass"));
        const kit = {
          kick: keep(new Tone.MembraneSynth({ pitchDecay: 0.02, octaves: 3, envelope: { attack: 0.001, decay: 0.22, sustain: 0 }, volume: -3 }).connect(ch)),
          snare: keep(new Tone.NoiseSynth({ noise: { type: "pink" }, envelope: { attack: 0.012, decay: 0.3, sustain: 0 }, volume: -4 }).connect(lp)),
          hat: keep(new Tone.NoiseSynth({ noise: { type: "pink" }, envelope: { attack: 0.004, decay: 0.06, sustain: 0 }, volume: -10 }).connect(hpHat)),
          crash: keep(new Tone.NoiseSynth({ noise: { type: "pink" }, envelope: { attack: 0.01, decay: 1.6, sustain: 0 }, volume: -14 }).connect(hpCrash)),
        };
        voice.play = (t, ev, sec, vel) => {
          for (const k of ev.k) {
            if (k === "kick") kit.kick.triggerAttackRelease(55, 0.2, t, vel);
            else if (k === "snare") kit.snare.triggerAttackRelease(0.25, t, vel);
            else if (k === "hat") kit.hat.triggerAttackRelease(0.05, t, vel);
            else if (k === "crash") kit.crash.triggerAttackRelease(1.2, t, vel);
          }
        };
        break;
      }
      default: { // "studio" kit
        const hpHat = fx(new Tone.Filter(7500, "highpass"));
        const hpCrash = fx(new Tone.Filter(4500, "highpass"));
        const bpSnare = fx(new Tone.Filter(1800, "bandpass", -12));
        const kit = {
          kick: keep(new Tone.MembraneSynth({ pitchDecay: 0.035, octaves: 6, envelope: { attack: 0.001, decay: 0.32, sustain: 0 }, volume: 2 }).connect(ch)),
          snareBody: keep(new Tone.MembraneSynth({ pitchDecay: 0.01, octaves: 2, envelope: { attack: 0.001, decay: 0.12, sustain: 0 }, volume: -10 }).connect(ch)),
          snare: keep(new Tone.NoiseSynth({ noise: { type: "white" }, envelope: { attack: 0.001, decay: 0.16, sustain: 0 }, volume: -2 }).connect(bpSnare)),
          hat: keep(new Tone.NoiseSynth({ noise: { type: "white" }, envelope: { attack: 0.001, decay: 0.045, sustain: 0 }, volume: -8 }).connect(hpHat)),
          crash: keep(new Tone.NoiseSynth({ noise: { type: "white" }, envelope: { attack: 0.001, decay: 1.3, sustain: 0 }, volume: -12 }).connect(hpCrash)),
        };
        voice.play = (t, ev, sec, vel) => {
          for (const k of ev.k) {
            if (k === "kick") kit.kick.triggerAttackRelease(48, 0.2, t, vel);
            else if (k === "snare") { kit.snare.triggerAttackRelease(0.12, t, vel); kit.snareBody.triggerAttackRelease(190, 0.08, t, vel * 0.7); }
            else if (k === "hat") kit.hat.triggerAttackRelease(0.04, t, vel);
            else if (k === "crash") kit.crash.triggerAttackRelease(1.0, t, vel);
          }
        };
      }
    }
    return voice;
  }
  function synthFor(id) {
    if (!S.synths[id]) S.synths[id] = makeVoice(voiceOf(id), channel(id), id);
    return S.synths[id];
  }
  async function setVoice(id, name, audition = true) {
    const st = S.parts[id];
    if (st) st.voice = name;
    localStorage.setItem(`voice.${id}`, name);
    const old = S.synths[id];
    delete S.synths[id];
    if (old) setTimeout(() => old.dispose(), 1500);   // let ringing notes finish
    const v = synthFor(id);
    if (v.loading) { toast("Loading piano samples…"); await v.loading.catch(() => null); if (v.ready) toast("Piano ready"); }
    if (audition && transport.state !== "started" && v.ready && !v.dead) {
      try { await Tone.start(); } catch (_) { /* needs a gesture */ }
      const t = Tone.now() + 0.05;
      const demo = { melody: [[72], [76], [79]], chords: [[60, 64, 67, 72]], bass: [[36], [43], [36]] }[id];
      if (demo) demo.forEach((p, i) => v.play(t + i * 0.22, { p }, id === "chords" ? 0.9 : 0.2, 0.75));
      else ["kick", "hat", "snare", "hat"].forEach((k, i) => v.play(t + i * 0.2, { k: [k] }, 0.1, 0.8));
    }
  }
  function playEvent(id, time, ev) {
    const sec = Math.max(0.05, ((ev.d * 60) / (baseBpm() * S.speed)) * 0.95);
    const vel = Math.max(0.15, Math.min(1, ev.v || 0.7));
    Tone.getDraw().schedule(() => bumpMeter(id, vel), time);
    synthFor(id).play(time, ev, sec, vel);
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
    const loading = lv().parts.map((p) => synthFor(p.id).loading).filter(Boolean);
    if (loading.length) { toast("Loading piano samples…"); await Promise.all(loading).catch(() => null); }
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
    $("speedLabel").textContent = `${pct}% · ${tempoText(baseBpm() * S.speed)}`;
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
  function setCredits(doc, lines) {
    doc.querySelectorAll("score-partwise > credit").forEach((c) => c.remove());
    for (const [type, text, size, justify, valign] of lines) {
      const c = doc.createElement("credit"); c.setAttribute("page", "1");
      const t = doc.createElement("credit-type"); t.textContent = type; c.appendChild(t);
      const w = doc.createElement("credit-words"); w.textContent = text;
      for (const [k, v] of Object.entries({ "font-size": size, justify, valign })) w.setAttribute(k, v);
      c.appendChild(w);
      doc.querySelector("score-partwise").insertBefore(c, doc.querySelector("part-list"));
    }
  }
  function filteredXml(xmlText) {
    const L = lv();
    const doc = new DOMParser().parseFromString(xmlText, "application/xml");
    // the heading is the song (the level is on the Level switch); the PDF adds its own credits
    const mt = doc.querySelector("movement-title");
    if (mt) mt.textContent = (S.score && S.score.title) || "Untitled";
    const scoreParts = [...doc.querySelectorAll("part-list > score-part")];
    const parts = [...doc.querySelectorAll("score-partwise > part")];
    let harmonyKept = false;
    let visible = 0;
    const lead = leadSheet();
    scoreParts.forEach((sp, i) => {
      const info = L.parts[i];
      const show = lead ? !!info && info.id === "melody" : info && S.parts[info.id] ? S.parts[info.id].show : true;
      const partEl = parts.find((p) => p.getAttribute("id") === sp.getAttribute("id"));
      if (!show) { sp.remove(); partEl && partEl.remove(); return; }
      visible++;
      if (partEl && partEl.querySelector("harmony")) {
        if (harmonyKept) partEl.querySelectorAll("harmony").forEach((h) => h.remove());
        harmonyKept = true;
      }
    });
    if (visible < scoreParts.length) doc.querySelectorAll("part-list > part-group").forEach((g) => g.remove());
    if (!S.lyricsOn) doc.querySelectorAll("lyric").forEach((l) => l.remove());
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
      ...lyricSpacing(),
    });
    S.tk.loadData(data);
    const n = S.tk.getPageCount();
    let html = "";
    for (let i = 1; i <= n; i++) html += S.tk.renderToSVG(i);
    $("score").innerHTML = html;
    const tm = S.tk.renderToTimemap({ includeMeasures: true });
    const open = new Map();
    const u = beatUnit();   // Verovio counts quarter notes; the player counts beats (dotted quarters in 6/8)
    S.spans = []; S.measures = [];
    for (const e of tm) {
      const q = e.qstamp / u;
      if (e.measureOn) S.measures.push({ id: e.measureOn, q });
      for (const id of e.on || []) open.set(id, q);
      for (const id of e.off || []) if (open.has(id)) { S.spans.push({ id, on: open.get(id), off: q }); open.delete(id); }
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
  // ------------------------------------------------------------------ lyrics
  // with lyrics: smaller words and wider note spacing, so the syllables of quick notes don't run together
  const lyricSpacing = () => (S.lyricsOn && S.score && S.score.lyrics
    ? { lyricSize: 4, lyricWordSpace: 2, spacingLinear: 0.45, spacingNonLinear: 0.6 }
    : { lyricSize: 4.5, lyricWordSpace: 1.2, spacingLinear: 0.25, spacingNonLinear: 0.6 });
  function renderLyrics() {
    const sc = S.score, src = sc && sc.lyrics, can = !!sc && !!sc.lyrics_possible;
    $("lyricsOn").checked = S.lyricsOn;
    $("lyricsOn").disabled = !src;
    $("lyricsFind").hidden = !!src;
    $("lyricsFind").disabled = !can;
    $("lyricsEdit").hidden = !src;
    $("lyricsHint").textContent = !sc ? ""
      : src === "heard" ? "Heard by Whisper, a speech model: check them, since sung words are often misheard. Edit to fix them."
      : src === "typed" ? "Your lyrics, lined up with the singing."
      : can ? "Listen for the words in the vocal track and write them under the melody (a minute or two)."
      : "Lyrics need a sung melody from the separated vocal track and faster-whisper (requirements-ml.txt).";
  }
  async function lyricsCall(body, msg) {
    const panel = document.querySelector(".lyrics-panel");
    panel.classList.add("busy");
    const find = body.action === "find" || (body.action !== "remove" && !S.score.lyrics);
    if (find) $("lyricsHint").textContent = "Listening for the words… (a minute or two; the first time also downloads the model)";
    transport.pause(); setPlaying(false);
    try {
      const r = await api(`/api/pieces/${S.pieceId}/lyrics`, {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
      });
      S.score = await r.json();
      S.xml = {};
      if (body.action !== "remove") { S.lyricsOn = true; localStorage.setItem("lyrics", "1"); }
      renderInfo();
      await setLevel(S.level);
      tick(true);
      toast(msg);
      return true;
    } catch (e) {
      if (e.message !== "locked") toast(`Couldn't change the lyrics: ${e.message}`, 6000);
      return false;
    } finally {
      panel.classList.remove("busy");
      renderLyrics();
    }
  }
  async function openLyrics() {
    try {
      const r = await api(`/api/pieces/${S.pieceId}/lyrics`);
      $("lyricsText").value = (await r.json()).text || "";
    } catch (e) { return toast(`Couldn't load the lyrics: ${e.message}`, 5000); }
    $("lyricsHeard").hidden = S.score.lyrics !== "typed";
    $("lyricsDlg").showModal();
  }
  // On the Mac itself: a Phone button that shows the QR codes (there may be no terminal to print them in).
  async function setupPhone() {
    if (!ON_MAC) return;
    let info;
    try { info = await (await api("/api/phone")).json(); } catch { return; }
    if (!info.phone_mode || !(info.wifi || info.away)) return;
    const btn = $("phoneBtn");
    btn.hidden = false;
    btn.onclick = async () => {
      try { info = await (await api("/api/phone")).json(); } catch {}
      const esc = (t) => String(t).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
      const card = (l, title, note) => l ? `<div class="phone-qr"><div class="qr">${l.qr}</div><h3>${title}</h3><p>${note}</p><code>${esc(l.base)}</code></div>` : "";
      $("phoneQrs").innerHTML =
        card(info.away, "Anywhere", "Needs Tailscale switched on on the phone. Recording works here.") +
        card(info.wifi, "Home Wi-Fi", "Phone on the same Wi-Fi as this Mac.");
      $("phoneDlg").showModal();
    };
  }

  function setupLyrics() {
    $("lyricsOn").onchange = () => {
      S.lyricsOn = $("lyricsOn").checked;
      localStorage.setItem("lyrics", S.lyricsOn ? "1" : "0");
      render();
    };
    $("lyricsFind").onclick = () => lyricsCall({ action: "find" }, "Lyrics added");
    $("lyricsEdit").onclick = openLyrics;
    $("lyricsCancel").onclick = () => $("lyricsDlg").close();
    $("lyricsSave").onclick = async () => {
      $("lyricsDlg").close();
      await lyricsCall({ action: "text", text: $("lyricsText").value }, "Lyrics saved");
    };
    $("lyricsHeard").onclick = async () => { $("lyricsDlg").close(); await lyricsCall({ action: "heard" }, "Back to the heard words"); };
    $("lyricsRemove").onclick = async () => { $("lyricsDlg").close(); await lyricsCall({ action: "remove" }, "Lyrics removed"); };
  }

  // ------------------------------------------------------------------ view: full score / lead sheet
  const leadSheet = () => S.view === "lead" && !!lv() && lv().parts.some((p) => p.id === "melody");
  function renderView() {
    const hasTune = !!lv() && lv().parts.some((p) => p.id === "melody");
    document.querySelectorAll("#viewSel button").forEach((b) => {
      const on = b.dataset.view === (hasTune ? S.view : "score");
      b.classList.toggle("active", on);
      b.setAttribute("aria-checked", on);
      b.disabled = b.dataset.view === "lead" && !!S.score && !hasTune;
      if (b.dataset.view === "lead") b.title = b.disabled ? "This song has no melody line to write a lead sheet from"
        : "The melody with chord names above it; the other parts still play";
    });
  }
  function setView(v) {
    if (v === S.view) return;
    S.view = v; localStorage.setItem("view", v);
    renderView();
    render();
  }
  function setupView() {
    document.querySelectorAll("#viewSel button").forEach((b) => (b.onclick = () => setView(b.dataset.view)));
  }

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
  async function setLevel(l, fromStart = false) {
    if (!S.score) { S.level = l; renderLevels(); return; }
    const playing = !fromStart && transport.state === "started";
    const q = fromStart ? 0 : nowQ();
    if (playing) transport.pause();
    S.level = l; localStorage.setItem("level", l);
    renderLevels(); renderAccomp(); renderDrums(); renderView(); renderLyrics();
    buildPlayback();
    renderParts();
    renderPoly();
    buildField();
    document.querySelectorAll(".xml-link").forEach((a) => (a.href = `/api/pieces/${S.pieceId}/${l}.musicxml`));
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
        <div class="part-bottom">
          <select class="voice" aria-label="${id} sound">${(VOICES[id] || VOICES.melody).map(([v, label]) =>
            `<option value="${v}"${v === voiceOf(id) ? " selected" : ""}>${label}</option>`).join("")}</select>
          <input class="vol" type="range" min="-30" max="6" step="1" value="${st.vol}" aria-label="${id} volume">
        </div>`;
      S.meters[id] = { el: div.querySelector(".meter"), level: 0, shown: -1 };
      div.querySelector('[data-a="show"]').onclick = () => { st.show = !st.show; renderParts(); render(); };
      div.querySelector('[data-a="play"]').onclick = () => { st.play = !st.play; renderParts(); applyMix(); };
      div.querySelector('[data-a="solo"]').onclick = () => { st.solo = !st.solo; renderParts(); applyMix(); };
      div.querySelector(".vol").oninput = (e) => { st.vol = +e.target.value; applyMix(); };
      div.querySelector(".voice").onchange = (e) => setVoice(id, e.target.value);
      box.appendChild(div);
    }
  }
  function renderPoly() {
    const L = lv();
    const box = $("polyList");
    box.innerHTML = "";
    const items = L ? L.polyrhythms : [];
    if (!items.length) {
      const anyMaster = S.score && S.score.levels.master && S.score.levels.master.polyrhythms.length;
      box.innerHTML = `<p class="hint">${anyMaster && S.level !== "master"
        ? "None at this level: tuplets are written as straight rhythms here. Switch to Master to see them."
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
    const keyText = keyName(sc.key);
    const rows = [
      ["Tempo", tempoText(sc.bpm)], ["Meter", timeSig() + (sc.grid_edited && sc.time_sig_auto ? ` (detected ${sc.time_sig_auto})` : "")],
      ["Key", (sc.transpose ? `written in ${keyName(sc.key_written)} (${signed(sc.transpose)} semitones); recorded in ` : "") + keyText + (sc.key_auto && !sameKey(sc.key, sc.key_auto) ? ` (detected ${keyName(sc.key_auto)})` : "")
              + (sc.key_locked ? " · notes kept in key" : "")], ["Length", `${Math.floor(sc.duration / 60)}:${String(Math.round(sc.duration % 60)).padStart(2, "0")}`],
      ["Bars", lv() ? lv().n_bars : "–"], ["Swing", Object.values(sc.levels).some((l) => l.swing) ? "yes" : "no"],
    ];
    for (const [k, v] of Object.entries(sc.engines || {})) rows.push([k[0].toUpperCase() + k.slice(1), v]);
    $("info").innerHTML = rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("");
    const meta = [["Key", sc.transpose ? `${keyName(sc.key_written)} <small>(${signed(sc.transpose)})</small>` : keyText],
                  ["Time", timeSig()], ["Tempo", tempoText(sc.bpm)], ["Length", rows[3][1]]];
    $("pieceMeta").innerHTML = meta.map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join("");
  }


  // ------------------------------------------------------------------ tonal field (circle of fifths, field.js)
  function buildField() {
    if (!S.field) S.field = TonalField.create($("tonalField"));
    const sc = S.score, L = lv();
    // time spent on each chord node -> brightness/size ("where this song lives")
    const share = {};
    if (L) for (const c of L.chords) { const k = TonalField.chordNode(c); share[k] = (share[k] || 0) + (c.end - c.start); }
    S.field.build({ key: sc ? sc.key_written || sc.key : null, share });
  }
  function fieldNow(c) {
    if (S.field) S.field.now(c, transport.state === "started");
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
    $("deleteBtn").disabled = $("deleteBtn2").disabled = !S.pieceId;
    return list;
  }
  function clearPiece() {
    transport.stop(); setPlaying(false); transport.ticks = 0;
    S.pieceId = null; S.score = null; S.xml = {}; S.spans = []; S.measures = [];
    S.toneParts.forEach((p) => p.dispose()); S.toneParts = [];
    $("score").innerHTML = ""; $("partsList").innerHTML = ""; $("polyList").innerHTML = ""; $("info").innerHTML = "";
    $("empty").classList.remove("hidden");
    history.replaceState(null, "", location.pathname + location.search);
    buildField(); renderTiming(); renderKey(); renderTranspose(); renderAccomp();
  }
  async function deletePiece(id, title) {
    if (!confirm(`Delete “${title}”?\n\nIts recording and sheet music are removed from this Mac. This can't be undone.`)) return false;
    try {
      await api(`/api/pieces/${id}`, { method: "DELETE" });
    } catch (e) {
      if (e.message !== "locked") toast(`Couldn't delete it: ${e.message}`, 5000);
      return false;
    }
    if (id === S.pieceId) clearPiece();
    const list = await refreshPieces();
    toast(`Deleted “${title}”`);
    if (!list.some((p) => p.state === "done")) $("empty").classList.remove("hidden");
    return true;
  }
  /** Mixer state for every part any level has (a part can appear later: drums added as a groove). */
  function syncParts() {
    const keep = S.parts, prev = S.partsKept || {};
    S.parts = {};
    for (const l of LEVELS) for (const p of (S.score.levels[l] || { parts: [] }).parts) {
      const old = keep[p.id] || prev[p.id];
      if (!S.parts[p.id]) S.parts[p.id] = old ? { ...old, solo: false } : { name: p.name, show: true, play: true, solo: false, vol: 0 };
    }
    S.partsKept = { ...prev, ...keep };
  }
  async function loadPiece(id) {
    transport.stop(); setPlaying(false); transport.ticks = 0;
    S.pieceId = id; S.xml = {};
    S.score = await (await api(`/api/pieces/${id}/score.json`)).json();
    history.replaceState(null, "", `#${id}`);
    $("empty").classList.add("hidden");
    syncParts();
    if (!LEVELS.includes(S.level) || !S.score.levels[S.level]) S.level = LEVELS.find((l) => S.score.levels[l]) || "medium";
    S.loop = { on: false, from: 1, to: Math.min(4, Object.values(S.score.levels)[0].n_bars) };
    $("loopOn").checked = false;
    setSpeed(Math.round(S.speed * 100));
    renderInfo();
    renderTiming();
    renderKey(); renderTranspose();
    renderAccomp();
    renderDrums();
    $("scoreWrap").scrollTop = 0;
    await setLevel(S.level, true);   // a new piece always starts at bar 1
    tick(true);
  }

  // ------------------------------------------------------------------ time signature / bar-line corrections
  function renderTiming() {
    const sc = S.score;
    const auto = sc && (sc.time_sig_auto || timeSig());   // older pieces don't record it
    document.querySelectorAll("#tsSel button").forEach((b) => {
      b.setAttribute("aria-checked", !!sc && b.dataset.ts === timeSig());
      b.classList.toggle("auto", !!sc && b.dataset.ts === auto);
      b.title = sc && b.dataset.ts === auto ? "Detected" : "";
    });
    $("gridReset").disabled = !(sc && sc.grid_edited);
    $("timingHint").textContent = !sc ? "" : sc.grid_edited
      ? `Changed by you (detected ${auto}). Reset goes back to the detected bar lines.`
      : `Detected ${auto}. If bar 1 or the strong beats look wrong, change the time signature or nudge the bar line.`;
  }
  async function correctGrid(body, msg) {
    if (!S.pieceId) return;
    const panel = document.querySelector(".timing-panel");
    panel.classList.add("busy");
    transport.stop(); setPlaying(false); transport.ticks = 0;
    try {
      const r = await api(`/api/pieces/${S.pieceId}/grid`, {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
      });
      S.score = await r.json();
      S.xml = {};
      S.loop.to = Math.min(S.loop.to, lv().n_bars); S.loop.from = Math.min(S.loop.from, S.loop.to);
      setSpeed(Math.round(S.speed * 100));
      renderInfo(); renderTiming();
      await setLevel(S.level, true);
      tick(true);
      toast(msg);
    } catch (e) {
      if (e.message !== "locked") toast(`Couldn't change it: ${e.message}`, 5000);
    } finally {
      panel.classList.remove("busy");
    }
  }
  // ------------------------------------------------------------------ key correction / keep notes in key
  const keyName = (k) => `${(TonalField.usesFlats(k) ? NOTE_NAMES_FLAT : TonalField.NOTE_NAMES_SHARP)[k.tonic]} ${k.mode}`;
  const sameKey = (a, b) => !!a && !!b && a.tonic === b.tonic && a.mode === b.mode;
  function renderKey() {
    const sc = S.score, sel = $("keySel");
    if (!sel.options.length) {
      for (const mode of ["major", "minor"]) {
        const g = document.createElement("optgroup");
        g.label = mode === "major" ? "Major" : "Minor";
        // around the circle of fifths, the way keys are usually listed
        for (let i = 0; i < 12; i++) {
          const tonic = (i * 7) % 12, o = document.createElement("option");
          o.value = `${tonic} ${mode}`;
          g.appendChild(o);
        }
        sel.appendChild(g);
      }
    }
    for (const o of sel.options) {
      const [t, m] = o.value.split(" "), k = { tonic: +t, mode: m };
      o.textContent = keyName(k) + (sc && sameKey(k, sc.key_auto) ? "  · detected" : "");
    }
    sel.disabled = $("keyLock").disabled = !sc;
    if (!sc) { $("keyHint").textContent = ""; $("keyReset").disabled = true; return; }
    sel.value = `${sc.key.tonic} ${sc.key.mode}`;
    $("keyLock").checked = !!sc.key_locked;
    $("keyReset").disabled = sameKey(sc.key, sc.key_auto) && !sc.key_lock_set;
    const auto = sc.key_lock_set ? "" : " (automatic)";
    $("keyHint").textContent = sc.key_locked
      ? `On${auto}: stray notes move to the nearest note of ${keyName(sc.key)}, and chord names stay in the key. A note the song keeps coming back to is kept.`
      : `Off${auto}: notes outside ${keyName(sc.key)} are written as heard${sc.key_lock_set ? "" : ", because the accompaniment uses them on purpose"}.`;
  }
  async function correctKey(body, msg) {
    if (!S.pieceId) return;
    const panel = document.querySelector(".key-panel");
    panel.classList.add("busy");
    transport.pause(); setPlaying(false);   // same notes in time: stay where the reader was
    try {
      const r = await api(`/api/pieces/${S.pieceId}/key`, {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
      });
      S.score = await r.json();
      S.xml = {};
      renderInfo(); renderKey(); renderTranspose();
      await setLevel(S.level);
      tick(true);
      toast(msg);
    } catch (e) {
      if (e.message !== "locked") toast(`Couldn't change it: ${e.message}`, 5000);
      renderKey(); renderTranspose();
    } finally {
      panel.classList.remove("busy");
    }
  }
  // ------------------------------------------------------------------ transpose
  const signed = (n) => (n > 0 ? "+" : n < 0 ? "−" : "") + Math.abs(n);
  function renderTranspose() {
    const sc = S.score, sel = $("transSel");
    sel.innerHTML = "";
    sel.disabled = !sc;
    if (!sc) { $("transHint").textContent = ""; return; }
    for (let n = 6; n >= -6; n--) {
      const o = document.createElement("option");
      const k = { tonic: (sc.key.tonic + n + 12) % 12, mode: sc.key.mode };
      o.value = n;
      o.textContent = n ? `${keyName(k)} (${signed(n)})` : `${keyName(k)} (recorded)`;
      sel.appendChild(o);
    }
    const n = sc.transpose || 0;
    sel.value = n;
    $("transReset").disabled = !n;
    $("transHint").textContent = n
      ? `Every part is written and played ${Math.abs(n)} semitone${Math.abs(n) > 1 ? "s" : ""} ${n > 0 ? "higher" : "lower"}, in ${keyName(sc.key_written)}.`
      : "Move the song to a key that suits your voice or instrument.";
  }
  async function setTranspose(n) {
    if (!S.pieceId || !S.score || n === (S.score.transpose || 0)) return;
    const panel = document.querySelector(".key-panel");
    panel.classList.add("busy");
    transport.pause(); setPlaying(false);
    try {
      const r = await api(`/api/pieces/${S.pieceId}/transpose`, {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ semitones: n }),
      });
      S.score = await r.json();
      S.xml = {};
      renderInfo(); buildField();
      await setLevel(S.level);
      tick(true);
      toast(n ? `Transposed to ${keyName(S.score.key_written)}` : "Back to the recorded key");
    } catch (e) {
      if (e.message !== "locked") toast(`Couldn't transpose: ${e.message}`, 5000);
    } finally {
      panel.classList.remove("busy");
      renderTranspose();
    }
  }

  function setupKey() {
    $("transSel").onchange = () => setTranspose(+$("transSel").value);
    $("transReset").onclick = () => setTranspose(0);
    $("keySel").onchange = () => {
      const [t, m] = $("keySel").value.split(" ");
      correctKey({ tonic: +t, mode: m }, `Now in ${keyName({ tonic: +t, mode: m })}`);
    };
    $("keyLock").onchange = () => correctKey({ lock: $("keyLock").checked },
      $("keyLock").checked ? "Notes kept in the key" : "Notes written as heard");
    $("keyReset").onclick = () => correctKey({ reset: true }, "Back to the detected key");
  }

  // ------------------------------------------------------------------ piano part: as played / block chords / arpeggios
  const ACC_WORDS = { played: "the notes as played", block: "block chords", arpeggio: "arpeggios" };
  function renderAccomp() {
    const sc = S.score, style = (sc && sc.accomp) || "auto";
    document.querySelectorAll("#accSel button").forEach((b) => {
      b.setAttribute("aria-checked", !!sc && b.dataset.acc === style);
      b.disabled = !sc;
    });
    if (!sc || !sc.accomp_levels) { $("accHint").textContent = ""; return; }
    const here = sc.accomp_levels[S.level];
    const name = S.level[0].toUpperCase() + S.level.slice(1);
    let why = "";
    if (style === "auto") why = here === "played" && (S.level === "medium" || S.level === "hard")
      ? " This song uses notes outside its key, so Auto keeps what was played."
      : " Auto: block chords on Easy, arpeggios on Medium and Hard, as played on Master.";
    else if (style === "played" && S.level === "easy") why = " Easy always uses block chords.";
    if (here !== "played") why += " Built from the chord names.";
    $("accHint").textContent = `${name}: ${ACC_WORDS[here]}.${why}`;
  }
  async function setAccomp(style) {
    if (!S.pieceId || !S.score || style === (S.score.accomp || "auto")) return;
    const panel = document.querySelector(".accomp-panel");
    panel.classList.add("busy");
    transport.pause(); setPlaying(false);
    try {
      const r = await api(`/api/pieces/${S.pieceId}/accompaniment`, {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ style }),
      });
      S.score = await r.json();
      S.xml = {};
      await setLevel(S.level);
      tick(true);
      toast(style === "auto" ? "Piano part: automatic" : `Piano part: ${ACC_WORDS[style]}`);
    } catch (e) {
      if (e.message !== "locked") toast(`Couldn't change it: ${e.message}`, 5000);
    } finally {
      panel.classList.remove("busy");
      renderAccomp();
    }
  }
  // ------------------------------------------------------------------ drums: as played / groove / off
  const DRUM_WORDS = { played: "the hits as played", groove: "a steady groove", off: "no drums" };
  function renderDrums() {
    const sc = S.score, style = (sc && sc.drums_style) || "auto";
    document.querySelectorAll("#drumSel button").forEach((b) => {
      b.setAttribute("aria-checked", !!sc && b.dataset.drums === style);
      b.disabled = !sc || (b.dataset.drums === "played" && !sc.has_drums);
    });
    if (!sc || !sc.drums_levels) { $("drumHint").textContent = ""; return; }
    const here = sc.drums_levels[S.level];
    const name = S.level[0].toUpperCase() + S.level.slice(1);
    let why = "";
    if (!sc.has_drums) why = style === "groove" ? " The recording has no drums: a plain beat for the meter, wherever there are chords."
      : " The recording has no drums. Groove adds a plain beat.";
    else if (style === "auto") why = " Auto: a steady groove up to Hard, the hits as played on Master.";
    else if (here === "groove") why = " The pattern that repeats in each section; fills are left out.";
    $("drumHint").textContent = `${name}: ${DRUM_WORDS[here]}.${why}`;
  }
  async function setDrums(style) {
    if (!S.pieceId || !S.score || style === (S.score.drums_style || "auto")) return;
    const panel = document.querySelector(".drums-panel");
    panel.classList.add("busy");
    transport.pause(); setPlaying(false);
    try {
      const r = await api(`/api/pieces/${S.pieceId}/drums`, {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ style }),
      });
      S.score = await r.json();
      S.xml = {};
      syncParts();
      await setLevel(S.level);
      tick(true);
      toast(style === "auto" ? "Drums: automatic" : `Drums: ${DRUM_WORDS[style]}`);
    } catch (e) {
      if (e.message !== "locked") toast(`Couldn't change it: ${e.message}`, 5000);
    } finally {
      panel.classList.remove("busy");
      renderDrums();
    }
  }
  function setupDrums() {
    document.querySelectorAll("#drumSel button").forEach((b) => (b.onclick = () => setDrums(b.dataset.drums)));
  }
  function setupAccomp() {
    document.querySelectorAll("#accSel button").forEach((b) => (b.onclick = () => setAccomp(b.dataset.acc)));
  }

  function setupTiming() {
    document.querySelectorAll("#tsSel button").forEach((b) => (b.onclick = () => {
      if (b.dataset.ts !== timeSig()) correctGrid({ time_sig: b.dataset.ts }, `Now in ${b.dataset.ts}`);
    }));
    $("barEarlier").onclick = () => correctGrid({ shift: -1 }, "Bar lines moved an 8th earlier");
    $("barLater").onclick = () => correctGrid({ shift: 1 }, "Bar lines moved an 8th later");
    $("gridReset").onclick = () => correctGrid({ reset: true }, "Back to the detected bar lines");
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
  function failedRow(row, id, st) {
    row.className = "job error";
    row.innerHTML = `<div class="row"><b></b><button type="button" class="rm">Remove</button></div><div class="msg"></div>`;
    row.querySelector("b").textContent = st.title || "Untitled";
    row.querySelector(".msg").textContent = `couldn't transcribe: ${st.message || "unknown error"}`;
    row.querySelector(".rm").onclick = async () => { if (await deletePiece(id, st.title || "Untitled")) row.remove(); };
    if (st.fallback) offerNotube(row, id, st);
  }
  // YouTube refused the link: offer noTube's converter (the person downloads the MP3 there). On the Mac,
  // the page then watches the Downloads folder and imports the file; on the phone it goes through the File tab.
  function offerNotube(row, id, st) {
    row.querySelector(".msg").textContent = "YouTube didn't let HowsItGo download this one.";
    const box = document.createElement("div");
    box.className = "fallback";
    box.innerHTML = `<p></p><div class="row"><a class="tune-in small" target="_blank" rel="noopener noreferrer">Get the MP3 from noTube ↗</a><span class="wait"></span></div>`;
    box.querySelector("p").textContent = ON_MAC
      ? "Get the MP3 from noTube instead: click Download there, and HowsItGo picks the file up from your Downloads folder by itself."
      : "Get the MP3 from noTube instead: download it there, then come back and upload it on the File / voice memo tab.";
    const a = box.querySelector("a");
    a.href = st.fallback;
    a.onclick = () => {
      if (ON_MAC) waitForDownload(row, id, st, Date.now() / 1000 - 5);
      else box.querySelector(".wait").textContent = "Then choose the file on the File / voice memo tab.";
    };
    row.appendChild(box);
  }
  async function waitForDownload(row, id, st, since) {
    if (row.dataset.waiting) return;
    row.dataset.waiting = "1";
    const msg = row.querySelector(".wait");
    msg.textContent = "Waiting for the MP3 in Downloads…";
    let last = null;
    const end = Date.now() + 15 * 60e3;
    while (row.isConnected && Date.now() < end) {
      await new Promise((r) => setTimeout(r, 2000));
      let f;
      try { f = (await (await api(`/api/downloads/latest?since=${since}`)).json()).file; }
      catch (e) { msg.textContent = "Can't read the Downloads folder: upload the file on the File tab instead."; break; }
      if (f && last && f.name === last.name && f.size === last.size && f.size > 0) {   // finished writing
        msg.textContent = `Found “${f.name}”`;
        try {
          const body = { name: f.name, title: st.title_given ? st.title : "", engine: $("engineInput").value, meter: $("meterInput").value };
          const { id: nid } = await (await api("/api/downloads/import", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) })).json();
          await api(`/api/pieces/${id}`, { method: "DELETE" }).catch(() => {});
          row.remove();
          watchJob(nid);
          await refreshPieces();
        } catch (e) { msg.textContent = "Couldn't import it: " + e.message; }
        return;
      }
      last = f;
    }
    if (row.isConnected && Date.now() >= end) msg.textContent = "Stopped waiting. Upload the file on the File tab instead.";
    delete row.dataset.waiting;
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
      if (st.state === "error") { failedRow(row, id, st); await refreshPieces(); return; }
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

  // ------------------------------------------------------------------ PDF export
  // Verovio engraves the shown parts onto real pages; svg2pdf draws each page into jsPDF as vectors.
  // The Leipzig music font is embedded so chord-symbol accidentals and tempo notes come out right.
  const loadScript = (src) => new Promise((res, rej) => {
    const s = document.createElement("script");
    s.src = src; s.onload = res; s.onerror = () => rej(new Error(`couldn't load ${src}`));
    document.head.appendChild(s);
  });
  let pdfLibs = null;
  function loadPdfLibs() {
    if (!pdfLibs) {
      pdfLibs = (async () => {
        await loadScript("/static/vendor/jspdf.umd.min.js");
        await loadScript("/static/vendor/svg2pdf.umd.min.js");
        const bytes = new Uint8Array(await (await api("/static/vendor/fonts/Leipzig.ttf")).arrayBuffer());
        let bin = "";
        for (let i = 0; i < bytes.length; i += 0x8000) bin += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
        return btoa(bin);
      })().catch((e) => { pdfLibs = null; throw e; });
    }
    return pdfLibs;
  }
  // the PDF's built-in Times font only covers Western European characters
  const pdfSafe = (s) => s.replace(/♭/g, "b").replace(/♯/g, "#").replace(/[^\x20-\xFF–—‘’“”…]/g, "").trim();
  const PAPER = { letter: { mm: [215.9, 279.4], label: "US Letter" }, a4: { mm: [210, 297], label: "A4" } };
  const defaultPaper = () => localStorage.getItem("paper") || (/^en-(US|CA)|^es-(MX|US)|^fil/.test(navigator.language) ? "letter" : "a4");
  async function exportPdf() {
    if (!S.score || !S.tk) return toast("Open a piece first");
    const btns = document.querySelectorAll(".pdf-btn");
    btns.forEach((b) => (b.disabled = true));
    toast("Engraving PDF…", 20000);
    try {
      const font = await loadPdfLibs();
      let xml = S.xml[S.level];
      if (!xml) xml = S.xml[S.level] = await (await api(`/api/pieces/${S.pieceId}/${S.level}.musicxml`)).text();
      const data = filteredXml(xml);
      if (!data) throw new Error("all parts are hidden");
      const doc = new DOMParser().parseFromString(data, "application/xml");
      doc.querySelectorAll("work-title, movement-title, creator, credit-words").forEach((n) => (n.textContent = pdfSafe(n.textContent)));
      // page header: Verovio engraves MusicXML <credit>s (title, level, credit line)
      const title = pdfSafe(S.score.title || "Untitled") || "Untitled";
      setCredits(doc, [["title", title, "22", "center", "top"],
                       ["subtitle", `${LEVEL_LABEL[S.level]} level`, "13", "center", "top"],
                       ["composer", "transcribed by HowsItGo?", "10", "right", "bottom"]]);
      const paper = $("paperSel").value in PAPER ? $("paperSel").value : "letter";
      const [wMm, hMm] = PAPER[paper].mm;
      const zoom = 0.72;                      // Verovio units are 1/10 mm at scale 100; 0.72 → ~5.2 mm staves
      const u = (mm) => Math.round((mm * 10) / zoom);
      const tk = S.pdfTk || (S.pdfTk = new verovio.toolkit());
      tk.setOptions({
        pageWidth: u(wMm), pageHeight: u(hMm), scale: 100, adjustPageHeight: false, svgViewBox: true,
        breaks: "auto", header: "auto", footer: "none", justifyVertically: false,
        pageMarginLeft: u(13), pageMarginRight: u(13), pageMarginTop: u(12), pageMarginBottom: u(16),
        spacingSystem: 12, mnumInterval: 0, ...lyricSpacing(),
      });
      tk.loadData(new XMLSerializer().serializeToString(doc));
      const pages = tk.getPageCount();
      const pdf = new jspdf.jsPDF({ unit: "pt", format: paper, compress: true });
      pdf.addFileToVFS("Leipzig.ttf", font);
      for (const style of ["normal", "bold", "italic", "bolditalic"]) pdf.addFont("Leipzig.ttf", "Leipzig", style);
      const W = pdf.internal.pageSize.getWidth(), H = pdf.internal.pageSize.getHeight();
      // svg2pdf reads computed styles, so each page is laid out (invisibly) in the document
      const stage = document.createElement("div");
      stage.style.cssText = "position:fixed;left:-10000px;top:0;width:800px;visibility:hidden;color:#000;fill:#000";
      document.body.appendChild(stage);
      try {
        for (let i = 1; i <= pages; i++) {
          if (i > 1) pdf.addPage(paper);
          stage.innerHTML = tk.renderToSVG(i);
          const svg = stage.querySelector("svg");
          svg.querySelectorAll("style").forEach((st) => (st.textContent = st.textContent.replace(/@font-face\s*\{[^}]*\}/g, "")));
          // the inner scaling <svg> has only a viewBox; give it the page's size explicitly for svg2pdf
          const [, , vw, vh] = svg.getAttribute("viewBox").split(/\s+/).map(Number);
          svg.setAttribute("width", vw); svg.setAttribute("height", vh);
          svg.querySelectorAll(":scope > svg").forEach((inner) => { inner.setAttribute("width", vw); inner.setAttribute("height", vh); });
          await pdf.svg(svg, { x: 0, y: 0, width: W, height: H });
          pdf.setFont("helvetica", "normal"); pdf.setFontSize(8); pdf.setTextColor(130);
          pdf.text(`${title} · ${LEVEL_LABEL[S.level]} · page ${i} of ${pages}`, W / 2, H - 22, { align: "center" });
          pdf.text("HowsItGo?", W - 36, H - 22, { align: "right" });
        }
      } finally { stage.remove(); }
      pdf.setProperties({ title: `${title} (${LEVEL_LABEL[S.level]})`, creator: "HowsItGo?", subject: "Sheet music" });
      const name = `${title.replace(/[\\/:*?"<>|]+/g, "").slice(0, 80) || "score"} - ${LEVEL_LABEL[S.level]}.pdf`;
      const blob = pdf.output("blob");
      const file = new File([blob], name, { type: "application/pdf" });
      if (mobileQ.matches && navigator.canShare && navigator.canShare({ files: [file] })) {
        await navigator.share({ files: [file], title: name }).catch(() => null);
      } else {
        const a = document.createElement("a");
        a.href = URL.createObjectURL(blob); a.download = name;
        document.body.appendChild(a); a.click();
        setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 10000);
      }
      toast(`PDF ready: ${pages} page${pages > 1 ? "s" : ""}`);
      S.lastPdf = { pages, bytes: blob.size, name };
    } catch (e) {
      toast("PDF export failed: " + e.message, 5000);
      throw e;
    } finally {
      btns.forEach((b) => (b.disabled = false));
    }
  }

  // ------------------------------------------------------------------ theme
  const themeQ = window.matchMedia("(prefers-color-scheme: light)");
  function applyTheme(t) {
    document.documentElement.dataset.theme = t;
    document.querySelector('meta[name="theme-color"]').setAttribute("content", t === "light" ? "#f3eee2" : "#070a12");
    const b = $("themeBtn");
    b.setAttribute("aria-label", t === "light" ? "Switch to dark mode" : "Switch to light mode");
    b.title = b.getAttribute("aria-label");
  }
  function setupTheme() {
    applyTheme(localStorage.getItem("theme") || (themeQ.matches ? "light" : "dark"));
    $("themeBtn").onclick = () => {
      const t = document.documentElement.dataset.theme === "light" ? "dark" : "light";
      localStorage.setItem("theme", t);
      applyTheme(t);
    };
    themeQ.addEventListener("change", () => { if (!localStorage.getItem("theme")) applyTheme(themeQ.matches ? "light" : "dark"); });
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
    setupTheme();
    buildDial();
    document.querySelectorAll(".pdf-btn").forEach((b) => (b.onclick = () => exportPdf().catch(() => null)));
    $("paperSel").value = defaultPaper();
    $("paperSel").onchange = (e) => localStorage.setItem("paper", e.target.value);
    document.querySelectorAll("#roomSel button").forEach((b) => (b.onclick = () => { bus(); setRoom(b.dataset.room); }));
    setRoom(localStorage.getItem("room") || "studio", false);
    placeConsoleExtra();
    mobileQ.addEventListener("change", () => { placeConsoleExtra(); setDrawer(false); render(); });
    $("ctlBtn").onclick = () => setDrawer(!$("side").classList.contains("open"));
    $("scrim").onclick = () => setDrawer(false);
    let y0 = null;
    $("drawerGrip").parentElement.addEventListener("touchstart", (e) => { if ($("side").scrollTop <= 0) y0 = e.touches[0].clientY; }, { passive: true });
    $("drawerGrip").parentElement.addEventListener("touchmove", (e) => { if (y0 !== null && e.touches[0].clientY - y0 > 70) { setDrawer(false); y0 = null; } }, { passive: true });
    if (!window.isSecureContext || !navigator.mediaDevices) {
      $("recBtn").disabled = true;
      $("recHint").textContent = "Recording in the browser needs a secure (https) connection, which phone mode on Wi-Fi doesn't have. Open the Tailscale https address instead, or record with Voice Memos and upload the file.";
    }
    $("playBtn").onclick = play;
    $("stopBtn").onclick = stop;
    $("speed").oninput = (e) => setSpeed(+e.target.value);
    $("pieceSelect").onchange = (e) => loadPiece(e.target.value);
    $("deleteBtn").onclick = $("deleteBtn2").onclick = () => {
      if (!S.pieceId) return;
      const opt = $("pieceSelect").selectedOptions[0];
      const title = (opt && opt.textContent) || (S.score && S.score.title) || "this transcription";
      deletePiece(S.pieceId, title);
    };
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
    setupTiming();
    setupKey();
    setupAccomp();
    setupDrums();
    setupLyrics();
    setupPhone();
    setupView();
    renderLevels();
    renderView();
  }

  wire();
  buildField();
  const start = async () => {
    S.tk = new verovio.toolkit();
    try {
      const list = await refreshPieces(location.hash.slice(1) || null);
      // resume watching unfinished jobs
      list.filter((p) => p.state === "queued" || p.state === "running").forEach((p) => watchJob(p.id));
      // failed transcriptions can't be opened; list them in the dialog so they can be removed
      list.filter((p) => p.state === "error").forEach((p) => { const row = document.createElement("div"); $("jobs").appendChild(row); failedRow(row, p.id, p); });
      if (!list.some((p) => p.state === "done")) $("empty").classList.remove("hidden");
    } catch (e) { toast("Server not reachable: " + e.message, 5000); }
  };
  if (verovio.module.calledRun) start(); else verovio.module.onRuntimeInitialized = start;
  window.__app = S; // for debugging in the console
  S.debug = { makeVoice, VOICES, loadPiano };
})();
