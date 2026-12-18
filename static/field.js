/* HowsItGo? tonal field: keys and chords on a circle of fifths, drawn like a radio dial.
 * Shared by the player (app.js) and the live key finder (listen.js).
 *
 *   const f = TonalField.create(svgElement);
 *   f.build({ key: { tonic: 0, mode: "major" } | null, share: { "M0": 0.4, "m3": 0.1, ... } });
 *   f.now({ root: 9, quality: "min" } | null, trail);   // light the current chord, turn the needle
 */
(function () {
  "use strict";
  const SVGNS = "http://www.w3.org/2000/svg";
  const NOTE_NAMES_FLAT = ["C", "D♭", "D", "E♭", "E", "F", "G♭", "G", "A♭", "A", "B♭", "B"];
  const NOTE_NAMES_SHARP = ["C", "C♯", "D", "D♯", "E", "F", "F♯", "G", "G♯", "A", "A♯", "B"];
  const fifthIdx = (pc) => (pc * 7) % 12;              // C=0, G=1, D=2 ...
  const MAJ_R = 96, MIN_R = 62;
  const nodePos = (idx, r) => { const a = (-90 + idx * 30) * Math.PI / 180; return [r * Math.cos(a), r * Math.sin(a)]; };
  const hue = (idx) => `hsl(${(idx * 30 + 20) % 360} var(--node-s) var(--node-l))`;
  const MINORISH = new Set(["min", "min7", "dim", "hdim7", "dim7"]);

  /** "M<fifth index>" for major-ish chords, "m<index of the relative major>" for minor-ish ones. */
  function chordNode(c) {
    if (!c) return null;
    return MINORISH.has(c.quality) ? `m${fifthIdx((c.root + 3) % 12)}` : `M${fifthIdx(c.root)}`;
  }
  function usesFlats(key) {
    if (!key) return true;
    return [5, 10, 3, 8, 1, 6].includes(key.mode === "major" ? key.tonic : (key.tonic + 3) % 12);
  }
  function el(tag, attrs, parent) {
    const e = document.createElementNS(SVGNS, tag);
    for (const [k, v] of Object.entries(attrs || {})) e.setAttribute(k, v);
    if (parent) parent.appendChild(e);
    return e;
  }

  function create(svg) {
    const F = { nodes: {}, angle: 0, last: null };

    F.build = function ({ key = null, share = {} } = {}) {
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
      const total = Object.values(share).reduce((a, b) => a + b, 0);
      const names = usesFlats(key) ? NOTE_NAMES_FLAT : NOTE_NAMES_SHARP;
      // key region: the tonic, its two fifth-neighbours, and their relative minors
      if (key) {
        const kIdx = key.mode === "major" ? fifthIdx(key.tonic) : fifthIdx((key.tonic + 3) % 12);
        const a0 = (-90 + (kIdx - 1.5) * 30) * Math.PI / 180, a1 = (-90 + (kIdx + 1.5) * 30) * Math.PI / 180;
        const R1 = MAJ_R + 16, R0 = MIN_R - 14;
        const p = (r, a) => `${(r * Math.cos(a)).toFixed(2)} ${(r * Math.sin(a)).toFixed(2)}`;
        el("path", { class: "key-region", d: `M ${p(R0, a0)} L ${p(R1, a0)} A ${R1} ${R1} 0 0 1 ${p(R1, a1)} L ${p(R0, a1)} A ${R0} ${R0} 0 0 0 ${p(R0, a0)} Z` }, svg);
      }
      F.trails = el("g", { class: "trails" }, svg);
      const needle = el("line", { x1: 0, y1: 0, x2: 0, y2: -(MAJ_R - 14), class: "needle", opacity: 0 }, svg);
      needle.style.transformOrigin = "0px 0px";
      needle.style.transform = `rotate(${F.angle}deg)`;
      F.needle = needle;
      F.nodes = {};
      for (let i = 0; i < 12; i++) {
        for (const minor of [false, true]) {
          const k = (minor ? "m" : "M") + i;
          const pc = minor ? ((i * 7) % 12 + 9) % 12 : (i * 7) % 12;
          const [x, y] = nodePos(i, minor ? MIN_R : MAJ_R);
          const sh = total ? Math.sqrt((share[k] || 0) / total) : 0;
          const g = el("g", { class: "node" + (minor ? " minor" : ""), transform: `translate(${x.toFixed(2)} ${y.toFixed(2)})` }, svg);
          const base = minor ? 8 : 10;
          if (key && ((key.mode === "major" && !minor && pc === key.tonic) || (key.mode === "minor" && minor && pc === key.tonic))) {
            g.classList.add("key");
            el("circle", { r: base + 6 + sh * 8, class: "halo" }, g);
          }
          el("circle", { r: base + sh * 8, class: "dot", style: `fill:${hue(i)}`, "fill-opacity": (0.12 + 0.75 * sh).toFixed(3) }, g);
          el("text", {}, g).textContent = names[pc] + (minor ? "m" : "");
          F.nodes[k] = { g, x, y, i };
        }
      }
      el("circle", { r: 4, class: "hub" }, svg);
      if (key) {
        el("text", { y: -2, class: "center-key" }, svg).textContent = names[key.tonic];
        el("text", { y: 11, class: "center-sub" }, svg).textContent = key.mode.toUpperCase();
      }
      const last = F.last;
      F.last = null;
      if (last) F.now(last.c, false);
    };

    /** Light chord c ({root, quality}) and turn the needle to it; trail = draw a fading arc from the last one. */
    F.now = function (c, trail) {
      const k = chordNode(c);
      if (k === (F.last && F.last.k)) return;
      const prev = F.last && F.nodes[F.last.k];
      if (prev) prev.g.classList.remove("now");
      const node = k && F.nodes[k];
      if (node) {
        node.g.classList.add("now");
        node.g.parentNode.appendChild(node.g);  // draw on top
        // radio needle: turn the short way round
        let target = node.i * 30;
        while (target - F.angle > 180) target -= 360;
        while (target - F.angle < -180) target += 360;
        F.angle = target;
        F.needle.setAttribute("y2", -(k[0] === "m" ? MIN_R - 12 : MAJ_R - 14));
        F.needle.style.transform = `rotate(${target}deg)`;
        F.needle.setAttribute("opacity", 1);
        if (prev && trail) {
          const t = el("path", { class: "trail", d: `M ${prev.x.toFixed(1)} ${prev.y.toFixed(1)} Q ${((prev.x + node.x) * 0.25).toFixed(1)} ${((prev.y + node.y) * 0.25).toFixed(1)} ${node.x.toFixed(1)} ${node.y.toFixed(1)}` }, F.trails);
          setTimeout(() => t.remove(), 3300);
        }
      } else {
        F.needle.setAttribute("opacity", 0);
      }
      F.last = k ? { k, c } : null;
    };
    return F;
  }

  window.TonalField = { create, chordNode, usesFlats, NOTE_NAMES_FLAT, NOTE_NAMES_SHARP };
})();
