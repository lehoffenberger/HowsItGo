"""Stage 3: a level arrangement -> MusicXML (via music21).

Events are split at bar lines and at tuplet-window edges (tied), so every tuplet is complete and
every note value is something a reader can recognise.
"""
from __future__ import annotations

import re
from fractions import Fraction

from music21 import (chord, clef, duration, expressions, harmony as m21harmony, key, layout, metadata,
                     meter, note, percussion, stream, tempo, tie)
from music21 import pitch as m21pitch

from . import harmony
from .rhythm import Window

DRUM_POS = {"kick": ("F", 4, "normal"), "snare": ("C", 5, "normal"), "hat": ("G", 5, "x"),
            "crash": ("A", 5, "x")}
LEVEL_TITLES = {"master": "Master", "hard": "Hard", "medium": "Medium", "easy": "Easy"}


def _pitch(midi: int, flats: bool) -> m21pitch.Pitch:
    p = m21pitch.Pitch(midi=midi)
    if flats and p.accidental is not None and p.accidental.name == "sharp":
        p = p.getEnharmonic()
    return p


def _aligned_units(a: Fraction, b: Fraction) -> list[tuple[Fraction, Fraction]]:
    """Split [a, b) in straight time into power-of-two units aligned to their own length (for rests)."""
    out = []
    while a < b:
        u = Fraction(4)
        while u > Fraction(1, 32) and (u > b - a or (a % u) != 0):
            u /= 2
        if u <= Fraction(1, 32) and (u > b - a or a % u):
            u = b - a
        out.append((a, a + u))
        a += u
    return out


def _tuplet_units(a: Fraction, b: Fraction, w: Window) -> list[tuple[Fraction, Fraction]]:
    units = sorted({k * w.step for k in (1, 2, 3, 4, 6) if k * w.step <= w.length}, reverse=True)
    out = []
    while a < b:
        u = next((u for u in units if u <= b - a), b - a)
        out.append((a, a + u))
        a += u
    return out


def _compound_rests(a: Fraction, b: Fraction) -> list[tuple[Fraction, Fraction]]:
    """Rests in compound time (beats = dotted quarters): a whole beat is one dotted-quarter rest,
    the rest of a beat is filled with 8th/16th rests aligned inside the beat."""
    out = []
    while a < b:
        beat_end = Fraction(int(a // 1) + 1)
        e = min(b, beat_end)
        if a % 1 == 0 and e - a == 1:
            out.append((a, e))
        else:
            while a < e:   # thirds (8ths) and sixths (16ths) of the beat
                u = Fraction(1, 3) if (a * 3) % 1 == 0 and e - a >= Fraction(1, 3) else Fraction(1, 6)
                u = min(u, e - a)
                out.append((a, a + u))
                a += u
        a = e
    return out


def _segments(a: Fraction, b: Fraction, bounds: list[Fraction], wmap: dict[int, Window], rest: bool,
              compound: bool = False):
    cuts = [x for x in bounds if a < x < b]
    pieces = []
    for s, e in zip([a] + cuts, cuts + [b]):
        w = wmap.get(int(s // 1))
        if w is not None and w.tuplet:
            pieces += _tuplet_units(s, e, w)
        elif rest and compound:
            pieces += _compound_rests(s, e)
        elif rest:
            # rests: break at beats, then merge into aligned power-of-two values
            pieces += _aligned_units(s, e)
        else:
            pieces.append((s, e))
    return pieces


def _element(ev, dur: Fraction, kind: str, flats: bool):
    if ev is None:
        el = note.Rest()
    elif ev.drums:
        hits = []
        for d in ev.drums:
            step, octv, head = DRUM_POS.get(d, DRUM_POS["snare"])
            u = note.Unpitched()
            u.displayStep, u.displayOctave = step, octv
            if head != "normal":
                u.notehead = head
            u.stemDirection = "up"
            hits.append(u)
        el = hits[0] if len(hits) == 1 else percussion.PercussionChord(hits)
    elif len(ev.pitches) == 1:
        el = note.Note(_pitch(ev.pitches[0], flats))
    else:
        el = chord.Chord([_pitch(p, flats) for p in ev.pitches])
    el.duration = duration.Duration(dur)
    return el


def _build_staff(st, windows: list[Window], n_bars: int, bpb: int, flats: bool,
                 unit: Fraction = Fraction(1)) -> list[stream.Measure]:
    """Events are in beats; music21 wants quarter notes: positions and lengths are scaled by `unit`
    (3/2 in compound meters, whose beat is a dotted quarter)."""
    compound = unit != 1
    wmap = {k: w for w in windows for k in range(w.start, w.end)}
    bounds = sorted({Fraction(m * bpb) for m in range(n_bars + 1)} |
                    {Fraction(x) for w in windows if w.tuplet for x in (w.start, w.end)})
    measures = [stream.Measure(number=i + 1) for i in range(n_bars)]
    total = Fraction(n_bars * bpb)
    cursor = Fraction(0)
    items = []  # (start, end, ev or None)
    for ev in sorted(st.events, key=lambda e: e.start):
        s, e = max(ev.start, cursor), min(ev.end, total)
        if s >= e:
            continue
        if s > cursor:
            items.append((cursor, s, None))
        items.append((s, e, ev))
        cursor = e
    if cursor < total:
        items.append((cursor, total, None))
    for s, e, ev in items:
        # whole-bar rest
        if ev is None and s % bpb == 0 and e - s >= bpb:
            for m in range(int(s // bpb), int(e // bpb)):
                r = note.Rest()
                r.duration = duration.Duration(bpb * unit)
                r.fullMeasure = True
                measures[m].insert(0, r)
            s = Fraction(int(e // bpb) * bpb)
            if s >= e:
                continue
        segs = _segments(s, e, bounds, wmap, rest=ev is None, compound=compound)
        for i, (a, b) in enumerate(segs):
            el = _element(ev, (b - a) * unit, "", flats)
            if ev is not None and len(segs) > 1:
                el.tie = tie.Tie("start" if i == 0 else "stop" if i == len(segs) - 1 else "continue")
            if i == 0 and getattr(ev, "lyric", None):
                el.lyrics.append(note.Lyric(ev.lyric[0], syllabic=ev.lyric[1], applyRaw=True))
            m = int(a // bpb)
            measures[m].insert((a - m * bpb) * unit, el)
    return measures


def _m21_clef(name: str):
    return {"treble": clef.TrebleClef(), "bass": clef.BassClef(), "percussion": clef.PercussionClef()}[name]


def to_musicxml(lv: dict, analysis: dict, path: str) -> None:
    bpb, n_bars = lv["beats_per_bar"], lv["n_bars"]
    unit = Fraction(lv.get("beat_unit", 1)).limit_denominator(4)
    tonic, mode = analysis["key"]["tonic"], analysis["key"]["mode"]
    flats = harmony.uses_flats(tonic, mode)
    k = key.Key(_pitch(60 + tonic, flats).name, mode)

    sc = stream.Score()
    sc.metadata = metadata.Metadata()
    sc.metadata.title = analysis.get("title", "Transcription")
    sc.metadata.movementName = f"{LEVEL_TITLES[lv['level']]} level"
    sc.metadata.composer = "transcribed by HowsItGo?"

    first = True
    harmony_parts = {"melody", "chords"}
    for part in lv["parts"]:
        staff_streams = []
        for si, st in enumerate(part.staves):
            multi = len(part.staves) > 1
            p = stream.PartStaff() if multi else stream.Part()
            p.id = f"{part.id}-{st.id}" if multi else part.id
            p.partName = part.name
            p.partAbbreviation = {"melody": "Mel.", "chords": "Pno.", "bass": "Bass", "drums": "Dr."}[part.id]
            measures = _build_staff(st, part.windows, n_bars, bpb, flats, unit)
            m0 = measures[0]
            m0.insert(0, _m21_clef(st.clef))
            if st.clef != "percussion":
                m0.insert(0, key.KeySignature(k.sharps))
            m0.insert(0, meter.TimeSignature(lv.get("time_sig", f"{bpb}/4")))
            if first:
                mm = tempo.MetronomeMark(number=round(analysis["grid"]["bpm"]), referent=duration.Duration(float(unit)))
                m0.insert(0, mm)
                if lv.get("swing"):
                    m0.insert(0, expressions.TextExpression("Swing"))
                first = False
            if part.id in harmony_parts and si == 0:
                for c in lv["chords"]:
                    m = c["start"] // bpb
                    if m >= n_bars:
                        continue
                    cs = m21harmony.ChordSymbol(root=_pitch(60 + c["root"], flats).name,
                                                kind=harmony.QUALITIES[c["quality"]][4])
                    cs.writeAsChord = False
                    measures[m].insert(Fraction(c["start"] - m * bpb) * unit, cs)
            if si == 0:
                for pr in lv["polyrhythms"]:
                    top = next((q.id for q in lv["parts"] if q.id in pr["parts"]), None)
                    if part.id == top:
                        m = pr["start"] // bpb
                        if m < n_bars:
                            te = expressions.TextExpression(pr["ratio"])
                            te.style.fontStyle = "italic"
                            measures[m].insert(Fraction(pr["start"] - m * bpb) * unit, te)
            for m in measures:
                p.append(m)
            staff_streams.append(p)
            sc.insert(0, p)
        if len(staff_streams) > 1:
            sc.insert(0, layout.StaffGroup(staff_streams, name=part.name, abbreviation="Pno.", symbol="brace",
                                           barTogether=True))
    sc.write("musicxml", fp=path)
    # an explicit zero alteration in a chord symbol is drawn as a natural sign ("E♮Maj7")
    with open(path, encoding="utf-8") as f:
        xml = f.read()
    xml = re.sub(r"\s*<(root|bass)-alter>0</(root|bass)-alter>", "", xml)
    with open(path, "w", encoding="utf-8") as f:
        f.write(xml)
