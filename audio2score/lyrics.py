"""Lyrics: the words sung in the vocal track (Whisper, via faster-whisper), split into syllables and set
under the melody notes.

Whisper hears each word and when it is sung. Each word's syllables (pyphen's hyphenation dictionaries)
go to the melody notes that sound while it is sung, one syllable per note; a held syllable over several
notes keeps only its first. A word that lands on no note of its own (sung quickly, or the level merged
its notes) joins the previous note's text.

Sung words are harder to hear than speech, so the reader can paste the right lyrics: align_text keeps
Whisper's timing for the words that match and spreads the rest between them.

The model (~1.6 GB) is downloaded on first use into the Hugging Face cache.
"""
from __future__ import annotations

import difflib
import re

import numpy as np

MODEL = "large-v3-turbo"   # much better than "small" on sung words (Avalanche: confident English, few misheard lines)
SR = 16000

_model = None


def available() -> bool:
    try:
        import faster_whisper  # noqa: F401
    except ImportError:
        return False
    return True


def _load():
    global _model
    if _model is None:
        from faster_whisper import WhisperModel
        _model = WhisperModel(MODEL, device="cpu", compute_type="int8")
    return _model


def transcribe(y: np.ndarray, sr: int) -> dict:
    """{"language": code, "words": [[start s, end s, word], ...], "heard": the same words, "source": "heard"}
    ("words" are the ones written under the notes; "heard" stays as Whisper heard them, for align_text.)"""
    import librosa
    w = np.asarray(y, np.float32)
    if w.ndim > 1:
        w = w.mean(axis=1)
    if sr != SR:
        w = librosa.resample(w, orig_sr=sr, target_sr=SR)
    # condition_on_previous_text=False: a misheard line doesn't get repeated through the rest of the song
    segs, info = _load().transcribe(w, word_timestamps=True, condition_on_previous_text=False, beam_size=5)
    words = [[round(float(x.start), 3), round(float(x.end), 3), x.word.strip()]
             for s in segs for x in (s.words or []) if x.word.strip()]
    return {"language": info.language, "words": words, "heard": words, "source": "heard"}


# ---------------------------------------------------------------------------------- the reader's text

def _norm(w: str) -> str:
    return re.sub(r"[^\w']", "", w.lower()).replace("’", "'")


def as_text(lyr: dict) -> str:
    """The words as lines of text (a new line where the singer pauses for a breath or more)."""
    lines, prev = [], None
    for s, e, w in lyr.get("words") or []:
        if prev is None or s - prev > 1.2:
            lines.append([])
        lines[-1].append(w)
        prev = e
    return "\n".join(" ".join(ln) for ln in lines)


def align_text(lyr: dict, text: str) -> dict:
    """The reader's lyrics on Whisper's timing: words that match (ignoring case and punctuation) take the
    heard word's time; the others share the time between their matched neighbours."""
    heard = lyr.get("heard") or lyr.get("words") or []
    mine = text.split()
    if not mine:
        return {**lyr, "words": [], "source": "typed"}
    if not heard:
        raise ValueError("no sung words were heard to line the text up with")
    sm = difflib.SequenceMatcher(a=[_norm(w[2]) for w in heard], b=[_norm(w) for w in mine], autojunk=False)
    times: list[tuple[float, float] | None] = [None] * len(mine)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(j2 - j1):
                times[j1 + k] = (heard[i1 + k][0], heard[i1 + k][1])
        elif tag == "replace":   # same stretch of singing, other words: share its time
            a, b = heard[i1][0], heard[i2 - 1][1]
            step = (b - a) / (j2 - j1)
            for k in range(j2 - j1):
                times[j1 + k] = (a + k * step, a + (k + 1) * step)
    # words with no heard counterpart: spread between the neighbours that have a time
    i = 0
    while i < len(mine):
        if times[i] is not None:
            i += 1
            continue
        j = i
        while j < len(mine) and times[j] is None:
            j += 1
        a = times[i - 1][1] if i > 0 else (times[j][0] - 0.3 * (j - i) if j < len(mine) else 0.0)
        b = times[j][0] if j < len(mine) else a + 0.3 * (j - i)
        a, b = max(0.0, a), max(a + 0.05 * (j - i), b)
        step = (b - a) / (j - i)
        for k in range(j - i):
            times[i + k] = (a + k * step, a + (k + 1) * step)
        i = j
    words = [[round(s, 3), round(e, 3), w] for (s, e), w in zip(times, mine)]
    return {**lyr, "words": words, "source": "typed"}


# ---------------------------------------------------------------------------------- words -> notes

def split_at_words(notes: list, words: list, edge: float = 0.2) -> list:
    """Melody notes ([onset s, offset s, midi, vel, ...]) cut where a heard word starts well inside one
    that already carries the word before it. A singer repeating a pitch on new words ("the avalanche
    drops") often reaches the transcriber as one long note; the word's own start is the missing note.
    Whisper's word times are good to a tenth of a second or two, hence the margins."""
    starts = sorted(w[0] for w in words)
    out = []
    for n in notes:
        a = n[0]
        for c in starts:
            if not (a + edge < c < n[1] - edge):
                continue
            if not any(a - 0.3 <= s <= c - edge for s in starts):   # this note's own word
                continue
            out.append([a, c, *n[2:]])
            a = c
        out.append([a, n[1], *n[2:]])
    return out


# ---------------------------------------------------------------------------------- syllables -> notes

_dicts: dict = {}


def syllables(word: str, lang: str = "en") -> list[str]:
    """'tomorrow,' -> ['to', 'mor', 'row,'] (hyphenation points, close to sung syllables); punctuation and a contraction ('s, 'd) stay with the last
    syllable."""
    try:
        import pyphen
    except ImportError:
        return [word]
    if lang not in _dicts:
        code = next((c for c in pyphen.LANGUAGES if c.split("_")[0] == lang), None)
        _dicts[lang] = pyphen.Pyphen(lang=code or "en_US")
    m = re.match(r"^(\W*)(\w+)(.*)$", word)
    if not m or len(m.group(2)) < 4:
        return [word]
    lead, core, tail = m.groups()
    parts = [p for p in _dicts[lang].inserted(core, hyphen="\x00").split("\x00") if p] or [core]
    parts[0] = lead + parts[0]
    parts[-1] += tail
    return parts


def attach(events: list, words: list[tuple[float, float, str]], lang: str = "en") -> None:
    """Set ev.lyric = (text, syllabic) on the melody events (beats). words: (start beat, end beat, word)."""
    evs = sorted((e for e in events if e.pitches), key=lambda e: e.start)
    for e in evs:
        e.lyric = None
    starts = [float(e.start) for e in evs]
    ends = [float(e.end) for e in evs]
    ptr, last = 0, None
    for ws, we, word in words:
        # notes that start while the word is sung (a little early is fine: singers anticipate)
        idx = [i for i in range(ptr, len(evs)) if ws - 0.3 <= starts[i] < max(we - 0.1, ws + 0.2)]
        if not idx:   # a note already sounding when the word starts, not yet sung on
            idx = [i for i in range(ptr, len(evs)) if starts[i] <= ws < ends[i]][:1]
        if not idx:
            if last is not None and ws - ends[last] < 2.0:
                t, syl = evs[last].lyric
                evs[last].lyric = (f"{t} {word}" if syl in ("single", "end") else t + word, syl)
            continue
        syl = syllables(word, lang)
        k, m = len(syl), len(idx)
        if k > m:            # more syllables than notes: the last note takes the rest
            syl = syl[:m - 1] + ["".join(syl[m - 1:])]
            k = m
        for n, i in enumerate(idx[:k]):
            kind = "single" if k == 1 else "begin" if n == 0 else "end" if n == k - 1 else "middle"
            evs[i].lyric = (syl[n], kind)
        last = idx[k - 1]
        ptr = last + 1
    _spread(evs)


def _spread(evs: list) -> None:
    """A note holding several words ("passed a life") hands the later ones to the notes after it that
    have no syllable of their own (a held or repeated note), one word each, so words don't pile up."""
    i = 0
    while i < len(evs):
        lyr = evs[i].lyric
        if not lyr or " " not in lyr[0]:
            i += 1
            continue
        free = []
        j = i + 1
        while j < len(evs) and evs[j].lyric is None and len(free) < lyr[0].count(" "):
            free.append(j)
            j += 1
        if free:
            parts = lyr[0].split(" ")
            keep = len(parts) - len(free)
            evs[i].lyric = (" ".join(parts[:keep]), lyr[1])
            for n, f in enumerate(free):
                evs[f].lyric = (parts[keep + n], "single")
        i = max(j, i + 1)
