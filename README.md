# HowsItGo?

*"How's it go?"* — play it a song and it shows you how it goes.

Turn a recording into sheet music at three difficulty levels — **Easy, Medium, Hard** —
with separate **melody, piano/chords, bass and drum** parts, then practice with a player that highlights
notes as they play, changes speed, loops bars, and lets you show/mute/solo each part.

It also detects **polyrhythms**: triplets in one part against straight 8ths/16ths in another (3:2, 3:4…),
and cross-rhythm groupings inside a part (dotted-8th "4 against 3", dotted-quarter "2 against 3", hemiola).

![pipeline](docs/pipeline.svg)

## Quick start

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt          # core: signal processing + notation + web app
.venv/bin/pip install -r requirements-ml.txt       # optional ML models (better quality, ~1 GB)
.venv/bin/python server.py                         # open http://127.0.0.1:8000
```

Then **Tune in a song** → upload a file or voice memo, paste a YouTube (or other) link, or record from
the microphone.

For voice memos and links, install the converters: `brew install ffmpeg deno`. ffmpeg reads any format
(`.m4a` voice memos, `.aac`, `.ogg`, `.webm`, video files…). [yt-dlp](https://github.com/yt-dlp/yt-dlp)
(in `requirements.txt`) fetches audio from YouTube and most video/audio sites; it needs deno for YouTube.
Links are limited to 15 minutes. Only use audio you have the right to download.

### On your phone

```bash
.venv/bin/python server.py --phone      # listens on your Wi-Fi network and prints a QR code
```

1. Scan the QR code with the phone (same Wi-Fi as the Mac). The link carries a private access key, which
   is stored in `.access_key` and remembered by the phone's browser. Without it the server answers 401.
2. In Safari: **Share → Add to Home Screen**. HowsItGo? opens full screen like an app.
3. To transcribe a voice memo: in Voice Memos, **Share → Save to Files**, then upload it in HowsItGo?.
   Browsers allow microphone recording only on `localhost` or HTTPS, so **Record** is disabled over plain
   Wi-Fi http.

The Mac does the transcription, so it must be on and running the server. To use it away from home, put
both devices on [Tailscale](https://tailscale.com) and run `tailscale serve 8000` for an HTTPS address
(which also enables in-app recording).

### Sounds, themes and PDF

- **Sounds**: each part has its own sound picker in **Channels**: synth lead, grand piano (sampled), electric
  piano, flute, strings, vibraphone, organ, warm pad, strummed guitar, synth/electric/upright bass, and studio,
  808 or brushes drum kits. All are levelled to the same loudness. **Room** adds dry, studio or hall reverb.
- **Light and dark mode**: the sun/moon button in the top bar. It follows the system setting until you pick one.
- **PDF**: **PDF ↓** (top bar, or **Export** in the side panel) engraves the current level with the parts that
  are shown, on US Letter or A4, as a vector PDF. It is made in the browser, so it works on the phone too.

Third-party files in `static/vendor` and their licenses are listed in
[static/vendor/NOTICE.md](static/vendor/NOTICE.md).

### Design

The player is styled as a radio tuned to a tonal field: the difficulty levels are bands, each part is a
channel with its own level meter, speed is a tuning dial, and the **Tonal field** panel is a circle of
fifths (major outer ring, relative minors inside) whose needle swings to the current chord. Node size
shows how much of the piece sits on each chord, and the shaded wedge is the home key's region.

Command line:

```bash
.venv/bin/python cli.py transcribe song.mp3 -o out/song           # writes 5 MusicXML files + score.json
.venv/bin/python cli.py transcribe song.mp3 --engine classic       # pure DSP, no ML models
.venv/bin/python cli.py transcribe waltz.wav --meter 3             # override time-signature detection
.venv/bin/python cli.py rebuild out/song                           # re-arrange levels without re-analysing
```

The MusicXML files open in MuseScore, Finale, Sibelius, Dorico, etc.

## How it works

1. **Source separation** – [Demucs](https://github.com/facebookresearch/demucs) splits the mix into drums /
   bass / vocals / other. Classic fallback: harmonic–percussive separation (median filtering of the STFT).
2. **Melody** – pitch tracking on the vocal stem ([CREPE](https://github.com/maxrdz/torchcrepe), or pYIN),
   then a note-level autotune turns the f0 curve into notes: a Viterbi decoder over semitones where
   changing note costs about a fifth of a beat of being a semitone off, so vibrato, scoops, slides and
   drift are absorbed into the held note, and notes sung between two semitones lean towards the key.
   Repeated syllables on one pitch are split at consonant gaps and onsets with an energy dip.
   Instrumental tracks use the top line of the polyphonic transcription, with overtone "ghost notes" removed.
3. **Chords / accompaniment** – [Basic Pitch](https://github.com/spotify/basic-pitch) polyphonic notes.
   Classic fallback: constant-Q transform + harmonic summation with iterative harmonic subtraction.
4. **Bass** – pitch tracking on the bass stem, segmented the same way.
5. **Drums** – semi-adaptive NMF: the drum spectrogram is factored into kick / snare / hi-hat templates that
   adapt to the kit, plus free components that absorb bleed. Peaks of each activation row are hits;
   their height gives velocity (ghost notes vs accents); slow decay on the hat row = crash.
6. **Beat grid** – beat tracking, gap repair, meter (3 vs 4) and downbeat phase from low-frequency onsets +
   harmonic change, then a **phase calibration** that shifts the grid onto the actual attacks.
7. **Key & chords** – Krumhansl–Schmuckler key profiles; beat-synchronous chroma matched against
   maj/min/7/maj7/m7/dim/sus4 templates, smoothed by a Viterbi HMM that prefers changes on downbeats.
8. **Quantization with tuplets** – for every beat of every part, choose the subdivision (1, 2, 4 or
   triplet 3, 6, or quarter-note triplets over 2 beats) minimising timing error (in ms) + a complexity cost.
   This per-part, per-beat choice is what makes polyrhythms representable — and detectable.
9. **Arranging the levels** (all from one analysis):

| | Rhythm grid | Melody | Piano | Bass | Drums |
|---|---|---|---|---|---|
| | Rhythm grid | Melody and bass | Piano | Drums |
|---|---|---|---|---|
| **Hard** | 16ths, triplets, sextuplets | every note (flickers under ~1/8 beat folded in) | transcribed voicings (up to 5+4 notes) | full kit, ghost notes, crashes |
| **Medium** | 16ths, 8th-note triplets | notes shorter than a 16th folded into neighbours | transcribed, max 3+2 notes | no ghost notes |
| **Easy** | 8ths | notes shorter than an 8th folded into neighbours | generated triads + root, struck each bar | no ghost notes, crashes on downbeats |

Simplifying keeps the tune: a short note is merged with its neighbour and the more important of the two
pitches survives at its own place in the bar (importance = metric position + length + loudness + "is it a
chord tone"), so runs become 8ths on the beat and grace notes disappear without moving the downbeat.
Swing is detected and written as straight 8ths with a *Swing* marking below Hard (the player swings them back).

10. **Engraving** – music21 → MusicXML (events split at bar lines and tuplet boundaries, rests aligned);
    the player renders with [Verovio](https://www.verovio.org) and plays with [Tone.js](https://tonejs.github.io).

## Accuracy

`tests/make_test_song.py` synthesizes a 16-bar song with known notes (including a 3:2 triplet passage);
`tests/evaluate.py` scores a transcription against it. On that song (ML engine, Hard level):

| | F1 |
|---|---|
| Melody (onset ±0.07 beat + exact pitch) | 0.98 |
| Bass | 0.95 |
| Kick / snare / hi-hat | 1.00 / 0.81 / 0.92 |
| Chords (per beat) | 1.00 |
| Tempo, meter, key, polyrhythm (bars 9–10, 3:2) | all correct |

```bash
.venv/bin/python tests/make_test_song.py tests/data/test_song
.venv/bin/python cli.py transcribe tests/data/test_song.wav -o out/test_song
.venv/bin/python tests/evaluate.py out/test_song tests/data/test_song.truth.json
```

Synthetic audio is much easier than real recordings. Expect good results on solo instruments and clear
mixes, and a Hard score that needs some hand-correction on dense full-band mixes.

`tests/vocal_check.py` synthesizes a sung line with vibrato, scoops, slides, drift and consonants and scores
the note segmenter on it (F1 1.00, 27 of 27 notes; the previous hysteresis segmenter found 66 notes).

## Limitations / next steps

- Toms, rides and open hi-hats are folded into kick/snare/hat/crash.
- Meter detection chooses 4/4 vs 3/4 only (6/8 and odd meters → use `--meter` or edit); tempo changes are
  followed by the beat grid but written as one tempo.
- Quintuplets and other non-triplet tuplets are not notated.
- No in-app editing of the transcription yet; the player cannot yet play the original recording in sync.
- Transcription runs on the Mac (Demucs, CREPE and Basic Pitch are too heavy for a phone).
