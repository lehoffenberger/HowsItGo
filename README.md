# HowsItGo?

*"How's it go?"* — play it a song and it shows you how it goes.

Turn a recording into sheet music at four difficulty levels — **Easy, Medium, Hard, Master** —
with separate **melody, piano/chords, bass and drum** parts and the **lyrics** under the tune, then practice
with a player that highlights notes as they play, changes speed, loops bars, transposes, and lets you
show/mute/solo each part.

It also detects **polyrhythms**: triplets in one part against straight 8ths/16ths in another (3:2, 3:4…),
and cross-rhythm groupings inside a part (dotted-8th "4 against 3", dotted-quarter "2 against 3", hemiola).

![pipeline](docs/pipeline.svg)

## Quick start

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt          # core: signal processing + notation + web app
.venv/bin/pip install -r requirements-ml.txt       # optional ML models (better quality, ~1 GB;
                                                   # the singing model, ~180 MB, downloads on first use)
.venv/bin/python server.py                         # open http://127.0.0.1:8000
```

Then **Tune in a song** → upload a file or voice memo, paste a YouTube (or other) link, or record from
the microphone.

For voice memos and links, install the converters: `brew install ffmpeg deno`. ffmpeg reads any format
(`.m4a` voice memos, `.aac`, `.ogg`, `.webm`, video files…). [yt-dlp](https://github.com/yt-dlp/yt-dlp)
(in `requirements.txt`) fetches audio from YouTube and most video/audio sites; it needs deno for YouTube.
Links are limited to 15 minutes. Only use audio you have the right to download.

**When YouTube refuses** (its "confirm you're not a bot" check comes and goes), the failed link offers
**Get the MP3 from noTube ↗**, which opens [noTube](https://notube.net)'s converter with the video filled in.
You download the MP3 there yourself; HowsItGo never drives that site (its terms forbid robots). On the Mac,
the page then watches `~/Downloads` and starts transcribing the new audio file by itself (the first time,
macOS may ask to let HowsItGo read Downloads). On the phone, upload the downloaded file on the File tab.

If the server stops while songs are being transcribed, they start again from the beginning the next time
it starts.

### A Mac app instead of the terminal

```bash
tools/make_mac_app.sh        # makes ~/Applications/HowsItGo.app (drag it to the Dock)
```

Click **HowsItGo** to start the server (in phone mode) and open the page. Click it again while it runs to
open the page or **Stop server**. The first time, macOS may ask to let it use the folder the project is in
(for example Desktop): allow it. The server keeps running after you close the page and logs to
`out/server.log`. `tools/server_ctl.sh start|stop|status` does the same from a terminal. On the Mac, the
**Phone** button in the top bar shows the QR codes for your phone.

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

The Mac does the transcription, so it must be on and running the server.

**Away from home.** Put the Mac and the phone on [Tailscale](https://tailscale.com) (free for personal use;
sign in to the same account on both), then once on the Mac:

```bash
tailscale serve --bg http://127.0.0.1:8000   # first time: it links to a page to allow Serve for your account
```

That gives the Mac a private address like `https://<mac>.<tailnet>.ts.net` that only your own devices can
open. `server.py --phone` finds it and prints a second QR code for it. Requests that come in through it still
need the access key. Because the address is HTTPS, **Record** and **Live key** can use the phone's microphone
there. To stop it: `tailscale serve --https=443 off`.

### Sounds, themes and PDF

- **Sounds**: each part has its own sound picker in **Mixer**: synth lead, grand piano (sampled), electric
  piano, flute, strings, vibraphone, organ, warm pad, strummed guitar, synth/electric/upright bass, and studio,
  808 or brushes drum kits. All are levelled to the same loudness. **Room** adds dry, studio or hall reverb.
- **Light and dark mode**: the sun/moon button in the top bar. It follows the system setting until you pick one.
- **PDF**: **PDF ↓** (top bar, or **Export** in the side panel) engraves the current level with the parts that
  are shown, on US Letter or A4, as a vector PDF. It is made in the browser, so it works on the phone too.

- **Deleting a transcription**: the trash button next to the song list (or **Delete this transcription…**
  at the bottom of the side panel, which is where it lives on the phone). A failed job has a **Remove**
  button in the Tune-in dialog. Transcriptions live in `library/<id>/`.

Third-party files in `static/vendor` and their licenses are listed in
[static/vendor/NOTICE.md](static/vendor/NOTICE.md).

### Time signature and bar lines

Meters are detected as 4/4, 3/4, 6/8 or 12/8 (2/4 and 9/8 can be chosen by hand). If the bar lines are
off, the **Time & bars** panel fixes it in a couple of seconds without re-analysing: pick another time
signature, or nudge every bar line an 8th note earlier or later (**Reset** goes back to what was detected).
Chords are re-read on the new beats. The same from the command line: `cli.py rebar out/song --meter 6/8`.

### Key and "Keep notes in key"

The **Key** panel shows the detected key; pick another one if it's wrong. **Keep notes in key** pulls stray
notes into the key: a tune or bass note that lands outside it is moved to the neighbouring scale note it
most likely meant (preferring a note of the chord playing at the time), stray accompaniment notes are
dropped, and chord names are chosen from the key's own chords. It is on by default, because voice memos and
pop songs are nearly always diatonic and an out-of-key note in them is usually a pitch-tracking slip or a
singer between two notes. It turns itself off when a reliable accompaniment transcription uses notes
outside the key on purpose (more than 12% of its sound: ragtime, jazz, band arrangements with passing
chords). Even when on, a line's own recurring chromatic note is kept: a blues ♭3, or a raised 4th the tune
keeps coming back to. (Slips are scattered over many notes; a song's own chromatic note keeps returning.)
Changing the key or the switch rebuilds the scores in a couple of seconds, without re-analysing.

### Piano part: played, block chords or arpeggios

A transcribed strummed guitar is mostly noise on paper, so the **Piano part** panel can write the
accompaniment from the chord names instead: **Block** (chords struck on the bar or half bar, root in the
left hand) or **Arpeggio** (broken chords in the left hand in 8th notes: root-3rd-5th-octave-5th-3rd in
6/8, root-5th-octave-5th in 4/4; quarter notes on Easy in simple time). **Played** keeps the transcribed
notes. **Auto** (the default) gives block chords on Easy, arpeggios on Medium and Hard, and the notes as
played on Master; for a song that uses notes outside its key on purpose (see above) Medium and Hard keep the
notes as played.

The transcribed piano part leaves out blips above the treble staff (from G5) that are an overtone of a
chord still ringing: short notes, an octave or more above everything else sounding, that the note finder
hears in a bright attack. On *Avalanche* that removes 23 notes up to D♯7 that sat on ledger lines high over
the right hand, and 4 on *Lost in the Ocean*.

Block chords and arpeggios are fitted under the written melody so they don't grate against it: a chord
tone a half step (or a minor 9th) from a tune note sounding with it, F against the tune's E, is swapped for
another chord tone, and over a treble tune nothing is voiced at or above the tune. (A low, bass-clef tune is
accompanied from above, the way a guitar would.) Across the library this removes every arpeggio clash and
all but a few passing-note rubs under held block chords.

### Drums: played, groove or off

The **Drums** panel writes **Played** (the hits heard), **Groove** (in each 8-bar section, the hits that come
back in at least half of its bars, so fills and stray detections drop out; on Easy only the hits on the
beat), or **Off**. For a song without drums, Groove adds a plain beat for the meter wherever there are
chords: kick on 1 (and 3), snare on the backbeats, hi-hat 8ths; kick on 1 and snare on 4 in 6/8; kick on 1
and snare on 2 and 3 in 3/4. **Auto** gives the groove up to Hard, the hits on Master, and no drums for a
drumless song.

### Lead sheet

**View → Lead sheet** shows only the melody with chord names above it, the usual way songs are written for
singers and players who make up their own accompaniment. The other parts keep playing as a backing track,
and the PDF of this view is the lead sheet.

### Lyrics

New songs with a sung melody get their lyrics: [Whisper](https://github.com/openai/whisper) (large-v3-turbo,
through [faster-whisper](https://github.com/SYSTRAN/faster-whisper)) listens to the separated vocal track for
the words and when each is sung, [pyphen](https://github.com/Kozea/Pyphen) splits them into syllables, and
each syllable goes under the melody note sung with it. For songs made before, **Lyrics → Find lyrics** does
the same (a minute or two; the first time also downloads the ~1.6 GB model). **Show lyrics** hides or shows
them in the score, the lead sheet and the PDF.

Sung words are harder to hear than speech, so check them: **Edit** opens the words as text to fix or to
replace with the real lyrics. Words that match what was heard keep its timing; the rest share the time
between them. **Use the heard words** goes back.

The words also find notes the melody transcription merged: a singer repeating a pitch on a new word
("…the avalanche *drops*") often comes out as one long note. Where a heard word starts well inside a note
that already carries the word before it, the note is split there. On *Avalanche* that restores 13 notes; on
*Lost in the Ocean* it changes the melody's scores within noise (see Accuracy).

Medium and Easy write fewer notes than a fast singer sings syllables, so there several words can share a
note.

### Transpose

**Key → Transpose** writes and plays the whole song up to six semitones higher or lower, to suit a voice or
an instrument (the menu names the key it lands in). Chord names, the key signature and every part move
together; generated piano and bass parts stay in their usual range.

### Live key & chords

**Live key ↗** in the top bar (or `/listen`) listens through the microphone and shows the key after a few
seconds and the chords as they change, with Roman numerals, on the tonal-field dial. You can also drop a
recording on it to read its key and chord list in a second or two. It runs entirely in the browser:
nothing is uploaded, and it works without the transcription models. Browsers allow the microphone only on
`localhost` or HTTPS, so on the phone over plain Wi-Fi use the file drop, or open the Tailscale HTTPS address (see *On your phone*).

How it listens: 1/3-second FFT frames, ten a second; spectral peaks, corrected for the recording's tuning,
fold into a 12-tone chroma (when one voice or instrument is alone, only its fundamental counts, so a sung
note's overtones don't pull the key towards the dominant). The key is the best Krumhansl–Schmuckler
profile for the harmony heard so far; the chord is the best of the transcriber's chord templates over the
last ~0.3 s, with the bass favouring the root, and it must win twice in a row before the display changes.

### Design

The player is styled as a radio tuned to a tonal field: each part has its own level meter in the mixer,
speed is a tuning dial, and the **Tonal field** panel is a circle of
fifths (major outer ring, relative minors inside) whose needle swings to the current chord. Node size
shows how much of the piece sits on each chord, and the shaded wedge is the home key's region.

Command line:

```bash
.venv/bin/python cli.py transcribe song.mp3 -o out/song           # writes 3 MusicXML files + score.json
.venv/bin/python cli.py transcribe song.mp3 --engine classic       # pure DSP, no ML models
.venv/bin/python cli.py transcribe ballad.wav --meter 6/8          # override time-signature detection
.venv/bin/python cli.py rebuild out/song                           # re-arrange levels without re-analysing
.venv/bin/python cli.py rebar out/song --shift 1                   # move the bar lines an 8th later
```

The MusicXML files open in MuseScore, Finale, Sibelius, Dorico, etc.

## How it works

1. **Source separation** – [Demucs](https://github.com/facebookresearch/demucs) splits the mix into drums /
   bass / vocals / other. Classic fallback: harmonic–percussive separation (median filtering of the STFT).
2. **Melody** – sung notes from the vocal stem with [GAME](https://github.com/openvpi/GAME) (openvpi's
   Generative Adaptive MIDI Extractor, an ONNX model trained to turn singing into notes, run on the CPU),
   then put in tune phrase by phrase: each phrase is shifted by the amount (up to 0.8 semitone) that puts
   its notes on the key's scale, so a singer drifting flat or sharp doesn't round to the wrong notes.
   GAME tells quick runs from scoops and splits repeated syllables far better than hand-written rules
   (see Accuracy). The model is downloaded on first use to `~/.cache/howsitgo` (`$HOWSITGO_MODELS`
   to change it); without it, or if it fails, the earlier method is used: pitch tracking on the vocal
   stem ([CREPE](https://github.com/maxrdz/torchcrepe), or pYIN), then a note-level autotune turns the f0 curve into notes: a Viterbi decoder over semitones where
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
6. **Beat grid and meter** – beat tracking and gap repair, then the 8th-note pulse (the tracked beat split in
   two or three, or the tracked beat itself when it is that fast, judged from onsets between beats and from how
   the tune and bass split a beat: long-short is compound, even is simple). The beat is the grouping of 8ths,
   in twos (simple: 2/4, 3/4, 4/4) or threes (compound: 6/8, 12/8), whose accents line up best: kick and snare
   hits, bass attacks, long notes and chord changes. A 6/8 ballad's kick on 1 and snare on 4 groups in threes;
   a rock beat's kick on 1 and 3 and snare on 2 and 4 groups in twos. Bars and downbeats come from low-end
   attacks and harmonic change, then a **phase calibration** shifts the grid onto the actual attacks.
7. **Key & chords** – Krumhansl–Schmuckler key profiles; beat-synchronous chroma matched against
   major, minor and dominant-7th templates, plus a low-register chroma (C1–B2, bass and accompaniment) that
   favours the chord whose root is the bass note, smoothed by a Viterbi HMM that prefers changes on downbeats.
   maj7, m7, dim and sus4 are added afterwards where a decided chord's own chroma clearly has the extra note:
   offered to the decoder, they let Fmaj7 take Am's bars and Dm7 take F's.
8. **Quantization with tuplets** – for every beat of every part, choose the subdivision (1, 2, 4 or
   triplet 3, 6, or quarter-note triplets over 2 beats; in compound time 3 and 6 are plain 8ths and 16ths and
   duplets are the exception, written as dotted notes) minimising timing error (in ms) + a complexity cost.
   This per-part, per-beat choice is what makes polyrhythms representable — and detectable.
   The timing error is measured against the part's own **timing looseness**: how widely its onsets
   spread around the grid points (a mixture fit, typically 25–35 ms for a band, ~100 ms for loose
   a cappella singing). Subdivisions finer than about two of those widths aren't offered, so a singer
   wandering ±90 ms around the beat is written in quarters and 8ths, not dotted-8th-and-16th figures.
9. **Arranging the levels** (all from one analysis):

| | Rhythm grid | Melody and bass | Piano | Drums |
|---|---|---|---|---|
| **Master** | 16ths, triplets, sextuplets | every note (flickers under ~1/8 beat folded in) | transcribed voicings (up to 5+4 notes) | full kit, ghost notes, crashes |
| **Hard** | 16ths, 8th-note triplets | notes shorter than a 16th folded into neighbours | transcribed, max 3+2 notes (or arpeggios) | groove; no ghost notes |
| **Medium** | 8ths (no 16ths or triplets) | notes shorter than an 8th folded into neighbours | arpeggios in 8ths, or transcribed max 3+2 | groove in 8ths |
| **Easy** | 8ths | notes shorter than an 8th folded into neighbours; leaps folded back | generated triads + root, struck each bar | groove on the beats, crashes on downbeats |

Simplifying keeps the tune: a short note is merged with its neighbour and the more important of the two
pitches survives at its own place in the bar (importance = metric position + length + loudness + "is it a
chord tone"), so runs become 8ths on the beat and grace notes disappear without moving the downbeat.
Swing is detected and written as straight 8ths with a *Swing* marking below Master (the player swings them back).

10. **Engraving** – music21 → MusicXML (events split at bar lines and tuplet boundaries, rests aligned);
    the player renders with [Verovio](https://www.verovio.org) and plays with [Tone.js](https://tonejs.github.io).

## Accuracy

`tests/make_test_song.py` synthesizes a 16-bar song with known notes (including a 3:2 triplet passage);
`tests/evaluate.py` scores a transcription against it. On that song (ML engine, Master level):

| | F1 |
|---|---|
| Melody (onset ±0.07 beat + exact pitch) | 0.98 |
| Bass | 0.93 |
| Kick / snare / hi-hat | 1.00 / 0.81 / 0.92 (Hard's groove: 1.00 / 1.00 / 0.97) |
| Chords (per beat) | 1.00 |
| Tempo, meter, key, polyrhythm (bars 9–10, 3:2) | all correct |

`tests/make_meter_songs.py` adds songs in 6/8 (with and without drums), 3/4 and 12/8. Meter and bar lines
come out right for all of them, and for the real 6/8 and 4/4 recordings tried so far.

```bash
.venv/bin/python tests/make_test_song.py tests/data/test_song
.venv/bin/python cli.py transcribe tests/data/test_song.wav -o out/test_song
.venv/bin/python tests/evaluate.py out/test_song tests/data/test_song.truth.json
```

Synthetic audio is much easier than real recordings. Expect good results on solo instruments and clear
mixes, and a Master score that needs some hand-correction on dense full-band mixes.

On a real song, *Lost in the Ocean* (bars 5–17, scored against a published piano cover's melody, which
irons out some of the singer's anticipations, so 1.00 isn't reachable), the written Master melody:

| Note finder | notes (of 63) | pitch sequence | onset F1 (±1 8th) | note F1 (onset + pitch) |
|---|---|---|---|---|
| CREPE + rule-based segmenter | 49 | 0.59 | 0.75 | 0.46 |
| [SOME](https://github.com/openvpi/SOME) + key retuning | 79 | 0.59 | 0.80 | 0.59 |
| [ROSVOT](https://github.com/RickyL-2000/ROSVOT) | 71 | 0.57 | 0.82 | 0.54 |
| **GAME (medium) + key retuning** (used) | 62 | 0.73 | 0.88 | 0.61 |

Chords on *Lost in the Ocean* (all 141 bars, against the piano cover's left hand): 0.69 of the time right
(0.62 before the bass-register evidence and the smaller chord vocabulary). The cover reharmonizes some
passages (at bars 129–139 the recording plays C–Am–F–G where the cover writes F–C–Am–G); counting the
recording's own chords in the 35 bars where it clearly spells a different triad, the app is right 0.93 of the
time (0.84 before).

Splitting held notes where a heard word starts (see Lyrics) on the same bars: 64 notes, pitch sequence 0.70,
onset F1 0.87, note F1 0.60 on Master (0.73 / 0.86 / 0.62 without); 0.54 / 0.73 / 0.59 on Medium (0.52 /
0.70 / 0.58). Within noise for this song, whose melody errors are not merged repeats.

A trained chord model, [BTC](https://github.com/jayg996/BTC-ISMIR19), was tried on the same song: 0.71 against
the cover and 0.95 against the recording's own chords (0.69 / 0.93 built in), about three bars in 141, so it
isn't used.

On the a cappella *Twinkle Twinkle* the written tune matches the textbook melody 0.72 (Master) to 0.73
(Easy), up from 0.68–0.69. GAME's sampling is slightly random, so a re-run can differ by a note or two.

`tests/vocal_check.py` synthesizes a sung line with vibrato, scoops, slides, drift and consonants and scores
the note segmenter on it (F1 1.00, 27 of 27 notes; the previous hysteresis segmenter found 66 notes).

## Limitations / next steps

- Toms, rides and open hi-hats are folded into kick/snare/hat/crash.
- Chords for unaccompanied singing are read from the voice alone; a lead sheet for a cappella would need
  chords implied by the tune (a harmonization), which isn't done yet. Key changes within a song aren't
  followed (one key per song), which muddles the chords of a song that modulates.
- Meter detection covers 2/4, 3/4, 4/4, 6/8 and 12/8 (5/4, 7/8 and other odd meters are not detected or
  offered); a song that could be heard either way, like a 6/8 ballad strummed in even quarters, may need
  the **Time & bars** fix. A pickup before bar 1 is written as a mostly empty first bar. Tempo changes are
  followed by the beat grid but written as one tempo.
- Quintuplets and other non-triplet tuplets are not notated.
- Loosely sung a cappella is hard: on the public-domain *Twinkle Twinkle* recording the notes match the
  tune about three-quarters of the way (scored against the textbook melody, which the singer doesn't
  always hit, and repeated notes sung without a consonant between them, like "how I", can merge).
- Singers often come in a little ahead of the beat; the score writes that as heard (early), where a
  hand-made arrangement would usually straighten it onto the beat.
- No in-app editing of the transcription yet; the player cannot yet play the original recording in sync.
- Transcription runs on the Mac (Demucs, GAME and Basic Pitch are too heavy for a phone).
