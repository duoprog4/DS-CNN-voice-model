# Generating Data — "banana bread" key-phrase detector

How to build the dataset for a speaker-dependent "banana bread" detector on the XIAO ESP32S3 Sense.

## The Phrase

- Canonical phrase: **"banana bread"** — both words, natural connected speech, no pause between them
- Why it works: four syllables, roughly 0.7–1.0 s, clear `/b/` onset and `/d/` ending, stable stress (ba-NAN-a bread)
- Spelling in docs/labels: "banana bread"; use `banana_bread` in file names if needed
- Do **not** train variants like "banana" or "bread" alone as positives — they belong in `near_miss`

## Buckets

### Positives — `positive`

- ~30–40 repetitions per session, 5+ sessions
- Vary per session and within a session:
  - Distance: ~10 cm, ~30 cm, ~1 m
  - Style: normal, quieter, louder, faster, slower
  - Noise: quiet room, TV/radio, fan, wind
  - Time of day / room (kitchen, living room, bedroom)
- Say the phrase naturally; do not over-articulate. Include occasional relaxed/slurred productions ("bananabread")
- Never record all positives in one sitting — session overfitting is the main failure mode

### Owner negatives — `own_neg`

- You saying other sentences, numbers, names, dates, shopping lists
- Include sentences that contain "banana" or "bread" separately — these are the hardest owner negatives
- 40–60 clips per session; same mic and room as positives

### Other speakers — `other_neg`

- 2–3 other people, ideally saying:
  - "banana bread" (hard negative — must **not** trigger)
  - other sentences containing "banana" / "bread"
  - unrelated speech
- 20–30 clips per person per sitting
- Public speech (LibriSpeech/VCTK) as bulk negatives; split by speaker ID

### Noise — `noise`

- ESC-50 / FSD50K clips, room tone, TV/YouTube audio, wind, dishes, music
- 500–1,000 clips; training samples 1.2 s windows from them

### Near-misses — `near_miss`

- "banana" alone
- "bread" alone
- "banana split", "banana peel", "banana smoothie"
- "garlic bread", "bread and butter", "buy some bread"
- "banana ... bread" with a long pause between words (not the phrase as deployed)
- "bandana bread", "banana bed", "banana bred" (phonetic neighbours)
- First half only ("banana br—") and second half only ("—nana bread")
- 10–20 per session; say them with the same mic/distance as positives

## Recording Protocol

- The firmware streams **continuous** audio in 3 s frames: its silence detection only fires when the mic stops returning samples, which never happens with a live PDM stream. Frames are cut at arbitrary points, so a phrase can straddle two files
- Record one long take per session and segment it on the host (stitch frames, then split on energy) instead of relying on pauses
- Pause 1–2 s between repetitions anyway — it makes segmentation reliable
- Speak at a normal level; avoid shouting into the mic (clipping) and avoid whispering (poor SNR)
- Aim for peaks roughly −20 to −6 dBFS; `tools/trim_clips.py` warns on clipping and very quiet clips
- Measured room noise floor is about −47 dBFS RMS. The first pilot take peaked at only −27 dBFS — too quiet; move closer or speak up
- Keep sessions short (10–15 min) so voice/style drift is captured naturally across days

## Layout

```
data/
  raw/
    session_01/          # capture_serial.py output, one WAV per ~3 s frame
    session_02/
    ...
    neg_01/
  kws/
    positive/
    own_neg/
    other_neg/
    noise/
    near_miss/
    manifest.csv          # file,label,session,samples
```

`data/` is gitignored — recordings never get committed.

## Segmenting and Labelling

Raw frames are continuous 3 s slices, so segment a session into one clip per phrase:

```powershell
python tools\segment_utterances.py --in data\raw\session_01 --out data\kws\positive --label positive --session session_01 --dry-run
python tools\segment_utterances.py --in data\raw\session_01 --out data\kws\positive --label positive --session session_01
python tools\segment_utterances.py --in data\raw\neg_01 --out data\kws\own_neg --label own_neg --session neg_01
```

- Run `--dry-run` first to see how many utterances were found before writing anything
- Defaults: split on 600 ms of quiet, ignore bursts under 200 ms, pad 150 ms each side, center-pad to 1.2 s
- Output names are `{session}_utt_001.wav`, so clips from different sessions never collide
- Manifest rows (`file,label,session,samples`) are appended to `data/kws/<bucket>/manifest.csv`
- A noisy room (TV, fan) can merge everything into one long clip: raise `--threshold-db` (e.g. -30) or watch for the `<-- over --max-ms` warning
- Clips whose speech is shorter than `--min-phrase-ms` (500 ms) are flagged as possible fragments — listen to them before training, especially in `positive`
- `capture_serial.py` writes `capture_status.txt` in each raw session. If it reports dropped frames the stitched stream has gaps, and segmentation refuses to run unless you pass `--allow-gaps`; sessions recorded before that file existed only get a warning
- Clips that are already single phrases can go straight through `tools/trim_clips.py` instead
- Re-running skips existing outputs; `--overwrite` rewrites them and replaces their manifest rows instead of duplicating them

## Session Plan

1. **Pilot (today):** one session, ~20 positives + ~20 own negatives. Listen to the WAVs, check levels, run the trim tool. Fix mic/placement issues before scaling.
2. **Sessions 2–5:** 30–40 positives each on different days, rooms, and distances.
3. **Impostors:** 2–3 other people, including each saying "banana bread" 10–20 times.
4. **Bulk negatives:** download LibriSpeech/VCTK + ESC-50/FSD50K, preprocess identically.
5. **Near-misses:** record the list above in one or two short sessions.

## Before Training

- [ ] ≥ 100 positives from 5+ sessions
- [ ] ≥ 200 owner negatives, including "banana"/"bread" sentences
- [ ] ≥ 2 other speakers saying the phrase (hard negatives)
- [ ] ≥ 1,000 other-speech clips and ≥ 500 noise clips
- [ ] ≥ 100 near-miss clips
- [ ] Pilot audio verified: intelligible, no clipping, sane levels
- [ ] Splits chosen by session/speaker and written down