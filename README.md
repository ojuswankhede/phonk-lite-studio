# Phonk Lite Studio

**Built by Ojus Wankhede using AI**

A 100% client-side, zero-backend, static web application that transforms uploaded audio or video clips (`.mp3`, `.wav`, `.m4a`, `.ogg`, `.mp4`) into Indian Meme / Nostalgia Brazilian Phonk and Drift Phonk tracks entirely inside the visitor's browser using WebAssembly and the Web Audio API.

## Key Features

- **100% On-Device Processing:** Zero backend servers, zero tracking, and zero external audio uploads. All decoding, STFT vocal/melody isolation, key detection, drum/808 synthesis, and mastering run locally in browser RAM inside a dedicated Web Worker (`dsp-worker.js`).
- **Four Phonk Generation Modes:**
  1. **Desi Ad-Jingle Bounce (Tamborzão Montagem)** — 145 BPM Baile Funk bounce, sharp syllable stutters, telephone EQ, heavy square-clipped 808s.
  2. **Nostalgia Melodic Hardtekk (Cowbell Lead)** — 138 BPM 4x4 kick, -3 semitone vocal pitch shift, atmospheric reverb, key-locked 808 cowbell melodies.
  3. **Auto-Adaptive AI Style** — Analyses melodic stability, syllable transient peaks, spectral brightness, and crest factor to synthesise bespoke BPM, stutter cadence, cowbell harmony, and distortion.
  4. **Custom User Style Studio** — Create, save, edit, export, and import custom Phonk presets locally via `localStorage`.
- **Two Output Length Modes:**
  - **Full-Length 1:1 Remix:** Preserves the exact sample duration of the uploaded audio from start to finish.
  - **Short-Length Viral Cut (~30–40s):** High-impact edit centred around the target hook (`Intro` -> `Stutter Riser + 1-Beat Silence` -> `Drop 1` -> `Breakdown` -> `Drop 2`).
- **8 Language Modes & Phonetic Search:** Supports Auto-Detect, Mixed Marathi+Hindi+English, Marathi-English, Hinglish, Marathi, Hindi, English, and Manual Waveform Drag using `@huggingface/transformers` (`onnx-community/whisper-base`, `dtype: "q8"`, `device: "wasm"`) cached locally in `IndexedDB`.
- **Preview-First Workflow & On-Demand Studio Editor:** Instant Track Ready Preview Card with live LUFS/Peak metrics, 16-bit 44.1 kHz WAV export (with RIFF `LIST/INFO` metadata), 320 kbps client-side MP3 export, and an expandable multi-track stem mixer & arrangement editor.

## Instant Deployment

### Vercel
This repository includes `vercel.json` pre-configured with `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp` headers for multi-threaded WebAssembly performance:

```bash
npx vercel deploy --prod
```

### Local Development
Serve the static files over any local HTTP server (for example, Python's built-in server):

```bash
python -m http.server 8080
```

Then open `http://localhost:8080` in a modern browser.

## License

MIT License — Copyright (c) 2026 Ojus Wankhede. See [LICENSE](./LICENSE).
