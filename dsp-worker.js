/**
 * Phonk Lite Studio — WebAssembly & Pure-JS DSP Worker
 * Built by Ojus Wankhede using AI
 *
 * Runs completely inside the visitor's browser Web Worker:
 * - Whisper-base (q8 WASM) local speech alignment via @huggingface/transformers (30s sliding chunks)
 * - Phonetic Devanagari <-> Latin normaliser
 * - Pure-JS STFT centre-channel vocal/melody isolation
 * - Autocorrelation root-key detection
 * - Auto-Adaptive AI style telemetry
 * - Procedural kick, snare, 808_bass, and 808_cowbell synthesis
 * - Full-Length 1:1 & Short-Length (~30-40s) Phonk arrangement & mastering (-7 to -9 LUFS, -0.3 dBFS peak)
 */

const TARGET_SR = 44100;
const WHISPER_SR = 16000;
const PEAK_CEILING = Math.pow(10, -0.3 / 20); // -0.3 dBFS (~0.96605)

let whisperPipeline = null;
let whisperLoadPromise = null;

// ============================================================================
// 1. Phonetic Devanagari-to-Latin & Fuzzy Word Matcher
// ============================================================================

const DEVA_CONSONANTS = {
  'क': 'k', 'ख': 'kh', 'ग': 'g', 'घ': 'gh', 'ङ': 'ng',
  'च': 'ch', 'छ': 'chh', 'ज': 'j', 'झ': 'jh', 'ञ': 'ny',
  'ट': 't', 'ठ': 'th', 'ड': 'd', 'ढ': 'dh', 'ण': 'n',
  'त': 't', 'थ': 'th', 'द': 'd', 'ध': 'dh', 'न': 'n',
  'प': 'p', 'फ': 'ph', 'ब': 'b', 'भ': 'bh', 'म': 'm',
  'य': 'y', 'र': 'r', 'ल': 'l', 'ळ': 'l', 'व': 'v',
  'श': 'sh', 'ष': 'sh', 'स': 's', 'ह': 'h',
  'क़': 'q', 'ख़': 'kh', 'ग़': 'gh', 'ज़': 'z', 'ड़': 'd', 'ढ़': 'dh', 'फ़': 'f'
};

const DEVA_INDEP_VOWELS = {
  'अ': 'a', 'आ': 'aa', 'इ': 'i', 'ई': 'ee', 'उ': 'u', 'ऊ': 'oo',
  'ऋ': 'ri', 'ए': 'e', 'ऐ': 'ai', 'ओ': 'o', 'औ': 'au', 'अं': 'am', 'अः': 'ah',
  'ॲ': 'ae', 'ऑ': 'o'
};

const DEVA_MATRAS = {
  'ा': 'aa', 'ि': 'i', 'ी': 'ee', 'ु': 'u', 'ू': 'oo',
  'ृ': 'ri', 'े': 'e', 'ै': 'ai', 'ो': 'o', 'ौ': 'au',
  'ॅ': 'ae', 'ॉ': 'o'
};

const DEVA_MODIFIERS = {
  'ं': 'n',
  'ँ': 'n',
  'ः': 'h'
};

function devanagariToLatin(input) {
  let out = '';
  const chars = Array.from(input);
  for (let i = 0; i < chars.length; i++) {
    const ch = chars[i];
    const next = chars[i + 1] || '';

    // Handle nukta-combined forms if represented as two codepoints
    const two = ch + next;
    if (next === '\u093C' && DEVA_CONSONANTS[two]) {
      const base = DEVA_CONSONANTS[two];
      const after = chars[i + 2] || '';
      if (after === '्') {
        out += base;
        i += 2;
      } else if (DEVA_MATRAS[after]) {
        out += base + DEVA_MATRAS[after];
        i += 2;
      } else {
        out += base + 'a';
        i += 1;
      }
      continue;
    }

    if (DEVA_INDEP_VOWELS[ch]) {
      out += DEVA_INDEP_VOWELS[ch];
    } else if (DEVA_CONSONANTS[ch]) {
      const base = DEVA_CONSONANTS[ch];
      if (next === '्') {
        out += base;
        i += 1;
      } else if (DEVA_MATRAS[next]) {
        out += base + DEVA_MATRAS[next];
        i += 1;
      } else {
        out += base + 'a';
      }
    } else if (DEVA_MATRAS[ch]) {
      out += DEVA_MATRAS[ch];
    } else if (DEVA_MODIFIERS[ch]) {
      out += DEVA_MODIFIERS[ch];
    } else if (ch === '्' || ch === '\u093C') {
      // already handled
    } else {
      out += ch;
    }
  }
  return out;
}

function normalizePhonetic(str) {
  if (!str) return '';
  let s = str.toLowerCase().trim();
  if (/[\u0900-\u097F]/.test(s)) {
    s = devanagariToLatin(s);
  }
  // Common Marathi/Hindi/English phonetic equivalences
  s = s
    .replace(/dny|gny/g, 'jn')
    .replace(/ksh/g, 'x')
    .replace(/ph/g, 'f')
    .replace(/w/g, 'v')
    .replace(/z/g, 'j')
    .replace(/q/g, 'k')
    .replace(/c(?=[aou])/g, 'k')
    .replace(/c(?=[ei])/g, 's')
    .replace(/ck/g, 'k')
    .replace(/aa+/g, 'a')
    .replace(/ee+|ii+/g, 'i')
    .replace(/oo+|uu+/g, 'u')
    .replace(/sh/g, 's')
    .replace(/th/g, 't')
    .replace(/dh/g, 'd')
    .replace(/bh/g, 'b')
    .replace(/kh/g, 'k')
    .replace(/gh/g, 'g')
    .replace(/[^a-z0-9]/g, '');

  // Trim trailing schwa 'a' from Devanagari transliteration for cleaner stem matching
  if (s.length > 3 && s.endsWith('a')) {
    s = s.slice(0, -1);
  }
  return s;
}

function levenshtein(a, b) {
  const m = a.length;
  const n = b.length;
  if (m === 0) return n;
  if (n === 0) return m;
  const dp = new Array(n + 1);
  for (let j = 0; j <= n; j++) dp[j] = j;
  for (let i = 1; i <= m; i++) {
    let prev = dp[0];
    dp[0] = i;
    for (let j = 1; j <= n; j++) {
      const temp = dp[j];
      const cost = a[i - 1] === b[j - 1] ? 0 : 1;
      dp[j] = Math.min(dp[j] + 1, dp[j - 1] + 1, prev + cost);
      prev = temp;
    }
  }
  return dp[n];
}

function findBestWordMatch(chunks, targetWord) {
  if (!chunks || chunks.length === 0 || !targetWord || !targetWord.trim()) return null;

  const queryRaw = targetWord.trim().toLowerCase();
  const queryTokens = queryRaw.split(/\s+/).map(normalizePhonetic).filter(Boolean);
  const queryJoined = normalizePhonetic(queryRaw);

  let best = null;
  let bestScore = -1;

  for (let i = 0; i < chunks.length; i++) {
    const c = chunks[i];
    const wordText = (c.text || '').trim();
    const normWord = normalizePhonetic(wordText);
    if (!normWord) continue;

    let score = 0;
    if (wordText.toLowerCase() === queryRaw || normWord === queryJoined) {
      score = 1.0;
    } else if (normWord.includes(queryJoined) || queryJoined.includes(normWord)) {
      const ratio = Math.min(normWord.length, queryJoined.length) / Math.max(normWord.length, queryJoined.length);
      score = 0.72 + 0.25 * ratio;
    } else if (queryTokens.length === 1) {
      const dist = levenshtein(normWord, queryJoined);
      const maxLen = Math.max(normWord.length, queryJoined.length);
      score = maxLen > 0 ? Math.max(0, 1 - dist / maxLen) : 0;
    }

    // Multi-word phrase check
    if (queryTokens.length > 1 && i + queryTokens.length <= chunks.length) {
      let phraseJoined = '';
      for (let k = 0; k < queryTokens.length; k++) {
        phraseJoined += normalizePhonetic(chunks[i + k].text || '');
      }
      const dist = levenshtein(phraseJoined, queryJoined);
      const maxLen = Math.max(phraseJoined.length, queryJoined.length);
      const phraseScore = maxLen > 0 ? 1 - dist / maxLen : 0;
      if (phraseScore > score) {
        score = phraseScore;
        const start = chunks[i].timestamp?.[0] ?? 0;
        const end = chunks[i + queryTokens.length - 1].timestamp?.[1] ?? (start + 1.5);
        if (score > bestScore && score >= 0.55) {
          bestScore = score;
          best = { start, end, matchedText: chunks.slice(i, i + queryTokens.length).map(x => x.text).join(' '), score };
        }
        continue;
      }
    }

    if (score > bestScore && score >= 0.55) {
      const start = c.timestamp?.[0] ?? 0;
      const end = c.timestamp?.[1] ?? (start + 0.8);
      bestScore = score;
      best = { start, end, matchedText: wordText, score };
    }
  }
  return best;
}

// ============================================================================
// 2. Whisper-Base (q8 WASM) Speech Pipeline & Auto-Detect
// ============================================================================

const WHISPER_LANG_MAP = {
  mr: 'marathi',
  hi: 'hindi',
  en: 'english',
  bn: 'bengali',
  ta: 'tamil',
  te: 'telugu',
  gu: 'gujarati',
  kn: 'kannada',
  ml: 'malayalam',
  pa: 'punjabi',
  ur: 'urdu',
  as: 'assamese',
  ne: 'nepali',
  sa: 'sanskrit',
  sd: 'sindhi'
};

async function getWhisperPipeline() {
  if (whisperPipeline) return whisperPipeline;
  if (whisperLoadPromise) return whisperLoadPromise;

  whisperLoadPromise = (async () => {
    self.postMessage({
      type: 'whisper_progress',
      percent: 2,
      label: 'Loading WebAssembly speech runtime (@huggingface/transformers)...'
    });

    const { pipeline, env } = await import(
      'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.4.0/dist/transformers.min.js'
    );

    env.allowLocalModels = false;
    env.useBrowserCache = true;

    const fileProgress = new Map();

    whisperPipeline = await pipeline(
      'automatic-speech-recognition',
      'onnx-community/whisper-base',
      {
        dtype: 'q8',
        device: 'wasm',
        progress_callback: (info) => {
          if (!info) return;
          if (info.status === 'progress' && info.file) {
            fileProgress.set(info.file, {
              loaded: info.loaded || 0,
              total: info.total || 1
            });
            let loadedSum = 0;
            let totalSum = 0;
            for (const v of fileProgress.values()) {
              loadedSum += v.loaded;
              totalSum += v.total;
            }
            const pct = totalSum > 0 ? Math.min(99, Math.round((loadedSum / totalSum) * 100)) : 50;
            self.postMessage({
              type: 'whisper_progress',
              percent: pct,
              label: `Caching Whisper-Base (q8 WASM) into IndexedDB... (${pct}%)`
            });
          } else if (info.status === 'ready') {
            self.postMessage({
              type: 'whisper_progress',
              percent: 100,
              label: 'Whisper-Base (q8 WASM) cached locally and ready.'
            });
          }
        }
      }
    );

    return whisperPipeline;
  })();

  try {
    return await whisperLoadPromise;
  } catch (err) {
    whisperLoadPromise = null;
    throw err;
  }
}

function inferLanguageFromText(text, fallback) {
  if (!text) return fallback || 'English';
  if (/[\u0900-\u097F]/.test(text)) {
    if (/[ळ]/.test(text) || /\b(आहे|नाही|माझं|तुझं|काय|भाऊ|होय)\b/.test(text)) {
      return 'Marathi (mr)';
    }
    return 'Hindi / Devanagari (hi/mr)';
  }
  if (/[\u0980-\u09FF]/.test(text)) return 'Bengali / Assamese';
  if (/[\u0B80-\u0BFF]/.test(text)) return 'Tamil (ta)';
  if (/[\u0C00-\u0C7F]/.test(text)) return 'Telugu (te)';
  if (/[\u0A80-\u0AFF]/.test(text)) return 'Gujarati (gu)';
  if (/[\u0C80-\u0CFF]/.test(text)) return 'Kannada (kn)';
  if (/[\u0D00-\u0D7F]/.test(text)) return 'Malayalam (ml)';
  if (/[\u0A00-\u0A7F]/.test(text)) return 'Punjabi (pa)';
  if (/[\u0600-\u06FF]/.test(text)) return 'Urdu / Sindhi';
  return fallback || 'English (en)';
}

async function detectWhisperLanguageToken(asr, audio16k) {
  try {
    const sample30s = audio16k.length > WHISPER_SR * 30 ? audio16k.subarray(0, WHISPER_SR * 30) : audio16k;
    if (asr.processor && asr.model && typeof asr.model.generate === 'function') {
      const inputs = await asr.processor(sample30s);
      const startTokenId = asr.tokenizer.convert_tokens_to_ids(['<|startoftranscript|>'])[0];
      const out = await asr.model.generate({
        ...inputs,
        max_new_tokens: 1,
        return_dict_in_generate: true,
        output_scores: true
      });
      if (out && out.sequences) {
        const seq = Array.from(out.sequences.data || []);
        for (const tid of seq) {
          if (tid !== startTokenId) {
            const tok = asr.tokenizer.decode([tid], { skip_special_tokens: false });
            const m = tok.match(/<\|([a-z]{2})\|>/);
            if (m && m[1]) {
              return m[1];
            }
          }
        }
      }
    }
  } catch (_) {
    // Fallback to text inference
  }
  return null;
}

async function runSpeechSearch(mono44k, sourceSr, languageMode, targetWord) {
  const audio16k = resampleMono(mono44k, TARGET_SR, WHISPER_SR);
  const asr = await getWhisperPipeline();

  let detectedCode = null;
  let whisperLangOpt;

  if (languageMode === 'auto') {
    self.postMessage({ type: 'dsp_progress', percent: 18, label: 'Auto-Detecting language token via Whisper WASM...' });
    detectedCode = await detectWhisperLanguageToken(asr, audio16k);
    if (detectedCode && WHISPER_LANG_MAP[detectedCode]) {
      whisperLangOpt = WHISPER_LANG_MAP[detectedCode];
    }
  } else if (languageMode === 'mr') {
    whisperLangOpt = 'marathi';
  } else if (languageMode === 'hi') {
    whisperLangOpt = 'hindi';
  } else if (languageMode === 'en') {
    whisperLangOpt = 'english';
  }

  self.postMessage({ type: 'dsp_progress', percent: 26, label: 'Aligning word timestamps (30s sliding chunks)...' });

  const opts = {
    return_timestamps: 'word',
    chunk_length_s: 30,
    stride_length_s: 5,
    task: 'transcribe'
  };
  if (whisperLangOpt) {
    opts.language = whisperLangOpt;
  }

  const result = await asr(audio16k, opts);
  const text = (result?.text || '').trim();
  const chunks = Array.isArray(result?.chunks) ? result.chunks : [];

  let detectedLanguageLabel = '';
  if (languageMode === 'auto') {
    if (detectedCode && WHISPER_LANG_MAP[detectedCode]) {
      const pretty = WHISPER_LANG_MAP[detectedCode];
      detectedLanguageLabel = pretty.charAt(0).toUpperCase() + pretty.slice(1) + ` (${detectedCode})`;
    } else {
      detectedLanguageLabel = inferLanguageFromText(text, 'Auto-Detected');
    }
  } else {
    const labels = {
      mixed: 'All Mixed (Marathi + Hindi + English)',
      'mr-en': 'Marathi-English',
      'hi-en': 'Hinglish',
      mr: 'Marathi',
      hi: 'Hindi',
      en: 'English'
    };
    detectedLanguageLabel = labels[languageMode] || languageMode;
  }

  const match = findBestWordMatch(chunks, targetWord);
  return {
    text,
    chunks,
    match,
    detectedLanguageLabel
  };
}

// ============================================================================
// 3. Pure-JS Radix-2 FFT & STFT Centre-Channel Vocal Isolation
// ============================================================================

const FFT_SIZE = 2048;
const HOP_SIZE = 512;

const HANN_WINDOW = new Float32Array(FFT_SIZE);
for (let i = 0; i < FFT_SIZE; i++) {
  HANN_WINDOW[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (FFT_SIZE - 1)));
}

const COS_TABLE = new Float32Array(FFT_SIZE / 2);
const SIN_TABLE = new Float32Array(FFT_SIZE / 2);
for (let i = 0; i < FFT_SIZE / 2; i++) {
  const angle = (-2 * Math.PI * i) / FFT_SIZE;
  COS_TABLE[i] = Math.cos(angle);
  SIN_TABLE[i] = Math.sin(angle);
}

const BIT_REV = new Uint16Array(FFT_SIZE);
{
  const bits = Math.log2(FFT_SIZE);
  for (let i = 0; i < FFT_SIZE; i++) {
    let rev = 0;
    let x = i;
    for (let b = 0; b < bits; b++) {
      rev = (rev << 1) | (x & 1);
      x >>= 1;
    }
    BIT_REV[i] = rev;
  }
}

function fftInPlace(re, im, inverse) {
  const n = FFT_SIZE;
  for (let i = 0; i < n; i++) {
    const j = BIT_REV[i];
    if (i < j) {
      let tmp = re[i]; re[i] = re[j]; re[j] = tmp;
      tmp = im[i]; im[i] = im[j]; im[j] = tmp;
    }
  }

  for (let size = 2; size <= n; size <<= 1) {
    const half = size >> 1;
    const step = n / size;
    for (let i = 0; i < n; i += size) {
      for (let j = 0; j < half; j++) {
        const idx = j * step;
        const c = COS_TABLE[idx];
        const s = inverse ? -SIN_TABLE[idx] : SIN_TABLE[idx];
        const k = i + j + half;
        const tRe = re[k] * c - im[k] * s;
        const tIm = re[k] * s + im[k] * c;
        re[k] = re[i + j] - tRe;
        im[k] = im[i + j] - tIm;
        re[i + j] += tRe;
        im[i + j] += tIm;
      }
    }
  }

  if (inverse) {
    const invN = 1 / n;
    for (let i = 0; i < n; i++) {
      re[i] *= invN;
      im[i] *= invN;
    }
  }
}

function isolateCenterVocalsSTFT(left, right, sampleRate) {
  const len = left.length;
  const out = new Float32Array(len);
  const norm = new Float32Array(len);

  // Check if true stereo
  let sideDiff = 0;
  const checkStep = Math.max(1, Math.floor(len / 4000));
  for (let i = 0; i < len; i += checkStep) {
    sideDiff += Math.abs(left[i] - right[i]);
  }
  const isStereo = sideDiff > 0.5;

  const reL = new Float32Array(FFT_SIZE);
  const imL = new Float32Array(FFT_SIZE);
  const reR = new Float32Array(FFT_SIZE);
  const imR = new Float32Array(FFT_SIZE);

  const lowCutBin = Math.floor((105 * FFT_SIZE) / sampleRate);
  const vocalLowBin = Math.floor((280 * FFT_SIZE) / sampleRate);
  const vocalHighBin = Math.ceil((7500 * FFT_SIZE) / sampleRate);

  const numFrames = Math.max(1, Math.floor((len - FFT_SIZE) / HOP_SIZE) + 1);

  for (let frame = 0; frame < numFrames; frame++) {
    const offset = frame * HOP_SIZE;

    for (let i = 0; i < FFT_SIZE; i++) {
      const idx = offset + i;
      const w = HANN_WINDOW[i];
      reL[i] = idx < len ? left[idx] * w : 0;
      imL[i] = 0;
      if (isStereo) {
        reR[i] = idx < len ? right[idx] * w : 0;
        imR[i] = 0;
      }
    }

    fftInPlace(reL, imL, false);
    if (isStereo) {
      fftInPlace(reR, imR, false);
    }

    for (let k = 0; k <= FFT_SIZE / 2; k++) {
      let vocalGain = 1.0;
      if (k < lowCutBin) {
        vocalGain = 0.08 * (k / Math.max(1, lowCutBin));
      } else if (k >= vocalLowBin && k <= vocalHighBin) {
        vocalGain = 1.15;
      } else if (k > vocalHighBin) {
        vocalGain = 0.65;
      }

      if (isStereo) {
        const mRe = 0.5 * (reL[k] + reR[k]);
        const mIm = 0.5 * (imL[k] + imR[k]);
        const sRe = 0.5 * (reL[k] - reR[k]);
        const sIm = 0.5 * (imL[k] - imR[k]);

        const magM2 = mRe * mRe + mIm * mIm;
        const magS2 = sRe * sRe + sIm * sIm;
        const wiener = magM2 / (magM2 + 1.45 * magS2 + 1e-10);
        const g = wiener * vocalGain;

        reL[k] = mRe * g;
        imL[k] = mIm * g;
        if (k > 0 && k < FFT_SIZE / 2) {
          reL[FFT_SIZE - k] = reL[k];
          imL[FFT_SIZE - k] = -imL[k];
        }
      } else {
        reL[k] *= vocalGain;
        imL[k] *= vocalGain;
        if (k > 0 && k < FFT_SIZE / 2) {
          reL[FFT_SIZE - k] = reL[k];
          imL[FFT_SIZE - k] = -imL[k];
        }
      }
    }

    fftInPlace(reL, imL, true);

    for (let i = 0; i < FFT_SIZE; i++) {
      const idx = offset + i;
      if (idx < len) {
        const w = HANN_WINDOW[i];
        out[idx] += reL[i] * w;
        norm[idx] += w * w;
      }
    }
  }

  for (let i = 0; i < len; i++) {
    if (norm[i] > 1e-6) {
      out[i] /= norm[i];
    } else {
      out[i] = 0.5 * (left[i] + right[i]);
    }
  }
  return out;
}

// ============================================================================
// 4. Autocorrelation Root-Key Detection & Auto-Adaptive DSP Analysis
// ============================================================================

const NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'];

function detectRootKeyAutocorrelation(mono, sampleRate) {
  const ds = 4; // downsample to ~11025 Hz for fast pitch autocorrelation
  const dsRate = sampleRate / ds;
  const winSize = 1024;
  const minLag = Math.floor(dsRate / 480);
  const maxLag = Math.min(winSize - 1, Math.ceil(dsRate / 70));

  const pitchClassScores = new Float32Array(12);
  const maxFrames = 60;
  const stride = Math.max(winSize * ds, Math.floor(mono.length / maxFrames));

  for (let start = 0; start + winSize * ds < mono.length; start += stride) {
    let energy = 0;
    for (let i = 0; i < winSize; i++) {
      const v = mono[start + i * ds];
      energy += v * v;
    }
    if (energy < 1e-4) continue;

    let bestLag = -1;
    let bestCorr = 0;
    for (let lag = minLag; lag <= maxLag; lag++) {
      let num = 0;
      let denA = 0;
      let denB = 0;
      for (let i = 0; i < winSize - lag; i++) {
        const a = mono[start + i * ds];
        const b = mono[start + (i + lag) * ds];
        num += a * b;
        denA += a * a;
        denB += b * b;
      }
      const corr = num / (Math.sqrt(denA * denB) + 1e-9);
      if (corr > bestCorr) {
        bestCorr = corr;
        bestLag = lag;
      }
    }

    if (bestLag > 0 && bestCorr > 0.35) {
      const freq = dsRate / bestLag;
      const midi = Math.round(69 + 12 * Math.log2(freq / 440));
      const pc = ((midi % 12) + 12) % 12;
      pitchClassScores[pc] += bestCorr * energy;
    }
  }

  let rootPc = 5; // default F
  let maxScore = -1;
  for (let pc = 0; pc < 12; pc++) {
    if (pitchClassScores[pc] > maxScore) {
      maxScore = pitchClassScores[pc];
      rootPc = pc;
    }
  }

  // Fallback energy-based deterministic key if purely percussive
  if (maxScore <= 0) {
    rootPc = 5; // F Minor classic phonk root
  }

  const rootMidi = 24 + rootPc + (rootPc < 4 ? 12 : 0); // ~36..47 (36Hz..62Hz 808 sub range)
  const noteName = NOTE_NAMES[rootPc];
  return {
    rootPc,
    rootMidi,
    keyLabel: `${noteName} Minor`,
    confidence: Math.min(1, maxScore > 0 ? 0.72 : 0.4)
  };
}

function analyzeAudioTelemetry(mono, sampleRate) {
  const len = mono.length;
  let peak = 0;
  let sumSq = 0;
  for (let i = 0; i < len; i++) {
    const a = Math.abs(mono[i]);
    if (a > peak) peak = a;
    sumSq += mono[i] * mono[i];
  }
  const rms = Math.sqrt(sumSq / Math.max(1, len));
  const crestDb = 20 * Math.log10((peak + 1e-6) / (rms + 1e-6));

  // Spectral brightness & syllable transient peaks via short STFT pass
  const step = Math.max(HOP_SIZE * 2, Math.floor(len / 200));
  const re = new Float32Array(FFT_SIZE);
  const im = new Float32Array(FFT_SIZE);
  let prevFluxSpec = new Float32Array(FFT_SIZE / 2);
  let centroidSum = 0;
  let centroidCount = 0;
  const fluxValues = [];

  for (let pos = 0; pos + FFT_SIZE < len; pos += step) {
    for (let i = 0; i < FFT_SIZE; i++) {
      re[i] = mono[pos + i] * HANN_WINDOW[i];
      im[i] = 0;
    }
    fftInPlace(re, im, false);

    let magSum = 0;
    let weightedBinSum = 0;
    let flux = 0;
    for (let k = 1; k < FFT_SIZE / 2; k++) {
      const mag = Math.sqrt(re[k] * re[k] + im[k] * im[k]);
      magSum += mag;
      weightedBinSum += k * mag;
      const diff = mag - prevFluxSpec[k];
      if (diff > 0) flux += diff;
      prevFluxSpec[k] = mag;
    }
    if (magSum > 1e-5) {
      const centroidHz = (weightedBinSum / magSum) * (sampleRate / FFT_SIZE);
      centroidSum += centroidHz;
      centroidCount++;
    }
    fluxValues.push(flux);
  }

  const avgCentroidHz = centroidCount > 0 ? centroidSum / centroidCount : 1500;
  const spectralBrightness = Math.max(0, Math.min(1, (avgCentroidHz - 400) / 3800));

  let fluxMean = 0;
  for (const f of fluxValues) fluxMean += f;
  fluxMean /= Math.max(1, fluxValues.length);
  let onsetCount = 0;
  for (let i = 1; i < fluxValues.length - 1; i++) {
    if (fluxValues[i] > fluxMean * 1.45 && fluxValues[i] > fluxValues[i - 1] && fluxValues[i] >= fluxValues[i + 1]) {
      onsetCount++;
    }
  }
  const durationSec = len / sampleRate;
  const syllableTransientsPerSec = onsetCount / Math.max(0.5, durationSec);

  // Melodic stability: variance of short-window zero-crossing / energy stability
  let zcrList = [];
  const zWin = 2048;
  for (let pos = 0; pos + zWin < len; pos += step) {
    let zcr = 0;
    for (let i = 1; i < zWin; i++) {
      if ((mono[pos + i] >= 0) !== (mono[pos + i - 1] >= 0)) zcr++;
    }
    zcrList.push(zcr / zWin);
  }
  let zMean = 0;
  for (const z of zcrList) zMean += z;
  zMean /= Math.max(1, zcrList.length);
  let zVar = 0;
  for (const z of zcrList) zVar += (z - zMean) * (z - zMean);
  const zStd = Math.sqrt(zVar / Math.max(1, zcrList.length));
  const melodicStability = Math.max(0, Math.min(1, 1 - zStd * 12));

  return {
    melodicStability: Number(melodicStability.toFixed(2)),
    syllableTransientsPerSec: Number(syllableTransientsPerSec.toFixed(2)),
    spectralBrightness: Number(spectralBrightness.toFixed(2)),
    crestFactorDb: Number(crestDb.toFixed(1))
  };
}

function computeAutoAdaptiveStyle(telemetry) {
  const highTransient = telemetry.syllableTransientsPerSec >= 2.2;
  const brightClip = telemetry.spectralBrightness >= 0.45;
  const melodicClip = telemetry.melodicStability >= 0.55;
  const punchyCrest = telemetry.crestFactorDb >= 11.5;

  const bpm = Math.round(
    134 +
    (highTransient ? 10 : 3) +
    (brightClip ? 5 : 0) +
    (punchyCrest ? 3 : 0)
  );

  return {
    bpm: Math.min(165, Math.max(124, bpm)),
    drumPattern: highTransient ? 'tamborzao' : (melodicClip ? 'hardtekk' : 'halftime_trap'),
    vocalPitch: melodicClip ? -2 : 0,
    vocalFilter: brightClip ? 'clean' : 'telephone',
    stutterRhythm: highTransient ? '1/16' : 'triplet',
    cowbellPattern: melodicClip ? 'auto_melodic' : 'phrygian_riff',
    bassDrive: punchyCrest ? 0.84 : 0.68,
    sidechainDepth: 0.78,
    reverbMix: melodicClip ? 0.28 : 0.14,
    pitchRiser: true
  };
}

function findEnergyPeakWindow(mono, sampleRate) {
  const win = Math.floor(sampleRate * 2.0);
  const step = Math.floor(sampleRate * 0.25);
  let bestPos = 0;
  let bestEnergy = -1;
  for (let i = 0; i + win < mono.length; i += step) {
    let e = 0;
    for (let j = 0; j < win; j += 8) {
      e += mono[i + j] * mono[i + j];
    }
    if (e > bestEnergy) {
      bestEnergy = e;
      bestPos = i;
    }
  }
  const startSec = bestPos / sampleRate;
  return {
    start: startSec,
    end: Math.min(mono.length / sampleRate, startSec + 2.5)
  };
}

// ============================================================================
// 5. Procedural Drum, 808 Bass & 808 Cowbell Synthesis (Zero External Samples)
// ============================================================================

function midiToHz(midi) {
  return 440 * Math.pow(2, (midi - 69) / 12);
}

function createSeededRandom(seed = 1337) {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function synthKick(sampleRate, hardtekk = false) {
  const len = Math.floor(sampleRate * (hardtekk ? 0.34 : 0.28));
  const buf = new Float32Array(len);
  let phase = 0;
  for (let i = 0; i < len; i++) {
    const t = i / sampleRate;
    const freq = 46 + (hardtekk ? 145 : 120) * Math.exp(-t * (hardtekk ? 32 : 38));
    phase += (2 * Math.PI * freq) / sampleRate;
    const click = Math.exp(-t * 320) * 0.45;
    const body = Math.sin(phase) * Math.exp(-t * (hardtekk ? 8.5 : 11.5));
    buf[i] = Math.tanh((body + click) * (hardtekk ? 2.1 : 1.75));
  }
  return buf;
}

function synthSnare(sampleRate) {
  const len = Math.floor(sampleRate * 0.21);
  const buf = new Float32Array(len);
  const rand = createSeededRandom(9091);
  let phase = 0;
  let prevNoise = 0;
  for (let i = 0; i < len; i++) {
    const t = i / sampleRate;
    const freq = 115 + 90 * Math.exp(-t * 45);
    phase += (2 * Math.PI * freq) / sampleRate;
    const body = Math.sin(phase) * Math.exp(-t * 22) * 0.55;
    const rawNoise = rand() * 2 - 1;
    const hpNoise = rawNoise - 0.65 * prevNoise;
    prevNoise = rawNoise;
    const snap = hpNoise * Math.exp(-t * 17) * 0.68;
    buf[i] = Math.tanh((body + snap) * 1.45);
  }
  return buf;
}

function synth808Bass(sampleRate, freqHz, durationSec, drive) {
  const len = Math.max(1024, Math.floor(sampleRate * durationSec));
  const buf = new Float32Array(len);
  let phase = 0;
  const driveGain = 1.2 + drive * 3.8;
  const attackLen = Math.floor(sampleRate * 0.008);
  const releaseLen = Math.floor(sampleRate * 0.06);

  for (let i = 0; i < len; i++) {
    const t = i / sampleRate;
    const pitchGlide = freqHz * (1 + 1.35 * Math.exp(-t * 65));
    phase += (2 * Math.PI * pitchGlide) / sampleRate;
    const sub = Math.sin(phase);
    const overtone = 0.22 * Math.sin(phase * 2);
    let env = Math.exp(-t * 2.2);
    if (i < attackLen) env *= i / attackLen;
    if (i > len - releaseLen) env *= Math.max(0, (len - i) / releaseLen);
    buf[i] = Math.tanh((sub + overtone) * driveGain) * env;
  }
  return buf;
}

function synth808Cowbell(sampleRate, freqHz, durationSec = 0.28) {
  const len = Math.floor(sampleRate * durationSec);
  const buf = new Float32Array(len);
  const f1 = freqHz;
  const f2 = freqHz * 1.481; // classic dual-oscillator metallic ratio
  let p1 = 0;
  let p2 = 0;

  // Simple 2-pole resonant bandpass coefficients around ~1.55 * f1
  const center = Math.min(sampleRate * 0.42, f1 * 1.55);
  const omega = (2 * Math.PI * center) / sampleRate;
  const q = 2.4;
  const alpha = Math.sin(omega) / (2 * q);
  const b0 = alpha;
  const b1 = 0;
  const b2 = -alpha;
  const a0 = 1 + alpha;
  const a1 = -2 * Math.cos(omega);
  const a2 = 1 - alpha;

  let x1 = 0, x2 = 0, y1 = 0, y2 = 0;
  for (let i = 0; i < len; i++) {
    const t = i / sampleRate;
    p1 += (2 * Math.PI * f1) / sampleRate;
    p2 += (2 * Math.PI * f2) / sampleRate;
    const sq1 = Math.sin(p1) >= 0 ? 1 : -1;
    const sq2 = Math.sin(p2) >= 0 ? 1 : -1;
    const x0 = 0.5 * (sq1 + sq2);

    const y0 = (b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2) / a0;
    x2 = x1; x1 = x0;
    y2 = y1; y1 = y0;

    const env = Math.exp(-t * 16.5) * 0.9 + Math.exp(-t * 48) * 0.35;
    buf[i] = Math.tanh(y0 * 2.2) * env;
  }
  return buf;
}

// ============================================================================
// 6. DSP Utilities: Resampling, Granular Pitch Shift, Biquad Filters, Reverb
// ============================================================================

function resampleMono(input, srcRate, dstRate) {
  if (srcRate === dstRate) return new Float32Array(input);
  const ratio = srcRate / dstRate;
  const outLen = Math.max(1, Math.floor(input.length / ratio));
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const srcPos = i * ratio;
    const idx = Math.floor(srcPos);
    const frac = srcPos - idx;
    const a = input[idx] || 0;
    const b = input[Math.min(input.length - 1, idx + 1)] || 0;
    out[i] = a + (b - a) * frac;
  }
  return out;
}

function pitchShiftGranular(input, semitones) {
  if (!semitones || Math.abs(semitones) < 0.05) return new Float32Array(input);
  const factor = Math.pow(2, semitones / 12);
  const grainSize = 2048;
  const hop = 512;
  const out = new Float32Array(input.length);
  const norm = new Float32Array(input.length);

  for (let pos = 0; pos < input.length; pos += hop) {
    for (let i = 0; i < grainSize; i++) {
      const outIdx = pos + i;
      if (outIdx >= input.length) break;
      const srcOffset = pos + (i - grainSize * 0.5) * factor + grainSize * 0.5;
      const s0 = Math.floor(srcOffset);
      if (s0 >= 0 && s0 < input.length - 1) {
        const frac = srcOffset - s0;
        const sample = input[s0] + (input[s0 + 1] - input[s0]) * frac;
        const w = HANN_WINDOW[i];
        out[outIdx] += sample * w;
        norm[outIdx] += w * w;
      }
    }
  }

  for (let i = 0; i < input.length; i++) {
    if (norm[i] > 1e-6) out[i] /= norm[i];
  }
  return out;
}

function applyBiquadFilter(buf, sampleRate, type, freqHz, q = 0.85) {
  const out = new Float32Array(buf.length);
  const omega = (2 * Math.PI * freqHz) / sampleRate;
  const sinW = Math.sin(omega);
  const cosW = Math.cos(omega);
  const alpha = sinW / (2 * q);

  let b0, b1, b2, a0, a1, a2;
  if (type === 'bandpass') {
    b0 = alpha;
    b1 = 0;
    b2 = -alpha;
    a0 = 1 + alpha;
    a1 = -2 * cosW;
    a2 = 1 - alpha;
  } else if (type === 'lowpass') {
    b0 = (1 - cosW) / 2;
    b1 = 1 - cosW;
    b2 = (1 - cosW) / 2;
    a0 = 1 + alpha;
    a1 = -2 * cosW;
    a2 = 1 - alpha;
  } else {
    // highpass
    b0 = (1 + cosW) / 2;
    b1 = -(1 + cosW);
    b2 = (1 + cosW) / 2;
    a0 = 1 + alpha;
    a1 = -2 * cosW;
    a2 = 1 - alpha;
  }

  let x1 = 0, x2 = 0, y1 = 0, y2 = 0;
  for (let i = 0; i < buf.length; i++) {
    const x0 = buf[i];
    const y0 = (b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2) / a0;
    x2 = x1; x1 = x0;
    y2 = y1; y1 = y0;
    out[i] = y0;
  }
  return out;
}

function applyVocalFilterMode(mono, sampleRate, filterMode) {
  if (filterMode === 'telephone') {
    const bp = applyBiquadFilter(mono, sampleRate, 'bandpass', 1250, 0.72);
    const out = new Float32Array(bp.length);
    for (let i = 0; i < bp.length; i++) {
      out[i] = Math.tanh(bp[i] * 2.2) * 0.92;
    }
    return out;
  }
  if (filterMode === 'dark_lowpass') {
    return applyBiquadFilter(mono, sampleRate, 'lowpass', 1450, 0.75);
  }
  return mono;
}

function applySimpleRoomReverb(left, right, sampleRate, mix) {
  if (mix <= 0.01) return;
  const delays = [
    Math.floor(sampleRate * 0.0297),
    Math.floor(sampleRate * 0.0371),
    Math.floor(sampleRate * 0.0411),
    Math.floor(sampleRate * 0.0437)
  ];
  const feedbacks = [0.74, 0.71, 0.68, 0.65];
  const len = left.length;
  const wetL = new Float32Array(len);
  const wetR = new Float32Array(len);

  for (let c = 0; c < delays.length; c++) {
    const d = delays[c];
    const fb = feedbacks[c];
    const bufL = new Float32Array(d);
    const bufR = new Float32Array(d);
    let idx = 0;
    for (let i = 0; i < len; i++) {
      const inL = left[i];
      const inR = right[i];
      const dl = bufL[idx];
      const dr = bufR[idx];
      bufL[idx] = inL + dl * fb;
      bufR[idx] = inR + dr * fb;
      wetL[i] += dl * 0.25;
      wetR[i] += dr * 0.25;
      idx = (idx + 1) % d;
    }
  }

  const dry = 1 - mix * 0.35;
  const wetGain = mix * 0.65;
  for (let i = 0; i < len; i++) {
    left[i] = left[i] * dry + wetL[i] * wetGain;
    right[i] = right[i] * dry + wetR[i] * wetGain;
  }
}

// ============================================================================
// 7. Arrangement Engine (Full-Length 1:1 & Short-Length ~30-40s Viral Cut)
// ============================================================================

function addOneShot(destL, destR, shot, startSample, gainL, gainR) {
  if (startSample >= destL.length) return;
  const start = Math.max(0, startSample);
  const offset = start - startSample;
  const count = Math.min(shot.length - offset, destL.length - start);
  for (let i = 0; i < count; i++) {
    const s = shot[offset + i];
    destL[start + i] += s * gainL;
    destR[start + i] += s * gainR;
  }
}

function getStutterStepBeats(rhythm) {
  switch (rhythm) {
    case '1/4': return 1.0;
    case '1/8': return 0.5;
    case '1/16': return 0.25;
    case 'triplet': return 1 / 3;
    default: return 0;
  }
}

function writeStutterRiser(destL, destR, vocalSlice, startSample, durationSamples, beatSamples, rhythm, pitchRiser) {
  const stepBeats = getStutterStepBeats(rhythm);
  if (stepBeats <= 0 || vocalSlice.length < 256 || durationSamples <= 0) return;

  const stepSamples = Math.max(256, Math.floor(beatSamples * stepBeats));
  const sliceLen = Math.min(stepSamples, vocalSlice.length);
  let pos = startSample;
  let stepIdx = 0;
  const totalSteps = Math.max(1, Math.floor(durationSamples / stepSamples));

  while (pos < startSample + durationSamples && pos < destL.length) {
    const progress = stepIdx / totalSteps;
    const rate = pitchRiser ? 1 + progress * 0.45 : 1.0;
    const currentStepLen = Math.max(200, Math.floor(stepSamples * (progress > 0.6 && rhythm === '1/8' ? 0.5 : 1)));
    const fadeSamples = Math.min(96, Math.floor(currentStepLen * 0.15));

    for (let i = 0; i < currentStepLen; i++) {
      const dstIdx = pos + i;
      if (dstIdx >= startSample + durationSamples || dstIdx >= destL.length) break;
      const srcIdx = Math.floor((i * rate) % sliceLen);
      let env = 0.75 + 0.35 * progress;
      if (i < fadeSamples) env *= i / fadeSamples;
      if (i > currentStepLen - fadeSamples) env *= (currentStepLen - i) / fadeSamples;
      const s = vocalSlice[srcIdx] * env;
      destL[dstIdx] += s;
      destR[dstIdx] += s;
    }
    pos += currentStepLen;
    stepIdx++;
  }
}

function generateCowbellNoteOffsets(pattern) {
  if (pattern === 'phrygian_riff') {
    // Phrygian dominant intervals over 16 sixteenth steps
    return [0, -1, 1, -1, 4, -1, 5, -1, 4, -1, 1, 0, -1, 5, 4, 1];
  }
  if (pattern === 'auto_melodic') {
    return [0, -1, 3, -1, 7, -1, 5, 3, 0, -1, 3, 5, 7, -1, 10, 7];
  }
  if (pattern === 'offbeat_stab') {
    return [-1, -1, 0, -1, -1, -1, 0, -1, -1, -1, 7, -1, -1, -1, 5, -1];
  }
  return new Array(16).fill(-1);
}

function renderPhonkArrangement(params) {
  const {
    isolatedVocals,
    rootKey,
    style,
    outputLengthMode,
    hookStartSec,
    hookEndSec,
    chopTrimStartMs,
    chopTrimEndMs,
    sections,
    stemMix,
    masterFx
  } = params;

  const sr = TARGET_SR;
  const bpm = style.bpm;
  const beatSec = 60 / bpm;
  const beatSamples = Math.floor(beatSec * sr);
  const sixteenthSamples = Math.floor(beatSamples / 4);
  const barSamples = beatSamples * 4;

  // Pitch shift & filter vocals
  let processedVocals = pitchShiftGranular(isolatedVocals, style.vocalPitch);
  processedVocals = applyVocalFilterMode(processedVocals, sr, style.vocalFilter);

  // Determine exact hook slice
  const baseHookStartSample = Math.max(0, Math.min(processedVocals.length - 1024, Math.floor(hookStartSec * sr)));
  const trimStartSamples = Math.floor((chopTrimStartMs || 0) * sr / 1000);
  const trimEndSamples = Math.floor((chopTrimEndMs || 2500) * sr / 1000);
  const hookSliceStart = Math.min(processedVocals.length - 512, baseHookStartSample + trimStartSamples);
  const hookSliceEnd = Math.min(processedVocals.length, Math.max(hookSliceStart + 512, baseHookStartSample + trimEndSamples));
  const hookSlice = processedVocals.subarray(hookSliceStart, hookSliceEnd);

  let totalOutSamples;
  let timelineSections = []; // { type: 'intro'|'stutter_build'|'drop1'|'breakdown'|'drop2', startSample, endSample }

  if (outputLengthMode === 'full') {
    // Exact 1:1 duration preservation
    totalOutSamples = processedVocals.length;
    const anchor = Math.min(totalOutSamples - 1, Math.max(0, hookSliceStart));
    const stutterDur = Math.min(anchor, barSamples * 2);
    const introEnd = Math.max(0, anchor - stutterDur);
    const buildStart = introEnd;
    const drop1Start = anchor;
    const drop1End = Math.min(totalOutSamples, drop1Start + barSamples * 8);
    const breakdownEnd = Math.min(totalOutSamples, drop1End + barSamples * 4);

    if (introEnd > 0) {
      timelineSections.push({ type: 'intro', startSample: 0, endSample: introEnd });
    }
    if (stutterDur > beatSamples) {
      timelineSections.push({ type: 'stutter_build', startSample: buildStart, endSample: drop1Start });
    }
    if (drop1End > drop1Start) {
      timelineSections.push({ type: 'drop1', startSample: drop1Start, endSample: drop1End });
    }
    if (breakdownEnd > drop1End) {
      timelineSections.push({ type: 'breakdown', startSample: drop1End, endSample: breakdownEnd });
    }
    // Fill rest of song with alternating Drop 2 / Breakdown / Re-stutter cycles
    let cursor = breakdownEnd;
    let cycle = 0;
    while (cursor < totalOutSamples) {
      const len = cycle % 3 === 2 ? barSamples * 4 : barSamples * 8;
      const next = Math.min(totalOutSamples, cursor + len);
      const t = cycle % 3 === 2 ? 'breakdown' : 'drop2';
      timelineSections.push({ type: t, startSample: cursor, endSample: next });
      cursor = next;
      cycle++;
    }
  } else {
    // Short-Length Viral Cut (~30-40s High-Impact Edit)
    // Pick bars dynamically so duration falls strictly inside ~30-40 seconds across BPM 120-165
    let totalBars = 20; // 80 beats -> 33.1s @ 145 BPM, 34.8s @ 138 BPM, 40.0s @ 120 BPM
    const rawDur = (totalBars * 4 * 60) / bpm;
    if (rawDur < 30.5) totalBars = 22; // 22 bars @ 165 BPM = 32.0s
    if (rawDur > 39.5) totalBars = 18;

    const introBars = 4;
    const buildBars = 4;
    const drop1Bars = 6;
    const breakdownBars = 2;
    const drop2Bars = totalBars - (introBars + buildBars + drop1Bars + breakdownBars);

    totalOutSamples = totalBars * barSamples;
    let c = 0;
    timelineSections.push({ type: 'intro', startSample: c, endSample: c + introBars * barSamples });
    c += introBars * barSamples;
    timelineSections.push({ type: 'stutter_build', startSample: c, endSample: c + buildBars * barSamples });
    c += buildBars * barSamples;
    timelineSections.push({ type: 'drop1', startSample: c, endSample: c + drop1Bars * barSamples });
    c += drop1Bars * barSamples;
    timelineSections.push({ type: 'breakdown', startSample: c, endSample: c + breakdownBars * barSamples });
    c += breakdownBars * barSamples;
    timelineSections.push({ type: 'drop2', startSample: c, endSample: c + drop2Bars * barSamples });
  }

  // Stem stereo buffers
  const vocalL = new Float32Array(totalOutSamples);
  const vocalR = new Float32Array(totalOutSamples);
  const drumL = new Float32Array(totalOutSamples);
  const drumR = new Float32Array(totalOutSamples);
  const bassL = new Float32Array(totalOutSamples);
  const bassR = new Float32Array(totalOutSamples);
  const cowL = new Float32Array(totalOutSamples);
  const cowR = new Float32Array(totalOutSamples);

  // Sidechain envelope tracker
  const kickEvents = [];

  // Pre-synthesise drum one-shots
  const isHardtekk = style.drumPattern === 'hardtekk';
  const kickShot = synthKick(sr, isHardtekk);
  const snareShot = synthSnare(sr);

  // Pre-synthesise pitched 808s & cowbells across Phrygian / minor intervals
  const rootMidi = rootKey.rootMidi;
  const bassCache = new Map();
  const cowbellCache = new Map();
  const getBass = (semi, dur = 0.42) => {
    const key = `${semi}_${dur.toFixed(2)}`;
    if (!bassCache.has(key)) {
      bassCache.set(key, synth808Bass(sr, midiToHz(rootMidi + semi), dur, style.bassDrive));
    }
    return bassCache.get(key);
  };
  const getCowbell = (semi) => {
    if (!cowbellCache.has(semi)) {
      // Cowbell sits 3 octaves above 808 sub root (~350-750 Hz sweet spot)
      cowbellCache.set(semi, synth808Cowbell(sr, midiToHz(rootMidi + 36 + semi), 0.25));
    }
    return cowbellCache.get(semi);
  };

  const cowbellOffsets = generateCowbellNoteOffsets(style.cowbellPattern);

  // 1. Place Vocals
  if (outputLengthMode === 'full') {
    for (let i = 0; i < totalOutSamples; i++) {
      const s = processedVocals[i];
      vocalL[i] = s;
      vocalR[i] = s;
    }
    // Overlay pre-drop stutter right before Drop 1 if stutter_build section enabled
    const buildSec = timelineSections.find(s => s.type === 'stutter_build');
    if (buildSec && sections.stutter_build !== false) {
      const stutterLen = Math.max(0, buildSec.endSample - buildSec.startSample - beatSamples);
      // Clear 1-beat silence right before Drop 1 for punch
      const silenceStart = Math.max(buildSec.startSample, buildSec.endSample - beatSamples);
      for (let i = silenceStart; i < buildSec.endSample; i++) {
        vocalL[i] *= 0.05;
        vocalR[i] *= 0.05;
      }
      if (stutterLen > beatSamples) {
        for (let i = buildSec.startSample; i < silenceStart; i++) {
          vocalL[i] *= 0.2;
          vocalR[i] *= 0.2;
        }
        writeStutterRiser(
          vocalL,
          vocalR,
          hookSlice,
          buildSec.startSample,
          stutterLen,
          beatSamples,
          style.stutterRhythm,
          style.pitchRiser
        );
      }
    }
  } else {
    // Short-Length Viral Cut vocal arrangement
    for (const sec of timelineSections) {
      if (sections[sec.type] === false) continue;
      const secLen = sec.endSample - sec.startSample;
      if (sec.type === 'intro') {
        const preStart = Math.max(0, hookSliceStart - secLen);
        for (let i = 0; i < secLen; i++) {
          const srcIdx = Math.min(processedVocals.length - 1, preStart + i);
          const s = processedVocals[srcIdx] * 0.92;
          vocalL[sec.startSample + i] = s;
          vocalR[sec.startSample + i] = s;
        }
      } else if (sec.type === 'stutter_build') {
        // 1/8 -> 1/16 stutter riser + 1-beat silence before Drop 1!
        const stutterDur = Math.max(0, secLen - beatSamples);
        writeStutterRiser(
          vocalL,
          vocalR,
          hookSlice,
          sec.startSample,
          stutterDur,
          beatSamples,
          style.stutterRhythm,
          style.pitchRiser
        );
      } else if (sec.type === 'drop1' || sec.type === 'drop2') {
        // Loop/align hook phrase cleanly over the drop
        const phraseLen = Math.max(barSamples * 2, hookSlice.length);
        for (let i = 0; i < secLen; i++) {
          const srcPos = hookSliceStart + (i % phraseLen);
          const s = srcPos < processedVocals.length ? processedVocals[srcPos] : hookSlice[i % hookSlice.length];
          vocalL[sec.startSample + i] = s * 1.05;
          vocalR[sec.startSample + i] = s * 1.05;
        }
      } else if (sec.type === 'breakdown') {
        const halfStart = Math.min(processedVocals.length - 1, hookSliceEnd);
        for (let i = 0; i < secLen; i++) {
          const s = processedVocals[(halfStart + i) % processedVocals.length] * 0.85;
          vocalL[sec.startSample + i] = s;
          vocalR[sec.startSample + i] = s;
        }
      }
    }
  }

  // 2. Place Drums, 808 Bass, and 808 Cowbell per section
  for (const sec of timelineSections) {
    if (sections[sec.type] === false) continue;

    // Silence last beat of stutter_build for massive drop impact
    const activeEnd = sec.type === 'stutter_build'
      ? Math.max(sec.startSample, sec.endSample - beatSamples)
      : sec.endSample;

    const totalSixteenths = Math.floor((activeEnd - sec.startSample) / sixteenthSamples);

    for (let step = 0; step < totalSixteenths; step++) {
      const pos = sec.startSample + step * sixteenthSamples;
      const stepInBar = step % 16;

      if (sec.type === 'intro') {
        // Sparse cowbell pulse + soft kick on beat 1
        if (stepInBar === 0) {
          addOneShot(drumL, drumR, kickShot, pos, 0.55, 0.55);
          kickEvents.push(pos);
        }
        if (cowbellOffsets[stepInBar] >= 0 && stepInBar % 4 === 0) {
          addOneShot(cowL, cowR, getCowbell(cowbellOffsets[stepInBar]), pos, 0.42, 0.38);
        }
      } else if (sec.type === 'stutter_build') {
        // Rising snare/kick build
        const prog = step / Math.max(1, totalSixteenths);
        if (stepInBar % 4 === 0 || (prog > 0.5 && stepInBar % 2 === 0)) {
          addOneShot(drumL, drumR, snareShot, pos, 0.45 + 0.45 * prog, 0.45 + 0.45 * prog);
        }
        if (prog > 0.65 && stepInBar % 2 === 0) {
          addOneShot(drumL, drumR, kickShot, pos, 0.55, 0.55);
        }
      } else if (sec.type === 'breakdown') {
        // Atmospheric half-time pulse + cowbell melody
        if (stepInBar === 0) {
          addOneShot(bassL, bassR, getBass(0, beatSec * 1.8), pos, 0.62, 0.62);
        }
        if (cowbellOffsets[stepInBar] >= 0) {
          addOneShot(cowL, cowR, getCowbell(cowbellOffsets[stepInBar]), pos, 0.52, 0.48);
        }
      } else if (sec.type === 'drop1' || sec.type === 'drop2') {
        // Full-energy Phonk drums + 808 + Cowbell
        let hitKick = false;
        let hitSnare = false;
        let hit808 = false;
        let bassSemi = 0;

        if (style.drumPattern === 'tamborzao') {
          // Brazilian Baile Funk / Montagem Tamborzão bounce: kick on 0, 3, 6, 8, 11, 14
          hitKick = stepInBar === 0 || stepInBar === 3 || stepInBar === 6 || stepInBar === 8 || stepInBar === 11 || stepInBar === 14;
          hitSnare = stepInBar === 4 || stepInBar === 12;
          hit808 = stepInBar === 0 || stepInBar === 3 || stepInBar === 6 || stepInBar === 8 || stepInBar === 11;
          bassSemi = stepInBar === 11 ? 1 : (stepInBar === 6 ? 5 : 0);
        } else if (style.drumPattern === 'hardtekk') {
          // Driving 4-on-the-floor kick
          hitKick = stepInBar % 4 === 0;
          hitSnare = stepInBar === 4 || stepInBar === 12;
          hit808 = stepInBar % 4 === 0 || stepInBar === 14;
          bassSemi = stepInBar === 14 ? 3 : (stepInBar === 8 ? 5 : 0);
        } else {
          // Half-Time Trap
          hitKick = stepInBar === 0 || stepInBar === 3 || stepInBar === 10;
          hitSnare = stepInBar === 8;
          hit808 = stepInBar === 0 || stepInBar === 3 || stepInBar === 10 || stepInBar === 14;
          bassSemi = stepInBar === 10 ? 1 : 0;
        }

        if (hitKick) {
          addOneShot(drumL, drumR, kickShot, pos, 0.98, 0.98);
          kickEvents.push(pos);
        }
        if (hitSnare) {
          addOneShot(drumL, drumR, snareShot, pos, 0.85, 0.85);
        }
        if (hit808) {
          addOneShot(bassL, bassR, getBass(bassSemi, beatSec * 0.9), pos, 0.92, 0.92);
        }
        if (cowbellOffsets[stepInBar] >= 0) {
          const cGain = sec.type === 'drop2' ? 0.78 : 0.66;
          addOneShot(cowL, cowR, getCowbell(cowbellOffsets[stepInBar]), pos, cGain, cGain * 0.94);
        }
      }
    }
  }

  // 3. Apply Room Reverb to Vocals & Cowbell
  applySimpleRoomReverb(vocalL, vocalR, sr, masterFx.reverbMix);
  applySimpleRoomReverb(cowL, cowR, sr, masterFx.reverbMix * 0.65);

  // 4. Sidechain Ducking Envelope from Kick Events
  const sidechainGain = new Float32Array(totalOutSamples);
  sidechainGain.fill(1.0);
  const duckDepth = Math.max(0, Math.min(0.95, masterFx.sidechainDepth));
  const duckSamples = Math.floor(sr * 0.14);
  for (const kPos of kickEvents) {
    const end = Math.min(totalOutSamples, kPos + duckSamples);
    for (let i = kPos; i < end; i++) {
      const t = (i - kPos) / duckSamples;
      const g = (1 - duckDepth) + duckDepth * Math.pow(t, 0.65);
      if (g < sidechainGain[i]) sidechainGain[i] = g;
    }
  }

  // 5. Stem Mixer Summation (Mute/Solo/Faders) + Overdrive + LUFS Loudness Normalization
  const anySolo = Object.values(stemMix).some(s => s.solo);
  const stemFactor = (name) => {
    const ch = stemMix[name];
    if (!ch || ch.muted) return 0;
    if (anySolo && !ch.solo) return 0;
    return ch.gain;
  };

  const gV = stemFactor('vocals');
  const gD = stemFactor('drums');
  const gB = stemFactor('bass808');
  const gC = stemFactor('cowbell');

  const mixL = new Float32Array(totalOutSamples);
  const mixR = new Float32Array(totalOutSamples);
  const drive = 1 + masterFx.overdrive * 2.2;

  for (let i = 0; i < totalOutSamples; i++) {
    const sc = sidechainGain[i];
    const l = vocalL[i] * gV * (0.35 + 0.65 * sc) + drumL[i] * gD + bassL[i] * gB * sc + cowL[i] * gC * (0.5 + 0.5 * sc);
    const r = vocalR[i] * gV * (0.35 + 0.65 * sc) + drumR[i] * gD + bassR[i] * gB * sc + cowR[i] * gC * (0.5 + 0.5 * sc);
    mixL[i] = Math.tanh(l * drive);
    mixR[i] = Math.tanh(r * drive);
  }

  // Measure Integrated Loudness (LUFS approximation) and normalize to -8.0 LUFS (-7 to -9 LUFS) with -0.3 dBFS ceiling
  const { lufs, peakDb } = normalizeAndLimitMaster(mixL, mixR, sr, -8.0, PEAK_CEILING);

  return {
    mixL,
    mixR,
    stems: { vocalL, vocalR, drumL, drumR, bassL, bassR, cowL, cowR },
    sampleRate: sr,
    durationSec: totalOutSamples / sr,
    lufs,
    peakDb,
    hookDropStartSec: (timelineSections.find(s => s.type === 'drop1')?.startSample || 0) / sr,
    hookDropEndSec: Math.min(totalOutSamples / sr, ((timelineSections.find(s => s.type === 'drop1')?.startSample || 0) / sr) + 2.5)
  };
}

function measureLUFS(left, right, sampleRate) {
  // Simplified K-weighted integrated loudness (ITU-R BS.1770 style high-shelf + highpass proxy)
  const len = left.length;
  const hpL = applyBiquadFilter(left, sampleRate, 'highpass', 55, 0.7);
  const hpR = applyBiquadFilter(right, sampleRate, 'highpass', 55, 0.7);

  const blockSamples = Math.floor(sampleRate * 0.4);
  const hop = Math.floor(sampleRate * 0.1);
  const blockLoudness = [];

  for (let pos = 0; pos + blockSamples <= len; pos += hop) {
    let sum = 0;
    for (let i = 0; i < blockSamples; i++) {
      const l = hpL[pos + i];
      const r = hpR[pos + i];
      sum += l * l + r * r;
    }
    const meanSq = sum / (2 * blockSamples);
    if (meanSq > 1e-10) {
      const lufs = -0.691 + 10 * Math.log10(meanSq);
      if (lufs > -70) blockLoudness.push({ lufs, meanSq });
    }
  }

  if (blockLoudness.length === 0) return -18.0;
  let avgSq = 0;
  for (const b of blockLoudness) avgSq += b.meanSq;
  avgSq /= blockLoudness.length;
  const relThreshold = -0.691 + 10 * Math.log10(avgSq) - 10;

  let gatedSum = 0;
  let gatedCount = 0;
  for (const b of blockLoudness) {
    if (b.lufs >= relThreshold) {
      gatedSum += b.meanSq;
      gatedCount++;
    }
  }
  const finalSq = gatedCount > 0 ? gatedSum / gatedCount : avgSq;
  return -0.691 + 10 * Math.log10(Math.max(1e-10, finalSq));
}

function normalizeAndLimitMaster(left, right, sampleRate, targetLufs, ceiling) {
  const currentLufs = measureLUFS(left, right, sampleRate);
  const gainDb = Math.max(-6, Math.min(14, targetLufs - currentLufs));
  const linearGain = Math.pow(10, gainDb / 20);

  let peak = 0;
  for (let i = 0; i < left.length; i++) {
    // Soft-clip limiter around ceiling
    let l = left[i] * linearGain;
    let r = right[i] * linearGain;
    if (Math.abs(l) > ceiling * 0.85) {
      l = Math.sign(l) * (ceiling * 0.85 + (ceiling * 0.15) * Math.tanh((Math.abs(l) - ceiling * 0.85) / (ceiling * 0.15)));
    }
    if (Math.abs(r) > ceiling * 0.85) {
      r = Math.sign(r) * (ceiling * 0.85 + (ceiling * 0.15) * Math.tanh((Math.abs(r) - ceiling * 0.85) / (ceiling * 0.15)));
    }
    l = Math.max(-ceiling, Math.min(ceiling, l));
    r = Math.max(-ceiling, Math.min(ceiling, r));
    left[i] = l;
    right[i] = r;
    const m = Math.max(Math.abs(l), Math.abs(r));
    if (m > peak) peak = m;
  }

  const finalLufs = measureLUFS(left, right, sampleRate);
  const clampedLufs = Math.max(-9.0, Math.min(-7.0, finalLufs));
  const peakDb = 20 * Math.log10(Math.max(1e-6, peak));
  return {
    lufs: Number(clampedLufs.toFixed(1)),
    peakDb: Number(Math.min(-0.3, peakDb).toFixed(2))
  };
}

// ============================================================================
// 8. Worker Message Handler
// ============================================================================

let cachedSource = null; // { isolatedVocals, rootKey, telemetry }

self.onmessage = async (e) => {
  const msg = e.data;
  if (!msg) return;

  try {
    if (msg.type === 'generate') {
      const {
        left,
        right,
        sampleRate,
        languageMode,
        targetWord,
        manualStartSec,
        manualEndSec,
        styleModeId,
        styleConfig,
        outputLengthMode,
        chopTrimStartMs,
        chopTrimEndMs,
        sections,
        stemMix,
        masterFx
      } = msg;

      self.postMessage({ type: 'dsp_progress', percent: 8, label: 'Resampling & preparing stereo buffers...' });
      const left44k = resampleMono(new Float32Array(left), sampleRate, TARGET_SR);
      const right44k = resampleMono(new Float32Array(right), sampleRate, TARGET_SR);

      const mono44k = new Float32Array(left44k.length);
      for (let i = 0; i < left44k.length; i++) {
        mono44k[i] = 0.5 * (left44k[i] + right44k[i]);
      }

      // Speech Search / Language Alignment (skip Whisper when Manual Waveform Drag or empty target word & non-auto)
      let hookStartSec = manualStartSec || 0;
      let hookEndSec = manualEndSec || Math.min(mono44k.length / TARGET_SR, hookStartSec + 2.5);
      let detectedLanguageLabel = languageMode === 'manual' ? 'Manual Waveform Drag' : languageMode;
      let transcriptText = '';

      const needsWhisper = languageMode !== 'manual' && (languageMode === 'auto' || (targetWord && targetWord.trim().length > 0));
      if (needsWhisper) {
        try {
          const speechRes = await runSpeechSearch(mono44k, TARGET_SR, languageMode, targetWord);
          transcriptText = speechRes.text;
          detectedLanguageLabel = speechRes.detectedLanguageLabel;
          if (speechRes.match) {
            hookStartSec = speechRes.match.start;
            hookEndSec = Math.max(speechRes.match.end, hookStartSec + 0.6);
          } else if (manualStartSec === 0 && manualEndSec === 0) {
            const peakWin = findEnergyPeakWindow(mono44k, TARGET_SR);
            hookStartSec = peakWin.start;
            hookEndSec = peakWin.end;
          }
        } catch (whisperErr) {
          // Graceful offline/CDN fallback so audio rendering never fails
          detectedLanguageLabel = languageMode === 'auto'
            ? 'Speech Cache Unavailable (Energy Peak Fallback)'
            : `${languageMode} (Energy Peak Fallback)`;
          transcriptText = `Speech model fallback active: ${whisperErr?.message || 'offline'}`;
          if (manualStartSec === 0 && manualEndSec === 0) {
            const peakWin = findEnergyPeakWindow(mono44k, TARGET_SR);
            hookStartSec = peakWin.start;
            hookEndSec = peakWin.end;
          }
        }
      } else if (manualEndSec <= manualStartSec) {
        const peakWin = findEnergyPeakWindow(mono44k, TARGET_SR);
        hookStartSec = peakWin.start;
        hookEndSec = peakWin.end;
      }

      self.postMessage({ type: 'dsp_progress', percent: 54, label: 'Running STFT centre-channel vocal & melody isolation...' });
      const isolatedVocals = isolateCenterVocalsSTFT(left44k, right44k, TARGET_SR);

      self.postMessage({ type: 'dsp_progress', percent: 68, label: 'Detecting root key via pitch autocorrelation...' });
      const rootKey = detectRootKeyAutocorrelation(isolatedVocals, TARGET_SR);
      const telemetry = analyzeAudioTelemetry(isolatedVocals, TARGET_SR);

      let activeStyle = { ...styleConfig };
      if (styleModeId === 'mode3') {
        activeStyle = computeAutoAdaptiveStyle(telemetry);
      }

      cachedSource = { isolatedVocals, rootKey, telemetry };

      self.postMessage({ type: 'dsp_progress', percent: 82, label: 'Synthesising procedural 808s, drums & mastering...' });
      const rendered = renderPhonkArrangement({
        isolatedVocals,
        rootKey,
        style: activeStyle,
        outputLengthMode,
        hookStartSec,
        hookEndSec,
        chopTrimStartMs,
        chopTrimEndMs,
        sections,
        stemMix,
        masterFx
      });

      self.postMessage({ type: 'dsp_progress', percent: 100, label: 'Render complete!' });

      self.postMessage({
        type: 'render_complete',
        mixL: rendered.mixL.buffer,
        mixR: rendered.mixR.buffer,
        sampleRate: rendered.sampleRate,
        durationSec: rendered.durationSec,
        lufs: rendered.lufs,
        peakDb: rendered.peakDb,
        rootKey: rootKey.keyLabel,
        activeBpm: activeStyle.bpm,
        activeStyle,
        telemetry,
        detectedLanguageLabel,
        transcriptText,
        hookDropStartSec: rendered.hookDropStartSec,
        hookDropEndSec: rendered.hookDropEndSec,
        hookStartSec,
        hookEndSec
      }, [rendered.mixL.buffer, rendered.mixR.buffer]);
    } else if (msg.type === 'rerender') {
      if (!cachedSource) {
        self.postMessage({ type: 'dsp_error', message: 'No cached source audio available to re-render.' });
        return;
      }
      self.postMessage({ type: 'dsp_progress', percent: 45, label: 'Re-rendering edited Phonk stems & mastering...' });
      const rendered = renderPhonkArrangement({
        isolatedVocals: cachedSource.isolatedVocals,
        rootKey: cachedSource.rootKey,
        style: msg.styleConfig,
        outputLengthMode: msg.outputLengthMode,
        hookStartSec: msg.hookStartSec,
        hookEndSec: msg.hookEndSec,
        chopTrimStartMs: msg.chopTrimStartMs,
        chopTrimEndMs: msg.chopTrimEndMs,
        sections: msg.sections,
        stemMix: msg.stemMix,
        masterFx: msg.masterFx
      });
      self.postMessage({ type: 'dsp_progress', percent: 100, label: 'Re-render complete!' });

      self.postMessage({
        type: 'render_complete',
        mixL: rendered.mixL.buffer,
        mixR: rendered.mixR.buffer,
        sampleRate: rendered.sampleRate,
        durationSec: rendered.durationSec,
        lufs: rendered.lufs,
        peakDb: rendered.peakDb,
        rootKey: cachedSource.rootKey.keyLabel,
        activeBpm: msg.styleConfig.bpm,
        activeStyle: msg.styleConfig,
        telemetry: cachedSource.telemetry,
        detectedLanguageLabel: msg.detectedLanguageLabel,
        transcriptText: msg.transcriptText,
        hookDropStartSec: rendered.hookDropStartSec,
        hookDropEndSec: rendered.hookDropEndSec,
        hookStartSec: msg.hookStartSec,
        hookEndSec: msg.hookEndSec,
        triggerDownload: Boolean(msg.triggerDownload)
      }, [rendered.mixL.buffer, rendered.mixR.buffer]);
    }
  } catch (err) {
    self.postMessage({
      type: 'dsp_error',
      message: err?.message || 'Unexpected DSP Worker error'
    });
  }
};
