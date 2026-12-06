/**
 * Phonk Lite Studio — Client-Side UI, Audio I/O & Export Controller
 * Built by Ojus Wankhede using AI
 */

(() => {
  'use strict';

  const WATERMARK_TEXT = 'Built by Ojus Wankhede using AI';
  const PRESETS_STORAGE_KEY = 'phonk_lite_custom_presets_v1';
  const MAX_RECOMMENDED_BYTES = 100 * 1024 * 1024; // 100 MB
  const MAX_HARD_BYTES = 500 * 1024 * 1024;        // 500 MB

  const FALLBACK_STYLES = {
    modes: [
      {
        id: 'mode1',
        name: 'Desi Ad-Jingle Bounce (Tamborzão Montagem)',
        shortName: 'Desi Ad-Jingle Bounce',
        badge: '145 BPM • Montagem',
        hint: 'Fast 145 BPM Baile Funk bounce with sharp syllable stutters, telephone EQ (300 Hz–3.5 kHz), and heavy square-clipped 808s — ideal for viral ad jingles, public announcements, and punchy dialogues.',
        defaults: {
          bpm: 145, drumPattern: 'tamborzao', vocalPitch: 0, vocalFilter: 'telephone',
          stutterRhythm: '1/16', cowbellPattern: 'offbeat_stab', bassDrive: 0.85,
          sidechainDepth: 0.78, reverbMix: 0.14, pitchRiser: true
        }
      },
      {
        id: 'mode2',
        name: 'Nostalgia Melodic Hardtekk (Cowbell Lead)',
        shortName: 'Nostalgia Hardtekk',
        badge: '138 BPM • Cowbell Lead',
        hint: '138 BPM driving four-on-the-floor kick with -3 semitone vocal pitch shift, atmospheric reverb, and key-locked 808 cowbell melodies — ideal for retro themes, cartoon intros, and nostalgic hooks.',
        defaults: {
          bpm: 138, drumPattern: 'hardtekk', vocalPitch: -3, vocalFilter: 'clean',
          stutterRhythm: '1/8', cowbellPattern: 'auto_melodic', bassDrive: 0.65,
          sidechainDepth: 0.72, reverbMix: 0.34, pitchRiser: true
        }
      },
      {
        id: 'mode3',
        name: 'Auto-Adaptive AI Style',
        shortName: 'Auto-Adaptive AI',
        badge: 'Adaptive DSP',
        hint: "Analyses your clip's melodic stability, syllable transient peaks, spectral brightness, and dynamic crest factor to synthesise bespoke BPM, stutter cadence (triplet vs. 1/16th), cowbell harmony, and distortion automatically.",
        defaults: {
          bpm: 142, drumPattern: 'tamborzao', vocalPitch: -1, vocalFilter: 'clean',
          stutterRhythm: 'triplet', cowbellPattern: 'phrygian_riff', bassDrive: 0.72,
          sidechainDepth: 0.75, reverbMix: 0.22, pitchRiser: true
        }
      },
      {
        id: 'mode4',
        name: 'Custom User Style Studio',
        shortName: 'Custom Style Studio',
        badge: 'User Presets',
        hint: 'Create, name, save, edit, export, and import your own custom Phonk presets locally.',
        defaults: {
          bpm: 140, drumPattern: 'tamborzao', vocalPitch: -2, vocalFilter: 'clean',
          stutterRhythm: '1/16', cowbellPattern: 'auto_melodic', bassDrive: 0.70,
          sidechainDepth: 0.70, reverbMix: 0.20, pitchRiser: true
        }
      }
    ]
  };

  // Application State
  const state = {
    stylesData: FALLBACK_STYLES,
    selectedModeId: 'mode1',
    outputLengthMode: 'full', // 'full' | 'short'
    sourceFile: null,
    sourceLeft: null,
    sourceRight: null,
    sourceSampleRate: 44100,
    sourceDurationSec: 0,
    manualStartSec: 0,
    manualEndSec: 0,
    isDraggingWave: false,
    dragAnchorRatio: 0,

    // Rendered track state
    renderedLeft: null,
    renderedRight: null,
    renderedSampleRate: 44100,
    renderedDurationSec: 0,
    renderedMeta: null,
    activeStyleConfig: null,

    // Playback state
    audioCtx: null,
    playSource: null,
    isPlaying: false,
    playOffsetSec: 0,
    playStartCtxTime: 0,
    rafId: null,

    // Worker
    worker: null,
    isGenerating: false,

    // Stem Mixer
    stems: {
      vocals: { gain: 1.0, muted: false, solo: false },
      drums: { gain: 1.0, muted: false, solo: false },
      bass808: { gain: 1.0, muted: false, solo: false },
      cowbell: { gain: 1.0, muted: false, solo: false }
    }
  };

  // DOM helpers
  const $ = (id) => document.getElementById(id);

  function formatTime(sec) {
    if (!Number.isFinite(sec) || sec < 0) return '00:00';
    const m = Math.floor(sec / 60);
    const s = Math.floor(sec % 60);
    return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
  }

  function formatBytes(bytes) {
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function getAudioContext() {
    if (!state.audioCtx) {
      const Ctx = window.AudioContext || window.webkitAudioContext;
      state.audioCtx = new Ctx();
    }
    if (state.audioCtx.state === 'suspended') {
      state.audioCtx.resume();
    }
    return state.audioCtx;
  }

  // ============================================================================
  // 1. Initialization & Style Loading
  // ============================================================================

  async function init() {
    updateCoiBadge();
    try {
      const res = await fetch('styles.json', { cache: 'no-cache' });
      if (res.ok) {
        state.stylesData = await res.json();
      }
    } catch (_) {
      state.stylesData = FALLBACK_STYLES;
    }

    renderStyleCards();
    refreshSavedPresetsDropdown();
    bindEvents();
  }

  function updateCoiBadge() {
    const pill = $('coiStatusPill');
    if (!pill) return;
    if (window.crossOriginIsolated) {
      pill.textContent = 'Multi-Thread WASM Isolated';
      pill.title = 'Cross-Origin Isolation (COOP/COEP) active: SharedArrayBuffer multi-threaded WASM enabled.';
    } else {
      pill.textContent = 'Client WASM Ready';
    }
  }

  function renderStyleCards() {
    const grid = $('styleCardsGrid');
    grid.innerHTML = '';
    for (const mode of state.stylesData.modes) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = `style-card${mode.id === state.selectedModeId ? ' active' : ''}`;
      btn.dataset.modeId = mode.id;
      btn.setAttribute('aria-pressed', mode.id === state.selectedModeId ? 'true' : 'false');
      btn.innerHTML = `
        <div class="style-card-head">
          <strong>${escapeHtml(mode.name)}</strong>
          <span class="style-badge">${escapeHtml(mode.badge)}</span>
        </div>
        <p>${escapeHtml(mode.hint)}</p>
      `;
      btn.addEventListener('click', () => selectStyleMode(mode.id));
      grid.appendChild(btn);
    }
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function selectStyleMode(modeId) {
    state.selectedModeId = modeId;
    document.querySelectorAll('.style-card').forEach((card) => {
      const active = card.dataset.modeId === modeId;
      card.classList.toggle('active', active);
      card.setAttribute('aria-pressed', active ? 'true' : 'false');
    });

    const customBox = $('customStyleStudio');
    customBox.classList.toggle('hidden', modeId !== 'mode4');
  }

  function getActiveStyleConfig() {
    if (state.selectedModeId === 'mode4') {
      return {
        bpm: Number($('customBpmRange').value),
        drumPattern: $('customDrumSelect').value,
        vocalPitch: Number($('customPitchRange').value),
        vocalFilter: $('customVocalFilterSelect').value,
        stutterRhythm: $('customStutterSelect').value,
        cowbellPattern: $('customCowbellSelect').value,
        bassDrive: Number($('customBassDriveRange').value) / 100,
        sidechainDepth: Number($('customSidechainRange').value) / 100,
        reverbMix: 0.2,
        pitchRiser: true
      };
    }
    const mode = state.stylesData.modes.find(m => m.id === state.selectedModeId) || state.stylesData.modes[0];
    return { ...mode.defaults };
  }

  // ============================================================================
  // 2. Custom Style Presets (localStorage + Import/Export JSON)
  // ============================================================================

  function loadCustomPresets() {
    try {
      const raw = localStorage.getItem(PRESETS_STORAGE_KEY);
      const parsed = raw ? JSON.parse(raw) : [];
      return Array.isArray(parsed) ? parsed : [];
    } catch (_) {
      return [];
    }
  }

  function saveCustomPresetsList(list) {
    localStorage.setItem(PRESETS_STORAGE_KEY, JSON.stringify(list));
  }

  function refreshSavedPresetsDropdown(selectedName = '') {
    const select = $('savedPresetsSelect');
    const presets = loadCustomPresets();
    select.innerHTML = '<option value="">-- Select Saved Preset --</option>';
    for (const p of presets) {
      const opt = document.createElement('option');
      opt.value = p.name;
      opt.textContent = `${p.name} (${p.config.bpm} BPM)`;
      if (p.name === selectedName) opt.selected = true;
      select.appendChild(opt);
    }
  }

  function applyConfigToCustomUI(cfg) {
    if (!cfg) return;
    $('customBpmRange').value = cfg.bpm ?? 140;
    $('customBpmVal').textContent = $('customBpmRange').value;
    $('customDrumSelect').value = cfg.drumPattern ?? 'tamborzao';
    $('customPitchRange').value = cfg.vocalPitch ?? -2;
    $('customPitchVal').textContent = $('customPitchRange').value;
    $('customVocalFilterSelect').value = cfg.vocalFilter ?? 'clean';
    $('customStutterSelect').value = cfg.stutterRhythm ?? '1/16';
    $('customCowbellSelect').value = cfg.cowbellPattern ?? 'auto_melodic';
    const drivePct = Math.round((cfg.bassDrive ?? 0.7) * 100);
    $('customBassDriveRange').value = drivePct;
    $('customBassDriveVal').textContent = `${drivePct}%`;
    const scPct = Math.round((cfg.sidechainDepth ?? 0.7) * 100);
    $('customSidechainRange').value = scPct;
    $('customSidechainVal').textContent = `${scPct}%`;
  }

  function showCustomStatus(text) {
    const el = $('customPresetStatus');
    el.textContent = text;
    el.classList.remove('hidden');
  }

  // ============================================================================
  // 3. File Upload, Guardrails, Decoding & Synthetic Demo Hook
  // ============================================================================

  async function handleFileSelected(file) {
    if (!file) return;
    $('fileLimitBanner').classList.add('hidden');
    $('highRamBanner').classList.add('hidden');

    if (file.size > MAX_HARD_BYTES) {
      $('fileLimitBanner').textContent =
        `File blocked (${formatBytes(file.size)}): Files above 500 MB are blocked to prevent browser tab crashes.`;
      $('fileLimitBanner').classList.remove('hidden');
      $('generateTrackBtn').disabled = true;
      return;
    }

    if (file.size > MAX_RECOMMENDED_BYTES) {
      $('highRamBanner').classList.remove('hidden');
    }

    try {
      const arrayBuffer = await file.arrayBuffer();
      const ctx = getAudioContext();
      const decoded = await ctx.decodeAudioData(arrayBuffer);

      const left = decoded.getChannelData(0);
      const right = decoded.numberOfChannels > 1 ? decoded.getChannelData(1) : left;

      loadDecodedBuffers({
        name: file.name,
        sizeBytes: file.size,
        left: new Float32Array(left),
        right: new Float32Array(right),
        sampleRate: decoded.sampleRate
      });
    } catch (err) {
      $('fileLimitBanner').textContent =
        `Could not decode "${file.name}". Please ensure it is a valid MP3, WAV, M4A, OGG, or MP4 audio/video file.`;
      $('fileLimitBanner').classList.remove('hidden');
      $('generateTrackBtn').disabled = true;
    }
  }

  function loadDecodedBuffers({ name, sizeBytes, left, right, sampleRate }) {
    state.sourceFile = { name, sizeBytes };
    state.sourceLeft = left;
    state.sourceRight = right;
    state.sourceSampleRate = sampleRate;
    state.sourceDurationSec = left.length / sampleRate;
    state.manualStartSec = Math.min(state.sourceDurationSec * 0.25, Math.max(0, state.sourceDurationSec - 3));
    state.manualEndSec = Math.min(state.sourceDurationSec, state.manualStartSec + 2.5);

    $('sourceFileName').textContent = name;
    $('sourceFileSize').textContent = formatBytes(sizeBytes);
    $('sourceDuration').textContent = `${state.sourceDurationSec.toFixed(2)}s`;
    $('sourceSampleRate').textContent = `${sampleRate} Hz`;
    $('sourceMetaBar').classList.remove('hidden');
    $('waveformBox').classList.remove('hidden');
    $('generateTrackBtn').disabled = false;

    drawSourceWaveform();
    updateWaveformReadout();
  }

  function loadSyntheticDemoHook() {
    const sr = 44100;
    const durationSec = 8.0;
    const len = Math.floor(sr * durationSec);
    const left = new Float32Array(len);
    const right = new Float32Array(len);

    // Synthesize a clean speech-like formant + nostalgic minor melody hook (zero copyrighted audio)
    const notes = [174.61, 207.65, 233.08, 261.63]; // F3, G#3, A#3, C4
    for (let i = 0; i < len; i++) {
      const t = i / sr;
      const noteFreq = notes[Math.floor(t * 2) % notes.length];
      // Melodic pad
      const melody = 0.24 * Math.sin(2 * Math.PI * noteFreq * t) + 0.1 * Math.sin(4 * Math.PI * noteFreq * t);
      // Vocal-like cadence burst centered around 2.5s - 5.0s
      let vocal = 0;
      if (t >= 2.2 && t <= 5.2) {
        const syllableEnv = Math.pow(Math.max(0, Math.sin(Math.PI * ((t - 2.2) / 0.35))), 2);
        const f0 = 195 + 25 * Math.sin(2 * Math.PI * 1.4 * t);
        const f1 = 720 + 180 * Math.sin(2 * Math.PI * 2.1 * t);
        vocal = syllableEnv * (0.42 * Math.sin(2 * Math.PI * f0 * t) + 0.22 * Math.sin(2 * Math.PI * f1 * t));
      }
      left[i] = Math.tanh(melody + vocal);
      right[i] = Math.tanh(melody * 0.92 + vocal);
    }

    $('fileLimitBanner').classList.add('hidden');
    $('highRamBanner').classList.add('hidden');

    loadDecodedBuffers({
      name: 'synthetic_demo_hook.wav',
      sizeBytes: len * 4,
      left,
      right,
      sampleRate: sr
    });
  }

  function drawSourceWaveform() {
    const canvas = $('sourceWaveformCanvas');
    if (!canvas || !state.sourceLeft) return;
    const ctx = canvas.getContext('2d');
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    // Background grid
    ctx.fillStyle = '#07080d';
    ctx.fillRect(0, 0, w, h);

    // Highlight selected hook window
    if (state.sourceDurationSec > 0 && state.manualEndSec > state.manualStartSec) {
      const x1 = (state.manualStartSec / state.sourceDurationSec) * w;
      const x2 = (state.manualEndSec / state.sourceDurationSec) * w;
      ctx.fillStyle = 'rgba(34, 211, 238, 0.18)';
      ctx.fillRect(x1, 0, Math.max(4, x2 - x1), h);
      ctx.strokeStyle = '#22d3ee';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(x1, 0); ctx.lineTo(x1, h);
      ctx.moveTo(x2, 0); ctx.lineTo(x2, h);
      ctx.stroke();
    }

    const data = state.sourceLeft;
    const step = Math.max(1, Math.floor(data.length / w));
    const mid = h / 2;
    ctx.fillStyle = '#8b5cf6';

    for (let x = 0; x < w; x++) {
      let min = 1;
      let max = -1;
      const start = x * step;
      for (let j = 0; j < step; j += Math.max(1, Math.floor(step / 12))) {
        const v = data[start + j] || 0;
        if (v < min) min = v;
        if (v > max) max = v;
      }
      const yTop = mid + min * (mid - 8);
      const yBot = mid + max * (mid - 8);
      ctx.fillRect(x, yTop, 1, Math.max(1, yBot - yTop));
    }
  }

  function updateWaveformReadout() {
    $('waveformWindowReadout').textContent =
      `Hook Window: ${state.manualStartSec.toFixed(2)}s – ${state.manualEndSec.toFixed(2)}s (drag to adjust)`;
  }

  function drawOutputWaveform(progressRatio = 0) {
    const canvas = $('outputWaveformCanvas');
    if (!canvas || !state.renderedLeft) return;
    const ctx = canvas.getContext('2d');
    const w = canvas.width;
    const h = canvas.height;
    ctx.fillStyle = '#07080d';
    ctx.fillRect(0, 0, w, h);

    const data = state.renderedLeft;
    const step = Math.max(1, Math.floor(data.length / w));
    const mid = h / 2;
    const playX = Math.floor(progressRatio * w);

    for (let x = 0; x < w; x++) {
      let maxAbs = 0;
      const start = x * step;
      for (let j = 0; j < step; j += Math.max(1, Math.floor(step / 10))) {
        const v = Math.abs(data[start + j] || 0);
        if (v > maxAbs) maxAbs = v;
      }
      const barH = Math.max(2, maxAbs * (h - 10));
      ctx.fillStyle = x <= playX ? '#22d3ee' : '#f43f5e';
      ctx.fillRect(x, mid - barH / 2, 1, barH);
    }
  }

  // ============================================================================
  // 4. Web Worker Communication & Generation
  // ============================================================================

  function ensureWorker() {
    if (state.worker) return state.worker;
    state.worker = new Worker('dsp-worker.js', { type: 'module' });
    state.worker.onmessage = handleWorkerMessage;
    state.worker.onerror = (err) => {
      state.isGenerating = false;
      $('generateTrackBtn').disabled = false;
      $('dspProgressLabel').textContent = `Worker error: ${err.message || 'Unknown error'}`;
    };
    return state.worker;
  }

  function handleWorkerMessage(e) {
    const msg = e.data;
    if (!msg) return;

    if (msg.type === 'whisper_progress') {
      $('whisperProgressCard').classList.remove('hidden');
      $('whisperProgressLabel').textContent = msg.label || 'Downloading Whisper-Base...';
      $('whisperProgressPct').textContent = `${msg.percent}%`;
      $('whisperProgressFill').style.width = `${msg.percent}%`;
      return;
    }

    if (msg.type === 'dsp_progress') {
      $('dspProgressBox').classList.remove('hidden');
      $('dspProgressLabel').textContent = msg.label || 'Processing...';
      $('dspProgressPct').textContent = `${msg.percent}%`;
      $('dspProgressFill').style.width = `${msg.percent}%`;
      return;
    }

    if (msg.type === 'dsp_error') {
      state.isGenerating = false;
      $('generateTrackBtn').disabled = false;
      $('reRenderEditedBtn').disabled = false;
      $('dspProgressLabel').textContent = `Error: ${msg.message}`;
      return;
    }

    if (msg.type === 'render_complete') {
      state.isGenerating = false;
      $('generateTrackBtn').disabled = false;
      $('reRenderEditedBtn').disabled = false;

      stopPlayback();

      state.renderedLeft = new Float32Array(msg.mixL);
      state.renderedRight = new Float32Array(msg.mixR);
      state.renderedSampleRate = msg.sampleRate;
      state.renderedDurationSec = msg.durationSec;
      state.activeStyleConfig = msg.activeStyle;
      state.renderedMeta = msg;
      state.playOffsetSec = 0;

      // Update Track Ready Preview Card
      $('trackReadyPanel').classList.remove('hidden');
      const modeObj = state.stylesData.modes.find(m => m.id === state.selectedModeId);
      $('trackReadyModeBadge').textContent = modeObj ? modeObj.shortName : state.selectedModeId;

      $('metricDuration').textContent =
        state.outputLengthMode === 'full'
          ? `${msg.durationSec.toFixed(2)}s (1:1 Exact)`
          : `${msg.durationSec.toFixed(2)}s (Viral Cut)`;
      $('metricKey').textContent = msg.rootKey;
      $('metricBpm').textContent = `${msg.activeBpm} BPM`;
      $('metricHookWindow').textContent =
        `${msg.hookDropStartSec.toFixed(2)}s – ${msg.hookDropEndSec.toFixed(2)}s`;
      $('metricLanguage').textContent = msg.detectedLanguageLabel || 'Manual';
      $('metricLoudness').textContent = `${msg.lufs} LUFS / ${msg.peakDb} dBFS`;

      // Language badge & transcript
      const langBadge = $('detectedLangBadge');
      langBadge.textContent = `Detected: ${msg.detectedLanguageLabel}`;
      langBadge.classList.remove('hidden');

      if (msg.transcriptText) {
        $('transcriptText').textContent = msg.transcriptText;
        $('transcriptPreview').classList.remove('hidden');
      }

      // Adaptive AI telemetry chips for Mode 3
      if (state.selectedModeId === 'mode3' && msg.telemetry) {
        const t = msg.telemetry;
        $('adaptiveChips').innerHTML = `
          <span class="adaptive-chip">Melodic Stability: ${t.melodicStability}</span>
          <span class="adaptive-chip">Syllable Peaks/s: ${t.syllableTransientsPerSec}</span>
          <span class="adaptive-chip">Spectral Brightness: ${t.spectralBrightness}</span>
          <span class="adaptive-chip">Crest Factor: ${t.crestFactorDb} dB</span>
          <span class="adaptive-chip">Synthesised: ${msg.activeBpm} BPM • ${msg.activeStyle.stutterRhythm}</span>
        `;
        $('adaptiveTelemetry').classList.remove('hidden');
      } else {
        $('adaptiveTelemetry').classList.add('hidden');
      }

      // Sync Studio Editor sliders with active style
      syncEditorControlsFromStyle(msg.activeStyle, msg);

      // Update waveform & time readout
      $('previewCurrentTime').textContent = '00:00';
      $('previewTotalTime').textContent = formatTime(msg.durationSec);
      $('previewSeekBar').value = 0;
      drawOutputWaveform(0);

      if (msg.triggerDownload) {
        downloadWavFile();
      } else {
        $('trackReadyPanel').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
      }
    }
  }

  function getEditorSections() {
    const sections = {};
    document.querySelectorAll('.arr-section-toggle').forEach((cb) => {
      sections[cb.value] = cb.checked;
    });
    return sections;
  }

  function getMasterFxConfig() {
    return {
      overdrive: Number($('fxOverdriveRange').value) / 100,
      sidechainDepth: Number($('fxSidechainRange').value) / 100,
      reverbMix: Number($('fxReverbRange').value) / 100
    };
  }

  function syncEditorControlsFromStyle(style, meta) {
    $('editorBpmRange').value = style.bpm;
    $('editorBpmVal').textContent = style.bpm;
    $('editorPitchRange').value = style.vocalPitch;
    $('editorPitchVal').textContent = style.vocalPitch;
    $('editorStutterSelect').value = style.stutterRhythm;
    $('editorPitchRiserToggle').checked = style.pitchRiser !== false;

    const overPct = Math.round((style.bassDrive ?? 0.75) * 100);
    const scPct = Math.round((style.sidechainDepth ?? 0.75) * 100);
    const revPct = Math.round((style.reverbMix ?? 0.2) * 100);
    $('fxOverdriveRange').value = overPct;
    $('fxOverdriveVal').textContent = `${overPct}%`;
    $('fxSidechainRange').value = scPct;
    $('fxSidechainVal').textContent = `${scPct}%`;
    $('fxReverbRange').value = revPct;
    $('fxReverbVal').textContent = `${revPct}%`;

    const maxMs = Math.max(500, Math.round(state.sourceDurationSec * 1000));
    $('chopStartMsRange').max = maxMs;
    $('chopEndMsRange').max = maxMs;
    $('chopStartMsRange').value = 0;
    $('chopStartMsVal').textContent = '0 ms';
    const defEnd = Math.min(maxMs, Math.max(500, Math.round(((meta.hookEndSec - meta.hookStartSec) || 2.5) * 1000)));
    $('chopEndMsRange').value = defEnd;
    $('chopEndMsVal').textContent = `${defEnd} ms`;
  }

  function startGeneration() {
    if (!state.sourceLeft || state.isGenerating) return;
    state.isGenerating = true;
    $('generateTrackBtn').disabled = true;

    // Ensure Studio Editor stays hidden on fresh generation (Preview-First Workflow)
    $('studioEditorPanel').classList.add('hidden');
    $('toggleStudioEditorBtn').setAttribute('aria-expanded', 'false');
    $('toggleStudioEditorBtn').textContent = 'Edit Track in Studio';

    const styleConfig = getActiveStyleConfig();
    const worker = ensureWorker();

    // Clone buffers so main thread retains original audio for subsequent mode/length tests
    const leftCopy = state.sourceLeft.slice();
    const rightCopy = state.sourceRight.slice();

    worker.postMessage({
      type: 'generate',
      left: leftCopy.buffer,
      right: rightCopy.buffer,
      sampleRate: state.sourceSampleRate,
      languageMode: $('languageModeSelect').value,
      targetWord: $('targetWordInput').value,
      manualStartSec: state.manualStartSec,
      manualEndSec: state.manualEndSec,
      styleModeId: state.selectedModeId,
      styleConfig,
      outputLengthMode: state.outputLengthMode,
      chopTrimStartMs: 0,
      chopTrimEndMs: 2500,
      sections: { intro: true, stutter_build: true, drop1: true, breakdown: true, drop2: true },
      stemMix: state.stems,
      masterFx: {
        overdrive: styleConfig.bassDrive,
        sidechainDepth: styleConfig.sidechainDepth,
        reverbMix: styleConfig.reverbMix
      }
    }, [leftCopy.buffer, rightCopy.buffer]);
  }

  function triggerReRender(triggerDownload = false) {
    if (!state.renderedMeta || state.isGenerating) return;
    state.isGenerating = true;
    $('reRenderEditedBtn').disabled = true;

    const fx = getMasterFxConfig();
    const updatedStyle = {
      ...(state.activeStyleConfig || getActiveStyleConfig()),
      bpm: Number($('editorBpmRange').value),
      vocalPitch: Number($('editorPitchRange').value),
      stutterRhythm: $('editorStutterSelect').value,
      pitchRiser: $('editorPitchRiserToggle').checked,
      bassDrive: fx.overdrive,
      sidechainDepth: fx.sidechainDepth,
      reverbMix: fx.reverbMix
    };

    const worker = ensureWorker();
    worker.postMessage({
      type: 'rerender',
      styleConfig: updatedStyle,
      outputLengthMode: state.outputLengthMode,
      hookStartSec: state.renderedMeta.hookStartSec,
      hookEndSec: state.renderedMeta.hookEndSec,
      chopTrimStartMs: Number($('chopStartMsRange').value),
      chopTrimEndMs: Number($('chopEndMsRange').value),
      sections: getEditorSections(),
      stemMix: state.stems,
      masterFx: fx,
      detectedLanguageLabel: state.renderedMeta.detectedLanguageLabel,
      transcriptText: state.renderedMeta.transcriptText,
      triggerDownload
    });
  }

  // ============================================================================
  // 5. Interactive Audio Playback
  // ============================================================================

  function togglePlayPause() {
    if (!state.renderedLeft) return;
    if (state.isPlaying) {
      pausePlayback();
    } else {
      startPlayback(state.playOffsetSec);
    }
  }

  function startPlayback(offsetSec = 0) {
    if (!state.renderedLeft) return;
    stopPlayback();

    const ctx = getAudioContext();
    const sr = state.renderedSampleRate;
    const audioBuf = ctx.createBuffer(2, state.renderedLeft.length, sr);
    audioBuf.copyToChannel(state.renderedLeft, 0);
    audioBuf.copyToChannel(state.renderedRight, 1);

    const src = ctx.createBufferSource();
    src.buffer = audioBuf;
    src.connect(ctx.destination);

    const safeOffset = Math.max(0, Math.min(state.renderedDurationSec - 0.05, offsetSec));
    src.onended = () => {
      if (state.isPlaying) {
        state.isPlaying = false;
        state.playOffsetSec = 0;
        $('previewPlayIcon').innerHTML = '&#9654;';
        $('previewSeekBar').value = 0;
        $('previewCurrentTime').textContent = '00:00';
        drawOutputWaveform(0);
      }
    };

    src.start(0, safeOffset);
    state.playSource = src;
    state.isPlaying = true;
    state.playOffsetSec = safeOffset;
    state.playStartCtxTime = ctx.currentTime - safeOffset;
    $('previewPlayIcon').innerHTML = '&#10074;&#10074;';

    const tick = () => {
      if (!state.isPlaying) return;
      const elapsed = Math.min(state.renderedDurationSec, ctx.currentTime - state.playStartCtxTime);
      state.playOffsetSec = elapsed;
      const ratio = state.renderedDurationSec > 0 ? elapsed / state.renderedDurationSec : 0;
      $('previewSeekBar').value = Math.round(ratio * 1000);
      $('previewCurrentTime').textContent = formatTime(elapsed);
      drawOutputWaveform(ratio);
      state.rafId = requestAnimationFrame(tick);
    };
    state.rafId = requestAnimationFrame(tick);
  }

  function pausePlayback() {
    if (!state.isPlaying) return;
    const ctx = getAudioContext();
    state.playOffsetSec = Math.min(state.renderedDurationSec, ctx.currentTime - state.playStartCtxTime);
    stopPlayback(false);
  }

  function stopPlayback(resetOffset = true) {
    if (state.rafId) {
      cancelAnimationFrame(state.rafId);
      state.rafId = null;
    }
    if (state.playSource) {
      const src = state.playSource;
      state.playSource = null;
      src.onended = null;
      try { src.stop(); } catch (_) {}
    }
    state.isPlaying = false;
    if (resetOffset) state.playOffsetSec = 0;
    $('previewPlayIcon').innerHTML = '&#9654;';
  }

  function previewLiveChopWindow() {
    if (!state.sourceLeft || !state.renderedMeta) return;
    stopPlayback();
    const ctx = getAudioContext();
    const sr = state.sourceSampleRate;
    const baseStart = Math.floor(state.renderedMeta.hookStartSec * sr);
    const trimStart = Math.floor((Number($('chopStartMsRange').value) * sr) / 1000);
    const trimEnd = Math.floor((Number($('chopEndMsRange').value) * sr) / 1000);
    const sIdx = Math.max(0, Math.min(state.sourceLeft.length - 256, baseStart + trimStart));
    const eIdx = Math.min(state.sourceLeft.length, Math.max(sIdx + 512, baseStart + trimEnd));
    const len = eIdx - sIdx;

    const buf = ctx.createBuffer(2, len, sr);
    buf.copyToChannel(state.sourceLeft.subarray(sIdx, eIdx), 0);
    buf.copyToChannel(state.sourceRight.subarray(sIdx, eIdx), 1);

    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.connect(ctx.destination);
    src.start(0);
  }

  // ============================================================================
  // 6. WAV (with RIFF LIST -> INFO IART/ICMT) & MP3 (lamejs 320 kbps) Exporters
  // ============================================================================

  function encodeWav16BitWithMetadata(left, right, sampleRate) {
    const numSamples = left.length;
    const numChannels = 2;
    const dataByteLength = numSamples * numChannels * 2;

    const encoder = new TextEncoder();
    const metaBytes = encoder.encode(`${WATERMARK_TEXT}\0`); // 32 bytes (even-aligned)
    const padByte = metaBytes.length % 2 === 1 ? 1 : 0;
    const subChunkLen = metaBytes.length;
    const paddedSubLen = subChunkLen + padByte;

    // LIST -> INFO contains 'INFO' (4) + ('IART' (4) + size (4) + data) + ('ICMT' (4) + size (4) + data)
    const listPayloadSize = 4 + (8 + paddedSubLen) * 2;
    const totalSize = 12 + 24 + (8 + listPayloadSize) + (8 + dataByteLength);

    const buffer = new ArrayBuffer(totalSize);
    const view = new DataView(buffer);
    const bytes = new Uint8Array(buffer);

    let offset = 0;
    const writeStr = (str) => {
      for (let i = 0; i < str.length; i++) {
        view.setUint8(offset++, str.charCodeAt(i));
      }
    };

    // RIFF header
    writeStr('RIFF');
    view.setUint32(offset, totalSize - 8, true); offset += 4;
    writeStr('WAVE');

    // fmt chunk
    writeStr('fmt ');
    view.setUint32(offset, 16, true); offset += 4;
    view.setUint16(offset, 1, true); offset += 2; // PCM
    view.setUint16(offset, numChannels, true); offset += 2;
    view.setUint32(offset, sampleRate, true); offset += 4;
    view.setUint32(offset, sampleRate * numChannels * 2, true); offset += 4;
    view.setUint16(offset, numChannels * 2, true); offset += 2;
    view.setUint16(offset, 16, true); offset += 2;

    // LIST -> INFO chunk (IART + ICMT)
    writeStr('LIST');
    view.setUint32(offset, listPayloadSize, true); offset += 4;
    writeStr('INFO');

    for (const tag of ['IART', 'ICMT']) {
      writeStr(tag);
      view.setUint32(offset, subChunkLen, true); offset += 4;
      bytes.set(metaBytes, offset);
      offset += paddedSubLen;
    }

    // data chunk
    writeStr('data');
    view.setUint32(offset, dataByteLength, true); offset += 4;

    for (let i = 0; i < numSamples; i++) {
      const l = Math.max(-1, Math.min(1, left[i]));
      const r = Math.max(-1, Math.min(1, right[i]));
      view.setInt16(offset, l < 0 ? l * 0x8000 : l * 0x7fff, true);
      offset += 2;
      view.setInt16(offset, r < 0 ? r * 0x8000 : r * 0x7fff, true);
      offset += 2;
    }

    return new Blob([buffer], { type: 'audio/wav' });
  }

  function encodeMp3320kbps(left, right, sampleRate) {
    if (!window.lamejs || !window.lamejs.Mp3Encoder) {
      throw new Error('MP3 encoder (lamejs) is not loaded yet.');
    }

    const mp3Encoder = new window.lamejs.Mp3Encoder(2, sampleRate, 320);
    const numSamples = left.length;
    const leftInt16 = new Int16Array(numSamples);
    const rightInt16 = new Int16Array(numSamples);

    for (let i = 0; i < numSamples; i++) {
      const l = Math.max(-1, Math.min(1, left[i]));
      const r = Math.max(-1, Math.min(1, right[i]));
      leftInt16[i] = l < 0 ? l * 0x8000 : l * 0x7fff;
      rightInt16[i] = r < 0 ? r * 0x8000 : r * 0x7fff;
    }

    const mp3Data = [];
    const blockSize = 1152;
    for (let i = 0; i < numSamples; i += blockSize) {
      const lChunk = leftInt16.subarray(i, i + blockSize);
      const rChunk = rightInt16.subarray(i, i + blockSize);
      const mp3buf = mp3Encoder.encodeBuffer(lChunk, rChunk);
      if (mp3buf.length > 0) mp3Data.push(mp3buf);
    }
    const endBuf = mp3Encoder.flush();
    if (endBuf.length > 0) mp3Data.push(endBuf);

    return new Blob(mp3Data, { type: 'audio/mpeg' });
  }

  function buildDownloadFilename(ext) {
    const base = (state.sourceFile?.name || 'phonk_track').replace(/\.[^.]+$/, '').replace(/[^a-zA-Z0-9_-]+/g, '_');
    return `${base}_${state.selectedModeId}_${state.outputLengthMode}_OjusWankhedeAI.${ext}`;
  }

  function triggerBlobDownload(blob, filename) {
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(() => URL.revokeObjectURL(url), 10000);
  }

  function downloadWavFile() {
    if (!state.renderedLeft) return;
    const blob = encodeWav16BitWithMetadata(state.renderedLeft, state.renderedRight, state.renderedSampleRate);
    triggerBlobDownload(blob, buildDownloadFilename('wav'));
  }

  function downloadMp3File() {
    if (!state.renderedLeft) return;
    try {
      const blob = encodeMp3320kbps(state.renderedLeft, state.renderedRight, state.renderedSampleRate);
      triggerBlobDownload(blob, buildDownloadFilename('mp3'));
    } catch (err) {
      alert(`MP3 Export Note: ${err.message}`);
    }
  }

  // ============================================================================
  // 7. Modals & Event Bindings
  // ============================================================================

  function openModal(modalId) {
    const el = $(modalId);
    if (el) el.classList.remove('hidden');
  }

  function closeModal(modalId) {
    const el = $(modalId);
    if (el) el.classList.add('hidden');
  }

  function bindEvents() {
    // Modals
    document.querySelectorAll('[data-modal-open]').forEach((btn) => {
      btn.addEventListener('click', () => openModal(btn.dataset.modalOpen));
    });
    document.querySelectorAll('[data-modal-close]').forEach((btn) => {
      btn.addEventListener('click', () => closeModal(btn.dataset.modalClose));
    });
    document.querySelectorAll('.modal-backdrop').forEach((backdrop) => {
      backdrop.addEventListener('click', (e) => {
        if (e.target === backdrop) backdrop.classList.add('hidden');
      });
    });
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') {
        document.querySelectorAll('.modal-backdrop').forEach((m) => m.classList.add('hidden'));
      }
    });

    $('clearLocalCacheBtn').addEventListener('click', async () => {
      localStorage.removeItem(PRESETS_STORAGE_KEY);
      refreshSavedPresetsDropdown();
      try {
        if (window.caches) {
          const keys = await window.caches.keys();
          await Promise.all(keys.map((k) => window.caches.delete(k)));
        }
        if (window.indexedDB && indexedDB.databases) {
          const dbs = await indexedDB.databases();
          for (const db of dbs) {
            if (db.name) indexedDB.deleteDatabase(db.name);
          }
        }
      } catch (_) {}
      $('clearCacheStatus').textContent = 'Local presets and speech model caches cleared.';
    });

    // Drop zone & file input
    const dropZone = $('dropZone');
    const fileInput = $('mediaFileInput');
    dropZone.addEventListener('click', () => fileInput.click());
    dropZone.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        fileInput.click();
      }
    });
    fileInput.addEventListener('change', (e) => {
      if (e.target.files?.[0]) handleFileSelected(e.target.files[0]);
    });
    dropZone.addEventListener('dragover', (e) => {
      e.preventDefault();
      dropZone.classList.add('drag-over');
    });
    dropZone.addEventListener('dragleave', () => dropZone.classList.remove('drag-over'));
    dropZone.addEventListener('drop', (e) => {
      e.preventDefault();
      dropZone.classList.remove('drag-over');
      if (e.dataTransfer?.files?.[0]) handleFileSelected(e.dataTransfer.files[0]);
    });

    $('loadDemoHookBtn').addEventListener('click', loadSyntheticDemoHook);

    // Interactive waveform drag selection
    const waveCanvas = $('sourceWaveformCanvas');
    const getRatio = (evt) => {
      const rect = waveCanvas.getBoundingClientRect();
      return Math.max(0, Math.min(1, (evt.clientX - rect.left) / Math.max(1, rect.width)));
    };
    waveCanvas.addEventListener('mousedown', (e) => {
      if (!state.sourceDurationSec) return;
      state.isDraggingWave = true;
      state.dragAnchorRatio = getRatio(e);
      state.manualStartSec = state.dragAnchorRatio * state.sourceDurationSec;
      state.manualEndSec = Math.min(state.sourceDurationSec, state.manualStartSec + 1.0);
      drawSourceWaveform();
      updateWaveformReadout();
    });
    window.addEventListener('mousemove', (e) => {
      if (!state.isDraggingWave || !state.sourceDurationSec) return;
      const r = getRatio(e);
      const a = Math.min(state.dragAnchorRatio, r);
      const b = Math.max(state.dragAnchorRatio, r);
      state.manualStartSec = a * state.sourceDurationSec;
      state.manualEndSec = Math.max(state.manualStartSec + 0.3, b * state.sourceDurationSec);
      drawSourceWaveform();
      updateWaveformReadout();
    });
    window.addEventListener('mouseup', () => {
      state.isDraggingWave = false;
    });

    // Output Length Mode toggle
    document.querySelectorAll('.length-card').forEach((card) => {
      card.addEventListener('click', () => {
        state.outputLengthMode = card.dataset.lengthMode;
        document.querySelectorAll('.length-card').forEach((c) => {
          const active = c === card;
          c.classList.toggle('active', active);
          c.setAttribute('aria-pressed', active ? 'true' : 'false');
        });
      });
    });

    // Mode 4 Custom Studio controls
    $('customBpmRange').addEventListener('input', (e) => { $('customBpmVal').textContent = e.target.value; });
    $('customPitchRange').addEventListener('input', (e) => { $('customPitchVal').textContent = e.target.value; });
    $('customBassDriveRange').addEventListener('input', (e) => { $('customBassDriveVal').textContent = `${e.target.value}%`; });
    $('customSidechainRange').addEventListener('input', (e) => { $('customSidechainVal').textContent = `${e.target.value}%`; });

    $('saveCustomPresetBtn').addEventListener('click', () => {
      const name = $('customPresetNameInput').value.trim();
      if (!name) {
        showCustomStatus('Enter a preset name before saving.');
        return;
      }
      const presets = loadCustomPresets().filter(p => p.name !== name);
      presets.push({ name, config: getActiveStyleConfig() });
      saveCustomPresetsList(presets);
      refreshSavedPresetsDropdown(name);
      showCustomStatus(`Saved preset "${name}" locally.`);
    });

    $('savedPresetsSelect').addEventListener('change', (e) => {
      const name = e.target.value;
      if (!name) return;
      const found = loadCustomPresets().find(p => p.name === name);
      if (found) {
        $('customPresetNameInput').value = found.name;
        applyConfigToCustomUI(found.config);
        showCustomStatus(`Loaded preset "${found.name}".`);
      }
    });

    $('deleteCustomPresetBtn').addEventListener('click', () => {
      const name = $('savedPresetsSelect').value || $('customPresetNameInput').value.trim();
      if (!name) return;
      const presets = loadCustomPresets().filter(p => p.name !== name);
      saveCustomPresetsList(presets);
      refreshSavedPresetsDropdown();
      $('customPresetNameInput').value = '';
      showCustomStatus(`Deleted preset "${name}".`);
    });

    $('exportStyleJsonBtn').addEventListener('click', () => {
      const payload = {
        name: $('customPresetNameInput').value.trim() || 'Custom Phonk Style',
        builtBy: WATERMARK_TEXT,
        config: getActiveStyleConfig()
      };
      const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
      triggerBlobDownload(blob, 'phonk_custom_style_OjusWankhedeAI.json');
      showCustomStatus('Exported custom style JSON.');
    });

    $('importStyleJsonBtn').addEventListener('click', () => $('importStyleJsonInput').click());
    $('importStyleJsonInput').addEventListener('change', async (e) => {
      const file = e.target.files?.[0];
      if (!file) return;
      try {
        const data = JSON.parse(await file.text());
        const cfg = data.config || data;
        applyConfigToCustomUI(cfg);
        if (data.name) $('customPresetNameInput').value = data.name;
        showCustomStatus(`Imported style "${data.name || file.name}".`);
      } catch (_) {
        showCustomStatus('Invalid JSON style file.');
      }
    });

    // Generate Track
    $('generateTrackBtn').addEventListener('click', startGeneration);

    // Preview Card Player & Downloads
    $('previewPlayPauseBtn').addEventListener('click', togglePlayPause);
    $('previewSeekBar').addEventListener('input', (e) => {
      if (!state.renderedDurationSec) return;
      const ratio = Number(e.target.value) / 1000;
      const targetSec = ratio * state.renderedDurationSec;
      if (state.isPlaying) {
        startPlayback(targetSec);
      } else {
        state.playOffsetSec = targetSec;
        $('previewCurrentTime').textContent = formatTime(targetSec);
        drawOutputWaveform(ratio);
      }
    });

    $('downloadWavBtn').addEventListener('click', downloadWavFile);
    $('downloadMp3Btn').addEventListener('click', downloadMp3File);

    // Toggle On-Demand Studio Editor
    $('toggleStudioEditorBtn').addEventListener('click', () => {
      const editor = $('studioEditorPanel');
      const isHidden = editor.classList.toggle('hidden');
      $('toggleStudioEditorBtn').setAttribute('aria-expanded', isHidden ? 'false' : 'true');
      $('toggleStudioEditorBtn').textContent = isHidden ? 'Edit Track in Studio' : 'Hide Studio Editor';
      if (!isHidden) {
        editor.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
      }
    });

    // Studio Editor controls
    $('chopStartMsRange').addEventListener('input', (e) => { $('chopStartMsVal').textContent = `${e.target.value} ms`; });
    $('chopEndMsRange').addEventListener('input', (e) => { $('chopEndMsVal').textContent = `${e.target.value} ms`; });
    $('liveChopPreviewBtn').addEventListener('click', previewLiveChopWindow);
    $('editorBpmRange').addEventListener('input', (e) => { $('editorBpmVal').textContent = e.target.value; });
    $('editorPitchRange').addEventListener('input', (e) => { $('editorPitchVal').textContent = e.target.value; });
    $('fxOverdriveRange').addEventListener('input', (e) => { $('fxOverdriveVal').textContent = `${e.target.value}%`; });
    $('fxSidechainRange').addEventListener('input', (e) => { $('fxSidechainVal').textContent = `${e.target.value}%`; });
    $('fxReverbRange').addEventListener('input', (e) => { $('fxReverbVal').textContent = `${e.target.value}%`; });

    // Stem Mixer
    document.querySelectorAll('.stem-fader').forEach((fader) => {
      fader.addEventListener('input', (e) => {
        const stem = e.target.id.replace('stemFader_', '');
        const pct = Number(e.target.value);
        state.stems[stem].gain = pct / 100;
        $(`stemVal_${stem}`).textContent = `${pct}%`;
      });
    });

    document.querySelectorAll('.stem-mute').forEach((btn) => {
      btn.addEventListener('click', () => {
        const stem = btn.dataset.stem;
        state.stems[stem].muted = !state.stems[stem].muted;
        btn.classList.toggle('active', state.stems[stem].muted);
        btn.setAttribute('aria-pressed', state.stems[stem].muted ? 'true' : 'false');
      });
    });

    document.querySelectorAll('.stem-solo').forEach((btn) => {
      btn.addEventListener('click', () => {
        const stem = btn.dataset.stem;
        state.stems[stem].solo = !state.stems[stem].solo;
        btn.classList.toggle('active', state.stems[stem].solo);
        btn.setAttribute('aria-pressed', state.stems[stem].solo ? 'true' : 'false');
      });
    });

    $('reRenderEditedBtn').addEventListener('click', () => triggerReRender(true));
  }

  document.addEventListener('DOMContentLoaded', init);
})();
