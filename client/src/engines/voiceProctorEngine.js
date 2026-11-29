/**
 * VeritasProctor v9.0 — Edge Neural Voice (Kokoro-82M ONNX) & Realtime AI Proctor Engine
 * ======================================================================================
 * Privacy-first, zero-bloat browser speech synthesis, voice input, proactive spoken coaching,
 * and bidirectional real-time audio/vision transport client:
 *
 *  1. Multi-Tier Speech Synthesis (`speak()` + serialized FIFO queue, concurrency = 1):
 *       Tier 1: Provider-supplied native neural audio (`options.audioBase64`) via Web Audio API
 *       Tier 2: Self-hosted local Kokoro-82M ONNX (`onnxruntime-web`, 256-D voice style `.bin`,
 *               24 kHz Float32 PCM) when weights exist under `/models/kokoro/` or via
 *               `window.__VERITAS_KOKORO_TTS__` runtime hook
 *       Tier 3: Zero-latency Browser Web Speech API (`window.speechSynthesis`) matched to the
 *               selected accent/gender (`af_*`, `am_*`, `bf_*`, `bm_*`), with silent caption
 *               fallback for headless or voice-less environments
 *  2. Echo-Prevention Gate:
 *       Tracks `isSpeaking` and enforces `micMutedUntil = performance.now() + 350` after every
 *       utterance so open microphones never feed AI speech back into STT or Gemini/OpenAI Live.
 *  3. Proactive Spoken Coaching (`speakCoaching()`):
 *       Per-category cooldown throttle + mute awareness so repeated pose/scene alerts never nag.
 *  4. Push-to-Talk & Continuous Voice Input (`startListening()` / `stopListening()`):
 *       `SpeechRecognition || webkitSpeechRecognition` with graceful degradation & echo gate.
 *  5. Bidirectional Real-Time Voice & Vision (`startRealtimeSession()` / `sendRealtimeVideoFrame()`):
 *       - `gemini_live_ws`: WebSocket 16 kHz PCM16 mic uplink, periodic JPEG frames, 24 kHz PCM16
 *         Web Audio API downlink, interruption barge-in, and live input/output transcripts.
 *       - `openai_realtime_webrtc`: `RTCPeerConnection` SDP offer/answer with ephemeral bearer
 *         token, remote audio stream playback, and `'oai-events'` data channel transcripts.
 */

export const KOKORO_VOICES = [
  { id: 'af_heart', label: 'Heart (US Female · Grade A)', accent: 'en-US' },
  { id: 'af_bella', label: 'Bella (US Female · Grade A)', accent: 'en-US' },
  { id: 'am_michael', label: 'Michael (US Male · Grade A)', accent: 'en-US' },
  { id: 'bf_emma', label: 'Emma (UK Female · Grade A)', accent: 'en-GB' },
  { id: 'bm_george', label: 'George (UK Male · Grade A)', accent: 'en-GB' },
];

const KOKORO_SAMPLE_RATE = 24000;
const KOKORO_STYLE_DIM = 256;
const KOKORO_MAX_TOKENS = 510;
const GEMINI_INPUT_SAMPLE_RATE = 16000;
const GEMINI_OUTPUT_SAMPLE_RATE = 24000;
const DEFAULT_ECHO_MUTE_TAIL_MS = 350;

// Compact lexicon for common proctoring & exam vocabulary to improve Kokoro G2P quality
const PROCTOR_IPA_LEXICON = Object.freeze({
  please: 'plˈiːz',
  keep: 'kˈiːp',
  your: 'jˈʊɹ',
  face: 'fˈeɪs',
  camera: 'kˈæmɹə',
  screen: 'skɹˈiːn',
  exam: 'ɪɡzˈæm',
  session: 'sˈɛʃən',
  proctor: 'pɹˈɑːktɚ',
  veritas: 'vˈɛɹɪtæs',
  center: 'sˈɛntɚ',
  centered: 'sˈɛntɚd',
  frame: 'fɹˈeɪm',
  desk: 'dˈɛsk',
  phone: 'fˈoʊn',
  device: 'dɪvˈaɪs',
  detected: 'dɪtˈɛktɪd',
  eyes: 'ˈaɪz',
  look: 'lˈʊk',
  looking: 'lˈʊkɪŋ',
  away: 'əwˈeɪ',
  hands: 'hˈændz',
  visible: 'vˈɪzəbəl',
  quiet: 'kwˈaɪət',
  room: 'ɹˈuːm',
  audio: 'ˈɔːdioʊ',
  voice: 'vˈɔɪs',
  check: 'tʃˈɛk',
  ready: 'ɹˈɛdi',
  question: 'kwˈɛstʃən',
  answer: 'ˈænsɚ',
  time: 'tˈaɪm',
  remaining: 'ɹɪmˈeɪnɪŋ',
  minutes: 'mˈɪnɪts',
  thank: 'θˈæŋk',
  you: 'jˈuː',
  hello: 'həlˈoʊ',
  welcome: 'wˈɛlkəm',
  warning: 'wˈɔːɹnɪŋ',
  alert: 'əlˈɜːɹt',
  stay: 'stˈeɪ',
  focus: 'fˈoʊkəs',
  focused: 'fˈoʊkəst',
  the: 'ðə',
  and: 'ænd',
  for: 'fɔːɹ',
  with: 'wɪð',
  this: 'ðɪs',
  that: 'ðæt',
  from: 'fɹʌm',
  are: 'ɑːɹ',
  is: 'ɪz',
  to: 'tuː',
  in: 'ɪn',
  on: 'ɑːn',
  of: 'ʌv',
  not: 'nɑːt',
  now: 'naʊ',
  here: 'hɪɹ',
  help: 'hɛlp',
});

function nowMs() {
  if (typeof performance !== 'undefined' && typeof performance.now === 'function') {
    return performance.now();
  }
  return Date.now();
}

function clamp(val, min, max) {
  if (!Number.isFinite(val)) return min;
  return val < min ? min : val > max ? max : val;
}

function getAudioContextCtor() {
  if (typeof window === 'undefined') return null;
  return window.AudioContext || window.webkitAudioContext || null;
}

function stripDataUrlPrefix(input) {
  if (typeof input !== 'string') return { mimeType: null, base64: '' };
  const trimmed = input.trim();
  const match = trimmed.match(/^data:([^;]+);base64,([\s\S]+)$/i);
  if (match) {
    return { mimeType: match[1].toLowerCase(), base64: match[2].replace(/\s+/g, '') };
  }
  return { mimeType: null, base64: trimmed.replace(/\s+/g, '') };
}

function base64ToUint8Array(base64) {
  const clean = String(base64 || '').replace(/\s+/g, '');
  if (!clean) return new Uint8Array(0);
  if (typeof atob === 'function') {
    const binary = atob(clean);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i += 1) {
      bytes[i] = binary.charCodeAt(i);
    }
    return bytes;
  }
  if (typeof Buffer !== 'undefined') {
    return new Uint8Array(Buffer.from(clean, 'base64'));
  }
  return new Uint8Array(0);
}

function uint8ArrayToBase64(bytes) {
  if (!bytes || bytes.length === 0) return '';
  if (typeof btoa === 'function') {
    let binary = '';
    const chunkSize = 0x8000;
    for (let i = 0; i < bytes.length; i += chunkSize) {
      const sub = bytes.subarray(i, Math.min(i + chunkSize, bytes.length));
      binary += String.fromCharCode(...sub);
    }
    return btoa(binary);
  }
  if (typeof Buffer !== 'undefined') {
    return Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength).toString('base64');
  }
  return '';
}

function pcm16BytesToFloat32(bytes) {
  const sampleCount = Math.floor(bytes.byteLength / 2);
  const float32 = new Float32Array(sampleCount);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  for (let i = 0; i < sampleCount; i += 1) {
    const sample = view.getInt16(i * 2, true);
    float32[i] = sample < 0 ? sample / 32768 : sample / 32767;
  }
  return float32;
}

function downsampleFloat32ToPcm16Bytes(input, inputRate, targetRate = GEMINI_INPUT_SAMPLE_RATE) {
  if (!input || input.length === 0) return new Uint8Array(0);
  let samples = input;
  if (inputRate && targetRate && inputRate !== targetRate) {
    const ratio = inputRate / targetRate;
    const outLength = Math.max(1, Math.floor(input.length / ratio));
    samples = new Float32Array(outLength);
    for (let i = 0; i < outLength; i += 1) {
      const srcPos = i * ratio;
      const idx = Math.floor(srcPos);
      const frac = srcPos - idx;
      const s0 = input[idx] || 0;
      const s1 = input[Math.min(idx + 1, input.length - 1)] || 0;
      samples[i] = s0 + (s1 - s0) * frac;
    }
  }
  const pcmBytes = new Uint8Array(samples.length * 2);
  const view = new DataView(pcmBytes.buffer);
  for (let i = 0; i < samples.length; i += 1) {
    const s = clamp(samples[i], -1, 1);
    const int16 = s < 0 ? Math.round(s * 32768) : Math.round(s * 32767);
    view.setInt16(i * 2, int16, true);
  }
  return pcmBytes;
}

function parseSampleRateFromMime(mimeType, fallbackRate = GEMINI_OUTPUT_SAMPLE_RATE) {
  if (!mimeType) return fallbackRate;
  const match = String(mimeType).match(/rate\s*=\s*(\d+)/i);
  if (match) {
    const parsed = Number.parseInt(match[1], 10);
    if (Number.isFinite(parsed) && parsed >= 8000 && parsed <= 96000) {
      return parsed;
    }
  }
  return fallbackRate;
}

/**
 * Lightweight grapheme-to-IPA phoneme converter for Kokoro-82M ONNX tokenizer vocabularies.
 * Keeps the client bundle zero-bloat without requiring heavy external phonemizer packages.
 */
export function textToKokoroPhonemes(text) {
  const normalized = String(text || '')
    .replace(/\s+/g, ' ')
    .trim();
  if (!normalized) return '';

  const tokens = normalized.match(/[A-Za-z']+|[0-9]+|[.,!?;:—\-()]+|\s+/g) || [normalized];
  const out = [];

  for (const token of tokens) {
    if (/^\s+$/.test(token)) {
      out.push(' ');
      continue;
    }
    if (/^[.,!?;:—\-()]+$/.test(token)) {
      out.push(token);
      continue;
    }

    const lower = token.toLowerCase();
    if (PROCTOR_IPA_LEXICON[lower]) {
      out.push(PROCTOR_IPA_LEXICON[lower]);
      continue;
    }

    // Rule-based lightweight English grapheme -> IPA approximation
    let word = lower
      .replace(/tion\b/g, 'ʃən')
      .replace(/sion\b/g, 'ʒən')
      .replace(/igh/g, 'aɪ')
      .replace(/tch/g, 'tʃ')
      .replace(/ch/g, 'tʃ')
      .replace(/sh/g, 'ʃ')
      .replace(/th/g, 'θ')
      .replace(/ph/g, 'f')
      .replace(/ng/g, 'ŋ')
      .replace(/ck/g, 'k')
      .replace(/qu/g, 'kw')
      .replace(/ee|ea/g, 'iː')
      .replace(/oo/g, 'uː')
      .replace(/ai|ay/g, 'eɪ')
      .replace(/oi|oy/g, 'ɔɪ')
      .replace(/ou|ow/g, 'aʊ')
      .replace(/er\b|or\b/g, 'ɚ')
      .replace(/c(?=[eiy])/g, 's')
      .replace(/c/g, 'k')
      .replace(/x/g, 'ks')
      .replace(/y\b/g, 'i')
      .replace(/r/g, 'ɹ');

    out.push(word);
  }

  return out.join('').replace(/\s+/g, ' ').trim();
}

/**
 * Selects the highest-quality natural English browser voice matching a Kokoro voice ID
 * (`af_*` -> US Female, `am_*` -> US Male, `bf_*` -> UK Female, `bm_*` -> UK Male).
 */
export function selectBestBrowserVoice(voices, voiceId = 'af_heart') {
  if (!Array.isArray(voices) || voices.length === 0) return null;

  const id = String(voiceId || 'af_heart').toLowerCase();
  const isUk = id.startsWith('b');
  const isMale = id.length >= 2 && id[1] === 'm';
  const targetLang = isUk ? 'en-gb' : 'en-us';

  const femaleHints = isUk
    ? ['google uk english female', 'sonia', 'libby', 'maisie', 'hazel', 'serena', 'martha', 'kate', 'stephanie', 'female']
    : ['google us english', 'aria', 'jenny', 'samantha', 'ava', 'allison', 'michelle', 'zira', 'susan', 'victoria', 'female'];
  const maleHints = isUk
    ? ['google uk english male', 'ryan', 'george', 'thomas', 'daniel', 'arthur', 'oliver', 'male']
    : ['google us english male', 'andrew', 'guy', 'christopher', 'david', 'alex', 'aaron', 'eric', 'mark', 'male'];

  const desiredHints = isMale ? maleHints : femaleHints;
  const oppositeHints = isMale ? femaleHints : maleHints;

  let bestVoice = null;
  let bestScore = -Infinity;

  for (const voice of voices) {
    if (!voice) continue;
    const lang = String(voice.lang || '').toLowerCase().replace('_', '-');
    const name = String(voice.name || '').toLowerCase();

    let score = 0;
    if (lang === targetLang) {
      score += 50;
    } else if (lang.startsWith(targetLang)) {
      score += 45;
    } else if (lang.startsWith('en-')) {
      score += 20;
    } else if (lang.startsWith('en')) {
      score += 15;
    } else {
      score -= 100;
    }

    // Prefer neural / natural / enhanced voices
    if (name.includes('natural') || name.includes('neural') || name.includes('online')) score += 25;
    if (name.includes('google')) score += 18;
    if (name.includes('microsoft') || name.includes('enhanced') || name.includes('premium')) score += 10;

    for (let i = 0; i < desiredHints.length; i += 1) {
      if (name.includes(desiredHints[i])) {
        score += 35 - Math.min(20, i * 2);
        break;
      }
    }

    for (const opp of oppositeHints) {
      if (opp !== 'google us english' && name.includes(opp)) {
        score -= 22;
        break;
      }
    }

    if (voice.default) score += 2;

    if (score > bestScore) {
      bestScore = score;
      bestVoice = voice;
    }
  }

  return bestVoice;
}

/**
 * Grabs a crisp, low-bandwidth JPEG snapshot data URL from a `<video>` element.
 * Safely returns `null` if the video element is absent, unready, or canvas capture fails.
 */
export function captureFrameDataUrl(videoEl, { maxWidth = 512, quality = 0.72 } = {}) {
  if (!videoEl || typeof document === 'undefined') return null;

  const vw = Number(videoEl.videoWidth || 0);
  const vh = Number(videoEl.videoHeight || 0);
  const readyState = typeof videoEl.readyState === 'number' ? videoEl.readyState : 2;
  if (vw <= 0 || vh <= 0 || readyState < 2) {
    return null;
  }

  try {
    const safeMaxWidth = Math.max(64, Number(maxWidth) || 512);
    const scale = vw > safeMaxWidth ? safeMaxWidth / vw : 1;
    const targetW = Math.max(1, Math.round(vw * scale));
    const targetH = Math.max(1, Math.round(vh * scale));

    const canvas = document.createElement('canvas');
    canvas.width = targetW;
    canvas.height = targetH;
    const ctx = canvas.getContext('2d');
    if (!ctx) return null;

    ctx.drawImage(videoEl, 0, 0, targetW, targetH);
    const dataUrl = canvas.toDataURL('image/jpeg', clamp(Number(quality), 0.1, 1.0));
    if (!dataUrl || dataUrl === 'data:,' || !dataUrl.startsWith('data:image/')) {
      return null;
    }
    return dataUrl;
  } catch {
    return null;
  }
}

export class VoiceProctorEngine {
  constructor({
    preferredEngine = 'kokoro_onnx',
    voiceId = 'af_heart',
    speed = 1.0,
    muted = false,
    kokoroBasePath = '/models/kokoro',
    wasmPaths = '/ort/',
    echoMuteTailMs = DEFAULT_ECHO_MUTE_TAIL_MS,
    onStateChange = null,
    onTranscript = null,
    onCaption = null,
    onError = null,
  } = {}) {
    this.preferredEngine = preferredEngine;
    this.voiceId = voiceId;
    this.speed = clamp(Number(speed) || 1.0, 0.5, 2.0);
    this.muted = Boolean(muted);
    this.kokoroBasePath = String(kokoroBasePath || '/models/kokoro').replace(/\/+$/, '');
    this.wasmPaths = wasmPaths || '/ort/';
    this.echoMuteTailMs = Math.max(0, Number(echoMuteTailMs) || DEFAULT_ECHO_MUTE_TAIL_MS);

    this.onStateChange = typeof onStateChange === 'function' ? onStateChange : null;
    this.onTranscript = typeof onTranscript === 'function' ? onTranscript : null;
    this.onCaption = typeof onCaption === 'function' ? onCaption : null;
    this.onError = typeof onError === 'function' ? onError : null;

    // Observable engine state
    this.isSpeaking = false;
    this.isListening = false;
    this.realtimeStatus = 'idle'; // 'idle' | 'connecting' | 'connected' | 'error' | 'closed'
    this.activeTtsEngine =
      preferredEngine === 'kokoro_onnx' ? 'browser_speech_kokoro_ready' : 'browser_speech';
    this.kokoroLocalWeightsReady = false;
    this.currentCaption = '';
    this.lastError = null;
    this.micMutedUntil = 0;

    // Serialized FIFO speech queue (concurrency = 1)
    this._speechQueue = [];
    this._speechProcessing = false;
    this._speechGeneration = 0;
    this._activePlaybackStopper = null;

    // Proactive coaching cooldown registry (category -> lastSpokenMs)
    this._coachingLastSpoken = new Map();

    // Cached Kokoro-82M ONNX probe + runtime assets
    this._kokoroProbeDone = false;
    this._kokoroProbePromise = null;
    this._kokoroSession = null;
    this._kokoroSessionPromise = null;
    this._kokoroOrt = null;
    this._kokoroTokenizer = null;
    this._kokoroVoiceCache = new Map();

    // Shared playback AudioContext
    this._audioCtx = null;

    // SpeechRecognition (STT) handle
    this._recognition = null;
    this._recognitionManualStop = false;

    // Realtime bidirectional transport handles (Gemini Live WS / OpenAI Realtime WebRTC)
    this._realtimeTransport = null;
    this._realtimeWs = null;
    this._realtimePc = null;
    this._realtimeDc = null;
    this._realtimeMicStream = null;
    this._realtimeMicCtx = null;
    this._realtimeMicSource = null;
    this._realtimeMicProcessor = null;
    this._realtimeRemoteAudio = null;
    this._realtimeNextPlayTime = 0;
    this._realtimeAudioSources = new Set();
    this._realtimeAssistantBuffer = '';

    this._destroyed = false;
  }

  // ---------------------------------------------------------------------------
  // State & Configuration Helpers
  // ---------------------------------------------------------------------------

  getState() {
    return {
      isSpeaking: this.isSpeaking,
      isListening: this.isListening,
      realtimeStatus: this.realtimeStatus,
      activeTtsEngine: this.activeTtsEngine,
      kokoroLocalWeightsReady: this.kokoroLocalWeightsReady,
      muted: this.muted,
      currentCaption: this.currentCaption,
      lastError: this.lastError,
    };
  }

  isMicEchoMuted() {
    return this.isSpeaking || nowMs() < this.micMutedUntil;
  }

  setMuted(muted) {
    this.muted = Boolean(muted);
    if (this._realtimeRemoteAudio) {
      this._realtimeRemoteAudio.muted = this.muted;
    }
    if (this.muted) {
      this.cancelSpeech();
    }
    this._emitState();
  }

  setVoiceId(voiceId) {
    if (voiceId && typeof voiceId === 'string') {
      this.voiceId = voiceId;
    }
  }

  setPreferredEngine(engine) {
    if (engine && typeof engine === 'string') {
      this.preferredEngine = engine;
      if (engine === 'kokoro_onnx' && !this.kokoroLocalWeightsReady) {
        this.activeTtsEngine = 'browser_speech_kokoro_ready';
      } else if (engine === 'browser_speech') {
        this.activeTtsEngine = 'browser_speech';
      }
      this._emitState();
    }
  }

  setSpeed(speed) {
    this.speed = clamp(Number(speed) || 1.0, 0.5, 2.0);
  }

  _emitState() {
    if (this._destroyed) return;
    if (this.onStateChange) {
      try {
        this.onStateChange(this.getState());
      } catch {
        // Never allow UI listener error to destabilize audio pipelines
      }
    }
  }

  _recordError(message, err = null) {
    const text = message || err?.message || String(err || 'Unknown voice engine error');
    this.lastError = text;
    if (this.onError) {
      try {
        this.onError({ message: text, error: err });
      } catch {
        // Ignore callback failure
      }
    }
    this._emitState();
  }

  _setCaption(text) {
    const next = String(text || '');
    if (this.currentCaption !== next) {
      this.currentCaption = next;
      if (this.onCaption) {
        try {
          this.onCaption(next);
        } catch {
          // Ignore callback failure
        }
      }
      this._emitState();
    }
  }

  _ensureAudioContext(preferredSampleRate = null) {
    const Ctor = getAudioContextCtor();
    if (!Ctor) return null;

    if (!this._audioCtx || this._audioCtx.state === 'closed') {
      try {
        this._audioCtx = preferredSampleRate
          ? new Ctor({ sampleRate: preferredSampleRate })
          : new Ctor();
      } catch {
        try {
          this._audioCtx = new Ctor();
        } catch {
          return null;
        }
      }
    }

    if (this._audioCtx && this._audioCtx.state === 'suspended') {
      this._audioCtx.resume().catch(() => {});
    }
    return this._audioCtx;
  }

  // ---------------------------------------------------------------------------
  // Tier 2 Kokoro-82M ONNX Weight Probe & Neural Synthesis
  // ---------------------------------------------------------------------------

  _getKokoroRuntimeHook() {
    if (typeof window === 'undefined') return null;
    const hook = window.__VERITAS_KOKORO_TTS__;
    if (!hook) return null;
    if (typeof hook === 'function') return { synthesize: hook };
    if (typeof hook.synthesize === 'function') return hook;
    if (typeof hook.generate === 'function') {
      return { synthesize: (text, opts) => hook.generate(text, opts) };
    }
    return null;
  }

  setKokoroWeightsHint(available) {
    if (this._getKokoroRuntimeHook()) {
      this.kokoroLocalWeightsReady = true;
      this._kokoroProbeDone = true;
      return;
    }
    if (available === false) {
      this.kokoroLocalWeightsReady = false;
      this._kokoroProbeDone = true;
      this._emitState();
    } else if (available === true) {
      this._kokoroProbeDone = false;
    }
  }

  async probeKokoroWeights(force = false) {
    if (this._getKokoroRuntimeHook()) {
      this.kokoroLocalWeightsReady = true;
      this._kokoroProbeDone = true;
      return true;
    }

    if (this._kokoroProbeDone && !force) {
      return this.kokoroLocalWeightsReady;
    }
    if (this._kokoroProbePromise && !force) {
      return this._kokoroProbePromise;
    }

    this._kokoroProbePromise = (async () => {
      if (typeof fetch !== 'function') {
        this.kokoroLocalWeightsReady = false;
        this._kokoroProbeDone = true;
        return false;
      }

      const modelUrl = `${this.kokoroBasePath}/model_quantized.onnx`;
      try {
        const res = await fetch(modelUrl, { method: 'HEAD', cache: 'no-cache' });
        const contentType = String(res.headers?.get?.('content-type') || '').toLowerCase();
        const contentLength = Number.parseInt(res.headers?.get?.('content-length') || '', 10);
        // Guard against Vite SPA fallback returning 200 text/html for missing static assets
        const looksLikeHtml = contentType.includes('text/html');
        const looksNonEmpty = !Number.isFinite(contentLength) || contentLength > 1024;
        this.kokoroLocalWeightsReady = Boolean(res.ok && !looksLikeHtml && looksNonEmpty);
      } catch {
        this.kokoroLocalWeightsReady = false;
      }

      this._kokoroProbeDone = true;
      this._kokoroProbePromise = null;
      this._emitState();
      return this.kokoroLocalWeightsReady;
    })();

    return this._kokoroProbePromise;
  }

  async _ensureKokoroSession() {
    if (this._kokoroSession && this._kokoroOrt) {
      return { session: this._kokoroSession, ort: this._kokoroOrt, tokenizer: this._kokoroTokenizer };
    }
    if (this._kokoroSessionPromise) {
      return this._kokoroSessionPromise;
    }

    this._kokoroSessionPromise = (async () => {
      const ortModule = await import('onnxruntime-web');
      const ort = ortModule?.default?.InferenceSession ? ortModule.default : ortModule;
      if (ort?.env?.wasm) {
        ort.env.wasm.wasmPaths = this.wasmPaths;
        ort.env.wasm.numThreads = 1;
        ort.env.wasm.proxy = false;
      }

      const modelUrl = `${this.kokoroBasePath}/model_quantized.onnx`;
      let session = null;
      const hasWebGpu = typeof navigator !== 'undefined' && Boolean(navigator.gpu);
      if (hasWebGpu) {
        try {
          session = await ort.InferenceSession.create(modelUrl, {
            executionProviders: ['webgpu'],
            graphOptimizationLevel: 'all',
          });
        } catch {
          session = null;
        }
      }
      if (!session) {
        session = await ort.InferenceSession.create(modelUrl, {
          executionProviders: ['wasm'],
          graphOptimizationLevel: 'all',
        });
      }

      let tokenizer = null;
      try {
        const tokRes = await fetch(`${this.kokoroBasePath}/tokenizer.json`);
        if (tokRes.ok) {
          tokenizer = await tokRes.json();
        }
      } catch {
        tokenizer = null;
      }

      this._kokoroOrt = ort;
      this._kokoroSession = session;
      this._kokoroTokenizer = tokenizer;
      this._kokoroSessionPromise = null;

      return { session, ort, tokenizer };
    })().catch((err) => {
      this._kokoroSessionPromise = null;
      throw err;
    });

    return this._kokoroSessionPromise;
  }

  async _loadKokoroVoiceEmbedding(voiceId) {
    const safeVoiceId = KOKORO_VOICES.some((v) => v.id === voiceId) ? voiceId : 'af_heart';
    if (this._kokoroVoiceCache.has(safeVoiceId)) {
      return this._kokoroVoiceCache.get(safeVoiceId);
    }

    const res = await fetch(`${this.kokoroBasePath}/voices/${encodeURIComponent(safeVoiceId)}.bin`);
    if (!res.ok) {
      throw new Error(`Failed to fetch Kokoro voice style embedding "${safeVoiceId}" (HTTP ${res.status}).`);
    }
    const buffer = await res.arrayBuffer();
    const embedding = new Float32Array(buffer);
    if (embedding.length < KOKORO_STYLE_DIM) {
      throw new Error(`Invalid Kokoro voice embedding size for "${safeVoiceId}": ${embedding.length} floats.`);
    }
    this._kokoroVoiceCache.set(safeVoiceId, embedding);
    return embedding;
  }

  _encodeKokoroTokens(text, tokenizer) {
    const phonemes = textToKokoroPhonemes(text);
    const vocab = tokenizer?.model?.vocab || tokenizer?.vocab || {};
    const ids = [];

    for (const ch of phonemes) {
      if (Object.prototype.hasOwnProperty.call(vocab, ch)) {
        const id = Number(vocab[ch]);
        if (Number.isFinite(id) && id > 0) {
          ids.push(id);
        }
      }
      if (ids.length >= KOKORO_MAX_TOKENS) break;
    }

    if (ids.length === 0) {
      // Fallback: map ASCII code points to valid vocab indices if vocab is custom/minimal
      for (const ch of text.slice(0, KOKORO_MAX_TOKENS)) {
        const id = Number(vocab[ch]);
        if (Number.isFinite(id) && id > 0) ids.push(id);
      }
    }

    const padded = new BigInt64Array(ids.length + 2);
    padded[0] = 0n;
    for (let i = 0; i < ids.length; i += 1) {
      padded[i + 1] = BigInt(ids[i]);
    }
    padded[padded.length - 1] = 0n;
    return { tokenIds: padded, tokenCount: ids.length };
  }

  async _synthesizeKokoroAudio(text, { voiceId, speed }) {
    const hook = this._getKokoroRuntimeHook();
    if (hook) {
      const hookOut = await hook.synthesize(text, { voiceId, speed });
      if (hookOut instanceof Float32Array) {
        return { samples: hookOut, sampleRate: KOKORO_SAMPLE_RATE };
      }
      if (hookOut && hookOut.audio instanceof Float32Array) {
        return { samples: hookOut.audio, sampleRate: hookOut.sampleRate || KOKORO_SAMPLE_RATE };
      }
      if (hookOut && hookOut.samples instanceof Float32Array) {
        return { samples: hookOut.samples, sampleRate: hookOut.sampleRate || KOKORO_SAMPLE_RATE };
      }
      throw new Error('Custom __VERITAS_KOKORO_TTS__ hook did not return Float32Array PCM samples.');
    }

    const { session, ort, tokenizer } = await this._ensureKokoroSession();
    const voiceEmbedding = await this._loadKokoroVoiceEmbedding(voiceId);
    const { tokenIds, tokenCount } = this._encodeKokoroTokens(text, tokenizer);

    const maxFrames = Math.max(1, Math.floor(voiceEmbedding.length / KOKORO_STYLE_DIM));
    const frameIndex = Math.min(Math.max(0, tokenCount), maxFrames - 1);
    const styleOffset = frameIndex * KOKORO_STYLE_DIM;
    const styleVector = voiceEmbedding.slice(styleOffset, styleOffset + KOKORO_STYLE_DIM);

    const inputNames = Array.isArray(session.inputNames) ? session.inputNames : ['input_ids', 'style', 'speed'];
    const tokenInputName =
      inputNames.find((n) => n === 'input_ids' || n === 'tokens') || inputNames[0] || 'input_ids';
    const styleInputName = inputNames.find((n) => n === 'style') || 'style';
    const speedInputName = inputNames.find((n) => n === 'speed') || 'speed';

    const feeds = {
      [tokenInputName]: new ort.Tensor('int64', tokenIds, [1, tokenIds.length]),
      [styleInputName]: new ort.Tensor('float32', styleVector, [1, KOKORO_STYLE_DIM]),
      [speedInputName]: new ort.Tensor('float32', new Float32Array([clamp(speed, 0.5, 2.0)]), [1]),
    };

    const outputs = await session.run(feeds);
    const outputKey =
      (outputs.waveform && 'waveform') ||
      (outputs.audio && 'audio') ||
      (Array.isArray(session.outputNames) && session.outputNames[0]) ||
      Object.keys(outputs)[0];
    const waveformTensor = outputs[outputKey];
    if (!waveformTensor || !waveformTensor.data || waveformTensor.data.length === 0) {
      throw new Error('Kokoro-82M ONNX session produced an empty audio waveform.');
    }

    const samples =
      waveformTensor.data instanceof Float32Array
        ? waveformTensor.data
        : Float32Array.from(waveformTensor.data);
    return { samples, sampleRate: KOKORO_SAMPLE_RATE };
  }

  // ---------------------------------------------------------------------------
  // Low-Level Audio Playback Primitives
  // ---------------------------------------------------------------------------

  _playPcmFloat32(samples, sampleRate, generation) {
    return new Promise((resolve, reject) => {
      if (this._destroyed || generation !== this._speechGeneration) {
        resolve({ cancelled: true });
        return;
      }

      const ctx = this._ensureAudioContext();
      if (!ctx || !samples || samples.length === 0) {
        resolve({ fallbackNeeded: true });
        return;
      }

      try {
        const audioBuffer = ctx.createBuffer(1, samples.length, sampleRate);
        audioBuffer.copyToChannel(samples, 0);
        const source = ctx.createBufferSource();
        source.buffer = audioBuffer;
        source.connect(ctx.destination);

        let settled = false;
        const finish = (cancelled = false) => {
          if (settled) return;
          settled = true;
          clearTimeout(watchdog);
          if (this._activePlaybackStopper === stop) {
            this._activePlaybackStopper = null;
          }
          try {
            source.onended = null;
            source.disconnect();
          } catch {
            // Ignore disconnect errors
          }
          resolve({ cancelled });
        };

        const stop = () => {
          try {
            source.stop();
          } catch {
            // Already stopped
          }
          finish(true);
        };

        const durationMs = Math.ceil((samples.length / sampleRate) * 1000) + 1500;
        const watchdog = setTimeout(() => finish(false), Math.max(2000, durationMs));

        this._activePlaybackStopper = stop;
        source.onended = () => finish(false);
        source.start(0);
      } catch (err) {
        reject(err);
      }
    });
  }

  async _playAudioBase64(audioBase64, { audioMimeType = null, sampleRate = null } = {}, generation) {
    const parsed = stripDataUrlPrefix(audioBase64);
    const mimeType = (audioMimeType || parsed.mimeType || 'audio/mpeg').toLowerCase();
    const bytes = base64ToUint8Array(parsed.base64);
    if (bytes.byteLength === 0) {
      return { spoken: false, fallbackNeeded: true };
    }

    // Raw PCM16 base64 playback
    if (mimeType.startsWith('audio/pcm')) {
      const rate = sampleRate || parseSampleRateFromMime(mimeType, GEMINI_OUTPUT_SAMPLE_RATE);
      const float32 = pcm16BytesToFloat32(bytes);
      const res = await this._playPcmFloat32(float32, rate, generation);
      if (res.cancelled) return { spoken: false, cancelled: true };
      if (res.fallbackNeeded) return { spoken: false, fallbackNeeded: true };
      return { spoken: true };
    }

    // Tier 1a: Web Audio API decodeAudioData
    const ctx = this._ensureAudioContext();
    if (ctx && typeof ctx.decodeAudioData === 'function') {
      try {
        const copy = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
        const decoded = await ctx.decodeAudioData(copy);
        if (this._destroyed || generation !== this._speechGeneration) {
          return { spoken: false, cancelled: true };
        }
        const res = await new Promise((resolve) => {
          const source = ctx.createBufferSource();
          source.buffer = decoded;
          source.connect(ctx.destination);

          let settled = false;
          const finish = (cancelled = false) => {
            if (settled) return;
            settled = true;
            clearTimeout(watchdog);
            if (this._activePlaybackStopper === stop) {
              this._activePlaybackStopper = null;
            }
            try {
              source.onended = null;
              source.disconnect();
            } catch {
              // Ignore
            }
            resolve({ cancelled });
          };

          const stop = () => {
            try {
              source.stop();
            } catch {
              // Ignore
            }
            finish(true);
          };

          const watchdog = setTimeout(
            () => finish(false),
            Math.max(2500, Math.ceil((decoded.duration || 3) * 1000) + 1500)
          );
          this._activePlaybackStopper = stop;
          source.onended = () => finish(false);
          source.start(0);
        });

        return res.cancelled ? { spoken: false, cancelled: true } : { spoken: true };
      } catch {
        // Fall through to HTML <audio> element
      }
    }

    // Tier 1b: HTML <audio> fallback
    if (typeof Audio !== 'undefined') {
      try {
        const audio = new Audio(`data:${mimeType};base64,${parsed.base64}`);
        audio.muted = this.muted;
        const res = await new Promise((resolve, reject) => {
          let settled = false;
          const finish = (cancelled = false) => {
            if (settled) return;
            settled = true;
            clearTimeout(watchdog);
            if (this._activePlaybackStopper === stop) {
              this._activePlaybackStopper = null;
            }
            audio.onended = null;
            audio.onerror = null;
            resolve({ cancelled });
          };
          const stop = () => {
            try {
              audio.pause();
              audio.currentTime = 0;
            } catch {
              // Ignore
            }
            finish(true);
          };
          const watchdog = setTimeout(() => finish(false), 30000);
          this._activePlaybackStopper = stop;
          audio.onended = () => finish(false);
          audio.onerror = () => reject(new Error('HTML Audio element playback failed.'));
          const playPromise = audio.play();
          if (playPromise && typeof playPromise.catch === 'function') {
            playPromise.catch(reject);
          }
        });
        return res.cancelled ? { spoken: false, cancelled: true } : { spoken: true };
      } catch {
        return { spoken: false, fallbackNeeded: true };
      }
    }

    return { spoken: false, fallbackNeeded: true };
  }

  _playCaptionTimer(text, options = {}, generation) {
    const computedMs = clamp(
      Number(options.captionDurationMs) || Math.min(600, Math.max(120, text.length * 10)),
      40,
      4000
    );

    return new Promise((resolve) => {
      if (this._destroyed || generation !== this._speechGeneration) {
        resolve({ cancelled: true });
        return;
      }

      let settled = false;
      const finish = (cancelled = false) => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        if (this._activePlaybackStopper === stop) {
          this._activePlaybackStopper = null;
        }
        resolve({ cancelled });
      };
      const stop = () => finish(true);
      this._activePlaybackStopper = stop;
      const timer = setTimeout(() => finish(false), computedMs);
    });
  }

  async _getSpeechSynthesisVoices(synth) {
    try {
      let voices = synth.getVoices ? synth.getVoices() : [];
      if (voices && voices.length > 0) return voices;

      // Brief wait for Chromium async voice list population without stalling headless browsers
      await new Promise((resolve) => {
        let done = false;
        const finish = () => {
          if (done) return;
          done = true;
          clearTimeout(timer);
          try {
            if ('onvoiceschanged' in synth && synth.onvoiceschanged === onChanged) {
              synth.onvoiceschanged = null;
            }
          } catch {
            // Ignore
          }
          resolve();
        };
        const onChanged = () => finish();
        try {
          if ('onvoiceschanged' in synth && !synth.onvoiceschanged) {
            synth.onvoiceschanged = onChanged;
          }
        } catch {
          // Ignore
        }
        const timer = setTimeout(finish, 120);
      });

      voices = synth.getVoices ? synth.getVoices() : [];
      return Array.isArray(voices) ? voices : [];
    } catch {
      return [];
    }
  }

  async _playBrowserSpeech(text, { voiceId, speed, captionDurationMs } = {}, generation) {
    const hasSpeechApi =
      typeof window !== 'undefined' &&
      typeof window.speechSynthesis !== 'undefined' &&
      typeof SpeechSynthesisUtterance !== 'undefined';

    if (!hasSpeechApi) {
      const cap = await this._playCaptionTimer(text, { captionDurationMs }, generation);
      return { spoken: !cap.cancelled, cancelled: Boolean(cap.cancelled), usedCaptionFallback: true };
    }

    const synth = window.speechSynthesis;
    const voices = await this._getSpeechSynthesisVoices(synth);

    if (this._destroyed || generation !== this._speechGeneration) {
      return { spoken: false, cancelled: true, usedCaptionFallback: false };
    }

    // In headless Chrome / Linux without OS TTS voices, resolve cleanly via tiny caption timer
    if (!voices || voices.length === 0) {
      const cap = await this._playCaptionTimer(text, { captionDurationMs }, generation);
      return { spoken: !cap.cancelled, cancelled: Boolean(cap.cancelled), usedCaptionFallback: true };
    }

    const selectedVoice = selectBestBrowserVoice(voices, voiceId);

    return new Promise((resolve) => {
      try {
        const utterance = new SpeechSynthesisUtterance(text);
        if (selectedVoice) {
          utterance.voice = selectedVoice;
          utterance.lang = selectedVoice.lang || (String(voiceId).startsWith('b') ? 'en-GB' : 'en-US');
        } else {
          utterance.lang = String(voiceId).startsWith('b') ? 'en-GB' : 'en-US';
        }
        utterance.rate = clamp(Number(speed) || 1.0, 0.5, 2.0);
        utterance.pitch = 1.0;
        utterance.volume = this.muted ? 0 : 1.0;

        let settled = false;
        const finish = (cancelled = false, fallback = false) => {
          if (settled) return;
          settled = true;
          clearTimeout(watchdog);
          if (this._activePlaybackStopper === stop) {
            this._activePlaybackStopper = null;
          }
          utterance.onend = null;
          utterance.onerror = null;
          resolve({ spoken: !cancelled, cancelled, usedCaptionFallback: fallback });
        };

        const stop = () => {
          try {
            synth.cancel();
          } catch {
            // Ignore
          }
          finish(true, false);
        };

        // Safety watchdog prevents queue stalls if a browser drops utterance.onend
        const maxDurationMs = clamp(Math.max(4000, text.length * 110), 4000, 45000);
        const watchdog = setTimeout(() => {
          try {
            synth.cancel();
          } catch {
            // Ignore
          }
          finish(false, false);
        }, maxDurationMs);

        this._activePlaybackStopper = stop;
        utterance.onend = () => finish(false, false);
        utterance.onerror = () => finish(false, true);

        synth.speak(utterance);
      } catch {
        this._playCaptionTimer(text, { captionDurationMs }, generation).then((cap) => {
          resolve({ spoken: !cap.cancelled, cancelled: Boolean(cap.cancelled), usedCaptionFallback: true });
        });
      }
    });
  }

  // ---------------------------------------------------------------------------
  // Public Speech Queue API (`speak`, `cancelSpeech`, `speakCoaching`)
  // ---------------------------------------------------------------------------

  /**
   * Queues an utterance for serialized FIFO playback (concurrency = 1).
   * Resolves when playback completes or is cancelled.
   */
  speak(text, options = {}) {
    const cleanText = String(text || '').trim();
    const hasAudio = Boolean(options && options.audioBase64);

    if (this._destroyed) {
      return Promise.resolve({ spoken: false, engineUsed: 'destroyed', reason: 'destroyed' });
    }
    if (!cleanText && !hasAudio) {
      return Promise.resolve({ spoken: false, engineUsed: 'none', reason: 'empty_text' });
    }
    if (this.muted && !options.ignoreMute) {
      return Promise.resolve({ spoken: false, engineUsed: 'muted', reason: 'muted' });
    }

    if (options.interrupt) {
      this.cancelSpeech();
    }

    return new Promise((resolve) => {
      this._speechQueue.push({
        text: cleanText,
        options,
        resolve,
        cancelled: false,
      });
      this._drainSpeechQueue();
    });
  }

  /**
   * Immediately cancels any in-flight audio playback and clears all pending queued utterances.
   */
  cancelSpeech() {
    this._speechGeneration += 1;

    while (this._speechQueue.length > 0) {
      const item = this._speechQueue.shift();
      item.cancelled = true;
      try {
        item.resolve({ spoken: false, cancelled: true, engineUsed: 'cancelled' });
      } catch {
        // Ignore
      }
    }

    if (typeof this._activePlaybackStopper === 'function') {
      try {
        this._activePlaybackStopper();
      } catch {
        // Ignore
      }
      this._activePlaybackStopper = null;
    }

    if (typeof window !== 'undefined' && window.speechSynthesis) {
      try {
        window.speechSynthesis.cancel();
      } catch {
        // Ignore
      }
    }

    this._stopRealtimePlaybackBuffers();
    this.isSpeaking = false;
    this._setCaption('');
    this._emitState();
  }

  async _drainSpeechQueue() {
    if (this._speechProcessing) return;
    this._speechProcessing = true;

    try {
      while (this._speechQueue.length > 0 && !this._destroyed) {
        const item = this._speechQueue.shift();
        if (!item || item.cancelled) continue;

        if (this.muted && !item.options?.ignoreMute) {
          item.resolve({ spoken: false, engineUsed: 'muted', reason: 'muted' });
          continue;
        }

        const generation = this._speechGeneration;
        const result = await this._executeSpeechItem(item.text, item.options || {}, generation);
        try {
          item.resolve(result);
        } catch {
          // Ignore
        }
      }
    } finally {
      this._speechProcessing = false;
      if (this._speechQueue.length > 0 && !this._destroyed) {
        this._drainSpeechQueue();
      }
    }
  }

  async _executeSpeechItem(text, options, generation) {
    const voiceId = options.voiceId || this.voiceId;
    const speed = clamp(Number(options.speed ?? this.speed) || 1.0, 0.5, 2.0);
    const enginePreference = options.preferredEngine || this.preferredEngine;

    this.isSpeaking = true;
    this.micMutedUntil = Math.max(this.micMutedUntil, nowMs() + this.echoMuteTailMs);
    if (text) {
      this._setCaption(text);
    } else {
      this._emitState();
    }

    let engineUsed = this.activeTtsEngine;
    let spoken = false;
    let cancelled = false;

    try {
      // Tier 1: Provider Native Audio (base64 encoded MP3/WAV/PCM)
      if (options.audioBase64) {
        this.activeTtsEngine = 'provider_native_audio';
        this._emitState();
        const nativeRes = await this._playAudioBase64(options.audioBase64, options, generation);
        if (nativeRes.cancelled) {
          cancelled = true;
          engineUsed = 'cancelled';
        } else if (nativeRes.spoken) {
          spoken = true;
          engineUsed = 'provider_native_audio';
          this.activeTtsEngine = 'provider_native_audio';
        }
      }

      // Tier 2: Local Self-Hosted Kokoro-82M ONNX (or __VERITAS_KOKORO_TTS__ runtime hook)
      if (!spoken && !cancelled && text && enginePreference === 'kokoro_onnx') {
        const weightsReady = await this.probeKokoroWeights();
        if (this._destroyed || generation !== this._speechGeneration) {
          cancelled = true;
          engineUsed = 'cancelled';
        } else if (weightsReady) {
          try {
            const { samples, sampleRate } = await this._synthesizeKokoroAudio(text, { voiceId, speed });
            if (this._destroyed || generation !== this._speechGeneration) {
              cancelled = true;
              engineUsed = 'cancelled';
            } else {
              this.activeTtsEngine = 'kokoro_onnx';
              this._emitState();
              const pcmRes = await this._playPcmFloat32(samples, sampleRate, generation);
              if (pcmRes.cancelled) {
                cancelled = true;
                engineUsed = 'cancelled';
              } else if (!pcmRes.fallbackNeeded) {
                spoken = true;
                engineUsed = 'kokoro_onnx';
              }
            }
          } catch (kokoroErr) {
            // Gracefully degrade to Tier 3 Web Speech API so the candidate still hears guidance
            this.lastError = kokoroErr?.message || 'Kokoro-82M synthesis fallback triggered.';
          }
        } else {
          this.activeTtsEngine = 'browser_speech_kokoro_ready';
          this._emitState();
        }
      }

      // Tier 3: Browser Web Speech API (zero-delay fallback + Kokoro-ready status)
      if (!spoken && !cancelled && text) {
        const preferredLabel =
          enginePreference === 'kokoro_onnx' ? 'browser_speech_kokoro_ready' : 'browser_speech';
        if (this.activeTtsEngine !== preferredLabel) {
          this.activeTtsEngine = preferredLabel;
          this._emitState();
        }
        const speechRes = await this._playBrowserSpeech(
          text,
          { voiceId, speed, captionDurationMs: options.captionDurationMs },
          generation
        );

        if (speechRes.cancelled) {
          cancelled = true;
          engineUsed = 'cancelled';
        } else {
          spoken = Boolean(speechRes.spoken);
          engineUsed =
            speechRes.usedCaptionFallback && typeof window === 'undefined'
              ? 'caption_only'
              : preferredLabel;
          this.activeTtsEngine = engineUsed;
        }
      }
    } finally {
      this.isSpeaking = false;
      // Echo-prevention tail window: keep mic suppressed for 350ms after playback ends
      this.micMutedUntil = nowMs() + this.echoMuteTailMs;
      if (this._speechQueue.length === 0) {
        this._setCaption('');
      } else {
        this._emitState();
      }
    }

    return { spoken, cancelled, engineUsed };
  }

  /**
   * Proactive spoken coaching with per-category cooldown suppression so repeated
   * posture, gaze, or scene alerts never nag or spam the candidate.
   */
  async speakCoaching(text, { category = 'general', cooldownMs = 20000, ...restOptions } = {}) {
    const cleanText = String(text || '').trim();
    const cat = String(category || 'general');

    if (this._destroyed) {
      return { spoken: false, engineUsed: 'destroyed' };
    }
    if (!cleanText) {
      return { spoken: false, engineUsed: 'none' };
    }
    if (this.muted && !restOptions.ignoreMute) {
      return { spoken: false, engineUsed: 'muted' };
    }

    const now = nowMs();
    const effectiveCooldown = Math.max(0, Number(cooldownMs) || 0);
    const lastSpoken = this._coachingLastSpoken.get(cat);
    if (typeof lastSpoken === 'number' && now - lastSpoken < effectiveCooldown) {
      return { spoken: false, engineUsed: 'cooldown' };
    }

    // Reserve category slot immediately so concurrent triggers in the same frame cannot double-fire
    this._coachingLastSpoken.set(cat, now);

    const result = await this.speak(cleanText, { ...restOptions, category: cat });
    return {
      spoken: Boolean(result.spoken),
      engineUsed: result.engineUsed || this.activeTtsEngine,
    };
  }

  // ---------------------------------------------------------------------------
  // Push-to-Talk & Continuous Voice Input (Web SpeechRecognition)
  // ---------------------------------------------------------------------------

  startListening({
    onInterim = null,
    onFinal = null,
    onError = null,
    continuous = false,
    lang = null,
  } = {}) {
    if (this._destroyed) {
      return { supported: false, listening: false, reason: 'VoiceProctorEngine has been destroyed.' };
    }

    const SpeechRecognitionCtor =
      typeof window !== 'undefined'
        ? window.SpeechRecognition || window.webkitSpeechRecognition || null
        : null;

    if (!SpeechRecognitionCtor) {
      this.isListening = false;
      this._emitState();
      return {
        supported: false,
        listening: false,
        reason: 'SpeechRecognition is not supported in this browser.',
      };
    }

    // Stop any previous active recognizer cleanly
    this.stopListening();

    try {
      const recognition = new SpeechRecognitionCtor();
      recognition.continuous = Boolean(continuous);
      recognition.interimResults = true;
      recognition.maxAlternatives = 1;
      recognition.lang = lang || (String(this.voiceId).startsWith('b') ? 'en-GB' : 'en-US');

      this._recognition = recognition;
      this._recognitionManualStop = false;

      recognition.onstart = () => {
        if (this._recognition !== recognition) return;
        this.isListening = true;
        this.lastError = null;
        this._emitState();
      };

      recognition.onresult = (event) => {
        if (this._recognition !== recognition) return;
        // Echo suppression: ignore mic transcripts arriving while AI audio or tail window is active
        if (this.isMicEchoMuted()) return;

        let interimTranscript = '';
        let finalTranscript = '';

        for (let i = event.resultIndex || 0; i < (event.results?.length || 0); i += 1) {
          const result = event.results[i];
          const text = String(result?.[0]?.transcript || '').trim();
          if (!text) continue;
          if (result.isFinal) {
            finalTranscript = finalTranscript ? `${finalTranscript} ${text}` : text;
          } else {
            interimTranscript = interimTranscript ? `${interimTranscript} ${text}` : text;
          }
        }

        if (interimTranscript) {
          try {
            onInterim?.(interimTranscript);
          } catch {
            // Ignore
          }
          try {
            this.onTranscript?.({ role: 'student', text: interimTranscript, isFinal: false });
          } catch {
            // Ignore
          }
        }

        if (finalTranscript) {
          try {
            onFinal?.(finalTranscript);
          } catch {
            // Ignore
          }
          try {
            this.onTranscript?.({ role: 'student', text: finalTranscript, isFinal: true });
          } catch {
            // Ignore
          }
        }
      };

      recognition.onerror = (event) => {
        if (this._recognition !== recognition) return;
        const code = String(event?.error || 'unknown');
        const benign = code === 'no-speech' || code === 'aborted';
        const message =
          code === 'not-allowed' || code === 'service-not-allowed'
            ? 'Microphone permission was denied for voice input.'
            : code === 'audio-capture'
              ? 'No microphone input device was found.'
              : code === 'network'
                ? 'Speech recognition network service is unavailable.'
                : `Speech recognition error: ${code}`;

        if (!benign) {
          this.lastError = message;
        }
        this.isListening = false;
        this._emitState();

        if (typeof onError === 'function') {
          try {
            onError({ code, message, benign });
          } catch {
            // Ignore
          }
        }
      };

      recognition.onend = () => {
        if (this._recognition !== recognition) return;
        this.isListening = false;
        this._emitState();
      };

      recognition.start();
      this.isListening = true;
      this._emitState();
      return { supported: true, listening: true };
    } catch (err) {
      this._recognition = null;
      this.isListening = false;
      const reason = err?.message || 'Unable to start speech recognition.';
      this._recordError(reason, err);
      if (typeof onError === 'function') {
        try {
          onError({ code: 'start-failed', message: reason, benign: false });
        } catch {
          // Ignore
        }
      }
      return { supported: false, listening: false, reason };
    }
  }

  stopListening() {
    this._recognitionManualStop = true;
    const recognition = this._recognition;
    this._recognition = null;
    if (recognition) {
      try {
        recognition.onstart = null;
        recognition.onresult = null;
        recognition.onerror = null;
        recognition.onend = null;
        recognition.stop();
      } catch {
        try {
          recognition.abort();
        } catch {
          // Ignore
        }
      }
    }
    if (this.isListening) {
      this.isListening = false;
      this._emitState();
    }
  }

  // ---------------------------------------------------------------------------
  // Real-Time Bidirectional Voice & Vision Client
  // ---------------------------------------------------------------------------

  /**
   * Starts a live full-duplex voice & vision proctoring session over either:
   *  - `transport === 'gemini_live_ws'` (Gemini Multimodal Live WebSocket)
   *  - `transport === 'openai_realtime_webrtc'` (OpenAI Realtime WebRTC)
   */
  async startRealtimeSession(sessionDescriptor) {
    if (this._destroyed) {
      return { connected: false, error: 'VoiceProctorEngine has been destroyed.' };
    }

    await this.stopRealtimeSession({ emitClosed: false });

    const descriptor = sessionDescriptor && typeof sessionDescriptor === 'object' ? sessionDescriptor : null;
    const transport = descriptor?.transport || '';

    if (!descriptor || !transport) {
      this.realtimeStatus = 'error';
      this._recordError('Missing realtime session descriptor or transport.');
      return { connected: false, error: this.lastError };
    }

    this.realtimeStatus = 'connecting';
    this.lastError = null;
    this._emitState();

    try {
      if (transport === 'gemini_live_ws') {
        return await this._startGeminiLiveWs(descriptor);
      }
      if (transport === 'openai_realtime_webrtc') {
        return await this._startOpenAiRealtimeWebRtc(descriptor);
      }
      throw new Error(`Unsupported realtime transport "${transport}".`);
    } catch (err) {
      await this.stopRealtimeSession({ emitClosed: false });
      this.realtimeStatus = 'error';
      this._recordError(err?.message || 'Failed to establish realtime voice session.', err);
      return { connected: false, transport, error: this.lastError };
    }
  }

  async _startGeminiLiveWs(descriptor) {
    if (!descriptor.wsUrl) {
      throw new Error('Gemini Live session descriptor is missing wsUrl.');
    }
    if (typeof WebSocket === 'undefined') {
      throw new Error('WebSocket API is unavailable in this environment.');
    }

    this._realtimeTransport = 'gemini_live_ws';
    this._realtimeAssistantBuffer = '';

    let wsTargetUrl = descriptor.wsUrl;
    if (descriptor.ephemeralToken) {
      try {
        const parsedWs = new URL(descriptor.wsUrl);
        if (!parsedWs.searchParams.has('access_token') && !parsedWs.searchParams.has('key')) {
          parsedWs.searchParams.set('access_token', String(descriptor.ephemeralToken));
        }
        wsTargetUrl = parsedWs.toString();
      } catch {
        wsTargetUrl = descriptor.wsUrl;
      }
    }

    const ws = new WebSocket(wsTargetUrl);
    this._realtimeWs = ws;

    await new Promise((resolve, reject) => {
      let settled = false;
      const cleanup = () => {
        clearTimeout(timeout);
        ws.removeEventListener('open', onOpen);
        ws.removeEventListener('error', onErr);
        ws.removeEventListener('close', onClose);
      };
      const onOpen = () => {
        if (settled) return;
        settled = true;
        cleanup();
        resolve();
      };
      const onErr = () => {
        if (settled) return;
        settled = true;
        cleanup();
        reject(new Error('Gemini Live WebSocket connection failed.'));
      };
      const onClose = (ev) => {
        if (settled) return;
        settled = true;
        cleanup();
        reject(new Error(`Gemini Live WebSocket closed before open (code ${ev?.code || 1006}).`));
      };
      const timeout = setTimeout(() => {
        if (settled) return;
        settled = true;
        cleanup();
        reject(new Error('Gemini Live WebSocket connection timed out.'));
      }, 15000);
      ws.addEventListener('open', onOpen);
      ws.addEventListener('error', onErr);
      ws.addEventListener('close', onClose);
    });

    if (this._destroyed || this._realtimeWs !== ws) {
      try {
        ws.close(1000, 'Aborted');
      } catch {
        // Ignore
      }
      return { connected: false, transport: 'gemini_live_ws' };
    }

    // Send Gemini Live setup frame if provided or construct from descriptor
    if (descriptor.setupMessage) {
      ws.send(JSON.stringify(descriptor.setupMessage));
    } else if (descriptor.model) {
      const setupPayload = {
        setup: {
          model: descriptor.model,
          generationConfig: {
            responseModalities: ['AUDIO'],
            ...((descriptor.voiceName || descriptor.voice)
              ? {
                  speechConfig: {
                    voiceConfig: {
                      prebuiltVoiceConfig: { voiceName: descriptor.voiceName || descriptor.voice },
                    },
                  },
                }
              : {}),
          },
          ...(descriptor.systemInstruction
            ? {
                systemInstruction:
                  typeof descriptor.systemInstruction === 'string'
                    ? { parts: [{ text: descriptor.systemInstruction }] }
                    : descriptor.systemInstruction,
              }
            : {}),
        },
      };
      ws.send(JSON.stringify(setupPayload));
    }

    ws.onmessage = (event) => {
      this._handleGeminiWsMessage(event.data).catch(() => {});
    };

    ws.onerror = () => {
      if (this._realtimeWs !== ws) return;
      this.realtimeStatus = 'error';
      this._recordError('Gemini Live WebSocket transport error.');
    };

    ws.onclose = () => {
      if (this._realtimeWs !== ws) return;
      this._stopRealtimeMicPipeline();
      this._stopRealtimePlaybackBuffers();
      this._realtimeWs = null;
      this.isSpeaking = false;
      this.isListening = false;
      this.realtimeStatus = 'closed';
      this._emitState();
    };

    // Start 16 kHz PCM16 microphone streaming (with echo suppression gate)
    await this._startGeminiMicPipeline(ws);

    this.realtimeStatus = 'connected';
    this.isListening = true;
    this._emitState();
    return { connected: true, transport: 'gemini_live_ws' };
  }

  async _startGeminiMicPipeline(ws) {
    if (typeof navigator === 'undefined' || !navigator.mediaDevices?.getUserMedia) {
      return;
    }

    const stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
        channelCount: 1,
      },
      video: false,
    });
    this._realtimeMicStream = stream;

    const AudioCtxCtor = getAudioContextCtor();
    if (!AudioCtxCtor) return;

    const micCtx = new AudioCtxCtor();
    this._realtimeMicCtx = micCtx;
    if (micCtx.state === 'suspended') {
      micCtx.resume().catch(() => {});
    }

    const source = micCtx.createMediaStreamSource(stream);
    this._realtimeMicSource = source;

    // ScriptProcessorNode (4096 samples ~85ms @ 48kHz) works everywhere without CSP worklet URLs
    const processor = micCtx.createScriptProcessor(4096, 1, 1);
    this._realtimeMicProcessor = processor;

    processor.onaudioprocess = (audioEvent) => {
      if (this._destroyed || this._realtimeWs !== ws || ws.readyState !== WebSocket.OPEN) {
        return;
      }
      // Echo-prevention gate: suppress mic uplink while AI is speaking or inside 350ms tail window
      if (this.isMicEchoMuted()) {
        return;
      }

      const inputData = audioEvent.inputBuffer.getChannelData(0);
      if (!inputData || inputData.length === 0) return;

      const pcm16Bytes = downsampleFloat32ToPcm16Bytes(
        inputData,
        micCtx.sampleRate || 48000,
        GEMINI_INPUT_SAMPLE_RATE
      );
      const base64Pcm = uint8ArrayToBase64(pcm16Bytes);
      if (!base64Pcm) return;

      try {
        ws.send(
          JSON.stringify({
            realtimeInput: {
              mediaChunks: [
                {
                  mimeType: `audio/pcm;rate=${GEMINI_INPUT_SAMPLE_RATE}`,
                  data: base64Pcm,
                },
              ],
            },
          })
        );
      } catch {
        // Ignore transient send error on closing socket
      }
    };

    // Route through a silent gain node so ScriptProcessorNode ticks without audible mic loopback
    const silentGain = micCtx.createGain();
    silentGain.gain.value = 0;
    source.connect(processor);
    processor.connect(silentGain);
    silentGain.connect(micCtx.destination);
  }

  async _handleGeminiWsMessage(rawData) {
    let textPayload = '';
    if (typeof rawData === 'string') {
      textPayload = rawData;
    } else if (typeof Blob !== 'undefined' && rawData instanceof Blob) {
      textPayload = await rawData.text();
    } else if (rawData instanceof ArrayBuffer) {
      textPayload = new TextDecoder().decode(rawData);
    } else {
      return;
    }

    let msg;
    try {
      msg = JSON.parse(textPayload);
    } catch {
      return;
    }
    if (!msg || typeof msg !== 'object') return;

    const serverContent = msg.serverContent;
    if (!serverContent) return;

    // Candidate barged in -> immediately cancel scheduled AI audio playback
    if (serverContent.interrupted) {
      this._stopRealtimePlaybackBuffers();
      this.isSpeaking = false;
      this.micMutedUntil = nowMs() + this.echoMuteTailMs;
      this._emitState();
    }

    // Live input transcription (student)
    const inputText = serverContent.inputTranscription?.text;
    if (typeof inputText === 'string' && inputText.trim()) {
      this._emitTranscript({
        role: 'student',
        text: inputText,
        isFinal: Boolean(serverContent.inputTranscription?.finished || serverContent.turnComplete),
      });
    }

    // Live output transcription (assistant)
    const outputText = serverContent.outputTranscription?.text;
    if (typeof outputText === 'string' && outputText.trim()) {
      this._realtimeAssistantBuffer += outputText;
      this._setCaption(this._realtimeAssistantBuffer.trim());
      this._emitTranscript({
        role: 'assistant',
        text: outputText,
        isFinal: Boolean(serverContent.outputTranscription?.finished || serverContent.turnComplete),
      });
    }

    // Model turn parts: text and/or 24 kHz PCM16 audio chunks
    const parts = serverContent.modelTurn?.parts;
    if (Array.isArray(parts)) {
      for (const part of parts) {
        if (typeof part?.text === 'string' && part.text.trim()) {
          this._realtimeAssistantBuffer += part.text;
          this._setCaption(this._realtimeAssistantBuffer.trim());
          this._emitTranscript({
            role: 'assistant',
            text: part.text,
            isFinal: Boolean(serverContent.turnComplete),
          });
        }

        const inline = part?.inlineData;
        if (inline?.data && String(inline.mimeType || '').toLowerCase().startsWith('audio/pcm')) {
          if (!this.muted) {
            const sampleRate = parseSampleRateFromMime(inline.mimeType, GEMINI_OUTPUT_SAMPLE_RATE);
            const pcmBytes = base64ToUint8Array(inline.data);
            const float32 = pcm16BytesToFloat32(pcmBytes);
            this._scheduleRealtimePcmChunk(float32, sampleRate);
          }
        }
      }
    }

    if (serverContent.turnComplete) {
      if (this._realtimeAssistantBuffer.trim()) {
        this._emitTranscript({
          role: 'assistant',
          text: this._realtimeAssistantBuffer.trim(),
          isFinal: true,
        });
      }
      this._realtimeAssistantBuffer = '';
    }
  }

  _scheduleRealtimePcmChunk(float32Samples, sampleRate = GEMINI_OUTPUT_SAMPLE_RATE) {
    if (!float32Samples || float32Samples.length === 0) return;
    const ctx = this._ensureAudioContext();
    if (!ctx) return;

    try {
      const buffer = ctx.createBuffer(1, float32Samples.length, sampleRate);
      buffer.copyToChannel(float32Samples, 0);

      const source = ctx.createBufferSource();
      source.buffer = buffer;
      source.connect(ctx.destination);

      const startAt = Math.max(ctx.currentTime + 0.01, this._realtimeNextPlayTime || 0);
      this._realtimeNextPlayTime = startAt + buffer.duration;

      this._realtimeAudioSources.add(source);
      if (!this.isSpeaking) {
        this.isSpeaking = true;
        this._emitState();
      }
      this.micMutedUntil = Math.max(
        this.micMutedUntil,
        nowMs() + Math.ceil((this._realtimeNextPlayTime - ctx.currentTime) * 1000) + this.echoMuteTailMs
      );

      source.onended = () => {
        this._realtimeAudioSources.delete(source);
        try {
          source.disconnect();
        } catch {
          // Ignore
        }
        if (this._realtimeAudioSources.size === 0) {
          this.isSpeaking = false;
          this.micMutedUntil = nowMs() + this.echoMuteTailMs;
          this._emitState();
        }
      };

      source.start(startAt);
    } catch {
      // Ignore audio scheduling errors in restricted contexts
    }
  }

  async _startOpenAiRealtimeWebRtc(descriptor) {
    const webrtcUrl = descriptor.webrtcUrl;
    const ephemeralToken = descriptor.ephemeralToken || descriptor.clientSecret || descriptor.token;

    if (!webrtcUrl) {
      throw new Error('OpenAI Realtime session descriptor is missing webrtcUrl.');
    }
    if (!ephemeralToken) {
      throw new Error('OpenAI Realtime session descriptor is missing ephemeralToken.');
    }
    if (typeof RTCPeerConnection === 'undefined') {
      throw new Error('RTCPeerConnection is unavailable in this browser.');
    }

    this._realtimeTransport = 'openai_realtime_webrtc';
    this._realtimeAssistantBuffer = '';

    const pc = new RTCPeerConnection(descriptor.rtcConfiguration || undefined);
    this._realtimePc = pc;

    // Attach remote audio playback element
    if (typeof document !== 'undefined') {
      const remoteAudio = document.createElement('audio');
      remoteAudio.autoplay = true;
      remoteAudio.playsInline = true;
      remoteAudio.muted = this.muted;
      this._realtimeRemoteAudio = remoteAudio;

      pc.ontrack = (event) => {
        if (this._realtimePc !== pc) return;
        const remoteStream = event.streams?.[0] || new MediaStream([event.track]);
        remoteAudio.srcObject = remoteStream;
        const playPromise = remoteAudio.play?.();
        if (playPromise && typeof playPromise.catch === 'function') {
          playPromise.catch(() => {});
        }
      };
    }

    // Capture local microphone audio track for full-duplex speech
    if (typeof navigator !== 'undefined' && navigator.mediaDevices?.getUserMedia) {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
        video: false,
      });
      this._realtimeMicStream = stream;
      for (const track of stream.getTracks()) {
        pc.addTrack(track, stream);
      }
    } else {
      pc.addTransceiver('audio', { direction: 'sendrecv' });
    }

    // Create OpenAI Realtime 'oai-events' data channel
    const dc = pc.createDataChannel('oai-events');
    this._realtimeDc = dc;

    dc.onopen = () => {
      if (this._realtimeDc !== dc) return;
      if (descriptor.sessionUpdate) {
        try {
          dc.send(JSON.stringify(descriptor.sessionUpdate));
        } catch {
          // Ignore
        }
      } else if (descriptor.instructions) {
        try {
          dc.send(
            JSON.stringify({
              type: 'session.update',
              session: {
                instructions: descriptor.instructions,
                input_audio_transcription: { model: 'whisper-1' },
              },
            })
          );
        } catch {
          // Ignore
        }
      }
      this.realtimeStatus = 'connected';
      this.isListening = true;
      this._emitState();
    };

    dc.onmessage = (event) => {
      if (this._realtimeDc !== dc) return;
      this._handleOpenAiDataChannelMessage(event.data);
    };

    dc.onclose = () => {
      if (this._realtimeDc !== dc) return;
      if (this.realtimeStatus === 'connected') {
        this.realtimeStatus = 'closed';
        this.isListening = false;
        this.isSpeaking = false;
        this._emitState();
      }
    };

    pc.onconnectionstatechange = () => {
      if (this._realtimePc !== pc) return;
      const state = pc.connectionState;
      if (state === 'connected') {
        this.realtimeStatus = 'connected';
      } else if (state === 'failed') {
        this.realtimeStatus = 'error';
        this._recordError('OpenAI Realtime WebRTC peer connection failed.');
        return;
      } else if (state === 'disconnected' || state === 'closed') {
        this.realtimeStatus = 'closed';
        this.isSpeaking = false;
        this.isListening = false;
      }
      this._emitState();
    };

    // Negotiate SDP offer/answer with OpenAI Realtime endpoint
    const offer = await pc.createOffer();
    await pc.setLocalDescription(offer);

    const sdpResp = await fetch(webrtcUrl, {
      method: 'POST',
      headers: {
        Authorization: `Bearer ${ephemeralToken}`,
        'Content-Type': 'application/sdp',
      },
      body: offer.sdp,
    });

    if (!sdpResp.ok) {
      const errText = await sdpResp.text().catch(() => '');
      throw new Error(
        `OpenAI Realtime SDP negotiation failed (HTTP ${sdpResp.status}${errText ? `: ${errText.slice(0, 160)}` : ''}).`
      );
    }

    const answerSdp = await sdpResp.text();
    await pc.setRemoteDescription({ type: 'answer', sdp: answerSdp });

    this.realtimeStatus = 'connected';
    this._emitState();
    return { connected: true, transport: 'openai_realtime_webrtc' };
  }

  _handleOpenAiDataChannelMessage(rawData) {
    let msg;
    try {
      msg = typeof rawData === 'string' ? JSON.parse(rawData) : null;
    } catch {
      return;
    }
    if (!msg || typeof msg !== 'object') return;

    switch (msg.type) {
      case 'response.audio_transcript.delta':
      case 'response.output_audio_transcript.delta': {
        const delta = String(msg.delta || '');
        if (delta) {
          this._realtimeAssistantBuffer += delta;
          this.isSpeaking = true;
          this._setCaption(this._realtimeAssistantBuffer.trim());
          this._emitTranscript({ role: 'assistant', text: delta, isFinal: false });
        }
        break;
      }

      case 'response.audio_transcript.done':
      case 'response.output_audio_transcript.done': {
        const transcript = String(msg.transcript || this._realtimeAssistantBuffer || '').trim();
        this._realtimeAssistantBuffer = '';
        if (transcript) {
          this._setCaption(transcript);
          this._emitTranscript({ role: 'assistant', text: transcript, isFinal: true });
        }
        break;
      }

      case 'output_audio_buffer.started':
      case 'response.audio.delta': {
        if (!this.isSpeaking) {
          this.isSpeaking = true;
          this._emitState();
        }
        break;
      }

      case 'output_audio_buffer.stopped':
      case 'output_audio_buffer.cleared':
      case 'response.audio.done':
      case 'response.done': {
        this.isSpeaking = false;
        this.micMutedUntil = nowMs() + this.echoMuteTailMs;
        this._emitState();
        break;
      }

      case 'conversation.item.input_audio_transcription.delta': {
        const delta = String(msg.delta || '');
        if (delta) {
          this._emitTranscript({ role: 'student', text: delta, isFinal: false });
        }
        break;
      }

      case 'conversation.item.input_audio_transcription.completed': {
        const transcript = String(msg.transcript || '').trim();
        if (transcript) {
          this._emitTranscript({ role: 'student', text: transcript, isFinal: true });
        }
        break;
      }

      case 'input_audio_buffer.speech_started': {
        this.isListening = true;
        this._emitState();
        break;
      }

      case 'error': {
        const errMsg = msg.error?.message || 'OpenAI Realtime session reported an error.';
        this._recordError(errMsg);
        break;
      }

      default:
        break;
    }
  }

  _emitTranscript(payload) {
    if (!this.onTranscript) return;
    try {
      this.onTranscript(payload);
    } catch {
      // Ignore consumer error
    }
  }

  /**
   * Injects a periodic webcam JPEG frame into an active realtime session so the live
   * multimodal AI proctor can see the candidate's current desk/room scene.
   */
  sendRealtimeVideoFrame(base64Jpeg) {
    if (this._destroyed || !base64Jpeg) return false;
    const { base64 } = stripDataUrlPrefix(base64Jpeg);
    if (!base64) return false;

    if (
      this._realtimeTransport === 'gemini_live_ws' &&
      this._realtimeWs &&
      this._realtimeWs.readyState === WebSocket.OPEN
    ) {
      try {
        this._realtimeWs.send(
          JSON.stringify({
            realtimeInput: {
              mediaChunks: [
                {
                  mimeType: 'image/jpeg',
                  data: base64,
                },
              ],
            },
          })
        );
        return true;
      } catch {
        return false;
      }
    }

    if (
      this._realtimeTransport === 'openai_realtime_webrtc' &&
      this._realtimeDc &&
      this._realtimeDc.readyState === 'open'
    ) {
      try {
        this._realtimeDc.send(
          JSON.stringify({
            type: 'conversation.item.create',
            item: {
              type: 'message',
              role: 'user',
              content: [
                {
                  type: 'input_image',
                  image_url: `data:image/jpeg;base64,${base64}`,
                },
              ],
            },
          })
        );
        return true;
      } catch {
        return false;
      }
    }

    return false;
  }

  /**
   * Sends a text turn directly into an active realtime session (optional convenience helper).
   */
  sendRealtimeText(text) {
    const clean = String(text || '').trim();
    if (this._destroyed || !clean) return false;

    if (
      this._realtimeTransport === 'gemini_live_ws' &&
      this._realtimeWs &&
      this._realtimeWs.readyState === WebSocket.OPEN
    ) {
      try {
        this._realtimeWs.send(
          JSON.stringify({
            clientContent: {
              turns: [{ role: 'user', parts: [{ text: clean }] }],
              turnComplete: true,
            },
          })
        );
        return true;
      } catch {
        return false;
      }
    }

    if (
      this._realtimeTransport === 'openai_realtime_webrtc' &&
      this._realtimeDc &&
      this._realtimeDc.readyState === 'open'
    ) {
      try {
        this._realtimeDc.send(
          JSON.stringify({
            type: 'conversation.item.create',
            item: {
              type: 'message',
              role: 'user',
              content: [{ type: 'input_text', text: clean }],
            },
          })
        );
        this._realtimeDc.send(JSON.stringify({ type: 'response.create' }));
        return true;
      } catch {
        return false;
      }
    }

    return false;
  }

  _stopRealtimeMicPipeline() {
    if (this._realtimeMicProcessor) {
      try {
        this._realtimeMicProcessor.onaudioprocess = null;
        this._realtimeMicProcessor.disconnect();
      } catch {
        // Ignore
      }
      this._realtimeMicProcessor = null;
    }

    if (this._realtimeMicSource) {
      try {
        this._realtimeMicSource.disconnect();
      } catch {
        // Ignore
      }
      this._realtimeMicSource = null;
    }

    if (this._realtimeMicCtx) {
      try {
        if (this._realtimeMicCtx.state !== 'closed') {
          this._realtimeMicCtx.close().catch(() => {});
        }
      } catch {
        // Ignore
      }
      this._realtimeMicCtx = null;
    }

    if (this._realtimeMicStream) {
      for (const track of this._realtimeMicStream.getTracks()) {
        try {
          track.stop();
        } catch {
          // Ignore
        }
      }
      this._realtimeMicStream = null;
    }
  }

  _stopRealtimePlaybackBuffers() {
    for (const source of this._realtimeAudioSources) {
      try {
        source.onended = null;
        source.stop();
        source.disconnect();
      } catch {
        // Ignore
      }
    }
    this._realtimeAudioSources.clear();
    this._realtimeNextPlayTime = 0;
  }

  async stopRealtimeSession({ emitClosed = true } = {}) {
    this._stopRealtimeMicPipeline();
    this._stopRealtimePlaybackBuffers();

    if (this._realtimeWs) {
      const ws = this._realtimeWs;
      this._realtimeWs = null;
      try {
        ws.onmessage = null;
        ws.onerror = null;
        ws.onclose = null;
        if (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING) {
          ws.close(1000, 'Session ended');
        }
      } catch {
        // Ignore
      }
    }

    if (this._realtimeDc) {
      const dc = this._realtimeDc;
      this._realtimeDc = null;
      try {
        dc.onopen = null;
        dc.onmessage = null;
        dc.onclose = null;
        dc.close();
      } catch {
        // Ignore
      }
    }

    if (this._realtimePc) {
      const pc = this._realtimePc;
      this._realtimePc = null;
      try {
        pc.ontrack = null;
        pc.onconnectionstatechange = null;
        pc.close();
      } catch {
        // Ignore
      }
    }

    if (this._realtimeRemoteAudio) {
      try {
        this._realtimeRemoteAudio.pause();
        this._realtimeRemoteAudio.srcObject = null;
      } catch {
        // Ignore
      }
      this._realtimeRemoteAudio = null;
    }

    this._realtimeTransport = null;
    this._realtimeAssistantBuffer = '';
    this.isSpeaking = false;
    this.isListening = false;

    if (emitClosed) {
      this.realtimeStatus = 'idle';
      this._emitState();
    }
  }

  // ---------------------------------------------------------------------------
  // Complete Resource Teardown
  // ---------------------------------------------------------------------------

  destroy() {
    if (this._destroyed) return;
    this._destroyed = true;

    this.cancelSpeech();
    this.stopListening();
    this.stopRealtimeSession({ emitClosed: false });

    if (this._audioCtx) {
      try {
        if (this._audioCtx.state !== 'closed') {
          this._audioCtx.close().catch(() => {});
        }
      } catch {
        // Ignore
      }
      this._audioCtx = null;
    }

    if (this._kokoroSession && typeof this._kokoroSession.release === 'function') {
      try {
        this._kokoroSession.release();
      } catch {
        // Ignore
      }
    }
    this._kokoroSession = null;
    this._kokoroVoiceCache.clear();
    this._coachingLastSpoken.clear();

    this.onStateChange = null;
    this.onTranscript = null;
    this.onCaption = null;
    this.onError = null;
  }
}

export default VoiceProctorEngine;
