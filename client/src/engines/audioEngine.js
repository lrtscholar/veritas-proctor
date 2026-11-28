/**
 * VeritasProctor — Tier 1 Continuous Acoustic Intelligence, Silero VAD v5 & Voiceprint Engine
 * ============================================================================================
 * Privacy-first local Web Audio API monitoring engine (`AudioMonitorEngine`):
 *   - Auto-loads real local **Silero VAD v5 ONNX** (`/models/silero_vad.onnx`) via
 *     `onnxruntime-web` (WASM) with a 16 kHz linear resampler (`resampleTo16k`) feeding
 *     exact `512`-sample chunks and preserving the persistent `[2, 1, 128]` LSTM
 *     `state -> stateN` tensor across frames (graceful spectral VAD fallback if unavailable).
 *   - Pure-JS from-scratch **MFCC Speaker Voiceprint Extractor** (zero external libraries):
 *     Pre-emphasis (0.97) -> Hann window -> Radix-2 Cooley-Tukey FFT -> Power spectrum ->
 *     26 triangular Mel filterbanks (80 Hz .. min(7600, sr/2)) -> Log energies ->
 *     Type-II DCT -> 13 MFCCs -> L2-normalized 26-D voiceprint (13 mean + 13 std).
 *   - Candidate voiceprint enrollment (`enrollVoiceprint`) during Onboarding Step 2 and
 *     continuous active-speech verification during exam `sample()`: detects a different
 *     speaker in the room (`speakerVoiceprintDrift > 0.42`, `audio_second_speaker_detected`)
 *     even if the student simultaneously whispers or moves their lips!
 *   - Enhanced Audio-vs-Lip-Sync MAR cross-checker fusing Silero VAD `p_speech` against
 *     `visionState.lipsMoving` / `mouthOpenRatio` over a rolling 1.5s window to flag
 *     external voice or playback (`audio_external_voice_or_playback`), automatically
 *     respecting `allowScreenReader` accommodations.
 */

const SILERO_SAMPLE_RATE = 16000;
const SILERO_CHUNK_SIZE = 512;
const SILERO_STATE_SIZE = 2 * 1 * 128;

const MFCC_NUM_FILTERS = 26;
const MFCC_NUM_COEFFS = 13;
const MFCC_PRE_EMPHASIS = 0.97;
const MFCC_LIFTER_L = 22;
const MFCC_LOW_FREQ_HZ = 80;
const MFCC_HIGH_FREQ_CAP_HZ = 7600;
const VOICEPRINT_DIM = MFCC_NUM_COEFFS * 2; // 26-D (13 mean + 13 std)
const VOICEPRINT_DRIFT_THRESHOLD = 0.42;
const SUSTAINED_SPEECH_MS = 600;

const _melFilterbankCache = new Map();
const _dctMatrixCache = new Map();

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function clamp01(v) {
  if (!Number.isFinite(v)) return 0;
  return clamp(v, 0, 1);
}

function nextPowerOf2(n) {
  let p = 1;
  while (p < n) p <<= 1;
  return p;
}

function hzToMel(hz) {
  return 2595 * Math.log10(1 + hz / 700);
}

function melToHz(mel) {
  return 700 * (Math.pow(10, mel / 2595) - 1);
}

/**
 * Linear resampler converting an arbitrary sample-rate mono PCM frame to 16 kHz.
 * Returns a `Float32Array` suitable for chunking into exact 512-sample Silero VAD v5 windows.
 */
export function resampleTo16k(floatFrame, sourceSampleRate = SILERO_SAMPLE_RATE) {
  if (!floatFrame || floatFrame.length === 0) {
    return new Float32Array(0);
  }
  const sr = Number(sourceSampleRate);
  if (!Number.isFinite(sr) || sr <= 0 || Math.abs(sr - SILERO_SAMPLE_RATE) < 1) {
    return floatFrame instanceof Float32Array
      ? floatFrame.slice()
      : Float32Array.from(floatFrame);
  }

  const ratio = sr / SILERO_SAMPLE_RATE;
  const outLength = Math.max(1, Math.round(floatFrame.length / ratio));
  const out = new Float32Array(outLength);
  const lastIdx = floatFrame.length - 1;

  for (let i = 0; i < outLength; i += 1) {
    const srcPos = i * ratio;
    const idx0 = Math.floor(srcPos);
    if (idx0 >= lastIdx) {
      out[i] = floatFrame[lastIdx];
    } else {
      const frac = srcPos - idx0;
      out[i] = floatFrame[idx0] * (1 - frac) + floatFrame[idx0 + 1] * frac;
    }
  }
  return out;
}

/**
 * In-place iterative Radix-2 Cooley-Tukey FFT.
 * `real` and `imag` must be typed arrays of the same power-of-2 length.
 */
function fftRadix2(real, imag) {
  const n = real.length;
  if (n <= 1) return;

  // Bit-reversal permutation
  for (let i = 1, j = 0; i < n; i += 1) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) {
      j ^= bit;
    }
    j ^= bit;
    if (i < j) {
      const tr = real[i];
      real[i] = real[j];
      real[j] = tr;
      const ti = imag[i];
      imag[i] = imag[j];
      imag[j] = ti;
    }
  }

  // Butterfly stages
  for (let size = 2; size <= n; size <<= 1) {
    const half = size >> 1;
    const theta = (-2 * Math.PI) / size;
    const wStepReal = Math.cos(theta);
    const wStepImag = Math.sin(theta);

    for (let start = 0; start < n; start += size) {
      let wReal = 1.0;
      let wImag = 0.0;
      for (let k = 0; k < half; k += 1) {
        const evenIdx = start + k;
        const oddIdx = evenIdx + half;

        const oddR = real[oddIdx];
        const oddI = imag[oddIdx];
        const tReal = wReal * oddR - wImag * oddI;
        const tImag = wReal * oddI + wImag * oddR;

        real[oddIdx] = real[evenIdx] - tReal;
        imag[oddIdx] = imag[evenIdx] - tImag;
        real[evenIdx] += tReal;
        imag[evenIdx] += tImag;

        const nextWReal = wReal * wStepReal - wImag * wStepImag;
        wImag = wReal * wStepImag + wImag * wStepReal;
        wReal = nextWReal;
      }
    }
  }
}

/**
 * Builds and caches the 26 triangular Mel filterbanks spanning
 * `[80 Hz, min(7600, sampleRate / 2)]` over `fftSize / 2 + 1` spectrum bins.
 */
function getMelFilterbank(fftSize, sampleRate, numFilters = MFCC_NUM_FILTERS) {
  const nyquist = sampleRate / 2;
  const highFreq = Math.min(MFCC_HIGH_FREQ_CAP_HZ, nyquist);
  const lowFreq = Math.min(MFCC_LOW_FREQ_HZ, highFreq * 0.25);
  const key = `${fftSize}:${Math.round(sampleRate)}:${numFilters}`;
  if (_melFilterbankCache.has(key)) {
    return _melFilterbankCache.get(key);
  }

  const numBins = (fftSize >> 1) + 1;
  const binHz = sampleRate / fftSize;

  const lowMel = hzToMel(lowFreq);
  const highMel = hzToMel(highFreq);
  const melPoints = new Float64Array(numFilters + 2);
  const hzPoints = new Float64Array(numFilters + 2);

  for (let i = 0; i < numFilters + 2; i += 1) {
    melPoints[i] = lowMel + ((highMel - lowMel) * i) / (numFilters + 1);
    hzPoints[i] = melToHz(melPoints[i]);
  }

  const filters = new Array(numFilters);
  for (let m = 0; m < numFilters; m += 1) {
    const fLeft = hzPoints[m];
    const fCenter = hzPoints[m + 1];
    const fRight = hzPoints[m + 2];

    const startBin = Math.max(0, Math.floor(fLeft / binHz));
    const endBin = Math.min(numBins - 1, Math.ceil(fRight / binHz));
    const entries = [];

    for (let k = startBin; k <= endBin; k += 1) {
      const freq = k * binHz;
      let weight = 0;
      if (freq >= fLeft && freq <= fCenter && fCenter > fLeft) {
        weight = (freq - fLeft) / (fCenter - fLeft);
      } else if (freq > fCenter && freq <= fRight && fRight > fCenter) {
        weight = (fRight - freq) / (fRight - fCenter);
      }
      if (weight > 0) {
        entries.push([k, weight]);
      }
    }

    // Guarantee narrow low-frequency triangular filters never vanish at smaller FFT sizes
    if (entries.length === 0) {
      const nearestBin = clamp(Math.round(fCenter / binHz), 1, numBins - 1);
      entries.push([nearestBin, 1.0]);
    }
    filters[m] = entries;
  }

  _melFilterbankCache.set(key, filters);
  return filters;
}

/**
 * Builds and caches the HTK-liftered orthonormal Type-II DCT basis matrix for MFCC
 * coefficients `c = 1 .. numCoeffs` (discarding DC energy `c0` and applying standard
 * sinusoidal liftering `L = 22` so vocal-tract formant harmonics are balanced cleanly).
 */
function getDctMatrix(numFilters = MFCC_NUM_FILTERS, numCoeffs = MFCC_NUM_COEFFS) {
  const key = `${numFilters}:${numCoeffs}:${MFCC_LIFTER_L}`;
  if (_dctMatrixCache.has(key)) {
    return _dctMatrixCache.get(key);
  }
  const scale = Math.sqrt(2 / numFilters);
  const matrix = new Array(numCoeffs);
  for (let c = 0; c < numCoeffs; c += 1) {
    const order = c + 1; // c1..c13 (gain-invariant vocal-tract formant shape cepstra)
    const lifter = 1 + (MFCC_LIFTER_L / 2) * Math.sin((Math.PI * order) / MFCC_LIFTER_L);
    const row = new Float64Array(numFilters);
    for (let m = 0; m < numFilters; m += 1) {
      row[m] = scale * lifter * Math.cos((Math.PI * order * (m + 0.5)) / numFilters);
    }
    matrix[c] = row;
  }
  _dctMatrixCache.set(key, matrix);
  return matrix;
}

/**
 * Extracts a 13-dimensional MFCC feature vector from a mono audio frame:
 *   Pre-emphasis (0.97) -> Hann window -> Radix-2 Cooley-Tukey FFT ->
 *   Power spectrum -> 26 triangular Mel filterbanks (80 Hz .. min(7600, sr/2)) ->
 *   Log filterbank energies -> Type-II DCT (with HTK sinusoidal liftering) -> 13 MFCCs.
 */
export function extractMfccFrame(samples, sampleRate = SILERO_SAMPLE_RATE) {
  const out = new Float32Array(MFCC_NUM_COEFFS);
  if (!samples || samples.length < 32) {
    return out;
  }
  const sr = Number(sampleRate) > 0 ? Number(sampleRate) : SILERO_SAMPLE_RATE;

  // Cap single-frame analysis length to 4096 samples for bounded latency
  const frameLen = Math.min(samples.length, 4096);
  const startOffset = samples.length > frameLen ? Math.floor((samples.length - frameLen) / 2) : 0;

  // Measure frame RMS for silence gating & gain normalization
  let sumSq = 0;
  for (let i = 0; i < frameLen; i += 1) {
    const v = samples[startOffset + i];
    sumSq += v * v;
  }
  const rms = Math.sqrt(sumSq / frameLen);
  if (!Number.isFinite(rms) || rms < 1e-6) {
    return out;
  }
  const invRms = 1 / rms;

  const fftSize = nextPowerOf2(Math.max(256, frameLen));
  const real = new Float64Array(fftSize);
  const imag = new Float64Array(fftSize);

  // 1. Pre-emphasis (y[n] = x[n] - 0.97 * x[n-1]) + 2. Hann window
  const denom = Math.max(1, frameLen - 1);
  let prev = samples[startOffset] * invRms;
  real[0] = prev * 0.0; // Hann(0) = 0
  for (let n = 1; n < frameLen; n += 1) {
    const curr = samples[startOffset + n] * invRms;
    const preEmph = curr - MFCC_PRE_EMPHASIS * prev;
    const hann = 0.5 * (1 - Math.cos((2 * Math.PI * n) / denom));
    real[n] = preEmph * hann;
    prev = curr;
  }

  // 3. Radix-2 Cooley-Tukey FFT
  fftRadix2(real, imag);

  // 4. Power spectrum
  const numBins = (fftSize >> 1) + 1;
  const power = new Float64Array(numBins);
  const invFft = 1 / fftSize;
  for (let k = 0; k < numBins; k += 1) {
    const r = real[k];
    const im = imag[k];
    power[k] = (r * r + im * im) * invFft;
  }

  // 5. 26 triangular Mel filterbanks + 6. Log filterbank energies (40 dB perceptual dynamic floor)
  const filters = getMelFilterbank(fftSize, sr, MFCC_NUM_FILTERS);
  const energies = new Float64Array(MFCC_NUM_FILTERS);
  let maxEnergy = 1e-12;
  for (let m = 0; m < MFCC_NUM_FILTERS; m += 1) {
    let energy = 0;
    const entries = filters[m];
    for (let j = 0; j < entries.length; j += 1) {
      energy += power[entries[j][0]] * entries[j][1];
    }
    energies[m] = energy;
    if (energy > maxEnergy) maxEnergy = energy;
  }

  const dynamicFloor = Math.max(1e-10, maxEnergy * 1e-4);
  const logEnergies = new Float64Array(MFCC_NUM_FILTERS);
  for (let m = 0; m < MFCC_NUM_FILTERS; m += 1) {
    logEnergies[m] = Math.log(Math.max(energies[m], dynamicFloor));
  }

  // 7. Type-II DCT -> 13 MFCCs
  const dct = getDctMatrix(MFCC_NUM_FILTERS, MFCC_NUM_COEFFS);
  for (let c = 0; c < MFCC_NUM_COEFFS; c += 1) {
    const basis = dct[c];
    let sum = 0;
    for (let m = 0; m < MFCC_NUM_FILTERS; m += 1) {
      sum += logEnergies[m] * basis[m];
    }
    out[c] = sum;
  }

  return out;
}

/**
 * Computes cosine similarity in `[-1, 1]` between two equal-length numeric vectors.
 * Returns `0` safely if either vector is empty or zero-norm.
 */
export function cosineSimilarity(vecA, vecB) {
  if (!vecA || !vecB || vecA.length === 0 || vecA.length !== vecB.length) {
    return 0;
  }
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < vecA.length; i += 1) {
    const a = Number(vecA[i]) || 0;
    const b = Number(vecB[i]) || 0;
    dot += a * b;
    normA += a * a;
    normB += b * b;
  }
  const denom = Math.sqrt(normA * normB);
  if (denom <= 1e-12) return 0;
  return clamp(dot / denom, -1, 1);
}

/**
 * Aggregates an array of 13-D MFCC frames into an L2-normalized **26-D Speaker Voiceprint**
 * (`[mean_0..mean_12, std_0..std_12]`).
 */
export function computeVoiceprintFromFrames(mfccFrames) {
  if (!Array.isArray(mfccFrames) || mfccFrames.length === 0) {
    return null;
  }
  const count = mfccFrames.length;
  const mean = new Float64Array(MFCC_NUM_COEFFS);
  const variance = new Float64Array(MFCC_NUM_COEFFS);

  for (let f = 0; f < count; f += 1) {
    const frame = mfccFrames[f];
    if (!frame || frame.length < MFCC_NUM_COEFFS) continue;
    for (let c = 0; c < MFCC_NUM_COEFFS; c += 1) {
      mean[c] += frame[c];
    }
  }
  for (let c = 0; c < MFCC_NUM_COEFFS; c += 1) {
    mean[c] /= count;
  }

  for (let f = 0; f < count; f += 1) {
    const frame = mfccFrames[f];
    if (!frame || frame.length < MFCC_NUM_COEFFS) continue;
    for (let c = 0; c < MFCC_NUM_COEFFS; c += 1) {
      const diff = frame[c] - mean[c];
      variance[c] += diff * diff;
    }
  }

  const vp = new Float32Array(VOICEPRINT_DIM);
  let normSq = 0;
  for (let c = 0; c < MFCC_NUM_COEFFS; c += 1) {
    const mVal = mean[c];
    const sVal = Math.sqrt(variance[c] / count);
    vp[c] = mVal;
    vp[MFCC_NUM_COEFFS + c] = sVal;
    normSq += mVal * mVal + sVal * sVal;
  }

  const norm = Math.sqrt(normSq);
  if (norm <= 1e-12) return null;
  for (let i = 0; i < VOICEPRINT_DIM; i += 1) {
    vp[i] /= norm;
  }
  return vp;
}

/**
 * Slices a longer PCM buffer into overlapping 32 ms MFCC sub-frames (hop 16 ms)
 * so both enrollment and exam verification capture rich vocal-tract statistics.
 */
function extractMfccsFromPcmBuffer(pcmSamples, sampleRate) {
  if (!pcmSamples || pcmSamples.length < 32) return [];
  const sr = Number(sampleRate) > 0 ? Number(sampleRate) : SILERO_SAMPLE_RATE;
  const winLen = Math.min(pcmSamples.length, Math.max(256, Math.round(sr * 0.032)));
  const hopLen = Math.max(128, Math.floor(winLen / 2));

  if (pcmSamples.length <= winLen) {
    const mfcc = extractMfccFrame(pcmSamples, sr);
    return hasNonZero(mfcc) ? [mfcc] : [];
  }

  const frames = [];
  for (let offset = 0; offset + winLen <= pcmSamples.length; offset += hopLen) {
    const slice = pcmSamples.subarray
      ? pcmSamples.subarray(offset, offset + winLen)
      : pcmSamples.slice(offset, offset + winLen);
    const mfcc = extractMfccFrame(slice, sr);
    if (hasNonZero(mfcc)) {
      frames.push(mfcc);
    }
  }
  return frames;
}

function hasNonZero(arr) {
  for (let i = 0; i < arr.length; i += 1) {
    if (Math.abs(arr[i]) > 1e-7) return true;
  }
  return false;
}

export class AudioMonitorEngine {
  constructor(options = {}) {
    // Default fftSize = 2048 so even at 48 kHz a single frame yields >= 512 samples at 16 kHz
    this.fftSize = options.fftSize || 2048;
    this.sensitivity = options.sensitivity ?? 0.5; // 0.35 (strict) .. 0.75 (lenient)
    this.lipSyncWindowMs = options.lipSyncWindowMs || 1500;
    this.eventCooldownMs = options.eventCooldownMs || 5000;
    this.wasmPaths = options.wasmPaths || '/ort/';
    this.sileroModelUrl = options.sileroModelUrl || '/models/silero_vad.onnx';
    this.allowScreenReader = Boolean(options.allowScreenReader);
    this.voiceprintDriftThreshold = options.voiceprintDriftThreshold ?? VOICEPRINT_DRIFT_THRESHOLD;
    this.sustainedSpeechMs = options.sustainedSpeechMs ?? SUSTAINED_SPEECH_MS;
    this.speechThreshold = options.speechThreshold ?? 0.5;
    this.onEvent = typeof options.onEvent === 'function' ? options.onEvent : null;

    this.audioCtx = null;
    this.sourceNode = null;
    this.analyser = null;
    this.timeData = null;
    this.freqData = null;
    this.running = false;

    // Adaptive ambient noise floor (linear RMS)
    this.noiseFloorRms = 0.012;
    this.calibrated = false;

    // Silero VAD v5 ONNX session & persistent [2, 1, 128] LSTM state
    this.ort = null;
    this.sileroSession = null;
    this.sileroState = new Float32Array(SILERO_STATE_SIZE);
    this._sileroPcmQueue = [];
    this._lastSileroProb = null;
    this.vadEngine = 'spectral-vad';

    // MFCC Speaker Voiceprint state
    this.enrolledVoiceprint = null;
    this.voiceprintEnrolled = false;
    this._speechStreakStartTs = null;
    this._lastSpeechTs = null;
    this._activeSpeechMfccs = [];
    this._lastVoiceprintDrift = 0;

    // Hardware microphone health & prolonged zero-PCM monitoring (v3.0)
    this.zeroSignalThresholdMs = options.zeroSignalThresholdMs ?? 10000;
    this.zeroSignalPeakEpsilon = options.zeroSignalPeakEpsilon ?? 1e-6;
    this._audioTrack = null;
    this._trackListeners = null;
    this._trackEnded = false;
    this._trackMuted = false;
    this._zeroSignalStartTs = null;
    this._zeroSignalDurationMs = 0;
    this.micHealth = 'ok'; // 'ok' | 'muted' | 'zero_signal' | 'disconnected'

    // Rolling 1.5s buffer for Audio-Lip-Sync MAR cross-checking
    this._syncBuffer = [];
    this._lastEmitAt = {};
    this._pollTimer = null;
    this.lastResult = null;
  }

  /**
   * Attaches `'ended'`, `'mute'`, and `'unmute'` health monitors to a MediaStreamAudioTrack.
   */
  attachTrackMonitor(track) {
    this._detachTrackMonitor();
    if (!track) return;

    this._audioTrack = track;
    this._trackEnded = track.readyState === 'ended';
    this._trackMuted = Boolean(track.muted || track.enabled === false);
    this._zeroSignalStartTs = null;
    this._zeroSignalDurationMs = 0;

    const onEnded = () => {
      this._trackEnded = true;
      this._evaluateAndEmitMicHealth(Date.now(), 0);
    };
    const onMute = () => {
      this._trackMuted = true;
      this._evaluateAndEmitMicHealth(Date.now(), 0);
    };
    const onUnmute = () => {
      this._trackMuted = false;
      this._zeroSignalStartTs = null;
      this._zeroSignalDurationMs = 0;
      this._evaluateAndEmitMicHealth(Date.now(), null);
    };

    if (typeof track.addEventListener === 'function') {
      track.addEventListener('ended', onEnded);
      track.addEventListener('mute', onMute);
      track.addEventListener('unmute', onUnmute);
    }

    this._trackListeners = { track, onEnded, onMute, onUnmute };
    this.micHealth = this._computeMicHealth();
    if (this.micHealth !== 'ok') {
      this._evaluateAndEmitMicHealth(Date.now(), null);
    }
  }

  _detachTrackMonitor() {
    if (this._trackListeners) {
      const { track, onEnded, onMute, onUnmute } = this._trackListeners;
      if (track && typeof track.removeEventListener === 'function') {
        try {
          track.removeEventListener('ended', onEnded);
          track.removeEventListener('mute', onMute);
          track.removeEventListener('unmute', onUnmute);
        } catch {
          // Ignore track listener cleanup error
        }
      }
      this._trackListeners = null;
    }
    this._audioTrack = null;
    this._trackEnded = false;
    this._trackMuted = false;
    this._zeroSignalStartTs = null;
    this._zeroSignalDurationMs = 0;
    this.micHealth = 'ok';
  }

  _computeMicHealth() {
    if (this._audioTrack) {
      if (this._audioTrack.readyState === 'ended') {
        this._trackEnded = true;
      }
      if (this._audioTrack.muted || this._audioTrack.enabled === false) {
        this._trackMuted = true;
      } else if (this._audioTrack.muted === false && this._audioTrack.enabled !== false) {
        this._trackMuted = false;
      }
    }

    if (this._trackEnded) return 'disconnected';
    if (this._trackMuted) return 'muted';
    if (this._zeroSignalDurationMs >= this.zeroSignalThresholdMs) return 'zero_signal';
    return 'ok';
  }

  _evaluateAndEmitMicHealth(now = Date.now(), maxAbs = null) {
    const health = this._computeMicHealth();
    this.micHealth = health;

    if (health !== 'ok') {
      const description =
        health === 'disconnected'
          ? 'Microphone audio track disconnected or unplugged. Please reconnect your microphone to continue.'
          : health === 'muted'
          ? 'Microphone appears muted at the OS or hardware level. Please unmute your microphone.'
          : `No microphone audio signal detected for ${Math.max(
              1,
              Math.round(this._zeroSignalDurationMs / 1000)
            )}s (possible hardware mute or wrong input device). Please check your microphone.`;

      this._emitDebounced(
        'audio_mic_muted_or_disconnected',
        {
          severity: 'medium',
          confidence: health === 'disconnected' ? 1.0 : 0.92,
          nonPunitiveWarning: true,
          description,
          metadata: {
            micHealth: health,
            nonPunitiveWarning: true,
            zeroSignalDurationMs: this._zeroSignalDurationMs,
            trackReadyState: this._audioTrack?.readyState || null,
            trackMuted: Boolean(this._trackMuted),
            maxAbs: maxAbs !== null ? Number(maxAbs.toFixed(8)) : null,
          },
        },
        now
      );
    }

    return health;
  }

  setAccommodation({ allowScreenReader = false, audioToleranceMultiplier = 1.0 } = {}) {
    this.allowScreenReader = Boolean(allowScreenReader);
    this.sensitivity = clamp(0.5 * audioToleranceMultiplier, 0.35, 1.15);
  }

  setSensitivity(sensitivity) {
    this.sensitivity = clamp(Number(sensitivity) || 0.5, 0.3, 1.2);
  }

  /**
   * Injects an already-initialized ONNX Runtime session (e.g. `onnxruntime-node` in tests
   * or preloaded browser session) for Silero VAD v5 inference.
   */
  attachSileroSession(session, ortModule) {
    if (!session || !ortModule) return false;
    this.sileroSession = session;
    this.ort = ortModule;
    this.sileroState = new Float32Array(SILERO_STATE_SIZE);
    this._sileroPcmQueue = [];
    this._lastSileroProb = null;
    this.vadEngine = 'silero-onnx';
    return true;
  }

  /**
   * Resets the persistent Silero v5 `[2, 1, 128]` LSTM hidden state and 16 kHz FIFO queue.
   */
  resetSileroState() {
    this.sileroState = new Float32Array(SILERO_STATE_SIZE);
    this._sileroPcmQueue = [];
    this._lastSileroProb = null;
  }

  /**
   * Loads local Silero VAD v5 ONNX (`/models/silero_vad.onnx`) via `onnxruntime-web`.
   * Gracefully falls back to calibrated Spectral VAD if unavailable.
   */
  async tryLoadSileroOnnx(modelUrl = this.sileroModelUrl) {
    try {
      if (typeof window === 'undefined') return false;
      const head = await fetch(modelUrl, { method: 'HEAD' });
      if (!head.ok) return false;

      const ort = await import('onnxruntime-web');
      if (ort?.env?.wasm) {
        ort.env.wasm.wasmPaths = this.wasmPaths;
        ort.env.wasm.numThreads = 1;
        ort.env.wasm.proxy = false;
      }

      this.sileroSession = await ort.InferenceSession.create(modelUrl, {
        executionProviders: ['wasm'],
      });
      this.ort = ort;
      this.resetSileroState();
      this.vadEngine = 'silero-onnx';
      return true;
    } catch {
      this.sileroSession = null;
      this.vadEngine = 'spectral-vad';
      return false;
    }
  }

  /**
   * Attaches a browser `MediaStream` and auto-enables local `/models/silero_vad.onnx` by default.
   */
  async attachStream(mediaStream, { trySilero = true } = {}) {
    if (!mediaStream) {
      throw new Error('AudioMonitorEngine requires a valid MediaStream.');
    }
    const audioTracks = mediaStream.getAudioTracks();
    if (!audioTracks.length) {
      throw new Error('No audio track present in MediaStream.');
    }

    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) {
      throw new Error('Web Audio API is not supported in this browser.');
    }

    this.stop();

    this.audioCtx = new AudioCtx();
    if (this.audioCtx.state === 'suspended') {
      try {
        await this.audioCtx.resume();
      } catch {
        // Resume may wait for user gesture; next sample will resume
      }
    }

    this.sourceNode = this.audioCtx.createMediaStreamSource(mediaStream);
    this.analyser = this.audioCtx.createAnalyser();
    this.analyser.fftSize = this.fftSize;
    this.analyser.smoothingTimeConstant = 0.65;
    this.sourceNode.connect(this.analyser);

    this.timeData = new Float32Array(this.analyser.fftSize);
    this.freqData = new Uint8Array(this.analyser.frequencyBinCount);
    this.running = true;
    this._syncBuffer = [];
    this.resetSileroState();
    this.attachTrackMonitor(audioTracks[0]);

    if (trySilero && !this.sileroSession) {
      await this.tryLoadSileroOnnx();
    }

    return {
      ready: true,
      sampleRate: this.audioCtx.sampleRate,
      fftSize: this.fftSize,
      vadEngine: this.vadEngine,
      voiceprintEnrolled: this.voiceprintEnrolled,
      micHealth: this.micHealth,
    };
  }

  /**
   * Calibrates the room's baseline ambient noise floor over `durationMs`.
   */
  async calibrateNoiseFloor(durationMs = 1200) {
    if (!this.analyser || !this.timeData) return this.noiseFloorRms;
    const samples = [];
    const end = Date.now() + durationMs;

    await new Promise((resolve) => {
      const tick = () => {
        if (!this.analyser || Date.now() >= end) {
          resolve();
          return;
        }
        this.analyser.getFloatTimeDomainData(this.timeData);
        let sq = 0;
        for (let i = 0; i < this.timeData.length; i += 1) {
          sq += this.timeData[i] * this.timeData[i];
        }
        samples.push(Math.sqrt(sq / this.timeData.length));
        setTimeout(tick, 80);
      };
      tick();
    });

    if (samples.length) {
      samples.sort((a, b) => a - b);
      // Use 65th percentile so a sudden cough doesn't bias the ambient floor upward
      const idx = Math.min(samples.length - 1, Math.floor(samples.length * 0.65));
      this.noiseFloorRms = clamp(samples[idx], 0.004, 0.08);
      this.calibrated = true;
    }
    return this.noiseFloorRms;
  }

  /**
   * Enrolls the candidate's L2-normalized 26-D MFCC speaker voiceprint (13 mean + 13 std)
   * from a live attached microphone over `durationMs` (typically while reading the short
   * calibration phrase in Onboarding Step 2). Stored strictly in local browser memory.
   */
  async enrollVoiceprint(durationMs = 2800) {
    if (!this.analyser || !this.timeData) {
      return {
        enrolled: false,
        voiceprintEnrolled: this.voiceprintEnrolled,
        frameCount: 0,
        reason: 'Microphone stream is not attached.',
      };
    }

    if (this.audioCtx?.state === 'suspended') {
      try {
        await this.audioCtx.resume();
      } catch {
        // Ignore resume failure
      }
    }

    const sampleRate = this.audioCtx?.sampleRate || 48000;
    const collectedFrames = [];
    const fallbackFrames = [];
    const energyThreshold = Math.max(0.008, this.noiseFloorRms * 1.15);
    const endAt = Date.now() + Math.max(400, Number(durationMs) || 2800);

    await new Promise((resolve) => {
      const captureTick = () => {
        if (!this.analyser || !this.timeData || Date.now() >= endAt) {
          resolve();
          return;
        }
        this.analyser.getFloatTimeDomainData(this.timeData);
        let sumSq = 0;
        for (let i = 0; i < this.timeData.length; i += 1) {
          sumSq += this.timeData[i] * this.timeData[i];
        }
        const rms = Math.sqrt(sumSq / this.timeData.length);
        if (rms > 1e-5) {
          const mfccs = extractMfccsFromPcmBuffer(this.timeData, sampleRate);
          if (rms >= energyThreshold) {
            for (const m of mfccs) collectedFrames.push(m);
          } else {
            for (const m of mfccs) fallbackFrames.push({ rms, mfcc: m });
          }
        }
        setTimeout(captureTick, 40);
      };
      captureTick();
    });

    let activeFrames = collectedFrames;
    if (activeFrames.length < 4 && fallbackFrames.length > 0) {
      fallbackFrames.sort((a, b) => b.rms - a.rms);
      const topCount = Math.max(4, Math.ceil(fallbackFrames.length * 0.6));
      activeFrames = fallbackFrames.slice(0, topCount).map((f) => f.mfcc);
    }

    const voiceprint = computeVoiceprintFromFrames(activeFrames);
    if (!voiceprint) {
      return {
        enrolled: false,
        voiceprintEnrolled: this.voiceprintEnrolled,
        frameCount: activeFrames.length,
        reason: 'Insufficient speech energy captured during calibration phrase.',
      };
    }

    this.enrolledVoiceprint = voiceprint;
    this.voiceprintEnrolled = true;
    this._lastVoiceprintDrift = 0;
    this._activeSpeechMfccs = [];

    return {
      enrolled: true,
      voiceprintEnrolled: true,
      voiceprint,
      dimensions: voiceprint.length,
      frameCount: activeFrames.length,
      durationMs,
    };
  }

  /**
   * Direct PCM voiceprint enrollment helper (supports offline/Node verification and
   * pre-recorded calibration buffers).
   */
  enrollVoiceprintFromPcm(pcmFloat32, sampleRate = SILERO_SAMPLE_RATE) {
    const mfccs = extractMfccsFromPcmBuffer(pcmFloat32, sampleRate);
    const voiceprint = computeVoiceprintFromFrames(mfccs);
    if (!voiceprint) {
      return {
        enrolled: false,
        voiceprintEnrolled: this.voiceprintEnrolled,
        frameCount: mfccs.length,
      };
    }
    this.enrolledVoiceprint = voiceprint;
    this.voiceprintEnrolled = true;
    this._lastVoiceprintDrift = 0;
    this._activeSpeechMfccs = [];
    return {
      enrolled: true,
      voiceprintEnrolled: true,
      voiceprint,
      dimensions: voiceprint.length,
      frameCount: mfccs.length,
    };
  }

  clearVoiceprint() {
    this.enrolledVoiceprint = null;
    this.voiceprintEnrolled = false;
    this._activeSpeechMfccs = [];
    this._lastVoiceprintDrift = 0;
  }

  /**
   * Starts a continuous polling loop (default 200ms / 5Hz) calling `onSample(result)`.
   */
  startLoop({ intervalMs = 200, getVisionState = null, onSample = null } = {}) {
    this.stopLoop();
    this._pollTimer = setInterval(async () => {
      if (!this.running) return;
      const visionState = typeof getVisionState === 'function' ? getVisionState() : null;
      const sample = await this.sample(visionState || {});
      if (typeof onSample === 'function') {
        onSample(sample);
      }
    }, intervalMs);
  }

  stopLoop() {
    if (this._pollTimer) {
      clearInterval(this._pollTimer);
      this._pollTimer = null;
    }
  }

  /**
   * Resamples an incoming audio frame to 16 kHz, queues exact 512-sample chunks, and
   * steps `silero_vad.onnx` while preserving the persistent `[2, 1, 128]` LSTM state.
   */
  async _runSileroStep(floatFrame, sourceSampleRate = this.audioCtx?.sampleRate || 48000) {
    if (!this.sileroSession || !this.ort || !floatFrame || floatFrame.length === 0) {
      return null;
    }
    try {
      const pcm16k = resampleTo16k(floatFrame, sourceSampleRate);
      for (let i = 0; i < pcm16k.length; i += 1) {
        this._sileroPcmQueue.push(pcm16k[i]);
      }
      // Keep queue bounded (~256 ms max backlog) to avoid main-thread stalls
      const maxQueue = SILERO_CHUNK_SIZE * 8;
      if (this._sileroPcmQueue.length > maxQueue) {
        this._sileroPcmQueue.splice(0, this._sileroPcmQueue.length - maxQueue);
      }

      if (this._sileroPcmQueue.length < SILERO_CHUNK_SIZE) {
        return this._lastSileroProb;
      }

      const srTensor = new this.ort.Tensor(
        'int64',
        BigInt64Array.from([BigInt(SILERO_SAMPLE_RATE)]),
        []
      );

      let maxProb = 0;
      let chunksProcessed = 0;
      while (this._sileroPcmQueue.length >= SILERO_CHUNK_SIZE) {
        const chunk = new Float32Array(SILERO_CHUNK_SIZE);
        for (let i = 0; i < SILERO_CHUNK_SIZE; i += 1) {
          chunk[i] = this._sileroPcmQueue[i];
        }
        this._sileroPcmQueue.splice(0, SILERO_CHUNK_SIZE);

        const feeds = {};
        for (const name of this.sileroSession.inputNames) {
          if (name === 'input') {
            feeds[name] = new this.ort.Tensor('float32', chunk, [1, SILERO_CHUNK_SIZE]);
          } else if (name === 'state') {
            feeds[name] = new this.ort.Tensor('float32', this.sileroState, [2, 1, 128]);
          } else if (name === 'sr') {
            feeds[name] = srTensor;
          }
        }

        const out = await this.sileroSession.run(feeds);
        if (out.stateN?.data) {
          this.sileroState = new Float32Array(out.stateN.data);
        }
        const probTensor = out.output || Object.values(out)[0];
        const p = clamp01(Number(probTensor?.data?.[0] ?? 0));
        if (p > maxProb) maxProb = p;
        chunksProcessed += 1;
      }

      if (chunksProcessed > 0) {
        this._lastSileroProb = maxProb;
      }
      return this._lastSileroProb;
    } catch {
      return null;
    }
  }

  /**
   * Computes spectral voice-band energy ratio (300–3400 Hz) and spectral flatness
   * either from `AnalyserNode` byte spectrum or via our pure-JS Radix-2 FFT fallback.
   */
  _computeSpectralMetrics(timeFrame, sampleRate, freqData = null) {
    if (freqData && freqData.length > 1) {
      const binHz = sampleRate / (freqData.length * 2);
      const lowBin = Math.max(1, Math.floor(300 / binHz));
      const highBin = Math.min(freqData.length - 1, Math.ceil(3400 / binHz));

      let totalPower = 0;
      let voicePower = 0;
      let logPowerSum = 0;
      let activeBins = 0;

      for (let b = 1; b < freqData.length; b += 1) {
        const mag = freqData[b] / 255;
        const power = mag * mag + 1e-9;
        totalPower += power;
        if (b >= lowBin && b <= highBin) {
          voicePower += power;
        }
        logPowerSum += Math.log(power);
        activeBins += 1;
      }

      const voiceBandRatio = totalPower > 1e-7 ? clamp01(voicePower / totalPower) : 0;
      const arithMean = totalPower / Math.max(1, activeBins);
      const geoMean = Math.exp(logPowerSum / Math.max(1, activeBins));
      const spectralFlatness = clamp01(geoMean / (arithMean + 1e-9));
      return { voiceBandRatio, spectralFlatness };
    }

    // Pure-JS FFT spectral fallback (for direct PCM analysis in Node / offline buffers)
    const len = Math.min(timeFrame.length, 2048);
    const fftSize = nextPowerOf2(Math.max(256, len));
    const real = new Float64Array(fftSize);
    const imag = new Float64Array(fftSize);
    const denom = Math.max(1, len - 1);
    for (let i = 0; i < len; i += 1) {
      const hann = 0.5 * (1 - Math.cos((2 * Math.PI * i) / denom));
      real[i] = timeFrame[i] * hann;
    }
    fftRadix2(real, imag);

    const numBins = fftSize >> 1;
    const binHz = sampleRate / fftSize;
    const lowBin = Math.max(1, Math.floor(300 / binHz));
    const highBin = Math.min(numBins - 1, Math.ceil(3400 / binHz));

    let totalPower = 0;
    let voicePower = 0;
    let logPowerSum = 0;
    let activeBins = 0;

    for (let b = 1; b < numBins; b += 1) {
      const power = (real[b] * real[b] + imag[b] * imag[b]) / fftSize + 1e-12;
      totalPower += power;
      if (b >= lowBin && b <= highBin) {
        voicePower += power;
      }
      logPowerSum += Math.log(power);
      activeBins += 1;
    }

    const voiceBandRatio = totalPower > 1e-10 ? clamp01(voicePower / totalPower) : 0;
    const arithMean = totalPower / Math.max(1, activeBins);
    const geoMean = Math.exp(logPowerSum / Math.max(1, activeBins));
    const spectralFlatness = clamp01(geoMean / (arithMean + 1e-12));
    return { voiceBandRatio, spectralFlatness };
  }

  /**
   * Core acoustic pipeline usable both by live Web Audio `sample()` and direct PCM testing:
   * runs Silero VAD v5, Spectral VAD, Audio-Lip-Sync MAR cross-check, and MFCC Voiceprint verification.
   */
  async analyzePcmFrame(
    timeFrame,
    sampleRate = SILERO_SAMPLE_RATE,
    visionState = {},
    now = Date.now(),
    freqData = null
  ) {
    if (!timeFrame || timeFrame.length === 0) {
      return this._idleResult();
    }

    const n = timeFrame.length;
    let sumSq = 0;
    let zeroCrossings = 0;
    let maxAbs = 0;
    let prev = timeFrame[0];

    for (let i = 0; i < n; i += 1) {
      const sampleVal = timeFrame[i];
      const absVal = sampleVal < 0 ? -sampleVal : sampleVal;
      if (absVal > maxAbs) maxAbs = absVal;
      sumSq += sampleVal * sampleVal;
      if ((sampleVal >= 0 && prev < 0) || (sampleVal < 0 && prev >= 0)) {
        zeroCrossings += 1;
      }
      prev = sampleVal;
    }

    // Track prolonged digital silence / hardware-muted microphone (>= 10s consecutive maxAbs < 1e-6)
    if (maxAbs < this.zeroSignalPeakEpsilon) {
      if (this._zeroSignalStartTs === null) {
        this._zeroSignalStartTs = now;
      }
      this._zeroSignalDurationMs = Math.max(0, now - this._zeroSignalStartTs);
    } else {
      this._zeroSignalStartTs = null;
      this._zeroSignalDurationMs = 0;
    }
    const micHealth = this._evaluateAndEmitMicHealth(now, maxAbs);

    const rms = Math.sqrt(sumSq / n);
    const zcr = zeroCrossings / n;

    const { voiceBandRatio, spectralFlatness } = this._computeSpectralMetrics(
      timeFrame,
      sampleRate,
      freqData
    );

    // Adaptive ambient noise floor update during quiet (non-dead-mic) frames
    const dynamicThreshold = Math.max(0.016, this.noiseFloorRms * (1.7 + this.sensitivity * 1.4));
    if (maxAbs >= this.zeroSignalPeakEpsilon && rms < dynamicThreshold * 0.95) {
      this.noiseFloorRms = this.noiseFloorRms * 0.97 + rms * 0.03;
    }

    // Calibrated spectral VAD probability
    const snrRatio = rms / (this.noiseFloorRms + 0.004);
    const tonalVoiceScore =
      clamp01((voiceBandRatio - 0.25) / 0.55) * clamp01((0.68 - spectralFlatness) / 0.5);
    const zcrVoiceScore = zcr >= 0.015 && zcr <= 0.28 ? 1.0 : 0.45;
    const energyScore = clamp01((snrRatio - (1.45 + this.sensitivity * 0.9)) / 3.2);
    const spectralSpeechProb = clamp01(energyScore * (0.45 + 0.55 * tonalVoiceScore) * zcrVoiceScore);

    // Silero VAD v5 neural inference (when ONNX session is loaded)
    let sileroProb = null;
    if (this.sileroSession) {
      sileroProb = await this._runSileroStep(timeFrame, sampleRate);
    }

    // Fuse Silero VAD v5 p_speech with spectral energy/voice-band cue
    let speechProbability = spectralSpeechProb;
    if (sileroProb !== null) {
      // Silero leads strongly; if Silero is confident (>0.55), never attenuate it away
      const blended = clamp01(sileroProb * 0.8 + spectralSpeechProb * 0.2);
      speechProbability = sileroProb >= 0.55 ? Math.max(sileroProb, blended) : blended;
    }

    const whisperDetected =
      rms > this.noiseFloorRms * (1.45 + this.sensitivity * 0.5) &&
      rms < dynamicThreshold * 1.35 &&
      voiceBandRatio > 0.35 &&
      zcr > 0.14 &&
      speechProbability < this.speechThreshold;

    const effectiveThreshold = clamp(
      this.speechThreshold + (this.sensitivity - 0.5) * 0.15,
      0.38,
      0.68
    );
    const speechActive = speechProbability >= effectiveThreshold;
    const allowScreenReader = Boolean(this.allowScreenReader || visionState?.allowScreenReader);

    // -------------------------------------------------------------------------
    // Sustained speech tracking & MFCC Speaker Voiceprint Verification
    // -------------------------------------------------------------------------
    let speechDurationMs = 0;
    let speakerVoiceprintDrift = 0;
    let secondSpeakerDetected = false;

    if (speechActive) {
      if (this._speechStreakStartTs === null) {
        this._speechStreakStartTs = now;
      }
      this._lastSpeechTs = now;
      speechDurationMs = Math.max(0, now - this._speechStreakStartTs);

      if (this.voiceprintEnrolled && this.enrolledVoiceprint) {
        const frameMfccs = extractMfccsFromPcmBuffer(timeFrame, sampleRate);
        for (const mfcc of frameMfccs) {
          this._activeSpeechMfccs.push({ ts: now, mfcc });
        }
        // Keep a rolling 3.5-second active speech segment for robust 26-D stats
        while (this._activeSpeechMfccs.length && now - this._activeSpeechMfccs[0].ts > 3500) {
          this._activeSpeechMfccs.shift();
        }

        if (speechDurationMs >= this.sustainedSpeechMs && this._activeSpeechMfccs.length >= 2) {
          const currentVoiceprint = computeVoiceprintFromFrames(
            this._activeSpeechMfccs.map((entry) => entry.mfcc)
          );
          if (currentVoiceprint) {
            const sim = cosineSimilarity(this.enrolledVoiceprint, currentVoiceprint);
            speakerVoiceprintDrift = Number(clamp01(1 - sim).toFixed(3));
            this._lastVoiceprintDrift = speakerVoiceprintDrift;

            if (speakerVoiceprintDrift > this.voiceprintDriftThreshold) {
              secondSpeakerDetected = true;
              this._emitDebounced('audio_second_speaker_detected', {
                severity: 'high',
                confidence: Number(clamp01(0.5 + speakerVoiceprintDrift * 0.5).toFixed(3)),
                description: `Sustained speech voiceprint diverged from enrolled candidate (MFCC drift ${speakerVoiceprintDrift.toFixed(2)} > ${this.voiceprintDriftThreshold}) — possible second speaker in room.`,
                metadata: {
                  speakerVoiceprintDrift,
                  cosineSimilarity: Number(sim.toFixed(3)),
                  speechDurationMs,
                  sileroProb: sileroProb !== null ? Number(sileroProb.toFixed(3)) : null,
                  speechProbability: Number(speechProbability.toFixed(3)),
                  vadEngine: this.vadEngine,
                },
              });
            }
          }
        }
      }
    } else if (this._lastSpeechTs !== null && now - this._lastSpeechTs > 450) {
      // Reset sustained speech streak after >450ms pause
      this._speechStreakStartTs = null;
      this._activeSpeechMfccs = [];
      this._lastVoiceprintDrift = 0;
    }

    // -------------------------------------------------------------------------
    // Enhanced Audio-vs-Lip-Sync MAR cross-checker using Silero VAD p_speech
    // -------------------------------------------------------------------------
    const marValue =
      visionState?.mouthOpenRatio != null
        ? Number(visionState.mouthOpenRatio)
        : visionState?.mar != null
        ? Number(visionState.mar)
        : null;
    const facePresent = (visionState?.faceCount ?? 1) > 0;
    const rawLipsMoving = Boolean(visionState?.lipsMoving);

    this._syncBuffer.push({
      ts: now,
      speechActive,
      speechProbability,
      sileroProb,
      voiceBandRatio,
      lipsMoving: rawLipsMoving,
      mar: Number.isFinite(marValue) ? marValue : null,
      facePresent,
      rms,
    });
    while (this._syncBuffer.length && now - this._syncBuffer[0].ts > this.lipSyncWindowMs) {
      this._syncBuffer.shift();
    }

    // Check MAR motion range across rolling 1.5s buffer when MAR is available
    let marRange = 0;
    const marVals = this._syncBuffer.filter((f) => f.mar !== null).map((f) => f.mar);
    if (marVals.length >= 2) {
      let minM = Infinity;
      let maxM = -Infinity;
      for (const v of marVals) {
        if (v < minM) minM = v;
        if (v > maxM) maxM = v;
      }
      marRange = maxM - minM;
    }

    let lipSyncMismatch = false;
    let mismatchConfidence = 0;
    if (!allowScreenReader && this._syncBuffer.length >= 4) {
      const speechFrames = this._syncBuffer.filter((f) => f.speechActive);
      const speechFraction = speechFrames.length / this._syncBuffer.length;
      if (speechFraction >= 0.45 && speechFrames.length >= 3) {
        const movingCount = speechFrames.filter(
          (f) => f.lipsMoving || (f.mar !== null && f.mar > 0.16)
        ).length;
        const avgVoiceRatio =
          speechFrames.reduce((acc, f) => acc + f.voiceBandRatio, 0) / speechFrames.length;
        const avgSpeechProb =
          speechFrames.reduce((acc, f) => acc + (f.sileroProb ?? f.speechProbability), 0) /
          speechFrames.length;
        const lipMovementRatio = movingCount / speechFrames.length;
        const marStationary = marVals.length < 2 || marRange < 0.045;

        if (lipMovementRatio <= 0.2 && marStationary && (avgVoiceRatio >= 0.35 || avgSpeechProb >= 0.6)) {
          lipSyncMismatch = true;
          mismatchConfidence = Number(
            clamp01(
              speechFraction * 0.4 +
                avgSpeechProb * 0.25 +
                (1 - lipMovementRatio) * 0.2 +
                avgVoiceRatio * 0.15
            ).toFixed(3)
          );
        }
      }
    }

    let classification = 'ambient';
    if (lipSyncMismatch) {
      classification = 'external_voice_suspected';
      this._emitDebounced('audio_external_voice_or_playback', {
        severity: 'high',
        confidence: mismatchConfidence || Number(speechProbability.toFixed(3)),
        description:
          'Sustained human-band speech detected over 1.5s while candidate lips/MAR remained stationary (possible external speaker, coach, or audio playback).',
        metadata: {
          voiceBandRatio: Number(voiceBandRatio.toFixed(3)),
          spectralFlatness: Number(spectralFlatness.toFixed(3)),
          speechProbability: Number(speechProbability.toFixed(3)),
          sileroProb: sileroProb !== null ? Number(sileroProb.toFixed(3)) : null,
          marRange: Number(marRange.toFixed(4)),
          speakerVoiceprintDrift,
          vadEngine: this.vadEngine,
        },
      });
    } else if (secondSpeakerDetected) {
      classification = 'second_speaker_detected';
    } else if (speechActive) {
      classification = 'speech_self';
    } else if (whisperDetected) {
      classification = 'whisper';
    }

    // Smooth perceptual 0–100 audio meter level for UI visualizers
    const db = 20 * Math.log10(Math.max(rms, 1e-5));
    const level = Math.round(clamp(((db + 55) / 50) * 100, 0, 100));
    const noiseFloorDb = Number((20 * Math.log10(Math.max(this.noiseFloorRms, 1e-5))).toFixed(1));

    const result = {
      level,
      rms: Number(rms.toFixed(5)),
      db: Number(db.toFixed(1)),
      noiseFloorDb,
      zcr: Number(zcr.toFixed(4)),
      voiceBandRatio: Number(voiceBandRatio.toFixed(3)),
      spectralFlatness: Number(spectralFlatness.toFixed(3)),
      speechProbability: Number(speechProbability.toFixed(3)),
      sileroProb: sileroProb !== null ? Number(sileroProb.toFixed(3)) : null,
      speechActive,
      speechDurationMs,
      lipSyncMismatch,
      mismatchConfidence,
      speakerVoiceprintDrift,
      secondSpeakerDetected,
      voiceprintEnrolled: this.voiceprintEnrolled,
      classification,
      micHealth,
      vadEngine: this.vadEngine,
      calibrated: this.calibrated,
      timestamp: new Date().toISOString(),
    };

    this.lastResult = result;
    return result;
  }

  /**
   * Analyzes the current live Web Audio frame and cross-checks against `visionState`
   * (lip movement / MAR) and the enrolled MFCC speaker voiceprint.
   */
  async sample(visionState = {}, now = Date.now()) {
    if (!this.analyser || !this.timeData || !this.freqData) {
      this._evaluateAndEmitMicHealth(now, null);
      return this._idleResult();
    }

    if (this.audioCtx?.state === 'suspended') {
      try {
        await this.audioCtx.resume();
      } catch {
        // Wait for user interaction
      }
    }

    this.analyser.getFloatTimeDomainData(this.timeData);
    this.analyser.getByteFrequencyData(this.freqData);

    const sampleRate = this.audioCtx?.sampleRate || 48000;
    return this.analyzePcmFrame(this.timeData, sampleRate, visionState, now, this.freqData);
  }

  _emitDebounced(eventType, payload, eventNow = Date.now()) {
    if (!this.onEvent) return;
    const last = this._lastEmitAt[eventType];
    if (last !== undefined && eventNow - last < this.eventCooldownMs) return;
    this._lastEmitAt[eventType] = eventNow;
    try {
      this.onEvent({
        source: 'audio',
        eventType,
        ...payload,
        timestamp: new Date().toISOString(),
      });
    } catch (err) {
      console.error('[AudioMonitorEngine] onEvent callback error:', err);
    }
  }

  _idleResult() {
    const micHealth = this._computeMicHealth();
    this.micHealth = micHealth;
    return {
      level: 0,
      rms: 0,
      db: -100,
      noiseFloorDb: -38,
      zcr: 0,
      voiceBandRatio: 0,
      spectralFlatness: 1,
      speechProbability: 0,
      sileroProb: this._lastSileroProb !== null ? Number(this._lastSileroProb.toFixed(3)) : null,
      speechActive: false,
      speechDurationMs: 0,
      lipSyncMismatch: false,
      mismatchConfidence: 0,
      speakerVoiceprintDrift: 0,
      secondSpeakerDetected: false,
      voiceprintEnrolled: this.voiceprintEnrolled,
      classification: 'ambient',
      micHealth,
      vadEngine: this.vadEngine,
      calibrated: this.calibrated,
      timestamp: new Date().toISOString(),
    };
  }

  stop() {
    this.stopLoop();
    this.running = false;
    this._detachTrackMonitor();
    if (this.sourceNode) {
      try {
        this.sourceNode.disconnect();
      } catch {
        // Ignore
      }
      this.sourceNode = null;
    }
    if (this.analyser) {
      try {
        this.analyser.disconnect();
      } catch {
        // Ignore
      }
      this.analyser = null;
    }
    if (this.audioCtx) {
      try {
        this.audioCtx.close();
      } catch {
        // Ignore
      }
      this.audioCtx = null;
    }
    this._syncBuffer = [];
    this._activeSpeechMfccs = [];
    this._speechStreakStartTs = null;
    this._lastSpeechTs = null;
    this.resetSileroState();
  }

  dispose() {
    this.stop();
    if (this.sileroSession && typeof this.sileroSession.release === 'function') {
      try {
        this.sileroSession.release();
      } catch {
        // Ignore
      }
    }
    this.sileroSession = null;
  }
}

export default AudioMonitorEngine;
