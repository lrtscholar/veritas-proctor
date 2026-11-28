/**
 * VeritasProctor v7.0 — Off-Main-Thread ONNX Runtime Web Worker
 * ==============================================================
 * Dedicated ES module Web Worker hosting `onnxruntime-web` inference for:
 *   1. Preferred v7.0 32-feature Neuro-Symbolic 1D Dilated TCN + Temporal Attention model
 *      (`/models/integrity_temporal_tcn_v7.onnx`, input `[1, 30, 32]`)
 *   2. Warm fallback / v2.0 24-feature 1D Dilated TCN + Temporal Attention model
 *      (`/models/integrity_temporal_tcn.onnx`, input `[1, 30, 24]`)
 *   3. Legacy v1.0 16-feature MLP fallback model
 *      (`/models/integrity_decision.onnx`, input `[1, 16]`)
 *
 * Protocol:
 *   Incoming: { id, type: 'init' | 'predict_tcn_v7' | 'predict_tcn' | 'predict_mlp' | 'dispose', payload }
 *   Outgoing: { id, ok: true, data } | { id, ok: false, error }
 *   Uses zero-copy transferable Float32Array buffers for inference inputs & outputs.
 */

import * as ortNamespace from 'onnxruntime-web';

const ort = ortNamespace?.InferenceSession
  ? ortNamespace
  : ortNamespace?.default || ortNamespace;

const DEFAULT_TCN_V7_MODEL_URL = '/models/integrity_temporal_tcn_v7.onnx';
const DEFAULT_TCN_MODEL_URL = '/models/integrity_temporal_tcn.onnx';
const DEFAULT_LEGACY_MODEL_URL = '/models/integrity_decision.onnx';
const DEFAULT_WASM_PATHS = '/ort/';
const TEMPORAL_WINDOW_STEPS = 30;
const TEMPORAL_V7_FEATURE_COUNT = 32;
const TEMPORAL_FEATURE_COUNT = 24;
const LEGACY_FEATURE_COUNT = 16;

let tcnV7Session = null;
let tcnSession = null;
let legacySession = null;
let executionProvider = 'wasm';
let initInProgress = false;
let inferenceChain = Promise.resolve();

function nowMs() {
  return typeof performance !== 'undefined' && typeof performance.now === 'function'
    ? performance.now()
    : Date.now();
}

function configureOrtEnv(wasmPaths = DEFAULT_WASM_PATHS) {
  if (ort?.env?.wasm) {
    ort.env.wasm.wasmPaths = wasmPaths || DEFAULT_WASM_PATHS;
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.proxy = false;
  }
}

async function createSessionWithProviders(modelUrl) {
  const canTryWebGpu = typeof navigator !== 'undefined' && Boolean(navigator.gpu);
  if (canTryWebGpu) {
    try {
      const adapter = await navigator.gpu.requestAdapter?.();
      if (adapter) {
        const gpuSession = await ort.InferenceSession.create(modelUrl, {
          executionProviders: ['webgpu'],
          graphOptimizationLevel: 'all',
        });
        return { session: gpuSession, provider: 'webgpu' };
      }
    } catch {
      // Gracefully fall back to WASM inside worker
    }
  }

  const wasmSession = await ort.InferenceSession.create(modelUrl, {
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'all',
  });
  return { session: wasmSession, provider: 'wasm' };
}

function releaseSessions() {
  for (const sess of [tcnV7Session, tcnSession, legacySession]) {
    if (sess && typeof sess.release === 'function') {
      try {
        sess.release();
      } catch {
        // Ignore release errors
      }
    }
  }
  tcnV7Session = null;
  tcnSession = null;
  legacySession = null;
}

async function handleInit(payload = {}) {
  if (initInProgress) {
    throw new Error('ONNX worker initialization already in progress.');
  }
  initInProgress = true;

  try {
    releaseSessions();

    const tcnV7ModelUrl = payload.tcnV7ModelUrl || DEFAULT_TCN_V7_MODEL_URL;
    const tcnModelUrl = payload.tcnModelUrl || DEFAULT_TCN_MODEL_URL;
    const legacyModelUrl = payload.legacyModelUrl || DEFAULT_LEGACY_MODEL_URL;
    const wasmPaths = payload.wasmPaths || DEFAULT_WASM_PATHS;

    configureOrtEnv(wasmPaths);

    let tcnV7Error = null;
    let tcnError = null;
    let legacyError = null;

    // 1. Preferred v7.0 32-feature Neuro-Symbolic TCN + Additive Temporal Attention ONNX model
    try {
      const createdV7 = await createSessionWithProviders(tcnV7ModelUrl);
      tcnV7Session = createdV7.session;
      executionProvider = createdV7.provider;
    } catch (err) {
      tcnV7Session = null;
      tcnV7Error = err?.message || String(err);
    }

    // 2. Warm fallback & backward-compatible v2.0 24-feature TCN + Attention ONNX model
    try {
      const created = await createSessionWithProviders(tcnModelUrl);
      tcnSession = created.session;
      if (!tcnV7Session) {
        executionProvider = created.provider;
      }
    } catch (err) {
      tcnSession = null;
      tcnError = err?.message || String(err);
    }

    // 3. Legacy v1.0 16-feature MLP ONNX model
    try {
      const createdLegacy = await createSessionWithProviders(legacyModelUrl);
      legacySession = createdLegacy.session;
      if (!tcnV7Session && !tcnSession) {
        executionProvider = createdLegacy.provider;
      }
    } catch (err) {
      legacySession = null;
      legacyError = err?.message || String(err);
    }

    if (!tcnV7Session && !tcnSession && !legacySession) {
      throw new Error(
        `Failed to load ONNX models in worker (TCN-v7: ${tcnV7Error || 'unknown'}; TCN-v2: ${tcnError || 'unknown'}; MLP: ${legacyError || 'unknown'}).`
      );
    }

    const modelArch = tcnV7Session
      ? 'neuro-symbolic-tcn-30x32'
      : tcnSession
        ? 'tcn-attention-30x24'
        : 'mlp-16x24x5';

    return {
      data: {
        ready: true,
        tcnV7Ready: Boolean(tcnV7Session),
        tcnReady: Boolean(tcnSession),
        legacyReady: Boolean(legacySession),
        executionProvider,
        modelArch,
        tcnV7Error,
        tcnError,
        legacyError,
      },
      transferables: [],
    };
  } finally {
    initInProgress = false;
  }
}

function toFloat32Array(input, expectedLength) {
  let arr;
  if (input instanceof Float32Array) {
    arr = input;
  } else if (input instanceof ArrayBuffer) {
    arr = new Float32Array(input);
  } else if (ArrayBuffer.isView(input)) {
    arr = new Float32Array(input.buffer, input.byteOffset, Math.floor(input.byteLength / 4));
  } else if (Array.isArray(input)) {
    arr = Float32Array.from(input);
  } else {
    arr = new Float32Array(expectedLength);
  }

  if (arr.length === expectedLength) return arr;
  const normalized = new Float32Array(expectedLength);
  normalized.set(arr.subarray(0, Math.min(arr.length, expectedLength)));
  return normalized;
}

async function runTemporalSession(session, payload, defaultFeatures, modelArch) {
  const dims =
    Array.isArray(payload.dims) && payload.dims.length === 3
      ? payload.dims
      : [1, TEMPORAL_WINDOW_STEPS, defaultFeatures];
  const expectedLen = dims[0] * dims[1] * dims[2];
  const sequence = toFloat32Array(payload.sequence, expectedLen);

  const t0 = nowMs();
  const inputTensor = new ort.Tensor('float32', sequence, dims);
  const outputs = await session.run({ sequence: inputTensor });
  const probTensor = outputs.probabilities || Object.values(outputs)[0];
  const attnTensor = outputs.attention_weights || Object.values(outputs)[1];

  const probabilities = new Float32Array(probTensor.data.length);
  probabilities.set(probTensor.data);

  const attentionWeights = attnTensor?.data
    ? new Float32Array(attnTensor.data.length)
    : new Float32Array(TEMPORAL_WINDOW_STEPS).fill(1 / TEMPORAL_WINDOW_STEPS);
  if (attnTensor?.data) {
    attentionWeights.set(attnTensor.data);
  }

  const inferenceMs = Number((nowMs() - t0).toFixed(2));
  return {
    data: {
      probabilities,
      attentionWeights,
      inferenceMs,
      executionProvider,
      modelArch,
    },
    transferables: [probabilities.buffer, attentionWeights.buffer],
  };
}

async function handlePredictTcnV7(payload = {}) {
  if (!tcnV7Session) {
    throw new Error('TCN v7 (30x32) ONNX session is not loaded in worker.');
  }
  return runTemporalSession(
    tcnV7Session,
    payload,
    TEMPORAL_V7_FEATURE_COUNT,
    'neuro-symbolic-tcn-30x32'
  );
}

async function handlePredictTcn(payload = {}) {
  const dims = Array.isArray(payload.dims) && payload.dims.length === 3 ? payload.dims : null;
  const seqLen = payload.sequence?.length ?? (payload.sequence?.byteLength ? payload.sequence.byteLength / 4 : 0);
  const wantsV7 =
    (dims && dims[2] === TEMPORAL_V7_FEATURE_COUNT) ||
    seqLen === TEMPORAL_WINDOW_STEPS * TEMPORAL_V7_FEATURE_COUNT;

  if (wantsV7) {
    if (!tcnV7Session) {
      throw new Error('TCN v7 (30x32) ONNX session is not loaded in worker.');
    }
    return runTemporalSession(
      tcnV7Session,
      payload,
      TEMPORAL_V7_FEATURE_COUNT,
      'neuro-symbolic-tcn-30x32'
    );
  }

  if (!tcnSession) {
    throw new Error('TCN v2 (30x24) ONNX session is not loaded in worker.');
  }
  return runTemporalSession(
    tcnSession,
    payload,
    TEMPORAL_FEATURE_COUNT,
    'tcn-attention-30x24'
  );
}

async function handlePredictMlp(payload = {}) {
  if (!legacySession) {
    throw new Error('Legacy MLP ONNX session is not loaded in worker.');
  }

  const dims =
    Array.isArray(payload.dims) && payload.dims.length === 2
      ? payload.dims
      : [1, LEGACY_FEATURE_COUNT];
  const expectedLen = dims[0] * dims[1];
  const features = toFloat32Array(payload.features, expectedLen);

  const t0 = nowMs();
  const inputTensor = new ort.Tensor('float32', features, dims);
  const outputs = await legacySession.run({ features: inputTensor });
  const outTensor = outputs.probabilities || Object.values(outputs)[0];

  const probabilities = new Float32Array(outTensor.data.length);
  probabilities.set(outTensor.data);

  const inferenceMs = Number((nowMs() - t0).toFixed(2));
  return {
    data: {
      probabilities,
      inferenceMs,
      executionProvider,
      modelArch: 'mlp-16x24x5',
    },
    transferables: [probabilities.buffer],
  };
}

function handleDispose() {
  releaseSessions();
  return {
    data: { disposed: true },
    transferables: [],
  };
}

/**
 * Processes a structured worker message. Exported for standalone verification if needed.
 */
export async function processWorkerMessage(message) {
  const { type, payload } = message || {};
  switch (type) {
    case 'init':
      return handleInit(payload);
    case 'predict_tcn_v7':
      return handlePredictTcnV7(payload);
    case 'predict_tcn':
      return handlePredictTcn(payload);
    case 'predict_mlp':
      return handlePredictMlp(payload);
    case 'dispose':
      return handleDispose();
    default:
      throw new Error(`Unknown ONNX worker message type: ${String(type)}`);
  }
}

if (typeof self !== 'undefined' && typeof self.addEventListener === 'function') {
  self.addEventListener('message', (event) => {
    const msg = event?.data || {};
    const { id } = msg;

    // Serialize ONNX Runtime WASM operations so concurrent messages never collide
    inferenceChain = inferenceChain
      .then(() => processWorkerMessage(msg))
      .then(({ data, transferables }) => {
        self.postMessage({ id, ok: true, data }, transferables || []);
      })
      .catch((err) => {
        self.postMessage({
          id,
          ok: false,
          error: err?.message || String(err),
        });
      });
  });
}
