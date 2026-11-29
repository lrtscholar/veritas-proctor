import { ACCOMMODATION_PRESETS } from '../../shared/constants.js';
import { getSetting } from '../db.js';
import { analyzeBehavioralTelemetry } from './behavioralAnalytics.js';

export const LLM_CONFIG_SETTING_KEY = 'llm_config';

export const AVAILABLE_PROVIDERS = [
  {
    id: 'local_expert_engine',
    label: 'Local Expert Engine — Built-In Zero-API-Key Basic Tier (Edge ONNX + TCN + Kokoro-82M Voice)',
    description:
      'Built-In Zero-API-Key Basic Tier: Edge ONNX + Neuro-Symbolic TCN + Kokoro-82M ONNX Voice + deterministic spatio-temporal cluster fusion. Runs 100% offline with zero API keys.',
    defaultApiUrl: '',
    defaultModel: 'local-multimodal-expert-v4',
    recommendedModels: ['local-multimodal-expert-v4', 'local-edge-scene-v9'],
    requiresApiKey: false,
    supportsVision: false,
    supportsAudioInput: false,
    supportsRealtimeVoice: false,
    realtimeVoiceModels: [],
  },
  {
    id: 'gemini',
    label: 'Google Gemini (Multimodal Vision + Live Realtime Voice)',
    description:
      'Google Generative Language generateContent API with inlineData vision/audio inspection and Gemini Live WebSocket real-time voice.',
    defaultApiUrl: 'https://generativelanguage.googleapis.com/v1beta',
    defaultModel: 'gemini-4-hydrogen',
    recommendedModels: [
      'gemini-4-hydrogen',
      'gemini-4-neon',
      'gemini-2.5-flash',
      'gemini-2.5-flash-lite',
      'gemini-2.5-pro',
    ],
    requiresApiKey: true,
    supportsVision: true,
    supportsAudioInput: true,
    supportsRealtimeVoice: true,
    realtimeVoiceModels: [
      'gemini-3.8-live',
      'gemini-3.8-live-extended-thinking',
      'gemini-3.1-flash-live-preview',
    ],
  },
  {
    id: 'anthropic',
    label: 'Anthropic Claude (Messages API + Vision)',
    description:
      'Anthropic /v1/messages endpoint with native base64 keyframe image blocks (anthropic-version: 2023-06-01).',
    defaultApiUrl: 'https://api.anthropic.com/v1',
    defaultModel: 'claude-haiku-4-5',
    recommendedModels: [
      'claude-haiku-4-5',
      'claude-haiku-4-5-20251001',
      'claude-sonnet-4-5',
      'claude-sonnet-4-20250514',
    ],
    requiresApiKey: true,
    supportsVision: true,
    supportsAudioInput: false,
    supportsRealtimeVoice: false,
    realtimeVoiceModels: [],
  },
  {
    id: 'openai',
    label: 'OpenAI (GPT-4.1 Vision + Realtime WebRTC Voice)',
    description:
      'OpenAI /v1/chat/completions endpoint supporting multimodal keyframe image_url blocks, TTS synthesis, and Realtime WebRTC voice.',
    defaultApiUrl: 'https://api.openai.com/v1',
    defaultModel: 'gpt-4.1-mini',
    recommendedModels: ['gpt-4.1-mini', 'gpt-4.1-nano', 'gpt-4o-mini', 'gpt-4o'],
    requiresApiKey: true,
    supportsVision: true,
    supportsAudioInput: true,
    supportsRealtimeVoice: true,
    realtimeVoiceModels: [
      'gpt-realtime-2.1-mini',
      'gpt-realtime-2.1',
      'gpt-4o-mini-realtime-preview',
    ],
  },
  {
    id: 'ollama',
    label: 'Self-Hosted Ollama / vLLM (Local VLM)',
    description:
      'On-premise FERPA-isolated OpenAI-compatible /v1/chat/completions server for Qwen3.8, Qwen3.5, Qwen3-VL, Gemma 3, or Llama 3.2 Vision.',
    defaultApiUrl: 'http://127.0.0.1:11434/v1',
    defaultModel: 'qwen3.8:27b',
    recommendedModels: [
      'qwen3.8:27b',
      'qwen3.5:27b',
      'qwen3-vl:8b',
      'gemma3:27b',
      'llama3.2-vision',
      'qwen2.5vl:7b',
    ],
    requiresApiKey: false,
    supportsVision: true,
    supportsAudioInput: false,
    supportsRealtimeVoice: false,
    realtimeVoiceModels: [],
  },
  {
    id: 'custom_openai',
    label: 'Custom OpenAI-Compatible Gateway (OpenRouter / Lunar.dev / LiteLLM)',
    description:
      'OpenAI-compatible /v1/chat/completions gateway for OpenRouter, Lunar.dev, LiteLLM, Groq, or custom institutional AI proxies with vision support.',
    defaultApiUrl: 'https://openrouter.ai/api/v1',
    defaultModel: 'google/gemini-4-hydrogen',
    recommendedModels: [
      'google/gemini-4-hydrogen',
      'anthropic/claude-haiku-4.5',
      'openai/gpt-4.1-mini',
      'qwen/qwen3.5-27b',
    ],
    requiresApiKey: true,
    supportsVision: true,
    supportsAudioInput: false,
    supportsRealtimeVoice: false,
    realtimeVoiceModels: [],
  },
];

export const VALID_LLM_PROVIDERS = new Set(AVAILABLE_PROVIDERS.map((p) => p.id));

export const VALID_LIVE_VOICE_MODES = new Set([
  'kokoro_onnx',
  'provider_realtime',
  'provider_tts',
  'browser_speech',
]);

export function clampLiveSceneIntervalSec(val, fallback = 30) {
  const num = Number(val);
  if (!Number.isFinite(num)) return fallback;
  return Math.max(15, Math.min(120, Math.round(num)));
}

export function getDefaultRealtimeVoiceModel(providerId) {
  const norm = String(providerId || 'local_expert_engine').trim().toLowerCase();
  if (norm === 'gemini') return 'gemini-3.8-live';
  if (norm === 'openai') return 'gpt-realtime-2.1-mini';
  return '';
}

export function getProviderSpec(providerId) {
  const norm = String(providerId || 'local_expert_engine').trim().toLowerCase();
  return (
    AVAILABLE_PROVIDERS.find((p) => p.id === norm) || AVAILABLE_PROVIDERS[0]
  );
}

const CLUSTER_WINDOW_MS = 20_000;

const SEVERITY_RANK = {
  info: 0,
  low: 1,
  medium: 2,
  high: 3,
  critical: 4,
};

const GAZE_LIKE_TYPES = new Set([
  'gaze_away',
  'off_screen_gaze',
  'head_pose_extreme',
  'head_turn',
  'looking_down',
  'gaze_notes_risk',
]);

const DEVICE_TYPES = new Set([
  'phone_detected',
  'cell_phone',
  'mobile_phone',
  'smartphone',
  'secondary_device',
  'secondary_device_risk',
  'tablet_detected',
  'laptop_detected',
  'prohibited_object',
  'book_detected',
  'notes_detected',
]);

const AUDIO_ASSIST_TYPES = new Set([
  'audio_lipsync_mismatch',
  'lipsync_mismatch',
  'external_voice',
  'audio_external_voice_or_playback',
  'audio_second_speaker_detected',
  'second_speaker_detected',
  'multiple_voices',
  'external_assistance_audio',
  'speech_detected',
  'whisper_detected',
]);

const BROWSER_BREACH_TYPES = new Set([
  'tab_switch',
  'window_blur',
  'fullscreen_exit',
  'screen_share_stopped',
  'clipboard_attempt',
  'copy_paste',
  'devtools_open',
  'virtual_camera',
  'multi_monitor',
  'vm_detected',
  'synthetic_input',
  'overlay_gaze_fixation_anomaly',
  'behavioral_keystroke_anomaly',
  'behavioral_anomaly_detected',
  'attestation_violation_detected',
  'browser_environment_violation',
  'essay_authorship_anomaly',
]);

const COMPANION_TAMPER_TYPES = new Set([
  'companion_disconnected',
  'companion_tilted',
  'companion_moved',
  'companion_tamper',
  'companion_backgrounded',
]);

const IDENTITY_TYPES = new Set([
  'multi_face',
  'second_person',
  'identity_drift',
  'face_missing',
  'face_spoof_detected',
  'face_spoof',
  'impersonation_spoof_risk',
]);

function readStoredLlmConfig() {
  try {
    const stored = getSetting(LLM_CONFIG_SETTING_KEY, null);
    return stored && typeof stored === 'object' ? stored : null;
  } catch {
    return null;
  }
}

export function getEffectiveLlmConfig(override = null) {
  const stored = readStoredLlmConfig();
  const envProviderRaw = String(process.env.LLM_PROVIDER || '').trim().toLowerCase();
  const envApiUrl = String(process.env.LLM_API_URL || '').trim();
  const envApiKey = String(process.env.LLM_API_KEY || '').trim();
  const envModel = String(process.env.LLM_MODEL || '').trim();

  let defaultProvider = 'local_expert_engine';
  if (envProviderRaw && VALID_LLM_PROVIDERS.has(envProviderRaw)) {
    defaultProvider = envProviderRaw;
  } else if (envApiUrl && envApiKey) {
    defaultProvider = 'openai';
  }

  const baseSpec = getProviderSpec(defaultProvider);
  const envConfig = {
    provider: baseSpec.id,
    apiUrl: envApiUrl || baseSpec.defaultApiUrl,
    apiKey: envApiKey,
    model: envModel || baseSpec.defaultModel,
    sendKeyframes: true,
    enabled:
      baseSpec.id !== 'local_expert_engine' &&
      (baseSpec.id === 'ollama' ? Boolean(envApiUrl || envProviderRaw) : Boolean(envApiKey)),
    liveSceneMonitoringEnabled: true,
    liveSceneIntervalSec: 30,
    liveSceneModel: '',
    liveVoiceEnabled: true,
    liveVoiceMode: 'kokoro_onnx',
    realtimeVoiceModel: getDefaultRealtimeVoiceModel(baseSpec.id),
    ttsVoice: 'af_heart',
    proactiveSpokenCoaching: true,
    strictAntiHintGuard: true,
  };

  let merged = { ...envConfig };
  if (stored) {
    const storedProvider = VALID_LLM_PROVIDERS.has(String(stored.provider || '').toLowerCase())
      ? String(stored.provider).toLowerCase()
      : merged.provider;
    const spec = getProviderSpec(storedProvider);
    const storedVoiceMode = String(stored.liveVoiceMode || '').trim().toLowerCase();
    const storedRealtimeModel =
      stored.realtimeVoiceModel !== undefined &&
      stored.realtimeVoiceModel !== null &&
      String(stored.realtimeVoiceModel).trim()
        ? String(stored.realtimeVoiceModel).trim()
        : getDefaultRealtimeVoiceModel(spec.id);

    merged = {
      provider: spec.id,
      apiUrl:
        stored.apiUrl !== undefined && stored.apiUrl !== null
          ? String(stored.apiUrl).trim()
          : spec.defaultApiUrl,
      apiKey:
        stored.apiKey !== undefined && stored.apiKey !== null
          ? String(stored.apiKey).trim()
          : merged.apiKey,
      model:
        stored.model !== undefined && stored.model !== null && String(stored.model).trim()
          ? String(stored.model).trim()
          : spec.defaultModel,
      sendKeyframes:
        stored.sendKeyframes !== undefined ? Boolean(stored.sendKeyframes) : true,
      enabled: stored.enabled !== undefined ? Boolean(stored.enabled) : false,
      liveSceneMonitoringEnabled:
        stored.liveSceneMonitoringEnabled !== undefined
          ? Boolean(stored.liveSceneMonitoringEnabled)
          : true,
      liveSceneIntervalSec: clampLiveSceneIntervalSec(stored.liveSceneIntervalSec, 30),
      liveSceneModel:
        stored.liveSceneModel !== undefined && stored.liveSceneModel !== null
          ? String(stored.liveSceneModel).trim()
          : '',
      liveVoiceEnabled:
        stored.liveVoiceEnabled !== undefined ? Boolean(stored.liveVoiceEnabled) : true,
      liveVoiceMode: VALID_LIVE_VOICE_MODES.has(storedVoiceMode)
        ? storedVoiceMode
        : 'kokoro_onnx',
      realtimeVoiceModel: storedRealtimeModel,
      ttsVoice:
        stored.ttsVoice !== undefined &&
        stored.ttsVoice !== null &&
        String(stored.ttsVoice).trim()
          ? String(stored.ttsVoice).trim()
          : 'af_heart',
      proactiveSpokenCoaching:
        stored.proactiveSpokenCoaching !== undefined
          ? Boolean(stored.proactiveSpokenCoaching)
          : true,
      strictAntiHintGuard:
        stored.strictAntiHintGuard !== undefined
          ? Boolean(stored.strictAntiHintGuard)
          : true,
    };
  }

  if (override && typeof override === 'object') {
    const nextProviderRaw = override.provider
      ? String(override.provider).trim().toLowerCase()
      : merged.provider;
    const spec = getProviderSpec(
      VALID_LLM_PROVIDERS.has(nextProviderRaw) ? nextProviderRaw : merged.provider
    );
    const providerChanged = spec.id !== merged.provider;

    let nextApiKey = merged.apiKey;
    if (override.clearApiKey === true) {
      nextApiKey = '';
    } else if (
      override.apiKey !== undefined &&
      override.apiKey !== null &&
      override.apiKey !== '__KEEP__' &&
      String(override.apiKey).trim() !== ''
    ) {
      nextApiKey = String(override.apiKey).trim();
    }

    const nextApiUrl =
      override.apiUrl !== undefined && override.apiUrl !== null
        ? String(override.apiUrl).trim()
        : providerChanged
        ? spec.defaultApiUrl
        : merged.apiUrl;

    const nextModel =
      override.model !== undefined && override.model !== null && String(override.model).trim()
        ? String(override.model).trim()
        : providerChanged
        ? spec.defaultModel
        : merged.model || spec.defaultModel;

    const nextLiveSceneModel =
      override.liveSceneModel !== undefined && override.liveSceneModel !== null
        ? String(override.liveSceneModel).trim()
        : providerChanged
        ? ''
        : merged.liveSceneModel;

    const overrideVoiceMode =
      override.liveVoiceMode !== undefined && override.liveVoiceMode !== null
        ? String(override.liveVoiceMode).trim().toLowerCase()
        : '';
    const nextLiveVoiceMode = VALID_LIVE_VOICE_MODES.has(overrideVoiceMode)
      ? overrideVoiceMode
      : merged.liveVoiceMode;

    const nextRealtimeVoiceModel =
      override.realtimeVoiceModel !== undefined && override.realtimeVoiceModel !== null
        ? String(override.realtimeVoiceModel).trim() || getDefaultRealtimeVoiceModel(spec.id)
        : providerChanged
        ? getDefaultRealtimeVoiceModel(spec.id)
        : merged.realtimeVoiceModel || getDefaultRealtimeVoiceModel(spec.id);

    const nextTtsVoice =
      override.ttsVoice !== undefined &&
      override.ttsVoice !== null &&
      String(override.ttsVoice).trim()
        ? String(override.ttsVoice).trim()
        : merged.ttsVoice || 'af_heart';

    merged = {
      provider: spec.id,
      apiUrl: nextApiUrl,
      apiKey: nextApiKey,
      model: nextModel,
      sendKeyframes:
        override.sendKeyframes !== undefined
          ? Boolean(override.sendKeyframes)
          : merged.sendKeyframes,
      enabled:
        override.enabled !== undefined ? Boolean(override.enabled) : merged.enabled,
      liveSceneMonitoringEnabled:
        override.liveSceneMonitoringEnabled !== undefined
          ? Boolean(override.liveSceneMonitoringEnabled)
          : merged.liveSceneMonitoringEnabled,
      liveSceneIntervalSec:
        override.liveSceneIntervalSec !== undefined
          ? clampLiveSceneIntervalSec(override.liveSceneIntervalSec, merged.liveSceneIntervalSec)
          : merged.liveSceneIntervalSec,
      liveSceneModel: nextLiveSceneModel,
      liveVoiceEnabled:
        override.liveVoiceEnabled !== undefined
          ? Boolean(override.liveVoiceEnabled)
          : merged.liveVoiceEnabled,
      liveVoiceMode: nextLiveVoiceMode,
      realtimeVoiceModel: nextRealtimeVoiceModel,
      ttsVoice: nextTtsVoice,
      proactiveSpokenCoaching:
        override.proactiveSpokenCoaching !== undefined
          ? Boolean(override.proactiveSpokenCoaching)
          : merged.proactiveSpokenCoaching,
      strictAntiHintGuard:
        override.strictAntiHintGuard !== undefined
          ? Boolean(override.strictAntiHintGuard)
          : merged.strictAntiHintGuard,
    };
  }

  return merged;
}

export function maskApiKey(apiKey) {
  const raw = String(apiKey || '').trim();
  if (!raw) return '';
  if (raw.length <= 8) return `${raw.slice(0, 2)}••••`;
  return `${raw.slice(0, 4)}••••••••${raw.slice(-4)}`;
}

export function sanitizeLlmConfig(config = null) {
  const effective = config || getEffectiveLlmConfig();
  const hasApiKey = Boolean(String(effective.apiKey || '').trim());
  return {
    provider: effective.provider,
    apiUrl: effective.apiUrl,
    model: effective.model,
    sendKeyframes: Boolean(effective.sendKeyframes),
    enabled: Boolean(effective.enabled),
    hasApiKey,
    apiKeyMasked: hasApiKey ? maskApiKey(effective.apiKey) : '',
    liveSceneMonitoringEnabled: Boolean(effective.liveSceneMonitoringEnabled),
    liveSceneIntervalSec: clampLiveSceneIntervalSec(effective.liveSceneIntervalSec, 30),
    liveSceneModel: String(effective.liveSceneModel || ''),
    liveVoiceEnabled: Boolean(effective.liveVoiceEnabled),
    liveVoiceMode: VALID_LIVE_VOICE_MODES.has(effective.liveVoiceMode)
      ? effective.liveVoiceMode
      : 'kokoro_onnx',
    realtimeVoiceModel: String(effective.realtimeVoiceModel || ''),
    ttsVoice: String(effective.ttsVoice || 'af_heart'),
    proactiveSpokenCoaching: Boolean(effective.proactiveSpokenCoaching),
    strictAntiHintGuard: Boolean(effective.strictAntiHintGuard),
    availableProviders: AVAILABLE_PROVIDERS,
  };
}

export function getLlmMode() {
  const cfg = getEffectiveLlmConfig();
  if (
    cfg.enabled &&
    cfg.provider !== 'local_expert_engine' &&
    (cfg.provider === 'ollama' || Boolean(cfg.apiKey))
  ) {
    return 'llm';
  }
  return 'local_expert_engine';
}

function resolveAccommodations(session, user) {
  const userAcc = user?.accommodations || {};
  const sessionAcc = session?.onboarding?.accommodations || {};
  const merged = { ...userAcc, ...sessionAcc };

  const presetId = merged.preset || merged.id || 'none';
  const preset = ACCOMMODATION_PRESETS[presetId] || ACCOMMODATION_PRESETS.none;

  const neurodivergentGaze =
    presetId === 'neurodivergent_gaze' ||
    Boolean(merged.neurodivergentGaze) ||
    Boolean(merged.neurodivergent_gaze) ||
    (preset.gazeToleranceMultiplier >= 2.0 && !merged.allowExternalCalculator);

  const financialCalc =
    presetId === 'quantitative_financial_calc' ||
    Boolean(merged.allowExternalCalculator) ||
    Boolean(merged.quantitative_financial_calc);

  const screenReader =
    presetId === 'screen_reader_assistive' ||
    Boolean(merged.allowScreenReader) ||
    Boolean(merged.screen_reader_assistive);

  return {
    presetId,
    label: merged.label || preset.label,
    extraTimeMultiplier: merged.extraTimeMultiplier ?? preset.extraTimeMultiplier,
    gazeToleranceMultiplier: merged.gazeToleranceMultiplier ?? preset.gazeToleranceMultiplier,
    audioToleranceMultiplier: merged.audioToleranceMultiplier ?? preset.audioToleranceMultiplier,
    allowBreaks: merged.allowBreaks ?? preset.allowBreaks,
    neurodivergentGaze,
    financialCalc,
    screenReader,
    notes: merged.notes || '',
  };
}

function buildAccommodationNotes(acc, exam) {
  const parts = [];
  if (acc.presetId === 'none' && !acc.neurodivergentGaze && !acc.financialCalc && !acc.screenReader) {
    parts.push('Standard Southern College MBA exam conditions applied (no disability or device accommodations on file).');
  } else {
    parts.push(`Active accommodation profile: ${acc.label}.`);
    if (acc.neurodivergentGaze) {
      parts.push(
        `Gaze & movement buffer active (${acc.gazeToleranceMultiplier}x threshold): isolated off-screen glances or head shifts without prohibited objects, audio coaching, or browser switches are automatically treated as accommodation-consistent false positives.`
      );
    }
    if (acc.financialCalc) {
      parts.push(
        `Approved physical financial calculator (HP 12C / BA II Plus) permitted (${acc.gazeToleranceMultiplier}x downward-gaze tolerance): brief downward looks to the desk without smartphone detection are discounted.`
      );
    }
    if (acc.screenReader) {
      parts.push(
        `Assistive screen-reader audio active (${acc.audioToleranceMultiplier}x audio tolerance): synthesized speech playback is expected unless paired with unauthorized devices or multi-person presence.`
      );
    }
    if (acc.extraTimeMultiplier > 1) {
      parts.push(`Extended duration multiplier of ${acc.extraTimeMultiplier}x authorized.`);
    }
  }

  if (exam?.allowCalculator) {
    parts.push('Exam policy permits on-screen financial calculator & scratchpad.');
  }

  return parts.join(' ');
}

function normalizeEventType(ev) {
  return String(ev.eventType || ev.event_type || '').toLowerCase();
}

function isGazeOnlyEvent(ev) {
  const t = normalizeEventType(ev);
  // Anti-Cluely off-DOM invisible AI overlay anomalies must NEVER be discounted as benign gaze
  if (t.includes('overlay') || t.includes('off_dom')) return false;
  return GAZE_LIKE_TYPES.has(t) || t.includes('gaze') || t.includes('head_pose');
}

function isDeviceEvent(ev) {
  const t = normalizeEventType(ev);
  const desc = String(ev.description || '').toLowerCase();
  return (
    DEVICE_TYPES.has(t) ||
    t.includes('phone') ||
    t.includes('book') ||
    t.includes('notes') ||
    t.includes('device') ||
    desc.includes('cell phone') ||
    desc.includes('smartphone')
  );
}

function isAudioAssistEvent(ev) {
  const t = normalizeEventType(ev);
  return (
    AUDIO_ASSIST_TYPES.has(t) ||
    t.includes('lipsync') ||
    t.includes('lip_sync') ||
    t.includes('second_speaker') ||
    t.includes('voiceprint') ||
    t.includes('voice') ||
    t.includes('speech')
  );
}

function isBrowserBreachEvent(ev) {
  const t = normalizeEventType(ev);
  return (
    BROWSER_BREACH_TYPES.has(t) ||
    t.includes('tab') ||
    t.includes('blur') ||
    t.includes('fullscreen') ||
    t.includes('clipboard') ||
    t.includes('devtools') ||
    t.includes('virtual_cam') ||
    t.includes('overlay') ||
    t.includes('keystroke') ||
    t.includes('essay_authorship')
  );
}

function isCompanionTamperEvent(ev) {
  const t = normalizeEventType(ev);
  return COMPANION_TAMPER_TYPES.has(t) || t.includes('companion_');
}

function isIdentityEvent(ev) {
  const t = normalizeEventType(ev);
  return (
    IDENTITY_TYPES.has(t) ||
    t.includes('multi_face') ||
    t.includes('identity') ||
    t.includes('spoof') ||
    t.includes('impersonation') ||
    t.includes('liveness')
  );
}

function clusterEventsSpatioTemporally(events) {
  const actionable = [...events]
    .filter((ev) => {
      const sev = String(ev.severity || 'info').toLowerCase();
      const t = normalizeEventType(ev);
      if (sev === 'info') return false;
      if (t === 'session_started' || t === 'companion_paired') return false;
      return true;
    })
    .sort((a, b) => new Date(a.timestamp).getTime() - new Date(b.timestamp).getTime());

  const clusters = [];
  for (const ev of actionable) {
    const ts = new Date(ev.timestamp).getTime();
    const lastCluster = clusters[clusters.length - 1];
    if (lastCluster && ts - lastCluster.lastTs <= CLUSTER_WINDOW_MS) {
      lastCluster.events.push(ev);
      lastCluster.lastTs = ts;
    } else {
      clusters.push({
        startTs: ts,
        lastTs: ts,
        events: [ev],
      });
    }
  }
  return clusters;
}

function classifyCluster(cluster, idx, acc) {
  const evs = cluster.events;
  const sources = [...new Set(evs.map((e) => e.source))];
  const eventTypes = [...new Set(evs.map((e) => normalizeEventType(e)))];

  const allDismissedByProctor = evs.every((e) => e.disposition === 'dismissed_fp');
  const activeEvs = evs.filter((e) => e.disposition !== 'dismissed_fp');
  const confirmedByProctor = evs.some((e) => e.disposition === 'confirmed');

  let maxSeverity = 'low';
  let maxRank = 0;
  let confSum = 0;
  for (const e of activeEvs.length ? activeEvs : evs) {
    const sev = String(e.severity || 'low').toLowerCase();
    const rank = SEVERITY_RANK[sev] ?? 1;
    if (rank > maxRank) {
      maxRank = rank;
      maxSeverity = sev;
    }
    confSum += Number(e.confidence ?? 0.75);
  }
  const avgConfidence = Number(
    (confSum / Math.max(1, activeEvs.length || evs.length)).toFixed(2)
  );

  const hasDevice = activeEvs.some(isDeviceEvent);
  const hasAudioAssist = activeEvs.some(isAudioAssistEvent);
  const hasLipSyncMismatch = activeEvs.some((e) => {
    const t = normalizeEventType(e);
    return (
      t.includes('lipsync') ||
      t.includes('lip_sync') ||
      t.includes('external_voice') ||
      t.includes('second_speaker') ||
      t.includes('voiceprint')
    );
  });
  const hasBrowserBreach = activeEvs.some(isBrowserBreachEvent);
  const hasCompanionTamper = activeEvs.some(isCompanionTamperEvent);
  const hasIdentityIssue = activeEvs.some(isIdentityEvent);
  const gazeOnly = activeEvs.length > 0 && activeEvs.every(isGazeOnlyEvent);
  const speechOnly =
    activeEvs.length > 0 &&
    activeEvs.every((e) => normalizeEventType(e).includes('speech') && !normalizeEventType(e).includes('lipsync'));

  const startIso = new Date(cluster.startTs).toISOString();
  const endIso = new Date(cluster.lastTs).toISOString();
  const durationSec = Math.max(1, Math.round((cluster.lastTs - cluster.startTs) / 1000));

  // Case 1: Human proctor already dismissed every event in cluster as false positive
  if (allDismissedByProctor) {
    return {
      clusterId: `CL-${idx + 1}`,
      startTime: startIso,
      endTime: endIso,
      durationSec,
      modalities: sources,
      eventTypes,
      eventCount: evs.length,
      maxSeverity,
      avgConfidence,
      corroborated: false,
      filteredAsFalsePositive: true,
      pattern: 'proctor_dismissed_fp',
      title: 'Proctor-Dismissed False Positive Cluster',
      assessment: 'All triggers in this 20-second window were reviewed and dismissed as benign by a Southern College proctor.',
      riskContribution: 0,
    };
  }

  // Case 2: Accommodation explains isolated gaze/head movement
  if (gazeOnly && (acc.neurodivergentGaze || acc.financialCalc)) {
    const reason = acc.neurodivergentGaze
      ? 'student neurodivergent gaze/movement accommodation'
      : 'approved physical financial calculator (HP 12C / BA II Plus) downward desk reference';
    return {
      clusterId: `CL-${idx + 1}`,
      startTime: startIso,
      endTime: endIso,
      durationSec,
      modalities: sources,
      eventTypes,
      eventCount: evs.length,
      maxSeverity,
      avgConfidence,
      corroborated: false,
      filteredAsFalsePositive: true,
      pattern: 'accommodation_explained_gaze',
      title: 'Accommodation-Consistent Gaze / Posture Shift (Filtered)',
      assessment: `Isolated off-screen gaze or posture variation without unauthorized device, audio coaching, or browser breach. Consistent with ${reason}.`,
      riskContribution: 0,
    };
  }

  // Case 3: Screen reader explains isolated speech
  if (speechOnly && acc.screenReader) {
    return {
      clusterId: `CL-${idx + 1}`,
      startTime: startIso,
      endTime: endIso,
      durationSec,
      modalities: sources,
      eventTypes,
      eventCount: evs.length,
      maxSeverity,
      avgConfidence,
      corroborated: false,
      filteredAsFalsePositive: true,
      pattern: 'accommodation_explained_audio',
      title: 'Screen Reader Audio Output (Filtered)',
      assessment: 'Isolated speech audio without lip-sync contradiction or secondary device is consistent with approved assistive screen-reader technology.',
      riskContribution: 0,
    };
  }

  // Case 4: Uncorroborated single low/medium signal with low confidence
  const isCrossModal = sources.length >= 2;
  const isSingleLowSignal =
    activeEvs.length === 1 &&
    !isCrossModal &&
    !hasDevice &&
    !hasLipSyncMismatch &&
    !hasBrowserBreach &&
    !hasCompanionTamper &&
    !hasIdentityIssue &&
    !confirmedByProctor &&
    (maxRank <= 2 && avgConfidence < 0.78);

  if (isSingleLowSignal) {
    return {
      clusterId: `CL-${idx + 1}`,
      startTime: startIso,
      endTime: endIso,
      durationSec,
      modalities: sources,
      eventTypes,
      eventCount: evs.length,
      maxSeverity,
      avgConfidence,
      corroborated: false,
      filteredAsFalsePositive: true,
      pattern: 'uncorroborated_transient_spike',
      title: 'Isolated Transient Sensor Spike (Filtered)',
      assessment: `Single-modality ${sources[0]} signal (${eventTypes[0]}, confidence ${Math.round(avgConfidence * 100)}%) with no corroborating visual, audio, peripheral, or browser evidence within 20 seconds.`,
      riskContribution: 4,
    };
  }

  // Corroborated or high-severity incident classification
  let pattern = 'multimodal_anomaly';
  let title = 'Corroborated Multimodal Integrity Anomaly';
  let assessment = '';
  let riskContribution = 18;

  if (hasDevice && (isCrossModal || hasBrowserBreach || hasCompanionTamper || hasAudioAssist)) {
    pattern = 'corroborated_unauthorized_device';
    title = 'Corroborated Unauthorized Secondary Device Usage';
    assessment = `Prohibited mobile/reference device detected alongside corroborating signals across ${sources.join(', ')} (${eventTypes.join(', ')}). Strong indicator of external resource consultation.`;
    riskContribution = 42;
  } else if (hasLipSyncMismatch && (isCrossModal || hasAudioAssist || avgConfidence >= 0.75)) {
    pattern = 'corroborated_external_audio_coaching';
    title = 'External Voice / Audio-Lip-Sync Contradiction';
    assessment = `Active speech detected while candidate jaw/lip landmarks remained stationary across ${sources.join(', ')}, indicating potential off-camera coaching, speakerphone, or playback assistance.`;
    riskContribution = 36;
  } else if (hasBrowserBreach && (isCrossModal || activeEvs.length >= 2 || maxRank >= 3)) {
    pattern = 'browser_lockdown_breach';
    title = 'Browser Lockdown / Environment Integrity Breach';
    assessment = `Exam environment boundary compromised (${eventTypes.join(', ')}) within a ${durationSec}s window, indicating focus departure, screen-lock evasion, or prohibited tooling.`;
    riskContribution = 30;
  } else if (hasCompanionTamper) {
    pattern = 'peripheral_camera_tamper';
    title = 'Mobile Peripheral Camera Tamper / Disconnect';
    assessment = `Dual-camera peripheral coverage interrupted or physically disturbed (${eventTypes.join(', ')}), creating an unmonitored desk blind spot.`;
    riskContribution = 28;
  } else if (hasIdentityIssue) {
    pattern = 'biometric_presence_anomaly';
    title = 'Biometric Presence / Multi-Person Anomaly';
    assessment = `Facial presence or identity continuity deviated from verified baseline (${eventTypes.join(', ')}).`;
    riskContribution = 32;
  } else if (hasDevice) {
    pattern = 'unauthorized_device_detected';
    title = 'Unauthorized Prohibited Object Detected';
    assessment = `Edge computer vision flagged a prohibited device or reference material (${eventTypes.join(', ')}) at ${Math.round(avgConfidence * 100)}% confidence.`;
    riskContribution = 32;
  } else {
    assessment = `Corroborated behavioral signals detected across ${sources.join(', ')} (${eventTypes.join(', ')}) within ${durationSec}s.`;
    riskContribution = isCrossModal ? 22 : 14;
  }

  if (confirmedByProctor) {
    riskContribution += 10;
  }

  return {
    clusterId: `CL-${idx + 1}`,
    startTime: startIso,
    endTime: endIso,
    durationSec,
    modalities: sources,
    eventTypes,
    eventCount: evs.length,
    maxSeverity,
    avgConfidence,
    corroborated: isCrossModal || maxRank >= 3 || confirmedByProctor,
    filteredAsFalsePositive: false,
    pattern,
    title,
    assessment,
    riskContribution,
  };
}

const BEHAVIORAL_FINDING_RISK_WEIGHTS = {
  SUSPICIOUS_OS_PROCESS: 45,
  BANNED_BROWSER_EXTENSION: 40,
  POST_LEAVE_ANSWER_FLIPS: 30,
  LOW_WINDOW_DUTY_CYCLE: 24,
  CURSOR_TELEPORT_JUMPS: 22,
  IMPOSSIBLE_READING_SPEED_BURST: 22,
  SECOND_MONITOR_CURSOR_EDGE_BIAS: 18,
  DIRECTIONAL_OFFSCREEN_GAZE_HOTSPOT: 14,
  CORNER_OVERLAY_GAZE_CONCENTRATION: 14,
  MULTI_WINDOW_OR_DISPLAY_ENVIRONMENT: 12,
  POST_LEAVE_ANSWER_FLIP_SINGLE: 12,
  ELEVATED_WINDOW_BLUR_RATE: 10,
  COHORT_BEHAVIORAL_OUTLIER: 10,
};

function mapBehavioralFindingModalities(code) {
  switch (code) {
    case 'SUSPICIOUS_OS_PROCESS':
      return ['desktop_sentinel', 'os_process_monitor'];
    case 'BANNED_BROWSER_EXTENSION':
      return ['browser_extension', 'browser'];
    case 'MULTI_WINDOW_OR_DISPLAY_ENVIRONMENT':
      return ['browser_extension', 'desktop_sentinel'];
    case 'DIRECTIONAL_OFFSCREEN_GAZE_HOTSPOT':
    case 'CORNER_OVERLAY_GAZE_CONCENTRATION':
      return ['primary_cam', 'behavioral_analytics'];
    case 'SECOND_MONITOR_CURSOR_EDGE_BIAS':
    case 'CURSOR_TELEPORT_JUMPS':
      return ['browser', 'cursor_telemetry'];
    case 'POST_LEAVE_ANSWER_FLIPS':
    case 'POST_LEAVE_ANSWER_FLIP_SINGLE':
    case 'IMPOSSIBLE_READING_SPEED_BURST':
      return ['browser', 'psychometric_timing'];
    case 'COHORT_BEHAVIORAL_OUTLIER':
      return ['cohort_statistics', 'behavioral_analytics'];
    default:
      return ['browser', 'behavioral_analytics'];
  }
}

function buildBehavioralSummarySnapshot(behavioralAnalysis) {
  if (!behavioralAnalysis) return null;
  const eye = behavioralAnalysis.eyeFocusSummary || {};
  const win = behavioralAnalysis.windowActivitySummary || {};
  const cur = behavioralAnalysis.cursorTelemetrySummary || {};
  const qSum = behavioralAnalysis.questionSummary || {};
  const env = behavioralAnalysis.environmentAttestation || {};
  const cohort = behavioralAnalysis.cohortComparison || {};
  return {
    behavioralRiskScore: behavioralAnalysis.behavioralRiskScore ?? 0,
    riskTier: behavioralAnalysis.riskTier || 'LOW',
    synthesized: Boolean(behavioralAnalysis.synthesized),
    activeDutyCyclePct: win.activeDutyCyclePct ?? 100,
    onScreenFocusPct: eye.onScreenFocusPct ?? 100,
    cursorExitCount: cur.cursorExitCount ?? 0,
    dominantExitEdge: cur.dominantExitEdge || 'none',
    edgeBiasRatio: cur.edgeBiasRatio ?? 0,
    teleportJumpCount: cur.teleportJumpCount ?? 0,
    postLeaveAnswerFlips: Math.max(
      Number(qSum.postLeaveAnswerFlipsTotal || 0),
      Number(cur.suspiciousPostLeaveSelections || 0)
    ),
    impossibleWpmCount: qSum.impossibleWpmCount ?? 0,
    attestationLevel: env.attestationLevel || 'WEB_STANDARD',
    extensionConnected: Boolean(env.extensionConnected),
    desktopAgentConnected: Boolean(env.desktopAgentConnected),
    bannedExtensions: env.bannedExtensions || [],
    suspiciousProcesses: env.suspiciousProcesses || [],
    cohortSize: cohort.cohortSize ?? 0,
    blurZScore: cohort.blurZScore ?? null,
    offScreenZScore: cohort.offScreenZScore ?? null,
    findingCount: (behavioralAnalysis.deterministicFindings || []).length,
  };
}

/**
 * Deterministic Multimodal Expert Adjudicator — always available offline with zero external API keys.
 * Fuses Tier 1/2 spatio-temporal event clusters with v4.0 Deterministic Behavioral Analytics & OS Attestation.
 */
export function runLocalExpertAdjudicator(
  { session, exam, user, events = [], behavioralAnalysis = null, cohortSessions = [] },
  fallbackReason = null
) {
  const acc = resolveAccommodations(session, user);
  const accommodationNotes = buildAccommodationNotes(acc, exam);

  const resolvedBehavioral =
    behavioralAnalysis ||
    analyzeBehavioralTelemetry({
      session,
      exam,
      user,
      cohortSessions,
    });
  const behavioralFindings = Array.isArray(resolvedBehavioral?.deterministicFindings)
    ? resolvedBehavioral.deterministicFindings
    : [];
  const behavioralSummary = buildBehavioralSummarySnapshot(resolvedBehavioral);

  const rawClusters = clusterEventsSpatioTemporally(events);
  const evaluated = rawClusters.map((c, idx) => classifyCluster(c, idx, acc));

  const filteredClusters = evaluated.filter((c) => c.filteredAsFalsePositive);
  const corroboratedClusters = evaluated.filter((c) => !c.filteredAsFalsePositive);

  const dismissedEventCount = events.filter((e) => e.disposition === 'dismissed_fp').length;
  const filteredByEngineEvents = filteredClusters
    .filter((c) => c.pattern !== 'proctor_dismissed_fp')
    .reduce((sum, c) => sum + c.eventCount, 0);
  const falsePositivesFiltered = dismissedEventCount + filteredByEngineEvents;

  const clusterRiskPoints = corroboratedClusters.reduce((sum, c) => sum + c.riskContribution, 0);
  const behavioralRiskPoints = behavioralFindings.reduce(
    (sum, f) => sum + (BEHAVIORAL_FINDING_RISK_WEIGHTS[f.code] ?? 10),
    0
  );
  const totalRiskPoints = clusterRiskPoints + behavioralRiskPoints;

  const trustScore = Number(session?.trustScore ?? session?.trust_score ?? 100);
  const hasCriticalBehavioral = behavioralFindings.some(
    (f) =>
      f.severity === 'critical' ||
      f.code === 'SUSPICIOUS_OS_PROCESS' ||
      f.code === 'BANNED_BROWSER_EXTENSION' ||
      f.code === 'POST_LEAVE_ANSWER_FLIPS'
  );
  const hasCriticalCorroborated =
    corroboratedClusters.some(
      (c) =>
        c.pattern === 'corroborated_unauthorized_device' ||
        c.pattern === 'corroborated_external_audio_coaching' ||
        c.maxSeverity === 'critical'
    ) || hasCriticalBehavioral;

  const distinctPatterns = new Set([
    ...corroboratedClusters.map((c) => c.pattern),
    ...behavioralFindings.map((f) => f.code),
  ]);
  const totalFindingUnits = corroboratedClusters.length + behavioralFindings.length;

  let verdict = 'CLEAR';
  let confidence = 0.93;
  let facultyRecommendation =
    'Clear — No further academic integrity action required. Release MBA assessment grade per standard Southern College policy.';

  if (
    totalRiskPoints >= 70 ||
    (hasCriticalCorroborated && distinctPatterns.size >= 2) ||
    (trustScore < 40 && totalFindingUnits >= 2)
  ) {
    verdict = 'HIGH_PROBABILITY_VIOLATION';
    confidence = Math.min(0.98, Number((0.84 + totalFindingUnits * 0.025).toFixed(2)));
    facultyRecommendation =
      'Formal Academic Integrity Review — Escalate corroborated multimodal & behavioral analytics dossier to the Southern College MBA Academic Integrity Committee and schedule a due-process student review before grade release.';
  } else if (
    totalRiskPoints >= 38 ||
    hasCriticalCorroborated ||
    (trustScore < 62 && totalFindingUnits >= 1)
  ) {
    verdict = 'INTERVENTION_REQUIRED';
    confidence = Math.min(0.93, Number((0.78 + totalFindingUnits * 0.025).toFixed(2)));
    facultyRecommendation =
      'Live Pop-In Check / Priority Proctor Audit — Inspect flagged primary & peripheral camera frames, behavioral duty-cycle/cursor timeline, and environment attestation findings prior to finalizing grade.';
  } else if (totalRiskPoints >= 16 || totalFindingUnits >= 1 || trustScore < 82) {
    verdict = 'REVIEW_RECOMMENDED';
    confidence = 0.81;
    facultyRecommendation =
      'Review Flagged Clips — Conduct a brief targeted review of the flagged timestamp windows and behavioral telemetry highlights prior to finalizing the examination grade.';
  } else {
    verdict = 'CLEAR';
    confidence = falsePositivesFiltered > 0 ? 0.91 : 0.96;
  }

  const studentName = user?.name || 'Candidate';
  const courseLabel = exam ? `${exam.course} (${exam.title})` : 'Southern College MBA Assessment';

  // Build concise deterministic behavioral narrative snippet
  const behavioralHighlights = [];
  if (behavioralSummary) {
    if (!behavioralSummary.synthesized) {
      behavioralHighlights.push(`${behavioralSummary.activeDutyCyclePct}% main-window active duty cycle`);
      behavioralHighlights.push(`${behavioralSummary.onScreenFocusPct}% on-screen eye focus`);
      if (behavioralSummary.cursorExitCount > 0) {
        const edgeNote =
          behavioralSummary.dominantExitEdge && behavioralSummary.dominantExitEdge !== 'none'
            ? ` (${Math.round(behavioralSummary.edgeBiasRatio * 100)}% ${behavioralSummary.dominantExitEdge}-edge bias)`
            : '';
        behavioralHighlights.push(`${behavioralSummary.cursorExitCount} viewport cursor exit(s)${edgeNote}`);
      }
    }
    if (behavioralSummary.postLeaveAnswerFlips > 0) {
      behavioralHighlights.push(`${behavioralSummary.postLeaveAnswerFlips} post-blur/post-leave answer flip(s)`);
    }
    if (behavioralSummary.impossibleWpmCount > 0) {
      behavioralHighlights.push(`${behavioralSummary.impossibleWpmCount} impossible >850 WPM answer burst(s)`);
    }
    if (behavioralSummary.bannedExtensions.length > 0) {
      behavioralHighlights.push(
        `prohibited browser extension(s): ${behavioralSummary.bannedExtensions.join(', ')}`
      );
    }
    if (behavioralSummary.suspiciousProcesses.length > 0) {
      behavioralHighlights.push(
        `prohibited OS process(es): ${behavioralSummary.suspiciousProcesses.join(', ')}`
      );
    }
  }

  let executiveSummary;
  if (verdict === 'CLEAR') {
    const cleanBehavioralClause =
      behavioralSummary && !behavioralSummary.synthesized
        ? ` Deterministic behavioral telemetry confirmed ${behavioralSummary.activeDutyCyclePct}% exam-window active duty cycle, ${behavioralSummary.onScreenFocusPct}% on-screen eye focus, and zero post-blur answer flips.`
        : '';
    executiveSummary =
      `${studentName} completed ${courseLabel} with a composite Integrity Trust Score of ${Math.round(trustScore)}/100. ` +
      (falsePositivesFiltered > 0
        ? `Edge sensors logged ${falsePositivesFiltered} low-risk/accommodation-consistent trigger(s) that were triaged as false positives with zero corroborated cross-modal violations.`
        : 'Continuous edge biometric, audio, peripheral, and browser telemetry remained within normal institutional bounds throughout the session.') +
      cleanBehavioralClause;
  } else {
    const patternTitles = [
      ...corroboratedClusters.map((c) => c.title),
      ...behavioralFindings.map((f) => f.title),
    ]
      .slice(0, 4)
      .join('; ');
    const behavioralSentence =
      behavioralHighlights.length > 0
        ? ` Deterministic behavioral analytics recorded ${behavioralHighlights.join(', ')} (Behavioral Risk ${behavioralSummary.behavioralRiskScore}/100, tier ${behavioralSummary.riskTier}).`
        : '';
    executiveSummary =
      `${studentName}'s ${courseLabel} session closed with an Integrity Trust Score of ${Math.round(trustScore)}/100, ${corroboratedClusters.length} corroborated multimodal cluster(s), and ${behavioralFindings.length} deterministic behavioral finding(s): ${patternTitles}. ` +
      `Cross-modal fusion across primary webcam, peripheral camera, audio lip-sync, browser guards, and OS attestation indicates substantive integrity risk` +
      (falsePositivesFiltered > 0
        ? ` after filtering ${falsePositivesFiltered} benign/false-positive signal(s).`
        : '.') +
      behavioralSentence;
  }

  const eventItemizedFindings = evaluated.map((c) => ({
    clusterId: c.clusterId,
    timestamp: c.startTime,
    endTime: c.endTime,
    title: c.title,
    severity: c.filteredAsFalsePositive ? 'info' : c.maxSeverity,
    modalities: c.modalities,
    confidence: c.avgConfidence,
    status: c.filteredAsFalsePositive ? 'filtered_false_positive' : 'corroborated_finding',
    assessment: c.assessment,
  }));

  const behavioralTimestamp =
    session?.submittedAt || session?.startedAt || new Date().toISOString();
  const behavioralItemizedFindings = behavioralFindings.map((f, idx) => ({
    clusterId: `BH-${idx + 1}`,
    timestamp: behavioralTimestamp,
    endTime: behavioralTimestamp,
    title: f.title,
    code: f.code,
    metric: f.metric,
    severity: f.severity || 'medium',
    modalities: mapBehavioralFindingModalities(f.code),
    confidence: f.severity === 'critical' ? 0.98 : 0.94,
    status: 'corroborated_finding',
    source: 'behavioral_analytics',
    assessment: f.detail,
    evidence: f.evidence || {},
  }));

  const itemizedFindings = [...eventItemizedFindings, ...behavioralItemizedFindings];

  return {
    mode: 'local_expert_engine',
    provider: 'local_expert_engine',
    model: 'local-multimodal-expert-v4',
    adjudicatedAt: new Date().toISOString(),
    ...(fallbackReason ? { fallbackReason } : {}),
    verdict,
    confidence,
    falsePositivesFiltered,
    corroboratedClusters,
    behavioralSummary,
    executiveSummary,
    facultyRecommendation,
    accommodationNotes,
    itemizedFindings,
  };
}

export const TIER3_SYSTEM_PROMPT = [
  'You are the Tier 3 Academic Integrity Adjudicator for VeritasProctor at Southern College School of Business (MBA Program).',
  'Analyze the chronological multimodal telemetry events (and attached camera keyframes when supplied) alongside the v4.0 Deterministic Behavioral Analytics report (window duty cycle, 24-cell eye focus, cursor edge exits, post-blur answer flips, impossible >850 WPM reading bursts, cohort Z-scores, and Extension/Desktop Sentinel OS process attestation) and the student accommodation profile.',
  'Filter out isolated false positives and accommodation-explained gaze/calculator/screen-reader behaviors.',
  'Highlight cross-modal corroborated clusters and deterministic behavioral / OS attestation violations.',
  'Respond ONLY with a valid JSON object matching this exact schema:',
  '{"verdict":"CLEAR|REVIEW_RECOMMENDED|INTERVENTION_REQUIRED|HIGH_PROBABILITY_VIOLATION","confidence":0.0,"falsePositivesFiltered":0,"executiveSummary":"","facultyRecommendation":"","accommodationNotes":"","itemizedFindings":[{"clusterId":"CL-1","timestamp":"","title":"","severity":"info|low|medium|high|critical","modalities":[],"confidence":0.0,"status":"filtered_false_positive|corroborated_finding","assessment":""}]}',
].join('\n');

const DATA_URL_RE = /^data:([^;]+);base64,(.+)$/s;

export function normalizeKeyframes(keyframes = [], maxCount = 4) {
  if (!Array.isArray(keyframes) || keyframes.length === 0) return [];
  const normalized = [];

  for (const item of keyframes) {
    if (normalized.length >= maxCount) break;
    if (!item) continue;

    let mimeType = 'image/jpeg';
    let base64 = '';
    let label = '';

    if (typeof item === 'string') {
      const trimmed = item.trim();
      if (!trimmed) continue;
      const match = trimmed.match(DATA_URL_RE);
      if (match) {
        mimeType = match[1].trim() || 'image/jpeg';
        base64 = match[2].trim();
      } else {
        base64 = trimmed;
      }
    } else if (typeof item === 'object') {
      label = String(
        item.label ||
          (item.eventType ? `${item.source || 'cam'}:${item.eventType}` : '')
      ).trim();
      const rawUrl = item.dataUrl || item.snapshotData || item.url || item.image;
      if (typeof rawUrl === 'string' && rawUrl.trim()) {
        const trimmed = rawUrl.trim();
        const match = trimmed.match(DATA_URL_RE);
        if (match) {
          mimeType = item.mimeType || match[1].trim() || 'image/jpeg';
          base64 = match[2].trim();
        } else {
          mimeType = item.mimeType || 'image/jpeg';
          base64 = trimmed;
        }
      } else if (typeof (item.base64 || item.data) === 'string') {
        mimeType = item.mimeType || 'image/jpeg';
        base64 = String(item.base64 || item.data).trim();
      }
    }

    if (!base64) continue;
    normalized.push({
      mimeType,
      base64,
      dataUrl: `data:${mimeType};base64,${base64}`,
      label,
    });
  }

  return normalized;
}

/**
 * Pure request builder for all 6 VeritasProctor VLM/LLM providers.
 * Exported directly so unit tests can assert exact wire formats for OpenAI,
 * Custom OpenAI-Compatible gateways (OpenRouter/Lunar.dev/LiteLLM), Anthropic,
 * Gemini (with optional inline audio), and Ollama without external network calls.
 */
export function buildProviderRequest({
  config = {},
  promptPayload = {},
  keyframes = [],
  inlineAudio = null,
  jsonMode = true,
  maxTokens = 1536,
  temperature = 0.15,
} = {}) {
  const providerRaw = String(config.provider || 'local_expert_engine').trim().toLowerCase();
  const spec = getProviderSpec(providerRaw);
  const provider = spec.id;

  if (provider === 'local_expert_engine') {
    return {
      provider,
      url: null,
      method: null,
      headers: {},
      body: null,
      keyframeCount: 0,
    };
  }

  let systemText = TIER3_SYSTEM_PROMPT;
  let userText = '';
  if (typeof promptPayload === 'string') {
    userText = promptPayload;
  } else if (promptPayload && typeof promptPayload === 'object') {
    if (promptPayload.systemPrompt || promptPayload.system) {
      systemText = String(promptPayload.systemPrompt || promptPayload.system);
    }
    if (promptPayload.userPrompt !== undefined || promptPayload.user !== undefined) {
      const rawUser = promptPayload.userPrompt ?? promptPayload.user;
      userText = typeof rawUser === 'string' ? rawUser : JSON.stringify(rawUser);
    } else {
      userText = JSON.stringify(promptPayload);
    }
  }

  const sendKeyframes = config.sendKeyframes !== false;
  const activeKeyframes = sendKeyframes ? normalizeKeyframes(keyframes, 4) : [];
  const apiUrl = String(config.apiUrl || spec.defaultApiUrl || '').trim().replace(/\/+$/, '');
  const apiKey = String(config.apiKey || '').trim();
  const model = String(config.model || spec.defaultModel).trim();

  if (provider === 'openai' || provider === 'custom_openai') {
    const url = apiUrl.endsWith('/chat/completions')
      ? apiUrl
      : `${apiUrl}/chat/completions`;
    const headers = {
      'Content-Type': 'application/json',
      ...(apiKey ? { Authorization: `Bearer ${apiKey}` } : {}),
    };
    const userContent =
      activeKeyframes.length > 0
        ? [
            { type: 'text', text: userText },
            ...activeKeyframes.map((kf) => ({
              type: 'image_url',
              image_url: { url: kf.dataUrl, detail: 'low' },
            })),
          ]
        : userText;

    return {
      provider,
      url,
      method: 'POST',
      headers,
      body: {
        model,
        temperature,
        ...(jsonMode !== false ? { response_format: { type: 'json_object' } } : {}),
        messages: [
          { role: 'system', content: systemText },
          { role: 'user', content: userContent },
        ],
      },
      keyframeCount: activeKeyframes.length,
    };
  }

  if (provider === 'anthropic') {
    const url = apiUrl.endsWith('/messages') ? apiUrl : `${apiUrl}/messages`;
    const headers = {
      'Content-Type': 'application/json',
      'anthropic-version': '2023-06-01',
      ...(apiKey ? { 'x-api-key': apiKey } : {}),
    };
    const contentBlocks = [
      ...activeKeyframes.map((kf) => ({
        type: 'image',
        source: {
          type: 'base64',
          media_type: kf.mimeType,
          data: kf.base64,
        },
      })),
      { type: 'text', text: userText },
    ];

    return {
      provider,
      url,
      method: 'POST',
      headers,
      body: {
        model,
        max_tokens: maxTokens,
        temperature,
        system: systemText,
        messages: [{ role: 'user', content: contentBlocks }],
      },
      keyframeCount: activeKeyframes.length,
    };
  }

  if (provider === 'gemini') {
    const modelPath = model.startsWith('models/') ? model : `models/${model}`;
    const url = apiUrl.includes(':generateContent')
      ? apiUrl
      : `${apiUrl}/${modelPath}:generateContent`;
    const headers = {
      'Content-Type': 'application/json',
      ...(apiKey ? { 'x-goog-api-key': apiKey } : {}),
    };
    const parts = [
      { text: userText },
      ...activeKeyframes.map((kf) => ({
        inlineData: {
          mimeType: kf.mimeType,
          data: kf.base64,
        },
      })),
    ];

    if (inlineAudio && typeof inlineAudio.base64 === 'string' && inlineAudio.base64.trim()) {
      parts.push({
        inlineData: {
          mimeType: String(inlineAudio.mimeType || 'audio/webm').trim(),
          data: inlineAudio.base64.trim(),
        },
      });
    }

    return {
      provider,
      url,
      method: 'POST',
      headers,
      body: {
        systemInstruction: {
          parts: [{ text: systemText }],
        },
        contents: [
          {
            role: 'user',
            parts,
          },
        ],
        generationConfig: {
          temperature,
          ...(jsonMode !== false ? { responseMimeType: 'application/json' } : {}),
        },
      },
      keyframeCount: activeKeyframes.length,
    };
  }

  // provider === 'ollama' (Local Ollama / vLLM OpenAI-compatible VLM server)
  const url = apiUrl.endsWith('/chat/completions')
    ? apiUrl
    : `${apiUrl}/chat/completions`;
  const headers = {
    'Content-Type': 'application/json',
    ...(apiKey ? { Authorization: `Bearer ${apiKey}` } : {}),
  };
  const userContent =
    activeKeyframes.length > 0
      ? [
          { type: 'text', text: userText },
          ...activeKeyframes.map((kf) => ({
            type: 'image_url',
            image_url: { url: kf.dataUrl },
          })),
        ]
      : userText;

  return {
    provider,
    url,
    method: 'POST',
    headers,
    body: {
      model,
      temperature,
      ...(jsonMode !== false ? { response_format: { type: 'json_object' } } : {}),
      messages: [
        { role: 'system', content: systemText },
        { role: 'user', content: userContent },
      ],
    },
    keyframeCount: activeKeyframes.length,
  };
}

export function extractProviderText(provider, data) {
  if (!data || typeof data !== 'object') return '';
  if (provider === 'anthropic') {
    const blocks = Array.isArray(data.content) ? data.content : [];
    return blocks
      .filter((b) => b && b.type === 'text' && typeof b.text === 'string')
      .map((b) => b.text)
      .join('\n')
      .trim();
  }
  if (provider === 'gemini') {
    const parts = data?.candidates?.[0]?.content?.parts;
    if (!Array.isArray(parts)) return '';
    return parts
      .map((p) => (typeof p?.text === 'string' ? p.text : ''))
      .join('\n')
      .trim();
  }
  // OpenAI & Ollama
  const content = data?.choices?.[0]?.message?.content;
  if (typeof content === 'string') return content.trim();
  if (Array.isArray(content)) {
    return content
      .map((c) => (typeof c === 'string' ? c : typeof c?.text === 'string' ? c.text : ''))
      .join('\n')
      .trim();
  }
  return '';
}

export function parseAdjudicatorJson(rawText) {
  if (typeof rawText !== 'string' || !rawText.trim()) return null;
  const trimmed = rawText.trim();
  try {
    return JSON.parse(trimmed);
  } catch {
    // Strip markdown ```json ... ``` fences or locate JSON object bounds
    const fenced = trimmed.match(/```(?:json)?\s*([\s\S]*?)```/i);
    if (fenced && fenced[1]) {
      try {
        return JSON.parse(fenced[1].trim());
      } catch {
        // fall through
      }
    }
    const startIdx = trimmed.indexOf('{');
    const endIdx = trimmed.lastIndexOf('}');
    if (startIdx >= 0 && endIdx > startIdx) {
      try {
        return JSON.parse(trimmed.slice(startIdx, endIdx + 1));
      } catch {
        return null;
      }
    }
    return null;
  }
}

function selectEventKeyframes(events = [], maxCount = 4) {
  const candidates = (Array.isArray(events) ? events : [])
    .filter((ev) => typeof ev?.snapshotData === 'string' && ev.snapshotData.trim().length > 0)
    .sort((a, b) => {
      const aDismissed = a.disposition === 'dismissed_fp' ? 1 : 0;
      const bDismissed = b.disposition === 'dismissed_fp' ? 1 : 0;
      if (aDismissed !== bDismissed) return aDismissed - bDismissed;
      const sevDiff =
        (SEVERITY_RANK[String(b.severity || 'low').toLowerCase()] ?? 1) -
        (SEVERITY_RANK[String(a.severity || 'low').toLowerCase()] ?? 1);
      if (sevDiff !== 0) return sevDiff;
      return new Date(b.timestamp || 0).getTime() - new Date(a.timestamp || 0).getTime();
    });

  return normalizeKeyframes(
    candidates.slice(0, maxCount).map((ev) => ({
      dataUrl: ev.snapshotData,
      source: ev.source,
      eventType: ev.eventType || ev.event_type,
      timestamp: ev.timestamp,
    })),
    maxCount
  );
}

/**
 * Dry-run & connectivity tester for Admin VLM/LLM Settings panel.
 * Always resolves cleanly without crashing if offline or unconfigured.
 */
export async function testLlmConfig(overrideConfig = null) {
  const startMs = Date.now();
  const cfg = getEffectiveLlmConfig(overrideConfig);
  const spec = getProviderSpec(cfg.provider);

  if (cfg.provider === 'local_expert_engine') {
    const nowIso = new Date().toISOString();
    const sampleResult = runLocalExpertAdjudicator({
      session: {
        id: 'dry-run-sample',
        status: 'submitted',
        trustScore: 92,
        riskLevel: 'LOW',
        onboarding: { accommodations: { preset: 'quantitative_financial_calc' } },
      },
      exam: {
        id: 'mba-640-midterm',
        code: 'MBA-640',
        title: 'MBA 640 — Corporate Finance & Valuation',
        course: 'MBA 640: Corporate Finance & Valuation',
        allowCalculator: true,
      },
      user: {
        id: 'usr-sample',
        name: 'Sample MBA Candidate',
        accommodations: { preset: 'quantitative_financial_calc' },
      },
      events: [
        {
          id: 'evt-dry-1',
          timestamp: nowIso,
          source: 'primary_cam',
          eventType: 'gaze_away',
          severity: 'low',
          confidence: 0.61,
          description: 'Brief downward gaze toward approved financial calculator.',
          disposition: 'unreviewed',
        },
      ],
    });

    return {
      ok: true,
      provider: 'local_expert_engine',
      model: cfg.model || spec.defaultModel,
      latencyMs: Date.now() - startMs,
      message:
        'Local Multimodal Expert Engine dry-run succeeded offline with accommodation-aware false-positive filtering.',
      sampleVerdict: sampleResult.verdict,
      sampleConfidence: sampleResult.confidence,
      falsePositivesFiltered: sampleResult.falsePositivesFiltered,
    };
  }

  const effectiveUrl = String(cfg.apiUrl || spec.defaultApiUrl || '').trim();
  if (!/^https?:\/\//i.test(effectiveUrl)) {
    return {
      ok: false,
      provider: cfg.provider,
      model: cfg.model || spec.defaultModel,
      latencyMs: Date.now() - startMs,
      message: `Valid HTTP(S) API URL is required for provider "${cfg.provider}".`,
      error: 'INVALID_API_URL',
    };
  }

  if (spec.requiresApiKey && !String(cfg.apiKey || '').trim()) {
    return {
      ok: false,
      provider: cfg.provider,
      model: cfg.model || spec.defaultModel,
      latencyMs: Date.now() - startMs,
      message: `An API key is required to connect to ${spec.label}. Local Expert Engine fallback remains active.`,
      error: 'MISSING_API_KEY',
    };
  }

  const reqSpec = buildProviderRequest({
    config: { ...cfg, apiUrl: effectiveUrl, sendKeyframes: false },
    promptPayload: {
      systemPrompt:
        'You are VeritasProctor connectivity verifier. Reply strictly with JSON: {"ok":true,"verdict":"CLEAR"}.',
      userPrompt: 'Perform a minimal health check and reply with {"ok":true,"verdict":"CLEAR"}.',
    },
    keyframes: [],
  });

  try {
    const response = await fetch(reqSpec.url, {
      method: reqSpec.method,
      headers: reqSpec.headers,
      body: JSON.stringify(reqSpec.body),
      signal: AbortSignal.timeout(8000),
    });

    const redactSecret = (raw) => {
      let s = String(raw || '').trim();
      const key = String(cfg.apiKey || '').trim();
      if (key && key.length >= 4) {
        s = s.split(key).join('[REDACTED]');
      }
      return s.slice(0, 180);
    };

    const latencyMs = Date.now() - startMs;
    if (!response.ok) {
      let detail = '';
      try {
        const errText = await response.text();
        detail = redactSecret(errText);
      } catch {
        detail = '';
      }
      return {
        ok: false,
        provider: cfg.provider,
        model: cfg.model || spec.defaultModel,
        latencyMs,
        message: `${spec.label} returned HTTP ${response.status}. Local Expert Engine fallback remains active.`,
        error: detail || `HTTP_${response.status}`,
      };
    }

    const data = await response.json();
    const rawText = extractProviderText(cfg.provider, data);
    const parsed = parseAdjudicatorJson(rawText);

    return {
      ok: true,
      provider: cfg.provider,
      model: cfg.model || spec.defaultModel,
      latencyMs,
      message: `Connected to ${spec.label} (${cfg.model || spec.defaultModel}) successfully.`,
      sampleVerdict: parsed?.verdict || 'CLEAR',
    };
  } catch (err) {
    let safeErr = String(err?.message || 'NETWORK_ERROR');
    const key = String(cfg.apiKey || '').trim();
    if (key && key.length >= 4) {
      safeErr = safeErr.split(key).join('[REDACTED]');
    }
    return {
      ok: false,
      provider: cfg.provider,
      model: cfg.model || spec.defaultModel,
      latencyMs: Date.now() - startMs,
      message: `Unable to reach ${spec.label} (${safeErr}). Local Expert Engine fallback remains active.`,
      error: safeErr,
    };
  }
}

/**
 * Tier 3 Contextual VLM / LLM Adjudicator:
 * Reads live DB settings['llm_config'] merged with env vars and supports all 5 providers:
 *   - local_expert_engine (deterministic built-in fallback)
 *   - openai (OpenAI / OpenRouter /v1/chat/completions + vision keyframes)
 *   - anthropic (Anthropic /v1/messages + base64 vision blocks)
 *   - gemini (Google Gemini generateContent + inlineData keyframes + JSON mode)
 *   - ollama (Local Ollama / vLLM /v1/chat/completions + vision keyframes)
 * Always falls back gracefully to local_expert_engine if external call fails or is unconfigured.
 */
export async function adjudicateSession({
  session,
  exam,
  user,
  events = [],
  behavioralAnalysis = null,
  cohortSessions = [],
  llmConfigOverride = null,
}) {
  const resolvedBehavioral =
    behavioralAnalysis ||
    analyzeBehavioralTelemetry({
      session,
      exam,
      user,
      cohortSessions,
    });

  const localBaseline = runLocalExpertAdjudicator({
    session,
    exam,
    user,
    events,
    behavioralAnalysis: resolvedBehavioral,
    cohortSessions,
  });

  const cfg = getEffectiveLlmConfig(llmConfigOverride);
  const spec = getProviderSpec(cfg.provider);

  if (
    !cfg.enabled ||
    cfg.provider === 'local_expert_engine' ||
    (spec.requiresApiKey && !cfg.apiKey)
  ) {
    return localBaseline;
  }

  const effectiveUrl = String(cfg.apiUrl || spec.defaultApiUrl || '').trim();
  if (!/^https?:\/\//i.test(effectiveUrl)) {
    return runLocalExpertAdjudicator(
      { session, exam, user, events, behavioralAnalysis: resolvedBehavioral, cohortSessions },
      `Invalid API URL for provider ${cfg.provider}`
    );
  }

  const compactEvents = events.slice(-60).map((e) => ({
    timestamp: e.timestamp,
    source: e.source,
    eventType: e.eventType || e.event_type,
    severity: e.severity,
    confidence: e.confidence,
    description: e.description,
    disposition: e.disposition,
  }));

  const userPayload = {
    exam: exam
      ? {
          code: exam.code,
          title: exam.title,
          course: exam.course,
          strictnessProfile: exam.strictnessProfile,
          allowCalculator: exam.allowCalculator,
        }
      : null,
    student: user
      ? {
          name: user.name,
          studentIdCode: user.studentIdCode,
          accommodations: user.accommodations,
        }
      : null,
    sessionSummary: {
      status: session?.status,
      trustScore: session?.trustScore ?? session?.trust_score,
      riskLevel: session?.riskLevel ?? session?.risk_level,
      companionConnected: session?.companionConnected ?? session?.companion_connected,
      scorePercent: session?.scorePercent ?? session?.score_percent,
    },
    behavioralAnalytics: {
      summary: localBaseline.behavioralSummary,
      cohortComparison: resolvedBehavioral.cohortComparison,
      environmentAttestation: resolvedBehavioral.environmentAttestation,
      deterministicFindings: resolvedBehavioral.deterministicFindings,
    },
    precomputedClusters: localBaseline.corroboratedClusters,
    events: compactEvents,
  };

  const keyframes = cfg.sendKeyframes ? selectEventKeyframes(events, 4) : [];
  const reqSpec = buildProviderRequest({
    config: { ...cfg, apiUrl: effectiveUrl },
    promptPayload: {
      systemPrompt: TIER3_SYSTEM_PROMPT,
      userPrompt: JSON.stringify(userPayload),
    },
    keyframes,
  });

  try {
    const response = await fetch(reqSpec.url, {
      method: reqSpec.method,
      headers: reqSpec.headers,
      body: JSON.stringify(reqSpec.body),
      signal: AbortSignal.timeout(15000),
    });

    if (!response.ok) {
      return runLocalExpertAdjudicator(
        { session, exam, user, events, behavioralAnalysis: resolvedBehavioral, cohortSessions },
        `${cfg.provider} endpoint returned HTTP ${response.status}`
      );
    }

    const data = await response.json();
    const rawContent = extractProviderText(cfg.provider, data);
    if (!rawContent) {
      return runLocalExpertAdjudicator(
        { session, exam, user, events, behavioralAnalysis: resolvedBehavioral, cohortSessions },
        `Empty ${cfg.provider} response payload`
      );
    }

    const parsed = parseAdjudicatorJson(rawContent);
    if (!parsed || typeof parsed !== 'object') {
      return runLocalExpertAdjudicator(
        { session, exam, user, events, behavioralAnalysis: resolvedBehavioral, cohortSessions },
        `Non-JSON ${cfg.provider} response payload`
      );
    }

    const validVerdicts = new Set([
      'CLEAR',
      'REVIEW_RECOMMENDED',
      'INTERVENTION_REQUIRED',
      'HIGH_PROBABILITY_VIOLATION',
    ]);

    return {
      mode: 'llm',
      provider: cfg.provider,
      model: cfg.model || spec.defaultModel,
      keyframesAnalyzed: reqSpec.keyframeCount,
      adjudicatedAt: new Date().toISOString(),
      verdict: validVerdicts.has(parsed.verdict) ? parsed.verdict : localBaseline.verdict,
      confidence:
        typeof parsed.confidence === 'number'
          ? Math.max(0, Math.min(1, parsed.confidence))
          : localBaseline.confidence,
      falsePositivesFiltered:
        typeof parsed.falsePositivesFiltered === 'number'
          ? parsed.falsePositivesFiltered
          : localBaseline.falsePositivesFiltered,
      corroboratedClusters: Array.isArray(parsed.corroboratedClusters)
        ? parsed.corroboratedClusters
        : localBaseline.corroboratedClusters,
      behavioralSummary: localBaseline.behavioralSummary,
      executiveSummary: parsed.executiveSummary || localBaseline.executiveSummary,
      facultyRecommendation: parsed.facultyRecommendation || localBaseline.facultyRecommendation,
      accommodationNotes: parsed.accommodationNotes || localBaseline.accommodationNotes,
      itemizedFindings: Array.isArray(parsed.itemizedFindings)
        ? parsed.itemizedFindings
        : localBaseline.itemizedFindings,
    };
  } catch (err) {
    return runLocalExpertAdjudicator(
      { session, exam, user, events, behavioralAnalysis: resolvedBehavioral, cohortSessions },
      `${cfg.provider} call fallback: ${err.message}`
    );
  }
}
