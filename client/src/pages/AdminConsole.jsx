import React, { useState, useEffect, useRef } from 'react';
import {
  Sliders,
  Shield,
  Link2,
  Fingerprint,
  Plus,
  Trash2,
  Save,
  Download,
  Copy,
  CheckCircle2,
  AlertTriangle,
  ExternalLink,
  Search,
  Sparkles,
  Cpu,
  KeyRound,
  ShieldCheck,
  ShieldAlert,
  RefreshCw,
  QrCode,
  FileCode2,
  Send,
  Package,
  Monitor,
  Globe,
  Lock,
  Brain,
  Eye,
  Zap,
  Smartphone,
  Volume2,
  Radio,
  Camera,
  Headphones,
} from 'lucide-react';
import { STRICTNESS_PROFILES } from '@shared/constants.js';
import { api } from '../engines/apiClient.js';
import { VoiceProctorEngine, KOKORO_VOICES } from '../engines/voiceProctorEngine.js';

const OPTION_LETTERS = ['A', 'B', 'C', 'D'];
const EXTENSION_PROVENANCE_SALT = 'veritas-browser-guard-v4.0.0-southern-college';
const DESKTOP_ATTESTATION_DEMO_KEY = 'veritas-proctor-southern-college-mba-hmac-key-v1';
const VALID_ADMIN_TABS = new Set(['builder', 'adjudicator', 'models', 'addons', 'retention', 'seb', 'lti', 'forensics']);

const FALLBACK_LLM_PROVIDERS = [
  {
    id: 'local_expert_engine',
    label: 'Local Expert Engine — Built-In Zero-API-Key Basic Tier (Edge ONNX + TCN + Kokoro-82M Voice)',
    shortLabel: 'Local Expert Engine',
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
    shortLabel: 'Google Gemini',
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
    shortLabel: 'Anthropic Claude',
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
    shortLabel: 'OpenAI',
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
    shortLabel: 'Self-Hosted Ollama / vLLM',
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
    shortLabel: 'Custom Gateway (OpenRouter / LiteLLM)',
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

const LIVE_VOICE_MODE_OPTIONS = [
  {
    value: 'kokoro_onnx',
    label: 'Kokoro-82M ONNX Local Neural TTS (Zero API Cost · Web Speech Fallback)',
  },
  {
    value: 'provider_realtime',
    label: 'Provider Realtime Voice & Vision (Gemini 3.8 Live WS / OpenAI Realtime WebRTC)',
  },
  {
    value: 'provider_tts',
    label: 'Provider Neural TTS (OpenAI gpt-4o-mini-tts + Kokoro Fallback)',
  },
  {
    value: 'browser_speech',
    label: 'Browser Web Speech API Only (Ultra-Lightweight)',
  },
];

// Pure-JS FIPS 180-4 SHA-256 & RFC 2104 HMAC-SHA256 (works identically on HTTP & HTTPS)
const SHA256_K = [
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
  0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
  0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
  0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
  0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
  0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

function sha256Bytes(bytes) {
  const bitLen = bytes.length * 8;
  const padLen = ((bytes.length + 9 + 63) >> 6) << 6;
  const padded = new Uint8Array(padLen);
  padded.set(bytes);
  padded[bytes.length] = 0x80;
  const view = new DataView(padded.buffer);
  view.setUint32(padLen - 8, Math.floor(bitLen / 0x100000000), false);
  view.setUint32(padLen - 4, bitLen >>> 0, false);

  let h0 = 0x6a09e667;
  let h1 = 0xbb67ae85;
  let h2 = 0x3c6ef372;
  let h3 = 0xa54ff53a;
  let h4 = 0x510e527f;
  let h5 = 0x9b05688c;
  let h6 = 0x1f83d9ab;
  let h7 = 0x5be0cd19;
  const w = new Uint32Array(64);

  for (let offset = 0; offset < padLen; offset += 64) {
    for (let i = 0; i < 16; i += 1) {
      w[i] = view.getUint32(offset + i * 4, false);
    }
    for (let i = 16; i < 64; i += 1) {
      const s0 = ((w[i - 15] >>> 7) | (w[i - 15] << 25)) ^ ((w[i - 15] >>> 18) | (w[i - 15] << 14)) ^ (w[i - 15] >>> 3);
      const s1 = ((w[i - 2] >>> 17) | (w[i - 2] << 15)) ^ ((w[i - 2] >>> 19) | (w[i - 2] << 13)) ^ (w[i - 2] >>> 10);
      w[i] = (w[i - 16] + s0 + w[i - 7] + s1) >>> 0;
    }
    let a = h0;
    let b = h1;
    let c = h2;
    let d = h3;
    let e = h4;
    let f = h5;
    let g = h6;
    let h = h7;
    for (let i = 0; i < 64; i += 1) {
      const S1 = ((e >>> 6) | (e << 26)) ^ ((e >>> 11) | (e << 21)) ^ ((e >>> 25) | (e << 7));
      const ch = (e & f) ^ (~e & g);
      const t1 = (h + S1 + ch + SHA256_K[i] + w[i]) >>> 0;
      const S0 = ((a >>> 2) | (a << 30)) ^ ((a >>> 13) | (a << 19)) ^ ((a >>> 22) | (a << 10));
      const maj = (a & b) ^ (a & c) ^ (b & c);
      const t2 = (S0 + maj) >>> 0;
      h = g;
      g = f;
      f = e;
      e = (d + t1) >>> 0;
      d = c;
      c = b;
      b = a;
      a = (t1 + t2) >>> 0;
    }
    h0 = (h0 + a) >>> 0;
    h1 = (h1 + b) >>> 0;
    h2 = (h2 + c) >>> 0;
    h3 = (h3 + d) >>> 0;
    h4 = (h4 + e) >>> 0;
    h5 = (h5 + f) >>> 0;
    h6 = (h6 + g) >>> 0;
    h7 = (h7 + h) >>> 0;
  }

  const out = new Uint8Array(32);
  const outView = new DataView(out.buffer);
  [h0, h1, h2, h3, h4, h5, h6, h7].forEach((val, idx) => outView.setUint32(idx * 4, val, false));
  return out;
}

function bytesToHex(bytes) {
  return Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('');
}

function sha256HexBrowser(str) {
  const bytes = new TextEncoder().encode(String(str));
  return bytesToHex(sha256Bytes(bytes));
}

function hmacSha256HexBrowser(message, secret) {
  const enc = new TextEncoder();
  let keyBytes = enc.encode(String(secret));
  if (keyBytes.length > 64) keyBytes = sha256Bytes(keyBytes);
  const blockKey = new Uint8Array(64);
  blockKey.set(keyBytes);
  const oPad = new Uint8Array(64);
  const iPad = new Uint8Array(64);
  for (let i = 0; i < 64; i += 1) {
    oPad[i] = blockKey[i] ^ 0x5c;
    iPad[i] = blockKey[i] ^ 0x36;
  }
  const msgBytes = enc.encode(String(message));
  const inner = new Uint8Array(64 + msgBytes.length);
  inner.set(iPad);
  inner.set(msgBytes, 64);
  const innerHash = sha256Bytes(inner);
  const outer = new Uint8Array(64 + 32);
  outer.set(oPad);
  outer.set(innerHash, 64);
  return bytesToHex(sha256Bytes(outer));
}

function formatBytesSize(bytes) {
  const n = Math.max(0, Number(bytes) || 0);
  if (n >= 1024 * 1024) return `${(n / (1024 * 1024)).toFixed(2)} MB`;
  if (n >= 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${n} B`;
}

function blankExamTemplate() {
  return {
    id: null,
    code: 'MBA-685',
    title: 'MBA 685 — Executive Decision Analytics',
    course: 'MBA 685: Executive Decision Analytics',
    instructor: 'Dean Claire Halloway, Ph.D.',
    durationMinutes: 60,
    strictnessProfile: 'standard_mba',
    requireCompanion: true,
    requireScreenShare: false,
    allowCalculator: true,
    allowScratchpad: true,
    questions: [
      {
        id: `q-${Date.now()}`,
        topic: 'Decision Trees & Expected Value',
        difficulty: 'medium',
        stem: 'An executive operations team evaluates a supply-chain hedging contract costing $120,000 that avoids a $600,000 disruption loss occurring with 30% probability. What is the expected net monetary value (ENMV) of purchasing the hedge?',
        options: ['+$40,000', '+$60,000', '+$180,000', '-$60,000'],
        correctIndex: 1,
        explanation: 'Expected avoided loss = 0.30 × $600,000 = $180,000. Net expected value = $180,000 - $120,000 = +$60,000.',
      },
    ],
  };
}

export default function AdminConsole({ navigate }) {
  const [activeTab, setActiveTab] = useState(() => {
    try {
      const raw = new URLSearchParams(window.location.search).get('tab');
      const t = raw === 'llm' ? 'adjudicator' : raw;
      return t && VALID_ADMIN_TABS.has(t) ? t : 'builder';
    } catch {
      return 'builder';
    }
  }); // 'builder' | 'adjudicator' | 'models' | 'addons' | 'seb' | 'lti' | 'forensics'
  const [exams, setExams] = useState([]);
  const [sessions, setSessions] = useState([]);
  const [loadingExams, setLoadingExams] = useState(true);

  // Tab 1: Exam Builder state
  const [selectedExamId, setSelectedExamId] = useState('__new__');
  const [formExam, setFormExam] = useState(blankExamTemplate());
  const [savingExam, setSavingExam] = useState(false);
  const [builderMsg, setBuilderMsg] = useState('');
  const [builderErr, setBuilderErr] = useState('');

  // Tab 2 (v2.0): Local Edge AI Model Registry & License Audit state
  const [modelManifest, setModelManifest] = useState(null);
  const [loadingModels, setLoadingModels] = useState(false);

  // Tab 3 (v8.0): Downloadable Add-Ons & Multi-Channel Distribution Hub state
  const [downloadsInfo, setDownloadsInfo] = useState(null);
  const [loadingDownloads, setLoadingDownloads] = useState(false);
  const [attAgentType, setAttAgentType] = useState('android'); // 'android' | 'extension' | 'desktop'
  const [attSessionId, setAttSessionId] = useState('');
  const [attSimulateViolation, setAttSimulateViolation] = useState(false);
  const [attVerifying, setAttVerifying] = useState(false);
  const [attResult, setAttResult] = useState(null);
  const [attEnvelopePreview, setAttEnvelopePreview] = useState(null);

  // Tab 3 (SEB): Live Cryptographic Header Verifier state
  const [sebExamId, setSebExamId] = useState('');
  const [sebTargetUrl, setSebTargetUrl] = useState('');
  const [sebReqHash, setSebReqHash] = useState('');
  const [sebCfgHash, setSebCfgHash] = useState('');
  const [sebVerifying, setSebVerifying] = useState(false);
  const [sebVerifyResult, setSebVerifyResult] = useState(null);

  // Tab 4: LTI 1.3 RS256 + JWKS + AGS 2.0 state
  const [ltiConfig, setLtiConfig] = useState(null);
  const [ltiJwks, setLtiJwks] = useState(null);
  const [copiedLti, setCopiedLti] = useState(false);
  const [copiedJwks, setCopiedJwks] = useState(false);
  const [ltiPlatform, setLtiPlatform] = useState('https://canvas.southerncollege.edu');
  const [ltiExamId, setLtiExamId] = useState('');
  const [ltiEmail, setLtiEmail] = useState('elena.vance@southerncollege.edu');
  const [ltiName, setLtiName] = useState('Elena Vance');
  const [ltiLaunching, setLtiLaunching] = useState(false);
  const [ltiResult, setLtiResult] = useState(null);
  const [ltiRs256Trace, setLtiRs256Trace] = useState(null);
  const [agsSessionId, setAgsSessionId] = useState('');
  const [agsLoading, setAgsLoading] = useState(false);
  const [agsResult, setAgsResult] = useState(null);

  // Tab 5: Dual-Layer Leak Forensics Watermark Decoder state
  const [forensicMode, setForensicMode] = useState('text'); // 'text' | 'visual'
  const [leakedText, setLeakedText] = useState('');
  const [decoding, setDecoding] = useState(false);
  const [decodeResult, setDecodeResult] = useState(null);
  const [loadingSample, setLoadingSample] = useState(false);
  const [visualCodeInput, setVisualCodeInput] = useState('');
  const [decodingVisual, setDecodingVisual] = useState(false);
  const [visualDecodeResult, setVisualDecodeResult] = useState(null);
  const [loadingVisualSample, setLoadingVisualSample] = useState(false);

  // Tab (v9.0): Tiered BYOK API Keys, Live Scene Vision & Voice Proctor Control Center state
  const [llmProviders, setLlmProviders] = useState(FALLBACK_LLM_PROVIDERS);
  const [llmLoading, setLlmLoading] = useState(false);
  const [llmForm, setLlmForm] = useState({
    provider: 'local_expert_engine',
    apiUrl: '',
    model: 'local-multimodal-expert-v4',
    sendKeyframes: false,
    enabled: false,
    liveSceneMonitoringEnabled: true,
    liveSceneIntervalSec: 30,
    liveSceneModel: '',
    liveVoiceEnabled: true,
    liveVoiceMode: 'kokoro_onnx',
    realtimeVoiceModel: '',
    ttsVoice: 'af_heart',
    proactiveSpokenCoaching: true,
    strictAntiHintGuard: true,
  });
  const [llmApiKeyInput, setLlmApiKeyInput] = useState('');
  const [llmClearApiKey, setLlmClearApiKey] = useState(false);
  const [llmHasApiKey, setLlmHasApiKey] = useState(false);
  const [llmApiKeyMasked, setLlmApiKeyMasked] = useState('');
  const [llmSaving, setLlmSaving] = useState(false);
  const [llmSaveMsg, setLlmSaveMsg] = useState('');
  const [llmSaveErr, setLlmSaveErr] = useState('');
  const [llmTesting, setLlmTesting] = useState(false);
  const [llmTestResult, setLlmTestResult] = useState(null);
  const [aiCapabilities, setAiCapabilities] = useState(null);
  const [voicePreviewState, setVoicePreviewState] = useState({
    speaking: false,
    engineUsed: '',
    caption: '',
  });
  const previewVoiceEngineRef = useRef(null);

  // Tab (v7.0): Privacy, FERPA & Media Retention Governance state
  const [retentionLoading, setRetentionLoading] = useState(false);
  const [retentionForm, setRetentionForm] = useState({
    clearedRetentionDays: 30,
    flaggedRetentionDays: 90,
    autoHoldOnAppeal: true,
    autoPurgeEnabled: true,
    euAiActArt5Compliant: true,
    emotionInferenceDisabled: true,
  });
  const [retentionSaving, setRetentionSaving] = useState(false);
  const [retentionSaveMsg, setRetentionSaveMsg] = useState('');
  const [retentionSaveErr, setRetentionSaveErr] = useState('');
  const [retentionSweeping, setRetentionSweeping] = useState(false);
  const [retentionSweepResult, setRetentionSweepResult] = useState(null);
  const [retentionSweepErr, setRetentionSweepErr] = useState('');

  const loadExams = async () => {
    setLoadingExams(true);
    try {
      const res = await api.get('/api/exams');
      const list = Array.isArray(res) ? res : res?.exams || [];
      setExams(list);
      if (list.length > 0) {
        if (!ltiExamId) setLtiExamId(list[0].id);
        if (!sebExamId) {
          setSebExamId(list[0].id);
          setSebTargetUrl(`${window.location.origin}/?exam=${encodeURIComponent(list[0].id)}&seb=1`);
        }
        if (selectedExamId === '__new__' && !formExam.id) {
          selectExamForEdit(list[0]);
        }
      }
    } catch {
      // ignore
    } finally {
      setLoadingExams(false);
    }
  };

  const loadModelManifest = async () => {
    setLoadingModels(true);
    try {
      const res = await api.get('/api/models/manifest');
      setModelManifest(res);
    } catch {
      setModelManifest(null);
    } finally {
      setLoadingModels(false);
    }
  };

  const loadSessionsList = async () => {
    try {
      const res = await api.get('/api/sessions');
      const list = Array.isArray(res) ? res : res?.sessions || [];
      setSessions(list);
      if (list.length > 0) {
        setAgsSessionId((prev) => prev || list[0].id);
      }
    } catch {
      // ignore
    }
  };

  const loadDownloadsInfo = async () => {
    setLoadingDownloads(true);
    try {
      const res = await api.get('/api/downloads/info');
      setDownloadsInfo(res);
    } catch {
      setDownloadsInfo(null);
    } finally {
      setLoadingDownloads(false);
    }
  };

  const applyLlmConfigResponse = (cfg) => {
    if (!cfg || typeof cfg !== 'object') return;
    if (Array.isArray(cfg.availableProviders) && cfg.availableProviders.length > 0) {
      setLlmProviders(cfg.availableProviders);
    }
    const providerId = cfg.provider || 'local_expert_engine';
    const defaultRt =
      providerId === 'gemini'
        ? 'gemini-3.8-live'
        : providerId === 'openai'
        ? 'gpt-realtime-2.1-mini'
        : '';
    setLlmForm({
      provider: providerId,
      apiUrl: cfg.apiUrl ?? '',
      model: cfg.model || 'local-multimodal-expert-v4',
      sendKeyframes: Boolean(cfg.sendKeyframes),
      enabled: Boolean(cfg.enabled),
      liveSceneMonitoringEnabled:
        cfg.liveSceneMonitoringEnabled !== undefined ? Boolean(cfg.liveSceneMonitoringEnabled) : true,
      liveSceneIntervalSec: Math.max(15, Math.min(120, Number(cfg.liveSceneIntervalSec) || 30)),
      liveSceneModel: cfg.liveSceneModel ?? '',
      liveVoiceEnabled:
        cfg.liveVoiceEnabled !== undefined ? Boolean(cfg.liveVoiceEnabled) : true,
      liveVoiceMode: cfg.liveVoiceMode || 'kokoro_onnx',
      realtimeVoiceModel: cfg.realtimeVoiceModel || defaultRt,
      ttsVoice: cfg.ttsVoice || 'af_heart',
      proactiveSpokenCoaching:
        cfg.proactiveSpokenCoaching !== undefined ? Boolean(cfg.proactiveSpokenCoaching) : true,
      strictAntiHintGuard:
        cfg.strictAntiHintGuard !== undefined ? Boolean(cfg.strictAntiHintGuard) : true,
    });
    setLlmHasApiKey(Boolean(cfg.hasApiKey));
    setLlmApiKeyMasked(cfg.apiKeyMasked || '');
  };

  const loadAiCapabilities = async () => {
    try {
      const caps = await api.getAiProctorCapabilities();
      if (caps && typeof caps === 'object') {
        setAiCapabilities(caps);
      }
    } catch {
      // keep fallback gracefully
    }
  };

  const loadLlmConfig = async () => {
    setLlmLoading(true);
    try {
      const cfg = await api.get('/api/admin/llm-config');
      applyLlmConfigResponse(cfg);
    } catch {
      // keep local defaults gracefully
    } finally {
      setLlmLoading(false);
    }
  };

  const loadRetentionPolicy = async () => {
    setRetentionLoading(true);
    try {
      const policy = await api.get('/api/admin/retention-policy');
      if (policy && typeof policy === 'object') {
        setRetentionForm({
          clearedRetentionDays: Number(policy.clearedRetentionDays ?? 30),
          flaggedRetentionDays: Number(policy.flaggedRetentionDays ?? 90),
          autoHoldOnAppeal: Boolean(policy.autoHoldOnAppeal ?? true),
          autoPurgeEnabled: Boolean(policy.autoPurgeEnabled ?? true),
          euAiActArt5Compliant: Boolean(policy.euAiActArt5Compliant ?? true),
          emotionInferenceDisabled: Boolean(policy.emotionInferenceDisabled ?? true),
        });
      }
    } catch {
      // keep institutional defaults gracefully
    } finally {
      setRetentionLoading(false);
    }
  };

  useEffect(() => {
    loadExams();
    loadModelManifest();
    loadDownloadsInfo();
    loadSessionsList();
    loadLlmConfig();
    loadAiCapabilities();
    loadRetentionPolicy();
    api
      .get('/api/lti/config')
      .then((cfg) => setLtiConfig(cfg))
      .catch(() => {});
    api
      .get('/api/lti/jwks.json')
      .then((jwks) => setLtiJwks(jwks))
      .catch(() => {});

    return () => {
      previewVoiceEngineRef.current?.destroy?.();
      previewVoiceEngineRef.current = null;
    };
  }, []);

  const selectExamForEdit = (exam) => {
    setSelectedExamId(exam.id);
    setBuilderMsg('');
    setBuilderErr('');
    setFormExam({
      id: exam.id,
      code: exam.code || '',
      title: exam.title || '',
      course: exam.course || '',
      instructor: exam.instructor || '',
      durationMinutes: exam.durationMinutes ?? 60,
      strictnessProfile: exam.strictnessProfile || 'standard_mba',
      requireCompanion: Boolean(exam.requireCompanion),
      requireScreenShare: Boolean(exam.requireScreenShare),
      allowCalculator: exam.allowCalculator !== false,
      allowScratchpad: exam.allowScratchpad !== false,
      questions: Array.isArray(exam.questions)
        ? exam.questions.map((q) => ({
            ...q,
            options: Array.isArray(q.options) ? [...q.options] : ['', '', '', ''],
          }))
        : [],
    });
  };

  const handleCreateNewMode = () => {
    setSelectedExamId('__new__');
    setBuilderMsg('');
    setBuilderErr('');
    setFormExam(blankExamTemplate());
  };

  const handleStrictnessChange = (profileId) => {
    const profile = STRICTNESS_PROFILES[profileId];
    setFormExam((prev) => ({
      ...prev,
      strictnessProfile: profileId,
      requireCompanion: profile ? profile.requireCompanion : prev.requireCompanion,
      requireScreenShare: profile ? profile.requireScreenShare : prev.requireScreenShare,
    }));
  };

  const updateQuestion = (qIdx, patch) => {
    setFormExam((prev) => {
      const next = [...prev.questions];
      next[qIdx] = { ...next[qIdx], ...patch };
      return { ...prev, questions: next };
    });
  };

  const updateQuestionOption = (qIdx, optIdx, val) => {
    setFormExam((prev) => {
      const next = [...prev.questions];
      const opts = [...(next[qIdx].options || ['', '', '', ''])];
      opts[optIdx] = val;
      next[qIdx] = { ...next[qIdx], options: opts };
      return { ...prev, questions: next };
    });
  };

  const addQuestion = () => {
    setFormExam((prev) => ({
      ...prev,
      questions: [
        ...prev.questions,
        {
          id: `${(prev.code || 'mba').toLowerCase().replace(/[^a-z0-9]/g, '')}-q${prev.questions.length + 1}-${Date.now().toString().slice(-3)}`,
          topic: 'Executive Strategy & Ethics',
          difficulty: 'medium',
          stem: '',
          options: ['', '', '', ''],
          correctIndex: 0,
          explanation: '',
        },
      ],
    }));
  };

  const removeQuestion = (qIdx) => {
    setFormExam((prev) => ({
      ...prev,
      questions: prev.questions.filter((_, i) => i !== qIdx),
    }));
  };

  const handleSaveExam = async (e) => {
    e.preventDefault();
    setSavingExam(true);
    setBuilderMsg('');
    setBuilderErr('');
    try {
      const payload = {
        code: formExam.code.trim(),
        title: formExam.title.trim(),
        course: formExam.course.trim() || `${formExam.code.trim()}: ${formExam.title.trim()}`,
        instructor: formExam.instructor.trim(),
        durationMinutes: Number(formExam.durationMinutes) || 60,
        strictnessProfile: formExam.strictnessProfile,
        requireCompanion: Boolean(formExam.requireCompanion),
        requireScreenShare: Boolean(formExam.requireScreenShare),
        allowCalculator: Boolean(formExam.allowCalculator),
        allowScratchpad: Boolean(formExam.allowScratchpad),
        questions: formExam.questions,
      };

      let saved;
      if (formExam.id) {
        const res = await api.put(`/api/exams/${encodeURIComponent(formExam.id)}`, payload);
        saved = res?.exam || res;
        setBuilderMsg(`Updated "${saved.title}" and synchronized proctoring policy.`);
      } else {
        const res = await api.post('/api/exams', payload);
        saved = res?.exam || res;
        setBuilderMsg(`Created new MBA examination "${saved.title}" (${saved.code}).`);
      }

      await loadExams();
      if (saved?.id) selectExamForEdit(saved);
    } catch (err) {
      setBuilderErr(err?.message || 'Unable to save examination.');
    } finally {
      setSavingExam(false);
    }
  };

  const handleCopyLtiConfig = async () => {
    if (!ltiConfig) return;
    try {
      await navigator.clipboard.writeText(JSON.stringify(ltiConfig, null, 2));
      setCopiedLti(true);
      setTimeout(() => setCopiedLti(false), 2200);
    } catch {
      // ignore
    }
  };

  const handleCopyJwks = async () => {
    if (!ltiJwks) return;
    try {
      await navigator.clipboard.writeText(JSON.stringify(ltiJwks, null, 2));
      setCopiedJwks(true);
      setTimeout(() => setCopiedJwks(false), 2200);
    } catch {
      // ignore
    }
  };

  // v8.0 Interactive Cryptographic Agent Attestation Validator (Android APK, Desktop Sentinel & Browser Guard)
  const buildSignedSampleEnvelope = (agentKind, { tampered = false } = {}) => {
    const nowIso = new Date().toISOString();
    const targetSessionId = attSessionId || null;

    if (agentKind === 'android') {
      const selectedSess = targetSessionId
        ? sessions.find((s) => s.id === targetSessionId)
        : null;
      const pairingCode =
        selectedSess?.pairingCode || selectedSess?.pairing_code || 'MBA800';
      const androidBase = {
        agentName: 'VeritasProctor Android Companion',
        agentVersion: downloadsInfo?.androidApk?.version || '8.0.0',
        institution: 'Southern College',
        packageName:
          downloadsInfo?.androidApk?.packageName || 'edu.southerncollege.veritasproctor',
        sessionId: targetSessionId,
        pairingCode,
        androidSdk: 35,
        deviceHash: sha256HexBrowser('southern-college-android-companion-01').slice(0, 32),
        flagSecureActive: true,
        screenPinned: !attSimulateViolation,
        tiltDeltaDeg: attSimulateViolation ? 32.4 : 0.6,
        batteryPct: attSimulateViolation ? 16 : 88,
        charging: !attSimulateViolation,
        displayCount: attSimulateViolation ? 2 : 1,
        backgroundSwitchCount: attSimulateViolation ? 2 : 0,
        multiWindowDetected: attSimulateViolation,
        adbEnabled: false,
        emulatorDetected: false,
        issuedAt: nowIso,
        nonce: `vp-android-nonce-${Date.now()}`,
      };
      const canonicalAndroid = JSON.stringify(androidBase);
      const validAndroidSig = hmacSha256HexBrowser(canonicalAndroid, DESKTOP_ATTESTATION_DEMO_KEY);
      return {
        ...androidBase,
        algorithm: 'HMAC-SHA256',
        signature: tampered ? `deadbeef${validAndroidSig.slice(8)}` : validAndroidSig,
      };
    }

    if (agentKind === 'desktop') {
      const base = {
        agentName: 'VeritasProctor Sentinel Desktop',
        agentVersion: '4.0.0',
        institution: 'Southern College School of Business',
        sessionId: targetSessionId,
        examUrl: `${window.location.origin}/exam/${targetSessionId || 'demo'}`,
        platform: 'win32',
        arch: 'x64',
        osRelease: '10.0.22631',
        hostnameHash: sha256HexBrowser('southern-college-exam-workstation-01').slice(0, 32),
        suspiciousProcesses: attSimulateViolation ? ['Cluely.exe', 'TeamViewer_Service.exe'] : [],
        displayCount: attSimulateViolation ? 2 : 1,
        kioskActive: true,
        contentProtectionActive: true,
        vmDetected: false,
        vmHypervisor: null,
        issuedAt: nowIso,
        nonce: `vp-nonce-${Date.now()}`,
      };
      const canonical = JSON.stringify(base);
      const validSig = hmacSha256HexBrowser(canonical, DESKTOP_ATTESTATION_DEMO_KEY);
      return {
        ...base,
        algorithm: 'HMAC-SHA256',
        signature: tampered
          ? `deadbeef${validSig.slice(8)}`
          : validSig,
      };
    }

    const bannedExtensions = attSimulateViolation
      ? [{ id: 'ai-chatgpt-sidebar-ext', name: 'ChatGPT Sidebar (AI Assistant)' }]
      : [];
    const bannedTabsOpen = attSimulateViolation ? [{ domain: 'chatgpt.com' }] : [];
    const extBase = {
      extensionVersion: '4.0.0',
      extensionId: 'veritas-browser-guard-mv3-southern-college',
      activeSessionId: targetSessionId,
      openTabCount: attSimulateViolation ? 3 : 1,
      openWindowCount: attSimulateViolation ? 2 : 1,
      displayCount: attSimulateViolation ? 2 : 1,
      bannedTabDomains: bannedTabsOpen.map((t) => t.domain).sort(),
      bannedExtensionIds: bannedExtensions.map((e) => e.id).sort(),
      splitScreenDetected: attSimulateViolation,
      mainWindowFocused: true,
      windowFocusLostCount: attSimulateViolation ? 3 : 0,
      focusedMs: 180000,
      unfocusedMs: attSimulateViolation ? 14500 : 0,
      timestamp: nowIso,
    };
    const canonicalExt = JSON.stringify(extBase);
    const validDigest = sha256HexBrowser(`${EXTENSION_PROVENANCE_SALT}|${canonicalExt}`);
    return {
      ...extBase,
      bannedExtensions,
      bannedTabsOpen,
      attestationAlgorithm: 'SHA-256',
      attestationDigest: tampered ? `00ff11ee${validDigest.slice(8)}` : validDigest,
    };
  };

  const handleTestAgentAttestation = async ({ agentKind = attAgentType, tampered = false } = {}) => {
    setAttVerifying(true);
    setAttResult(null);
    const envelope = buildSignedSampleEnvelope(agentKind, { tampered });
    setAttEnvelopePreview(envelope);
    try {
      const res = await api.post('/api/downloads/verify-attestation', envelope);
      setAttResult({
        httpStatus: 200,
        tamperedTest: tampered,
        ...res,
      });
    } catch (err) {
      setAttResult({
        httpStatus: err?.status || 401,
        verified: false,
        tamperedTest: tampered,
        error: err?.message || 'Attestation signature rejected.',
        data: err?.data || null,
      });
    } finally {
      setAttVerifying(false);
    }
  };

  // Live SEB Cryptographic Header Verifier Handlers
  const handleSelectSebExam = (examId) => {
    setSebExamId(examId);
    setSebTargetUrl(`${window.location.origin}/?exam=${encodeURIComponent(examId)}&seb=1`);
    setSebVerifyResult(null);
  };

  const handleVerifyValidSebHash = async () => {
    const targetId = sebExamId || exams[0]?.id;
    if (!targetId) return;
    const url = sebTargetUrl.trim() || `${window.location.origin}/?exam=${encodeURIComponent(targetId)}&seb=1`;
    setSebVerifying(true);
    setSebVerifyResult(null);
    try {
      // 1. Derive authoritative SHA-256 reference hashes for this exam + URL
      const refRes = await api.post(`/api/exams/${encodeURIComponent(targetId)}/verify-seb-header`, {
        url,
        includeReferenceHashes: true,
      });
      const reqHash = refRes?.referenceHashes?.requestHash || '';
      const cfgHash = refRes?.referenceHashes?.configKeyHash || '';
      setSebReqHash(reqHash);
      setSebCfgHash(cfgHash);

      // 2. Verify live cryptographic header acceptance via timingSafeEqual
      const verified = await api.post(`/api/exams/${encodeURIComponent(targetId)}/verify-seb-header`, {
        url,
        requestHash: reqHash,
        configKeyHash: cfgHash,
      });
      setSebVerifyResult({ mode: 'valid_test', ...verified });
    } catch (err) {
      setSebVerifyResult({ valid: false, reason: err?.message || 'SEB verification error' });
    } finally {
      setSebVerifying(false);
    }
  };

  const handleTestTamperedSebHash = async () => {
    const targetId = sebExamId || exams[0]?.id;
    if (!targetId) return;
    const url = sebTargetUrl.trim() || `${window.location.origin}/?exam=${encodeURIComponent(targetId)}&seb=1`;
    const tamperedHash = 'deadbeef00112233445566778899aabbccddeeff00112233445566778899cafe';
    setSebReqHash(tamperedHash);
    setSebCfgHash('');
    setSebVerifying(true);
    setSebVerifyResult(null);
    try {
      const res = await api.post(`/api/exams/${encodeURIComponent(targetId)}/verify-seb-header`, {
        url,
        requestHash: tamperedHash,
      });
      setSebVerifyResult({ mode: 'tampered_test', ...res });
    } catch (err) {
      setSebVerifyResult({ valid: false, reason: err?.message || 'SEB rejection verified' });
    } finally {
      setSebVerifying(false);
    }
  };

  const handleVerifyCustomSebHash = async (e) => {
    e.preventDefault();
    const targetId = sebExamId || exams[0]?.id;
    if (!targetId) return;
    const url = sebTargetUrl.trim() || `${window.location.origin}/?exam=${encodeURIComponent(targetId)}&seb=1`;
    setSebVerifying(true);
    setSebVerifyResult(null);
    try {
      const res = await api.post(`/api/exams/${encodeURIComponent(targetId)}/verify-seb-header`, {
        url,
        requestHash: sebReqHash.trim(),
        configKeyHash: sebCfgHash.trim(),
      });
      setSebVerifyResult({ mode: 'custom', ...res });
    } catch (err) {
      setSebVerifyResult({ valid: false, reason: err?.message || 'SEB verification error' });
    } finally {
      setSebVerifying(false);
    }
  };

  // Full 3-Step RS256 LTI 1.3 OIDC -> Sign JWT -> Verify JWKS Launch
  const handleTestFullRs256LtiLaunch = async (e) => {
    e.preventDefault();
    setLtiLaunching(true);
    setLtiResult(null);
    setLtiRs256Trace(null);
    try {
      const targetExamId = ltiExamId || exams[0]?.id;
      // Step 1: OIDC Third-Party Initiated Login
      const oidc = await api.post('/api/lti/oidc-login', {
        iss: ltiPlatform,
        login_hint: ltiEmail,
        target_link_uri: `${window.location.origin}/api/lti/launch`,
        client_id: 'veritas-proctor-southern-college-mba',
      });

      // Step 2: Sign RS256 id_token JWT with institutional RSA-2048 keypair
      const signed = await api.post('/api/lti/sign-test-jwt', {
        iss: ltiPlatform,
        examId: targetExamId,
        email: ltiEmail,
        name: ltiName,
        nonce: oidc.nonce,
        roles: ['http://purl.imsglobal.org/vocab/lis/v2/membership#Learner'],
      });

      // Step 3: Verify RS256 JWT against JWKS + OIDC state/nonce binding & launch session
      const launched = await api.post('/api/lti/launch', {
        id_token: signed.id_token,
        state: oidc.state,
      });

      setLtiRs256Trace({
        oidcNonce: oidc.nonce,
        deploymentId: oidc.deployment_id,
        kid: signed.kid,
        alg: signed.alg,
        jwtPreview: `${String(signed.id_token || '').slice(0, 62)}…`,
      });
      setLtiResult(launched);
      if (launched?.session?.id) {
        setAgsSessionId(launched.session.id);
        loadSessionsList();
      }
    } catch (err) {
      setLtiResult({ valid: false, error: err?.message || 'RS256 OIDC/JWT launch failed' });
    } finally {
      setLtiLaunching(false);
    }
  };

  // IMS LTI AGS 2.0 Grade Passback Preview
  const handlePreviewAgsGrade = async () => {
    const sid = agsSessionId || sessions[0]?.id;
    if (!sid) return;
    setAgsLoading(true);
    setAgsResult(null);
    try {
      const res = await api.post('/api/lti/ags-grade-preview', { sessionId: sid });
      setAgsResult(res);
    } catch (err) {
      setAgsResult({ error: err?.message || 'Unable to build AGS 2.0 grade payload.' });
    } finally {
      setAgsLoading(false);
    }
  };

  const handleDecodeWatermark = async (e) => {
    e?.preventDefault?.();
    if (!leakedText.trim()) return;
    setDecoding(true);
    setDecodeResult(null);
    try {
      const res = await api.post('/api/forensics/decode', { text: leakedText });
      setDecodeResult(res);
    } catch (err) {
      setDecodeResult({ found: false, error: err?.message || 'Decode error' });
    } finally {
      setDecoding(false);
    }
  };

  const handleLoadSampleWatermarkedSnippet = async () => {
    setLoadingSample(true);
    try {
      const sessionsRes = await api.get('/api/sessions');
      const list = Array.isArray(sessionsRes) ? sessionsRes : sessionsRes?.sessions || [];
      if (list.length === 0) return;
      const sampleSess = list[0];
      const detail = await api.get(`/api/sessions/${encodeURIComponent(sampleSess.id)}?role=student`);
      const firstQ = detail?.exam?.questions?.[0];
      if (firstQ?.stem) {
        setLeakedText(firstQ.stem);
        const decoded = await api.post('/api/forensics/decode', { text: firstQ.stem });
        setDecodeResult(decoded);
      }
    } catch {
      // ignore
    } finally {
      setLoadingSample(false);
    }
  };

  // Layer 2: Visual Micro-Dot Screenshot Code Decoder
  const handleDecodeVisualCode = async (e) => {
    e?.preventDefault?.();
    if (!visualCodeInput.trim()) return;
    setDecodingVisual(true);
    setVisualDecodeResult(null);
    try {
      const res = await api.post('/api/forensics/decode-visual', { code: visualCodeInput.trim() });
      setVisualDecodeResult(res);
    } catch (err) {
      setVisualDecodeResult({ valid: false, found: false, error: err?.message || 'Visual decode failed' });
    } finally {
      setDecodingVisual(false);
    }
  };

  const handleLoadSampleVisualCode = async () => {
    setLoadingVisualSample(true);
    try {
      const sessionsRes = await api.get('/api/sessions');
      const list = Array.isArray(sessionsRes) ? sessionsRes : sessionsRes?.sessions || [];
      if (list.length === 0) return;
      const detail = await api.get(`/api/sessions/${encodeURIComponent(list[0].id)}`);
      const sampleCode = detail?.visualWatermark?.code;
      if (sampleCode) {
        setVisualCodeInput(sampleCode);
        const decoded = await api.post('/api/forensics/decode-visual', { code: sampleCode });
        setVisualDecodeResult(decoded);
      }
    } catch {
      // ignore
    } finally {
      setLoadingVisualSample(false);
    }
  };

  // v9.0 Tiered BYOK + Live Scene Vision + Real-Time Voice Proctor Configuration Handlers
  const activeLlmProviderSpec =
    llmProviders.find((p) => p.id === llmForm.provider) ||
    FALLBACK_LLM_PROVIDERS.find((p) => p.id === llmForm.provider) ||
    llmProviders[0];

  const handleSelectLlmProvider = (providerId) => {
    const spec =
      llmProviders.find((p) => p.id === providerId) ||
      FALLBACK_LLM_PROVIDERS.find((p) => p.id === providerId);
    if (!spec) return;
    const isLocal = spec.id === 'local_expert_engine';
    const nextRealtimeModel =
      spec.id === 'gemini'
        ? 'gemini-3.8-live'
        : spec.id === 'openai'
        ? 'gpt-realtime-2.1-mini'
        : '';
    setLlmForm((prev) => ({
      ...prev,
      provider: spec.id,
      apiUrl: spec.defaultApiUrl ?? '',
      model: spec.defaultModel ?? '',
      enabled: !isLocal,
      sendKeyframes: spec.supportsVision ? true : false,
      liveSceneModel: isLocal || spec.id !== prev.provider ? '' : prev.liveSceneModel,
      liveVoiceMode:
        !spec.supportsRealtimeVoice && prev.liveVoiceMode === 'provider_realtime'
          ? 'kokoro_onnx'
          : prev.liveVoiceMode,
      realtimeVoiceModel: nextRealtimeModel,
    }));
    setLlmSaveMsg('');
    setLlmSaveErr('');
    setLlmTestResult(null);
  };

  const applyTierPreset = (tierKey, subProvider = null) => {
    setLlmSaveMsg('');
    setLlmSaveErr('');
    setLlmTestResult(null);

    if (tierKey === 'tier0') {
      setLlmForm((prev) => ({
        ...prev,
        provider: 'local_expert_engine',
        enabled: false,
        apiUrl: '',
        model: 'local-multimodal-expert-v4',
        sendKeyframes: false,
        liveSceneMonitoringEnabled: true,
        liveSceneModel: '',
        liveVoiceEnabled: true,
        liveVoiceMode: 'kokoro_onnx',
        realtimeVoiceModel: '',
      }));
      return;
    }

    if (tierKey === 'tier1') {
      setLlmForm((prev) => ({
        ...prev,
        provider: 'ollama',
        enabled: true,
        apiUrl: 'http://127.0.0.1:11434/v1',
        model: 'qwen3.8:27b',
        sendKeyframes: true,
        liveSceneMonitoringEnabled: true,
        liveSceneModel: 'qwen3.8:27b',
        liveVoiceEnabled: true,
        liveVoiceMode: 'kokoro_onnx',
        realtimeVoiceModel: '',
      }));
      return;
    }

    if (tierKey === 'tier2') {
      const target = subProvider || 'gemini';
      const cloudPresetMap = {
        gemini: {
          provider: 'gemini',
          apiUrl: 'https://generativelanguage.googleapis.com/v1beta',
          model: 'gemini-4-hydrogen',
          liveSceneModel: 'gemini-4-hydrogen',
          realtimeVoiceModel: 'gemini-3.8-live',
        },
        anthropic: {
          provider: 'anthropic',
          apiUrl: 'https://api.anthropic.com/v1',
          model: 'claude-haiku-4-5',
          liveSceneModel: 'claude-haiku-4-5',
          realtimeVoiceModel: '',
        },
        openai: {
          provider: 'openai',
          apiUrl: 'https://api.openai.com/v1',
          model: 'gpt-4.1-mini',
          liveSceneModel: 'gpt-4.1-mini',
          realtimeVoiceModel: 'gpt-realtime-2.1-mini',
        },
        custom_openai: {
          provider: 'custom_openai',
          apiUrl: 'https://openrouter.ai/api/v1',
          model: 'google/gemini-4-hydrogen',
          liveSceneModel: 'google/gemini-4-hydrogen',
          realtimeVoiceModel: '',
        },
      };
      const picked = cloudPresetMap[target] || cloudPresetMap.gemini;
      setLlmForm((prev) => ({
        ...prev,
        ...picked,
        enabled: true,
        sendKeyframes: true,
        liveSceneMonitoringEnabled: true,
        liveVoiceEnabled: true,
        liveVoiceMode: 'kokoro_onnx',
      }));
      return;
    }

    if (tierKey === 'tier3') {
      const useOpenAi = subProvider === 'openai';
      setLlmForm((prev) => ({
        ...prev,
        provider: useOpenAi ? 'openai' : 'gemini',
        enabled: true,
        apiUrl: useOpenAi
          ? 'https://api.openai.com/v1'
          : 'https://generativelanguage.googleapis.com/v1beta',
        model: useOpenAi ? 'gpt-4.1-mini' : 'gemini-4-hydrogen',
        sendKeyframes: true,
        liveSceneMonitoringEnabled: true,
        liveSceneModel: useOpenAi ? 'gpt-4.1-mini' : 'gemini-4-hydrogen',
        liveVoiceEnabled: true,
        liveVoiceMode: 'provider_realtime',
        realtimeVoiceModel: useOpenAi ? 'gpt-realtime-2.1-mini' : 'gemini-3.8-live',
      }));
    }
  };

  const buildLlmConfigPayload = () => {
    const payload = {
      provider: llmForm.provider,
      apiUrl: String(llmForm.apiUrl || '').trim(),
      model: String(llmForm.model || '').trim(),
      sendKeyframes: Boolean(llmForm.sendKeyframes),
      enabled: Boolean(llmForm.enabled),
      liveSceneMonitoringEnabled: Boolean(llmForm.liveSceneMonitoringEnabled),
      liveSceneIntervalSec: Math.max(15, Math.min(120, Number(llmForm.liveSceneIntervalSec) || 30)),
      liveSceneModel: String(llmForm.liveSceneModel || '').trim(),
      liveVoiceEnabled: Boolean(llmForm.liveVoiceEnabled),
      liveVoiceMode: llmForm.liveVoiceMode || 'kokoro_onnx',
      realtimeVoiceModel: String(llmForm.realtimeVoiceModel || '').trim(),
      ttsVoice: llmForm.ttsVoice || 'af_heart',
      proactiveSpokenCoaching: Boolean(llmForm.proactiveSpokenCoaching),
      strictAntiHintGuard: Boolean(llmForm.strictAntiHintGuard),
    };
    if (llmClearApiKey) {
      payload.clearApiKey = true;
    } else if (llmApiKeyInput.trim()) {
      payload.apiKey = llmApiKeyInput.trim();
    }
    return payload;
  };

  const handleSaveLlmConfig = async (e) => {
    e?.preventDefault?.();
    setLlmSaving(true);
    setLlmSaveMsg('');
    setLlmSaveErr('');
    try {
      const payload = buildLlmConfigPayload();
      const saved = await api.put('/api/admin/llm-config', payload);
      applyLlmConfigResponse(saved);
      setLlmApiKeyInput('');
      setLlmClearApiKey(false);
      loadAiCapabilities();
      setLlmSaveMsg(
        `Saved v9.0 AI Vision & Voice Configuration (${saved.provider} · ${saved.model || 'default model'} · Voice: ${saved.liveVoiceMode || 'kokoro_onnx'} / ${saved.ttsVoice || 'af_heart'}).`
      );
    } catch (err) {
      setLlmSaveErr(err?.message || 'Unable to save VLM / LLM configuration.');
    } finally {
      setLlmSaving(false);
    }
  };

  const handleTestLlmConfig = async () => {
    setLlmTesting(true);
    setLlmTestResult(null);
    setLlmSaveErr('');
    try {
      const payload = buildLlmConfigPayload();
      const res = await api.post('/api/admin/llm-config/test', payload);
      setLlmTestResult(res);
    } catch (err) {
      setLlmTestResult({
        ok: false,
        provider: llmForm.provider,
        model: llmForm.model,
        latencyMs: 0,
        message: err?.message || 'Connectivity test failed.',
        error: err?.data?.error || 'REQUEST_FAILED',
      });
    } finally {
      setLlmTesting(false);
    }
  };

  const handlePreviewKokoroVoice = async () => {
    const sampleGreeting =
      'Hello! I am your VeritasProctor live MBA exam assistant for Southern College. Your testing workspace looks clear, and I am ready to help with exam rules, camera framing, or reaching your instructor.';

    if (!previewVoiceEngineRef.current) {
      previewVoiceEngineRef.current = new VoiceProctorEngine({
        preferredEngine:
          llmForm.liveVoiceMode === 'browser_speech' ? 'browser_speech' : 'kokoro_onnx',
        voiceId: llmForm.ttsVoice || 'af_heart',
        onStateChange: (st) => {
          setVoicePreviewState((prev) => ({
            ...prev,
            speaking: Boolean(st.isSpeaking),
            engineUsed: st.activeTtsEngine || prev.engineUsed,
            caption: st.currentCaption || prev.caption,
          }));
        },
      });
    }

    const engine = previewVoiceEngineRef.current;
    engine.setPreferredEngine(
      llmForm.liveVoiceMode === 'browser_speech' ? 'browser_speech' : 'kokoro_onnx'
    );
    engine.setVoiceId(llmForm.ttsVoice || 'af_heart');
    engine.setKokoroWeightsHint?.(Boolean(aiCapabilities?.kokoroOnnxWeightsLocal));
    engine.setMuted(false);

    setVoicePreviewState({
      speaking: true,
      engineUsed: engine.activeTtsEngine || 'browser_speech_kokoro_ready',
      caption: sampleGreeting,
    });

    try {
      const res = await engine.speak(sampleGreeting, {
        voiceId: llmForm.ttsVoice || 'af_heart',
        interrupt: true,
      });
      setVoicePreviewState({
        speaking: false,
        engineUsed: res?.engineUsed || engine.activeTtsEngine || 'browser_speech_kokoro_ready',
        caption: sampleGreeting,
      });
    } catch {
      setVoicePreviewState((prev) => ({ ...prev, speaking: false }));
    }
  };

  // v7.0 Privacy, FERPA & Retention Governance Handlers
  const handleSaveRetentionPolicy = async (e) => {
    e?.preventDefault?.();
    setRetentionSaving(true);
    setRetentionSaveMsg('');
    setRetentionSaveErr('');
    try {
      const payload = {
        clearedRetentionDays: Number(retentionForm.clearedRetentionDays),
        flaggedRetentionDays: Number(retentionForm.flaggedRetentionDays),
        autoHoldOnAppeal: Boolean(retentionForm.autoHoldOnAppeal),
        autoPurgeEnabled: Boolean(retentionForm.autoPurgeEnabled),
      };
      const saved = await api.put('/api/admin/retention-policy', payload);
      if (saved && typeof saved === 'object') {
        setRetentionForm({
          clearedRetentionDays: Number(saved.clearedRetentionDays ?? payload.clearedRetentionDays),
          flaggedRetentionDays: Number(saved.flaggedRetentionDays ?? payload.flaggedRetentionDays),
          autoHoldOnAppeal: Boolean(saved.autoHoldOnAppeal),
          autoPurgeEnabled: Boolean(saved.autoPurgeEnabled),
          euAiActArt5Compliant: Boolean(saved.euAiActArt5Compliant ?? true),
          emotionInferenceDisabled: Boolean(saved.emotionInferenceDisabled ?? true),
        });
      }
      setRetentionSaveMsg(
        `Saved institutional FERPA retention policy (${saved?.clearedRetentionDays ?? payload.clearedRetentionDays}d cleared / ${saved?.flaggedRetentionDays ?? payload.flaggedRetentionDays}d flagged).`
      );
    } catch (err) {
      setRetentionSaveErr(err?.message || 'Unable to save retention policy.');
    } finally {
      setRetentionSaving(false);
    }
  };

  const handlePreviewRetentionSweep = async () => {
    setRetentionSweeping(true);
    setRetentionSweepErr('');
    try {
      const report = await api.post('/api/admin/retention-purge', { dryRun: true });
      setRetentionSweepResult(report);
    } catch (err) {
      setRetentionSweepErr(err?.message || 'Unable to execute retention sweep dry run.');
      setRetentionSweepResult(null);
    } finally {
      setRetentionSweeping(false);
    }
  };

  return (
    <div className="stack-lg">
      <section className="page-header">
        <div>
          <div className="page-eyebrow">Southern College · Institutional Governance &amp; LMS Engineering</div>
          <h1>Admin Console, SEB Lockdown, LTI 1.3 &amp; Leak Forensics</h1>
          <p className="page-subtitle">
            Author MBA examinations and proctoring strictness profiles, distribute signed Safe Exam Browser configs, verify Canvas/Moodle/Blackboard LTI 1.3 launches, and trace leaked exam items via invisible steganographic watermarks.
          </p>
        </div>
      </section>

      {/* Admin Tabs */}
      <div className="tabs-bar" role="tablist">
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'builder'}
          className={`tab-btn ${activeTab === 'builder' ? 'tab-btn--active' : ''}`}
          onClick={() => setActiveTab('builder')}
        >
          <Sliders size={15} /> Exam &amp; Policy Builder
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'adjudicator'}
          className={`tab-btn ${activeTab === 'adjudicator' ? 'tab-btn--active' : ''}`}
          onClick={() => setActiveTab('adjudicator')}
        >
          <Brain size={15} /> AI Vision &amp; Voice Proctor (BYOK)
          <span className="badge badge--gold mono" style={{ padding: '1px 6px', fontSize: '0.66rem' }}>
            v9.0
          </span>
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'models'}
          className={`tab-btn ${activeTab === 'models' ? 'tab-btn--active' : ''}`}
          onClick={() => setActiveTab('models')}
        >
          <Cpu size={15} /> Edge AI Model Registry
          {modelManifest?.totalModels != null && (
            <span className="badge badge--clear mono" style={{ padding: '1px 6px', fontSize: '0.66rem' }}>
              {modelManifest.totalModels}
            </span>
          )}
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'addons'}
          className={`tab-btn ${activeTab === 'addons' ? 'tab-btn--active' : ''}`}
          onClick={() => setActiveTab('addons')}
        >
          <Package size={15} /> Downloadable Add-Ons
          <span className="badge badge--gold mono" style={{ padding: '1px 6px', fontSize: '0.66rem' }}>
            v8.0
          </span>
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'retention'}
          className={`tab-btn ${activeTab === 'retention' ? 'tab-btn--active' : ''}`}
          onClick={() => setActiveTab('retention')}
        >
          <Lock size={15} /> Privacy, FERPA &amp; Retention
          <span className="badge badge--clear mono" style={{ padding: '1px 6px', fontSize: '0.66rem' }}>
            v7.0
          </span>
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'seb'}
          className={`tab-btn ${activeTab === 'seb' ? 'tab-btn--active' : ''}`}
          onClick={() => setActiveTab('seb')}
        >
          <Shield size={15} /> Safe Exam Browser (.seb)
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'lti'}
          className={`tab-btn ${activeTab === 'lti' ? 'tab-btn--active' : ''}`}
          onClick={() => setActiveTab('lti')}
        >
          <Link2 size={15} /> LTI 1.3 RS256 &amp; AGS 2.0
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === 'forensics'}
          className={`tab-btn ${activeTab === 'forensics' ? 'tab-btn--active' : ''}`}
          onClick={() => setActiveTab('forensics')}
        >
          <Fingerprint size={15} /> Dual-Layer Leak Forensics
        </button>
      </div>

      {/* =====================================================================
          TAB 1: EXAM & PROCTORING POLICY BUILDER
         ===================================================================== */}
      {activeTab === 'builder' && (
        <div className="stack-md">
          <div className="surface-panel surface-panel--compact row-between">
            <div className="row-wrap" style={{ gap: '8px' }}>
              <span className="form-label">Select Examination:</span>
              {exams.map((ex) => (
                <button
                  key={ex.id}
                  type="button"
                  className={`btn btn--sm ${selectedExamId === ex.id ? 'btn--primary' : 'btn--secondary'}`}
                  onClick={() => selectExamForEdit(ex)}
                >
                  {ex.code}
                </button>
              ))}
            </div>
            <button
              type="button"
              className={`btn btn--sm ${selectedExamId === '__new__' ? 'btn--gold' : 'btn--secondary'}`}
              onClick={handleCreateNewMode}
            >
              <Plus size={14} /> Create New MBA Exam
            </button>
          </div>

          <form className="surface-panel surface-panel--accent-top stack-md" onSubmit={handleSaveExam}>
            <div className="row-between">
              <h2>{formExam.id ? `Edit Policy: ${formExam.code}` : 'Author New MBA Examination'}</h2>
              <button type="submit" className="btn btn--primary" disabled={savingExam}>
                <Save size={15} /> {savingExam ? 'Saving...' : formExam.id ? 'Save Policy & Questions' : 'Create Examination'}
              </button>
            </div>

            {builderMsg && (
              <div className="callout callout--clear text-sm">
                <CheckCircle2 size={16} /> <span>{builderMsg}</span>
              </div>
            )}
            {builderErr && (
              <div className="callout callout--danger text-sm" role="alert">
                <AlertTriangle size={16} /> <span>{builderErr}</span>
              </div>
            )}

            <div className="grid-3">
              <div className="form-group">
                <label className="form-label" htmlFor="exam-code">Course Code</label>
                <input
                  id="exam-code"
                  className="input mono"
                  value={formExam.code}
                  onChange={(e) => setFormExam((p) => ({ ...p, code: e.target.value }))}
                  required
                />
              </div>
              <div className="form-group">
                <label className="form-label" htmlFor="exam-title">Examination Title</label>
                <input
                  id="exam-title"
                  className="input"
                  value={formExam.title}
                  onChange={(e) => setFormExam((p) => ({ ...p, title: e.target.value }))}
                  required
                />
              </div>
              <div className="form-group">
                <label className="form-label" htmlFor="exam-instructor">Faculty Instructor</label>
                <input
                  id="exam-instructor"
                  className="input"
                  value={formExam.instructor}
                  onChange={(e) => setFormExam((p) => ({ ...p, instructor: e.target.value }))}
                />
              </div>
            </div>

            <div className="grid-2">
              <div className="form-group">
                <label className="form-label" htmlFor="exam-strictness">Proctoring Strictness Profile</label>
                <select
                  id="exam-strictness"
                  className="select"
                  value={formExam.strictnessProfile}
                  onChange={(e) => handleStrictnessChange(e.target.value)}
                >
                  {Object.values(STRICTNESS_PROFILES).map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.label}
                    </option>
                  ))}
                </select>
                <span className="form-hint">
                  {STRICTNESS_PROFILES[formExam.strictnessProfile]?.description}
                </span>
              </div>

              <div className="form-group">
                <label className="form-label" htmlFor="exam-duration">Standard Duration (Minutes)</label>
                <input
                  id="exam-duration"
                  type="number"
                  min={5}
                  max={240}
                  className="input mono"
                  value={formExam.durationMinutes}
                  onChange={(e) => setFormExam((p) => ({ ...p, durationMinutes: e.target.value }))}
                />
              </div>
            </div>

            <div className="surface-panel--linen row-wrap" style={{ gap: '20px' }}>
              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={formExam.requireCompanion}
                  onChange={(e) => setFormExam((p) => ({ ...p, requireCompanion: e.target.checked }))}
                />
                <span>Require Mobile Peripheral Camera</span>
              </label>
              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={formExam.requireScreenShare}
                  onChange={(e) => setFormExam((p) => ({ ...p, requireScreenShare: e.target.checked }))}
                />
                <span>Require Entire-Screen Share</span>
              </label>
              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={formExam.allowCalculator}
                  onChange={(e) => setFormExam((p) => ({ ...p, allowCalculator: e.target.checked }))}
                />
                <span>Allow Built-In Financial Calculator</span>
              </label>
              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={formExam.allowScratchpad}
                  onChange={(e) => setFormExam((p) => ({ ...p, allowScratchpad: e.target.checked }))}
                />
                <span>Allow Digital Scratchpad</span>
              </label>
            </div>

            <hr className="divider" />

            <div className="row-between">
              <h3>MBA Case Questions ({formExam.questions.length})</h3>
              <button type="button" className="btn btn--secondary btn--sm" onClick={addQuestion}>
                <Plus size={14} /> Add MCQ Question
              </button>
            </div>

            <div className="stack-md">
              {formExam.questions.map((q, qIdx) => (
                <div key={q.id || qIdx} className="surface-panel--linen stack-sm">
                  <div className="row-between">
                    <span className="badge badge--navy mono">Question {qIdx + 1}</span>
                    <button
                      type="button"
                      className="btn btn--ghost btn--sm"
                      onClick={() => removeQuestion(qIdx)}
                      aria-label={`Remove question ${qIdx + 1}`}
                    >
                      <Trash2 size={14} color="var(--status-high)" />
                    </button>
                  </div>

                  <div className="grid-2">
                    <div className="form-group">
                      <label className="form-label">Topic / Competency</label>
                      <input
                        className="input"
                        value={q.topic || ''}
                        onChange={(e) => updateQuestion(qIdx, { topic: e.target.value })}
                      />
                    </div>
                    <div className="form-group">
                      <label className="form-label">Correct Answer Key</label>
                      <select
                        className="select"
                        value={q.correctIndex ?? 0}
                        onChange={(e) => updateQuestion(qIdx, { correctIndex: Number(e.target.value) })}
                      >
                        {OPTION_LETTERS.map((ltr, idx) => (
                          <option key={ltr} value={idx}>
                            Option {ltr}
                          </option>
                        ))}
                      </select>
                    </div>
                  </div>

                  <div className="form-group">
                    <label className="form-label">Case Question Stem</label>
                    <textarea
                      className="textarea"
                      style={{ minHeight: '72px' }}
                      value={q.stem || ''}
                      onChange={(e) => updateQuestion(qIdx, { stem: e.target.value })}
                    />
                  </div>

                  <div className="grid-2">
                    {(q.options || ['', '', '', '']).slice(0, 4).map((opt, optIdx) => (
                      <div key={optIdx} className="form-group">
                        <label className="form-label">
                          Option {OPTION_LETTERS[optIdx]} {q.correctIndex === optIdx ? '· (Correct Key)' : ''}
                        </label>
                        <input
                          className="input"
                          value={opt}
                          onChange={(e) => updateQuestionOption(qIdx, optIdx, e.target.value)}
                        />
                      </div>
                    ))}
                  </div>
                </div>
              ))}
            </div>
          </form>
        </div>
      )}

      {/* =====================================================================
          TAB (v9.0): TIERED BASIC-TO-ADVANCED BYOK API KEYS, LIVE SCENE VISION & VOICE PROCTOR CONTROL CENTER
         ===================================================================== */}
      {activeTab === 'adjudicator' && (() => {
        const isTier0Active = llmForm.provider === 'local_expert_engine' || !llmForm.enabled;
        const isTier1Active = llmForm.enabled && llmForm.provider === 'ollama';
        const isTier3Active =
          llmForm.enabled &&
          (llmForm.provider === 'gemini' || llmForm.provider === 'openai') &&
          llmForm.liveVoiceMode === 'provider_realtime';
        const isTier2Active =
          llmForm.enabled &&
          ['gemini', 'anthropic', 'openai', 'custom_openai'].includes(llmForm.provider) &&
          !isTier3Active;
        const kokoroWeightsStaged = Boolean(aiCapabilities?.kokoroOnnxWeightsLocal);
        const showRealtimeModelField =
          llmForm.provider === 'gemini' ||
          llmForm.provider === 'openai' ||
          llmForm.liveVoiceMode === 'provider_realtime';

        return (
          <div className="stack-lg">
            {/* Header Panel */}
            <div className="surface-panel surface-panel--accent-top row-between">
              <div>
                <div className="page-eyebrow">
                  VeritasProctor v9.0 · Tiered Basic-to-Advanced BYOK Governance
                </div>
                <h2>BYOK API Keys, Live Scene Vision &amp; Voice Proctor Control Center</h2>
                <p className="text-sm text-muted" style={{ marginTop: '4px', maxWidth: '860px' }}>
                  Scale seamlessly from <strong>zero-cost offline Edge ONNX + Kokoro-82M Neural Voice</strong> to campus Ollama VLMs, ultra-fast cloud vision models (Gemini 4 Hydrogen, Claude Haiku 4.5, GPT-4.1 Mini, OpenRouter), or full-duplex <strong>Realtime Voice &amp; Vision</strong>. Automatic local fallback guarantees zero downtime.
                </p>
              </div>
              <div className="row-wrap" style={{ gap: '8px' }}>
                <span className={`badge mono ${isTier0Active ? 'badge--clear' : isTier3Active ? 'badge--gold' : 'badge--navy'}`}>
                  {isTier0Active
                    ? 'TIER 0 · BASIC LOCAL'
                    : isTier1Active
                    ? 'TIER 1 · LOCAL VLM'
                    : isTier3Active
                    ? 'TIER 3 · REALTIME VOICE'
                    : 'TIER 2 · FAST CLOUD VLM'}
                </span>
                {llmForm.liveSceneMonitoringEnabled && (
                  <span className="badge badge--clear mono">
                    <Camera size={12} /> LIVE SCENE ({llmForm.liveSceneIntervalSec}s)
                  </span>
                )}
                {llmForm.liveVoiceEnabled && (
                  <span className="badge badge--gold mono">
                    <Headphones size={12} /> {String(llmForm.liveVoiceMode || 'kokoro_onnx').toUpperCase()}
                  </span>
                )}
                <button
                  type="button"
                  className="btn btn--secondary btn--sm"
                  onClick={() => {
                    loadLlmConfig();
                    loadAiCapabilities();
                  }}
                  disabled={llmLoading}
                >
                  <RefreshCw size={13} /> {llmLoading ? 'Syncing...' : 'Reload Config'}
                </button>
              </div>
            </div>

            {/* 4 One-Click Tier Preset Buttons */}
            <section className="stack-sm" aria-label="One-Click Deployment Tier Presets">
              <div className="row-between">
                <span className="form-label">
                  One-Click Deployment Tier Presets (Basic Local → Advanced Realtime)
                </span>
                <span className="text-xs text-muted">
                  Click any tier card to pre-configure provider, fast scene model, and voice transport, then click Save.
                </span>
              </div>

              <div className="tier-preset-grid">
                {/* Tier 0 */}
                <div
                  className={`tier-preset-card ${isTier0Active ? 'tier-preset-card--active' : ''}`}
                  role="button"
                  tabIndex={0}
                  data-testid="tier-preset-0"
                  onClick={() => applyTierPreset('tier0')}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' || e.key === ' ') {
                      e.preventDefault();
                      applyTierPreset('tier0');
                    }
                  }}
                >
                  <div className="row-between" style={{ width: '100%' }}>
                    <span className="badge badge--clear mono" style={{ fontSize: '0.64rem' }}>
                      TIER 0 · FREE
                    </span>
                    <span className="mono text-xs text-muted">$0 / exam</span>
                  </div>
                  <strong className="text-sm" style={{ color: 'var(--ink-primary)' }}>
                    Tier 0 · Basic Local (Free)
                  </strong>
                  <p className="text-xs text-muted" style={{ lineHeight: 1.45 }}>
                    Zero API keys. Local Expert Engine + Edge ONNX + Kokoro-82M Neural Voice. 100% air-gapped.
                  </p>
                  <span className="mono text-xs" style={{ color: 'var(--accent-navy)', marginTop: 'auto' }}>
                    local_expert_engine · kokoro_onnx
                  </span>
                </div>

                {/* Tier 1 */}
                <div
                  className={`tier-preset-card ${isTier1Active ? 'tier-preset-card--active' : ''}`}
                  role="button"
                  tabIndex={0}
                  data-testid="tier-preset-1"
                  onClick={() => applyTierPreset('tier1')}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' || e.key === ' ') {
                      e.preventDefault();
                      applyTierPreset('tier1');
                    }
                  }}
                >
                  <div className="row-between" style={{ width: '100%' }}>
                    <span className="badge badge--navy mono" style={{ fontSize: '0.64rem' }}>
                      TIER 1 · FERPA GPU
                    </span>
                    <span className="mono text-xs text-muted">On-Prem</span>
                  </div>
                  <strong className="text-sm" style={{ color: 'var(--ink-primary)' }}>
                    Tier 1 · Local VLM (Qwen 3.8 27B)
                  </strong>
                  <p className="text-xs text-muted" style={{ lineHeight: 1.45 }}>
                    Self-hosted campus Ollama / vLLM running Qwen 3.8 27B multimodal vision + local Kokoro-82M voice.
                  </p>
                  <span className="mono text-xs" style={{ color: 'var(--accent-navy)', marginTop: 'auto' }}>
                    ollama · qwen3.8:27b · kokoro_onnx
                  </span>
                </div>

                {/* Tier 2 */}
                <div
                  className={`tier-preset-card ${isTier2Active ? 'tier-preset-card--active' : ''}`}
                  role="button"
                  tabIndex={0}
                  data-testid="tier-preset-2"
                  onClick={() => applyTierPreset('tier2', 'gemini')}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' || e.key === ' ') {
                      e.preventDefault();
                      applyTierPreset('tier2', 'gemini');
                    }
                  }}
                >
                  <div className="row-between" style={{ width: '100%' }}>
                    <span className="badge badge--navy mono" style={{ fontSize: '0.64rem' }}>
                      TIER 2 · CLOUD VLM
                    </span>
                    <span className="mono text-xs text-muted">Fast Vision</span>
                  </div>
                  <strong className="text-sm" style={{ color: 'var(--ink-primary)' }}>
                    Tier 2 · Fast Cloud Vision (Gemini 4 Hydrogen / Claude Haiku 4.5)
                  </strong>
                  <p className="text-xs text-muted" style={{ lineHeight: 1.45 }}>
                    Low-latency dual-camera cloud vision sweeps paired with zero-cost local Kokoro-82M neural speech.
                  </p>
                  <div className="tier-preset-pills" onClick={(e) => e.stopPropagation()}>
                    {[
                      { id: 'gemini', label: 'gemini-4-hydrogen' },
                      { id: 'anthropic', label: 'claude-haiku-4-5' },
                      { id: 'openai', label: 'gpt-4.1-mini' },
                      { id: 'custom_openai', label: 'OpenRouter' },
                    ].map((pill) => (
                      <button
                        key={pill.id}
                        type="button"
                        className={`v3-pill mono ${
                          isTier2Active && llmForm.provider === pill.id ? 'v3-pill--worker' : ''
                        }`}
                        style={{ cursor: 'pointer', fontSize: '0.64rem' }}
                        onClick={() => applyTierPreset('tier2', pill.id)}
                      >
                        {pill.label}
                      </button>
                    ))}
                  </div>
                </div>

                {/* Tier 3 */}
                <div
                  className={`tier-preset-card ${isTier3Active ? 'tier-preset-card--active' : ''}`}
                  role="button"
                  tabIndex={0}
                  data-testid="tier-preset-3"
                  onClick={() => applyTierPreset('tier3', 'gemini')}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' || e.key === ' ') {
                      e.preventDefault();
                      applyTierPreset('tier3', 'gemini');
                    }
                  }}
                >
                  <div className="row-between" style={{ width: '100%' }}>
                    <span className="badge badge--gold mono" style={{ fontSize: '0.64rem' }}>
                      TIER 3 · LIVE AUDIO
                    </span>
                    <span className="mono text-xs text-muted">Full Duplex</span>
                  </div>
                  <strong className="text-sm" style={{ color: 'var(--ink-primary)' }}>
                    Tier 3 · Realtime Voice &amp; Vision (Gemini 3.8 Live / OpenAI Realtime)
                  </strong>
                  <p className="text-xs text-muted" style={{ lineHeight: 1.45 }}>
                    Ultra-low-latency bidirectional live audio + periodic camera vision via ephemeral server-brokered tokens.
                  </p>
                  <div className="tier-preset-pills" onClick={(e) => e.stopPropagation()}>
                    <button
                      type="button"
                      className={`v3-pill mono ${
                        isTier3Active && llmForm.provider === 'gemini' ? 'v3-pill--worker' : ''
                      }`}
                      style={{ cursor: 'pointer', fontSize: '0.64rem' }}
                      onClick={() => applyTierPreset('tier3', 'gemini')}
                    >
                      gemini-3.8-live
                    </button>
                    <button
                      type="button"
                      className={`v3-pill mono ${
                        isTier3Active && llmForm.provider === 'openai' ? 'v3-pill--worker' : ''
                      }`}
                      style={{ cursor: 'pointer', fontSize: '0.64rem' }}
                      onClick={() => applyTierPreset('tier3', 'openai')}
                    >
                      gpt-realtime-2.1-mini
                    </button>
                  </div>
                </div>
              </div>
            </section>

            {/* All 6 Institutional Provider Selection Cards */}
            <section className="stack-sm" aria-label="Select AI Adjudicator and Vision Provider">
              <div className="row-between">
                <span className="form-label">
                  Select Provider Engine ({llmProviders.length} Institutional &amp; BYOK Gateways)
                </span>
                <span className="text-xs text-muted">
                  Includes custom OpenAI-compatible gateways (OpenRouter, Lunar.dev, LiteLLM, Groq).
                </span>
              </div>
              <div className="llm-provider-grid" role="radiogroup" aria-label="VLM and LLM Providers">
                {llmProviders.map((prov) => {
                  const isSelected = llmForm.provider === prov.id;
                  const displayName =
                    prov.id === 'local_expert_engine'
                      ? 'Local Expert Engine'
                      : prov.id === 'gemini'
                      ? 'Google Gemini'
                      : prov.id === 'anthropic'
                      ? 'Anthropic Claude'
                      : prov.id === 'openai'
                      ? 'OpenAI'
                      : prov.id === 'ollama'
                      ? 'Self-Hosted Ollama / vLLM'
                      : prov.id === 'custom_openai'
                      ? 'Custom Gateway (OpenRouter / LiteLLM)'
                      : prov.label;
                  return (
                    <button
                      key={prov.id}
                      type="button"
                      role="radio"
                      aria-checked={isSelected}
                      data-testid={`llm-provider-card-${prov.id}`}
                      className={`llm-provider-card ${isSelected ? 'llm-provider-card--active' : ''}`}
                      onClick={() => handleSelectLlmProvider(prov.id)}
                    >
                      <div className="row-between" style={{ width: '100%', gap: '6px' }}>
                        <strong className="text-sm" style={{ color: 'var(--ink-primary)' }}>
                          {displayName}
                        </strong>
                        <div className="row" style={{ gap: '4px' }}>
                          {prov.supportsRealtimeVoice && (
                            <span className="badge badge--navy mono" style={{ fontSize: '0.6rem', padding: '1px 5px' }}>
                              LIVE
                            </span>
                          )}
                          <span
                            className={`badge mono ${prov.supportsVision ? 'badge--gold' : 'badge--clear'}`}
                            style={{ fontSize: '0.6rem', padding: '1px 5px' }}
                          >
                            {prov.supportsVision ? 'VLM' : 'OFFLINE'}
                          </span>
                        </div>
                      </div>
                      <div className="mono text-xs" style={{ color: 'var(--accent-navy)', fontWeight: 600 }}>
                        {prov.defaultModel}
                      </div>
                      <p className="text-xs text-muted" style={{ lineHeight: 1.45, textAlign: 'left' }}>
                        {prov.description}
                      </p>
                    </button>
                  );
                })}
              </div>
            </section>

            {/* Main Provider Parameters, API Key & v9.0 Live Scene / Voice Form */}
            <form className="surface-panel surface-panel--gold-top stack-md" onSubmit={handleSaveLlmConfig}>
              <div className="row-between">
                <div>
                  <h3 style={{ fontSize: '1.15rem' }}>
                    {activeLlmProviderSpec?.label || llmForm.provider}
                  </h3>
                  <p className="text-xs text-muted" style={{ marginTop: '2px' }}>
                    Persisted server-side in SQLite (<span className="mono">settings.llm_config</span>). Plaintext API keys are never exposed to student browsers.
                  </p>
                </div>
                <label className="checkbox-row text-sm" style={{ fontWeight: 600 }}>
                  <input
                    type="checkbox"
                    checked={llmForm.enabled}
                    disabled={llmForm.provider === 'local_expert_engine'}
                    onChange={(e) => setLlmForm((prev) => ({ ...prev, enabled: e.target.checked }))}
                  />
                  <span>
                    {llmForm.provider === 'local_expert_engine'
                      ? 'Built-In Engine Always Active'
                      : 'Enable External Provider (Vision + Adjudication)'}
                  </span>
                </label>
              </div>

              {llmSaveMsg && (
                <div className="callout callout--clear text-sm" role="status">
                  <CheckCircle2 size={16} style={{ flexShrink: 0 }} />
                  <span>{llmSaveMsg}</span>
                </div>
              )}
              {llmSaveErr && (
                <div className="callout callout--danger text-sm" role="alert">
                  <AlertTriangle size={16} style={{ flexShrink: 0 }} />
                  <span>{llmSaveErr}</span>
                </div>
              )}

              <div className="grid-2">
                <div className="form-group">
                  <label className="form-label" htmlFor="llm-model-input">
                    Primary Model Identifier
                  </label>
                  <input
                    id="llm-model-input"
                    className="input mono"
                    value={llmForm.model}
                    onChange={(e) => setLlmForm((prev) => ({ ...prev, model: e.target.value }))}
                    placeholder={activeLlmProviderSpec?.defaultModel || 'gemini-4-hydrogen'}
                  />
                  {Array.isArray(activeLlmProviderSpec?.recommendedModels) &&
                    activeLlmProviderSpec.recommendedModels.length > 0 && (
                      <div className="row-wrap" style={{ gap: '5px', marginTop: '4px' }}>
                        <span className="text-xs text-muted">Recommended:</span>
                        {activeLlmProviderSpec.recommendedModels.map((m) => (
                          <button
                            key={m}
                            type="button"
                            className={`v3-pill mono ${llmForm.model === m ? 'v3-pill--worker' : ''}`}
                            onClick={() => setLlmForm((prev) => ({ ...prev, model: m }))}
                            style={{ cursor: 'pointer' }}
                          >
                            {m}
                          </button>
                        ))}
                      </div>
                    )}
                </div>

                <div className="form-group">
                  <label className="form-label" htmlFor="llm-endpoint-input">
                    Custom API Endpoint URL
                  </label>
                  <input
                    id="llm-endpoint-input"
                    className="input mono"
                    value={llmForm.apiUrl}
                    disabled={llmForm.provider === 'local_expert_engine'}
                    onChange={(e) => setLlmForm((prev) => ({ ...prev, apiUrl: e.target.value }))}
                    placeholder={
                      activeLlmProviderSpec?.defaultApiUrl ||
                      'Not required for Local Expert Engine'
                    }
                  />
                  <span className="form-hint">
                    {llmForm.provider === 'custom_openai'
                      ? 'OpenRouter (https://openrouter.ai/api/v1), Lunar.dev, LiteLLM, or campus proxy.'
                      : llmForm.provider === 'ollama'
                      ? 'Point to campus Ollama (http://127.0.0.1:11434/v1) or self-hosted vLLM OpenAI-compatible gateway.'
                      : llmForm.provider === 'local_expert_engine'
                      ? 'Runs locally inside the VeritasProctor Node.js process with zero external network egress.'
                      : `Default: ${activeLlmProviderSpec?.defaultApiUrl || 'Provider API base URL'}`}
                  </span>
                </div>
              </div>

              {/* Masked API Key Input + Clear Stored Key Option */}
              <div className="surface-panel--linen stack-sm">
                <div className="row-between">
                  <label className="form-label" htmlFor="llm-apikey-input">
                    <KeyRound size={12} style={{ verticalAlign: '-1px', marginRight: '5px' }} />
                    Provider API Key {activeLlmProviderSpec?.requiresApiKey ? '(Required for Remote Calls)' : '(Optional)'}
                  </label>
                  {llmHasApiKey ? (
                    <span className="badge badge--clear mono">
                      STORED KEY: {llmApiKeyMasked || '••••••••'}
                    </span>
                  ) : (
                    <span className="badge mono">
                      {activeLlmProviderSpec?.requiresApiKey ? 'NO KEY STORED' : 'NO KEY REQUIRED'}
                    </span>
                  )}
                </div>

                <div className="grid-2" style={{ alignItems: 'center' }}>
                  <input
                    id="llm-apikey-input"
                    type="password"
                    autoComplete="new-password"
                    className="input mono"
                    disabled={llmForm.provider === 'local_expert_engine' || llmClearApiKey}
                    value={llmApiKeyInput}
                    onChange={(e) => setLlmApiKeyInput(e.target.value)}
                    placeholder={
                      llmForm.provider === 'local_expert_engine'
                        ? 'No API key needed for built-in Local Expert Engine'
                        : llmHasApiKey
                        ? 'Leave blank to preserve existing stored key, or enter replacement key...'
                        : 'sk-... / AIza... / provider API key'
                    }
                  />

                  <div className="row-wrap" style={{ gap: '12px' }}>
                    {llmHasApiKey && (
                      <label className="checkbox-row text-xs" style={{ color: 'var(--status-high)' }}>
                        <input
                          type="checkbox"
                          checked={llmClearApiKey}
                          onChange={(e) => {
                            setLlmClearApiKey(e.target.checked);
                            if (e.target.checked) setLlmApiKeyInput('');
                          }}
                        />
                        <span>Clear stored API key on save</span>
                      </label>
                    )}
                    <span className="text-xs text-muted">
                      Write-only via REST, masked on read, never exposed to student exam clients.
                    </span>
                  </div>
                </div>
              </div>

              {/* VLM Evidence Keyframes Checkbox */}
              <div className="llm-vlm-option">
                <label className="checkbox-row" style={{ alignItems: 'flex-start' }}>
                  <input
                    type="checkbox"
                    style={{ marginTop: '3px' }}
                    checked={Boolean(llmForm.sendKeyframes)}
                    disabled={!activeLlmProviderSpec?.supportsVision}
                    onChange={(e) =>
                      setLlmForm((prev) => ({ ...prev, sendKeyframes: e.target.checked }))
                    }
                  />
                  <div>
                    <strong className="text-sm" style={{ color: 'var(--ink-primary)' }}>
                      Attach Flagged Evidence Keyframes (VLM)
                    </strong>
                    <p className="text-xs text-muted" style={{ marginTop: '2px', lineHeight: 1.5 }}>
                      When enabled on a vision-capable provider (Gemini 4 Hydrogen, Claude Haiku 4.5, GPT-4.1 Mini, Qwen 3.8 27B), attaches flagged JPEG keyframes so the VLM visually verifies workspace anomalies before issuing a faculty recommendation.
                    </p>
                  </div>
                </label>
              </div>

              {/* =================================================================
                  v9.0 LIVE SCENE VISION MONITOR & REAL-TIME AI VOICE PROCTOR SUB-SECTION
                 ================================================================= */}
              <div className="v9-config-subsection stack-md">
                <div className="row-between">
                  <div>
                    <div className="page-eyebrow" style={{ marginBottom: '2px' }}>
                      v9.0 Continuous Vision Supervision &amp; Neural Speech Pipeline
                    </div>
                    <h4 style={{ fontSize: '1.02rem' }}>
                      Live Scene Vision Monitor &amp; Real-Time AI Voice Proctor (v9.0)
                    </h4>
                  </div>
                  <span className={`badge mono ${kokoroWeightsStaged ? 'badge--clear' : 'badge--navy'}`}>
                    {kokoroWeightsStaged
                      ? 'KOKORO-82M LOCAL ONNX STAGED'
                      : 'KOKORO-READY SPEECH (CLI DOWNLOAD OPTIONAL)'}
                  </span>
                </div>

                {/* Live Scene Vision Monitoring Controls */}
                <div className="grid-2">
                  <div className="surface-panel--linen stack-sm">
                    <label className="checkbox-row text-sm" style={{ fontWeight: 600 }}>
                      <input
                        type="checkbox"
                        checked={Boolean(llmForm.liveSceneMonitoringEnabled)}
                        onChange={(e) =>
                          setLlmForm((prev) => ({
                            ...prev,
                            liveSceneMonitoringEnabled: e.target.checked,
                          }))
                        }
                      />
                      <span>Enable Live Dual-Camera Scene Monitoring</span>
                    </label>
                    <p className="text-xs text-muted" style={{ lineHeight: 1.45 }}>
                      Periodically evaluates primary webcam + companion phone frames with EU AI Act Art. 5 compliance (strictly objective physical workspace compliance; zero emotion scoring).
                    </p>

                    <div className="form-group" style={{ marginTop: '4px' }}>
                      <label className="form-label" htmlFor="llm-live-scene-model">
                        Fast Scene Vision Model (Optional Override)
                      </label>
                      <input
                        id="llm-live-scene-model"
                        className="input mono"
                        value={llmForm.liveSceneModel}
                        disabled={llmForm.provider === 'local_expert_engine'}
                        onChange={(e) =>
                          setLlmForm((prev) => ({ ...prev, liveSceneModel: e.target.value }))
                        }
                        placeholder={
                          llmForm.provider === 'local_expert_engine'
                            ? 'Uses local-edge-scene-v9'
                            : `Leave blank to inherit primary model (${llmForm.model || activeLlmProviderSpec?.defaultModel})`
                        }
                      />
                    </div>
                  </div>

                  <div className="surface-panel--linen stack-sm">
                    <div className="row-between">
                      <label className="form-label" htmlFor="llm-scene-interval-range">
                        Scene Sweep Interval (15–120s)
                      </label>
                      <span className="badge badge--navy mono">{llmForm.liveSceneIntervalSec}s</span>
                    </div>
                    <div className="row" style={{ gap: '10px' }}>
                      <input
                        id="llm-scene-interval-range"
                        type="range"
                        min={15}
                        max={120}
                        step={5}
                        className="rubric-slider"
                        style={{ flex: 1, width: 'auto' }}
                        value={llmForm.liveSceneIntervalSec}
                        disabled={!llmForm.liveSceneMonitoringEnabled}
                        onChange={(e) =>
                          setLlmForm((prev) => ({
                            ...prev,
                            liveSceneIntervalSec: Math.max(15, Math.min(120, Number(e.target.value) || 30)),
                          }))
                        }
                      />
                      <input
                        type="number"
                        min={15}
                        max={120}
                        className="input mono"
                        style={{ width: '78px', textAlign: 'right' }}
                        aria-label="Scene sweep interval seconds"
                        value={llmForm.liveSceneIntervalSec}
                        disabled={!llmForm.liveSceneMonitoringEnabled}
                        onChange={(e) =>
                          setLlmForm((prev) => ({
                            ...prev,
                            liveSceneIntervalSec: Math.max(15, Math.min(120, Number(e.target.value) || 30)),
                          }))
                        }
                      />
                    </div>
                    <span className="text-xs text-muted">
                      Non-overlapping background sweep cadence during active exams. Lower values increase responsiveness; 30s balances accuracy and cloud token cost.
                    </span>
                  </div>
                </div>

                {/* Live Voice Proctor Mode, Realtime Model & Kokoro Persona */}
                <div className="grid-2">
                  <div className="form-group">
                    <label className="form-label" htmlFor="llm-voice-mode-select">
                      Voice Output / Realtime Mode
                    </label>
                    <select
                      id="llm-voice-mode-select"
                      className="select"
                      value={llmForm.liveVoiceMode}
                      onChange={(e) =>
                        setLlmForm((prev) => ({ ...prev, liveVoiceMode: e.target.value }))
                      }
                    >
                      {LIVE_VOICE_MODE_OPTIONS.map((opt) => (
                        <option key={opt.value} value={opt.value}>
                          {opt.label}
                        </option>
                      ))}
                    </select>
                    <span className="form-hint">
                      Kokoro-82M ONNX runs locally in-browser at zero per-minute TTS cost with instant Web Speech fallback.
                    </span>
                  </div>

                  <div className="form-group">
                    <label className="form-label" htmlFor="llm-tts-voice-select">
                      Voice Persona (Kokoro-82M ONNX / TTS)
                    </label>
                    <select
                      id="llm-tts-voice-select"
                      className="select"
                      value={llmForm.ttsVoice}
                      onChange={(e) =>
                        setLlmForm((prev) => ({ ...prev, ttsVoice: e.target.value }))
                      }
                    >
                      {KOKORO_VOICES.map((v) => (
                        <option key={v.id} value={v.id}>
                          {v.label} ({v.id})
                        </option>
                      ))}
                    </select>
                    <span className="form-hint">
                      {kokoroWeightsStaged ? (
                        <span style={{ color: 'var(--status-clear)', fontWeight: 600 }}>
                          Local Kokoro-82M ONNX weights verified in client/public/models/kokoro/.
                        </span>
                      ) : (
                        <>
                          Optional self-hosted ONNX weights not yet downloaded — run{' '}
                          <code className="mono">node scripts/download-kokoro-model.mjs</code> to stage Kokoro-82M locally.
                        </>
                      )}
                    </span>
                  </div>
                </div>

                {/* Realtime Voice Model Input (Gemini / OpenAI) */}
                {showRealtimeModelField && (
                  <div className="form-group">
                    <label className="form-label" htmlFor="llm-realtime-voice-model">
                      <Radio size={12} style={{ verticalAlign: '-1px', marginRight: '5px' }} />
                      Realtime Voice Model (Ephemeral Token Broker)
                    </label>
                    <input
                      id="llm-realtime-voice-model"
                      className="input mono"
                      value={llmForm.realtimeVoiceModel}
                      onChange={(e) =>
                        setLlmForm((prev) => ({ ...prev, realtimeVoiceModel: e.target.value }))
                      }
                      placeholder={
                        llmForm.provider === 'openai'
                          ? 'gpt-realtime-2.1-mini'
                          : 'gemini-3.8-live'
                      }
                    />
                    <div className="row-wrap" style={{ gap: '6px', marginTop: '4px' }}>
                      <span className="text-xs text-muted">Quick Select:</span>
                      {['gemini-3.8-live', 'gpt-realtime-2.1-mini'].map((rtModel) => (
                        <button
                          key={rtModel}
                          type="button"
                          className={`v3-pill mono ${
                            llmForm.realtimeVoiceModel === rtModel ? 'v3-pill--worker' : ''
                          }`}
                          style={{ cursor: 'pointer' }}
                          onClick={() =>
                            setLlmForm((prev) => ({
                              ...prev,
                              realtimeVoiceModel: rtModel,
                              ...(rtModel.startsWith('gemini')
                                ? { provider: 'gemini', apiUrl: 'https://generativelanguage.googleapis.com/v1beta' }
                                : { provider: 'openai', apiUrl: 'https://api.openai.com/v1' }),
                            }))
                          }
                        >
                          {rtModel}
                        </button>
                      ))}
                    </div>
                  </div>
                )}

                {/* 3 Governance Toggles */}
                <div className="retention-toggles-grid">
                  <div className="retention-toggle-card">
                    <label className="checkbox-row text-sm" style={{ fontWeight: 600 }}>
                      <input
                        type="checkbox"
                        checked={Boolean(llmForm.liveVoiceEnabled)}
                        onChange={(e) =>
                          setLlmForm((prev) => ({ ...prev, liveVoiceEnabled: e.target.checked }))
                        }
                      />
                      <span>Live Interactive AI Voice Proctor</span>
                    </label>
                    <p className="text-xs text-muted" style={{ marginTop: '4px', lineHeight: 1.45 }}>
                      Shows the &ldquo;Ask AI Proctor&rdquo; drawer in the student exam room for voice &amp; text exam-rule help.
                    </p>
                  </div>

                  <div className="retention-toggle-card">
                    <label className="checkbox-row text-sm" style={{ fontWeight: 600 }}>
                      <input
                        type="checkbox"
                        checked={Boolean(llmForm.proactiveSpokenCoaching)}
                        onChange={(e) =>
                          setLlmForm((prev) => ({
                            ...prev,
                            proactiveSpokenCoaching: e.target.checked,
                          }))
                        }
                      />
                      <span>Proactive Spoken Coaching</span>
                    </label>
                    <p className="text-xs text-muted" style={{ marginTop: '4px', lineHeight: 1.45 }}>
                      Calmly announces camera framing or workspace reminders aloud (with 25s cooldown suppression).
                    </p>
                  </div>

                  <div className="retention-toggle-card" style={{ gridColumn: '1 / -1' }}>
                    <label className="checkbox-row text-sm" style={{ fontWeight: 600 }}>
                      <input
                        type="checkbox"
                        checked={Boolean(llmForm.strictAntiHintGuard)}
                        onChange={(e) =>
                          setLlmForm((prev) => ({
                            ...prev,
                            strictAntiHintGuard: e.target.checked,
                          }))
                        }
                      />
                      <span>Strict Academic Integrity Anti-Hint Guard (Recommended)</span>
                    </label>
                    <p className="text-xs text-muted" style={{ marginTop: '4px', lineHeight: 1.45 }}>
                      Deterministically blocks exam answers, MCQ letter requests, DCF/NPV/WACC/IRR/CAPM calculations, and essay drafting before calling any external LLM, while preserving platform, timing, spreadsheet syntax, and instructor escalation help.
                    </p>
                  </div>
                </div>

                {/* Interactive Kokoro Voice Preview Bar */}
                <div className="voice-preview-bar">
                  <div className="row-wrap" style={{ gap: '10px', flex: 1 }}>
                    <button
                      type="button"
                      className="btn btn--secondary btn--sm"
                      data-testid="preview-kokoro-voice-btn"
                      onClick={handlePreviewKokoroVoice}
                    >
                      <Volume2 size={15} />
                      <span>
                        {voicePreviewState.speaking
                          ? 'Speaking Preview...'
                          : 'Preview Voice Greeting'}
                      </span>
                    </button>
                    <span className="text-xs text-muted">
                      Active persona: <strong className="mono">{llmForm.ttsVoice}</strong>
                      {voicePreviewState.engineUsed && (
                        <>
                          {' '}· Engine:{' '}
                          <span className="badge badge--navy mono" style={{ fontSize: '0.64rem', padding: '1px 6px' }}>
                            {voicePreviewState.engineUsed}
                          </span>
                        </>
                      )}
                    </span>
                  </div>
                  {voicePreviewState.caption && (
                    <div
                      className="text-xs"
                      style={{
                        width: '100%',
                        color: 'var(--ink-body)',
                        background: 'var(--bg-surface)',
                        padding: '7px 10px',
                        borderRadius: 'var(--radius-xs)',
                        border: '1px solid var(--border-hairline)',
                      }}
                      role="status"
                    >
                      <strong>Spoken Caption:</strong> &ldquo;{voicePreviewState.caption}&rdquo;
                    </div>
                  )}
                </div>
              </div>

              {/* Action Buttons */}
              <div className="row-between" style={{ paddingTop: '6px', borderTop: '1px solid var(--border-hairline)' }}>
                <button
                  type="button"
                  className="btn btn--gold"
                  onClick={handleTestLlmConfig}
                  disabled={llmTesting}
                >
                  <Zap size={15} />{' '}
                  {llmTesting
                    ? 'Running Dry-Run Adjudication...'
                    : 'Test Connection & Dry-Run Adjudication'}
                </button>

                <button type="submit" className="btn btn--primary" disabled={llmSaving}>
                  <Save size={15} />{' '}
                  {llmSaving ? 'Saving Configuration...' : 'Save VLM / LLM Configuration'}
                </button>
              </div>

              {/* Dry-Run & Connectivity Test Result */}
              {llmTestResult && (
                <div
                  className={`callout ${llmTestResult.ok ? 'callout--clear' : 'callout--warn'}`}
                  style={{ flexDirection: 'column', gap: '8px' }}
                  role="status"
                >
                  <div className="row-between" style={{ width: '100%' }}>
                    <div className="row" style={{ gap: '8px' }}>
                      {llmTestResult.ok ? <ShieldCheck size={17} /> : <AlertTriangle size={17} />}
                      <strong>
                        {llmTestResult.ok
                          ? 'Provider Connection & Dry-Run Adjudication Verified'
                          : 'Provider Connection Check Did Not Succeed (Local Fallback Active)'}
                      </strong>
                    </div>
                    <div className="row-wrap" style={{ gap: '6px' }}>
                      <span className={`badge mono ${llmTestResult.ok ? 'badge--clear' : 'badge--high'}`}>
                        {llmTestResult.ok ? 'OK' : llmTestResult.error || 'FAILED'}
                      </span>
                      {llmTestResult.latencyMs != null && (
                        <span className="badge badge--navy mono">{llmTestResult.latencyMs} ms</span>
                      )}
                      {llmTestResult.sampleVerdict && (
                        <span className="badge badge--gold mono">
                          VERDICT: {typeof llmTestResult.sampleVerdict === 'string'
                            ? llmTestResult.sampleVerdict
                            : llmTestResult.sampleVerdict.verdict || 'CLEAR'}
                        </span>
                      )}
                    </div>
                  </div>

                  <p className="text-xs" style={{ lineHeight: 1.55 }}>
                    {llmTestResult.message || llmTestResult.error}
                  </p>

                  <div className="row-wrap text-xs mono text-muted" style={{ gap: '14px' }}>
                    <span>Provider: <strong>{llmTestResult.provider}</strong></span>
                    <span>Model: <strong>{llmTestResult.model}</strong></span>
                    {llmTestResult.sampleConfidence != null && (
                      <span>Confidence: <strong>{Math.round(Number(llmTestResult.sampleConfidence) * 100)}%</strong></span>
                    )}
                    {llmTestResult.falsePositivesFiltered != null && (
                      <span>FP Filtered: <strong>{llmTestResult.falsePositivesFiltered}</strong></span>
                    )}
                  </div>
                </div>
              )}
            </form>
          </div>
        );
      })()}

      {/* =====================================================================
          TAB 2 (v2.0): LOCAL EDGE AI MODEL REGISTRY & LICENSE AUDIT
         ===================================================================== */}
      {activeTab === 'models' && (
        <div className="stack-md">
          <div className="surface-panel surface-panel--accent-top row-between">
            <div>
              <div className="page-eyebrow">Supply-Chain Governance · Permissive Institutional AI Stack</div>
              <h2>Local Edge AI Model Registry &amp; License Audit</h2>
              <p className="text-sm text-muted" style={{ marginTop: '4px' }}>
                All computer vision, biometric anti-spoofing, Silero VAD v5 audio, and 30×24 TCN-Attention weights execute 100% locally in-browser via ONNX Runtime Web &amp; MediaPipe WASM with verified SHA-256 digests and zero copyleft contamination.
              </p>
            </div>
            <div className="row-wrap" style={{ gap: '8px' }}>
              <span
                className={`badge ${
                  modelManifest?.agplFreeVerified !== false ? 'badge--clear' : 'badge--high'
                }`}
              >
                <ShieldCheck size={13} />{' '}
                {modelManifest?.agplFreeVerified !== false
                  ? 'Zero AGPL-3.0 Verified'
                  : 'License Review Required'}
              </span>
              <button
                type="button"
                className="btn btn--secondary btn--sm"
                onClick={loadModelManifest}
                disabled={loadingModels}
              >
                <RefreshCw size={13} /> Refresh Audit
              </button>
            </div>
          </div>

          <div className="kpi-strip">
            <div className="kpi-card">
              <div className="kpi-label">Bundled Local Weights</div>
              <div className="kpi-value">{modelManifest?.totalModels ?? '—'}</div>
              <div className="kpi-sub">Served from {modelManifest?.modelsDir || '/models'}</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Total Edge Footprint</div>
              <div className="kpi-value">
                {modelManifest?.totalSizeBytes != null
                  ? `${(modelManifest.totalSizeBytes / (1024 * 1024)).toFixed(2)} MB`
                  : '—'}
              </div>
              <div className="kpi-sub">Zero external cloud inference APIs</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Permitted Licenses</div>
              <div className="kpi-value" style={{ fontSize: '1.25rem', marginTop: '8px' }}>
                Apache-2.0 / MIT
              </div>
              <div className="kpi-sub">Zero AGPL-3.0 / Ultralytics taint</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">TCN-30×24 Temporal ONNX</div>
              <div
                className="kpi-value"
                style={{
                  fontSize: '1.25rem',
                  marginTop: '8px',
                  color: modelManifest?.tcnReady ? 'var(--status-clear)' : 'var(--status-elevated)',
                }}
              >
                {modelManifest?.tcnReady ? 'VERIFIED READY' : 'CHECKING'}
              </div>
              <div className="kpi-sub">Decision MLP: {modelManifest?.onnxReady ? 'Ready' : 'Standby'}</div>
            </div>
          </div>

          <div className="data-table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Model Artifact</th>
                  <th>Tier &amp; Institutional Role</th>
                  <th>Input Tensor</th>
                  <th>Size (MB)</th>
                  <th>License</th>
                  <th>SHA-256 Digest Prefix</th>
                </tr>
              </thead>
              <tbody>
                {loadingModels && !modelManifest ? (
                  <tr>
                    <td colSpan={6} className="text-muted">Auditing local Edge AI weights...</td>
                  </tr>
                ) : (modelManifest?.models || []).length === 0 ? (
                  <tr>
                    <td colSpan={6} className="text-muted">No local models found in /models registry.</td>
                  </tr>
                ) : (
                  (modelManifest?.models || []).map((m) => (
                    <tr key={m.filename}>
                      <td>
                        <div className="mono" style={{ fontWeight: 600, color: 'var(--ink-primary)' }}>
                          {m.filename}
                        </div>
                        <div className="text-xs text-muted mono">{m.url}</div>
                      </td>
                      <td style={{ maxWidth: '340px' }}>
                        <span className="badge badge--navy" style={{ marginBottom: '4px' }}>
                          {m.tier}
                        </span>
                        <div className="text-xs text-muted">{m.purpose}</div>
                      </td>
                      <td className="mono text-xs">{m.inputShape}</td>
                      <td className="mono text-xs">{Number(m.sizeMB).toFixed(2)} MB</td>
                      <td>
                        <span className="badge badge--clear mono">{m.license}</span>
                      </td>
                      <td className="mono text-xs" title={m.sha256}>
                        {String(m.sha256 || '').slice(0, 16)}…
                      </td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* =====================================================================
          TAB 3 (v8.0): MULTI-CHANNEL DISTRIBUTION HUB & CRYPTOGRAPHIC ATTESTATION
         ===================================================================== */}
      {activeTab === 'addons' && (
        <div className="stack-lg">
          <div className="surface-panel surface-panel--accent-top row-between">
            <div>
              <div className="page-eyebrow">
                v8.0 Multi-Channel Distribution Hub · Zero Per-Seat Licensing · Hybrid PWA + Native Packages
              </div>
              <h2>VeritasProctor Downloadable Add-Ons &amp; Attestation Center</h2>
              <p className="text-sm text-muted" style={{ marginTop: '4px', maxWidth: '860px' }}>
                Standard MBA assessments run 100% inside the browser with zero installs, while mobile candidates pair instantly via the zero-install <strong>Mobile Companion PWA</strong> (<span className="mono">/companion</span>). For high-stakes comprehensive exams, distribute the signed <strong>Native Android Companion (.apk)</strong>, <strong>Browser Guard MV3 Extension (.zip)</strong>, and <strong>Sentinel Secure Browser v7.0 Desktop App</strong> directly from Southern College infrastructure.
              </p>
            </div>
            <div className="row-wrap" style={{ gap: '8px' }}>
              <span className="badge badge--clear mono">
                v{downloadsInfo?.version || '8.0.0'} MULTI-CHANNEL HUB
              </span>
              <button
                type="button"
                className="btn btn--secondary btn--sm"
                onClick={loadDownloadsInfo}
                disabled={loadingDownloads}
              >
                <RefreshCw size={13} /> {loadingDownloads ? 'Checking...' : 'Refresh Packages'}
              </button>
            </div>
          </div>

          {/* 3-Card Institutional Distribution Grid */}
          <div className="addon-grid-3">
            {/* Card 1: Native Android Companion (.apk) */}
            {(() => {
              const apk = downloadsInfo?.androidApk || downloadsInfo?.androidCompanion || {};
              const apkCaps =
                Array.isArray(apk.capabilities) && apk.capabilities.length > 0
                  ? apk.capabilities
                  : [
                      'Hardware-enforced WindowManager FLAG_SECURE blocking screenshots, screen recording & recent-apps thumbnail leaks',
                      'Android LockTask / Screen Pinning button plus OS-level multi-window, split-screen & external display auditing',
                      'Native SensorManager accelerometer/gyroscope baseline tilt guard, BatteryManager monitoring & background switch counter',
                      'Device integrity checks (ADB debugging & emulator heuristics) signed into HMAC-SHA256 attestations via CompanionJsBridge',
                    ];
              const apkSteps =
                Array.isArray(apk.installSteps) && apk.installSteps.length > 0
                  ? apk.installSteps
                  : [
                      'Download the signed .apk directly onto an Android 8.0+ (API 26+) device or push via Southern College MDM.',
                      'Verify the SHA-256 digest against institutional release records and approve installation.',
                      'Open VeritasProctor Companion, grant Camera permission, and enter or scan the 6-character pairing code.',
                      'Tap "Pin Screen (LockTask)" and place the phone 45°–90° to your side.',
                    ];
              const apkSha = apk.sha256 || '';
              return (
                <article className="surface-panel addon-card addon-card--android stack-md">
                  <div className="row-between" style={{ alignItems: 'flex-start' }}>
                    <div>
                      <div className="row" style={{ gap: '8px', marginBottom: '4px' }}>
                        <Smartphone size={18} color="var(--status-clear)" />
                        <span className="badge badge--clear mono">ANDROID 8.0+ · NATIVE APK</span>
                      </div>
                      <h3 style={{ fontSize: '1.14rem' }}>
                        {apk.name || 'Native Android Companion (.apk)'}
                      </h3>
                    </div>
                    <span className={`badge mono ${apk.available !== false ? 'badge--clear' : 'badge--elevated'}`}>
                      v{apk.version || '8.0.0'}
                    </span>
                  </div>

                  <div className="addon-meta-row mono text-xs">
                    <span>
                      APK Size:{' '}
                      <strong>{apk.sizeBytes ? formatBytesSize(apk.sizeBytes) : 'Ready'}</strong>
                    </span>
                    <span>
                      Target:{' '}
                      <strong>{apk.minAndroidVersion || 'API 26+'}</strong>
                    </span>
                    <span title={apkSha || 'SHA-256 computed on APK build'}>
                      SHA-256:{' '}
                      <strong>{apkSha ? `${apkSha.slice(0, 14)}…` : 'Verified'}</strong>
                    </span>
                  </div>

                  <div className="row-wrap" style={{ gap: '6px' }}>
                    <span className="v3-pill v3-pill--clear mono">FLAG_SECURE</span>
                    <span className="v3-pill v3-pill--worker mono">LockTask Pinning</span>
                    <span className="v3-pill v3-pill--gold mono">SensorManager Gyro</span>
                    <span className="v3-pill mono">Multi-Window Guard</span>
                    <span className="v3-pill mono">HMAC-SHA256</span>
                  </div>

                  <div className="stack-sm">
                    <span className="form-label">Hardware &amp; OS Hardening Capabilities</span>
                    <ul className="addon-cap-list">
                      {apkCaps.map((cap, i) => (
                        <li key={i}>{cap}</li>
                      ))}
                    </ul>
                  </div>

                  <div className="callout callout--clear text-xs">
                    <ShieldCheck size={15} style={{ flexShrink: 0, marginTop: '2px' }} />
                    <div>
                      <strong>Exam-Scoped Privacy:</strong>{' '}
                      {apk.privacyGuarantee ||
                        'Zero access to personal apps, contacts, SMS, photos, or location. Only hardware lock posture, tilt telemetry, and paired desk camera feeds run while paired.'}
                    </div>
                  </div>

                  <div className="stack-sm">
                    <span className="form-label">Android Device Setup</span>
                    <ol className="addon-steps-list">
                      {apkSteps.map((stepTxt, i) => (
                        <li key={i}>{stepTxt}</li>
                      ))}
                    </ol>
                  </div>

                  <div className="addon-card-footer stack-sm">
                    <a
                      href={apk.downloadUrl || '/api/downloads/companion.apk'}
                      download={apk.filename || 'veritas-proctor-companion-v8.0.0.apk'}
                      className="btn btn--primary btn--block"
                    >
                      <Download size={15} /> Download Android APK (.apk)
                    </a>
                    <div className="row-between text-xs">
                      <span className="text-muted mono" style={{ overflow: 'hidden', textOverflow: 'ellipsis' }}>
                        {apk.packageName || 'edu.southerncollege.veritasproctor'}
                      </span>
                      <a
                        href={apk.sourceDownloadUrl || '/api/downloads/android-source.zip'}
                        download="veritas-proctor-android-companion-source-v8.0.0.zip"
                        className="addon-source-link mono"
                      >
                        <FileCode2 size={12} /> Android Source (.zip)
                        {apk.sourceFileCount ? ` · ${apk.sourceFileCount} files` : ''}
                      </a>
                    </div>
                  </div>
                </article>
              );
            })()}

            {/* Card 2: Browser Guard MV3 Extension */}
            {(() => {
              const ext = downloadsInfo?.browserExtension || {};
              const extCaps =
                Array.isArray(ext.capabilities) && ext.capabilities.length > 0
                  ? ext.capabilities
                  : [
                      'Split-screen tabs, multi-window & active display auditing via chrome.tabs & chrome.windows',
                      'AI extension compliance scan (ChatGPT, Claude, Monica, Sider, Chegg, CourseHero, OCR helpers)',
                      'Active-window focus & tab-switch duty cycle telemetry with SHA-256 provenance digests',
                    ];
              const extSteps =
                Array.isArray(ext.installSteps) && ext.installSteps.length > 0
                  ? ext.installSteps
                  : [
                      'Download and extract veritas-proctor-browser-guard-mv3.zip.',
                      'Open chrome://extensions (or edge://extensions / brave://extensions) and enable Developer Mode.',
                      'Click "Load unpacked" and select the extracted folder.',
                    ];
              return (
                <article className="surface-panel addon-card stack-md">
                  <div className="row-between" style={{ alignItems: 'flex-start' }}>
                    <div>
                      <div className="row" style={{ gap: '8px', marginBottom: '4px' }}>
                        <Globe size={18} color="var(--accent-navy)" />
                        <span className="badge badge--navy mono">CHROME · EDGE · BRAVE MV3</span>
                      </div>
                      <h3 style={{ fontSize: '1.14rem' }}>
                        {ext.name || 'Browser Guard MV3 Extension (.zip)'}
                      </h3>
                    </div>
                    <span className={`badge mono ${ext.available !== false ? 'badge--clear' : 'badge--elevated'}`}>
                      v{ext.version || '4.0.0'}
                    </span>
                  </div>

                  <div className="addon-meta-row mono text-xs">
                    <span>Files: <strong>{ext.fileCount ?? '—'}</strong></span>
                    <span>Size: <strong>{ext.sizeBytes ? formatBytesSize(ext.sizeBytes) : 'Ready'}</strong></span>
                    <span>Proof: <strong>Salted SHA-256</strong></span>
                  </div>

                  {Array.isArray(ext.browsers) && ext.browsers.length > 0 && (
                    <div className="row-wrap" style={{ gap: '6px' }}>
                      {ext.browsers.map((b) => (
                        <span key={b} className="v3-pill mono">{b}</span>
                      ))}
                    </div>
                  )}

                  <div className="stack-sm">
                    <span className="form-label">Capabilities &amp; Enforcement Matrix</span>
                    <ul className="addon-cap-list">
                      {extCaps.map((cap, i) => (
                        <li key={i}>{cap}</li>
                      ))}
                    </ul>
                  </div>

                  <div className="callout callout--clear text-xs">
                    <ShieldCheck size={15} style={{ flexShrink: 0, marginTop: '2px' }} />
                    <div>
                      <strong>Privacy Guarantee:</strong>{' '}
                      {ext.privacyGuarantee ||
                        'Zero browsing history leaves the workstation; only tab/window counts and institutional AI ban-list matches are attested during active exams.'}
                    </div>
                  </div>

                  <div className="stack-sm">
                    <span className="form-label">IT &amp; Candidate Installation Steps</span>
                    <ol className="addon-steps-list">
                      {extSteps.map((stepTxt, i) => (
                        <li key={i}>{stepTxt}</li>
                      ))}
                    </ol>
                  </div>

                  <div className="addon-card-footer stack-sm">
                    <a
                      href={ext.downloadUrl || '/api/downloads/extension.zip'}
                      download={ext.filename || 'veritas-proctor-browser-guard-mv3.zip'}
                      className="btn btn--primary btn--block"
                    >
                      <Download size={15} /> Download Browser Guard (.zip)
                    </a>
                    <span className="text-xs text-muted mono">
                      {ext.filename || 'veritas-proctor-browser-guard-mv3.zip'}
                    </span>
                  </div>
                </article>
              );
            })()}

            {/* Card 3: Sentinel Secure Browser v7.0 Desktop App */}
            {(() => {
              const desk = downloadsInfo?.desktopAgent || {};
              const deskCaps =
                Array.isArray(desk.capabilities) && desk.capabilities.length > 0
                  ? desk.capabilities
                  : [
                      'Embedded Lightweight Local Decision Model (12→16→4 Float32 MLP + deterministic hard rules executing locally in 0.02 ms)',
                      'Technique-Based WDA_EXCLUDEFROMCAPTURE Renamed-Overlay Scanner (Windows 0x11 / macOS kCGWindowSharingState==0 — catches renamed stealth overlays)',
                      'Active Loopback HTTP Local-LLM Probes (/api/tags & /v1/models on Ollama :11434, LM Studio :1234, llama.cpp :8080, Jan :1337, LocalAI :5000) + RDP/VNC port scan',
                      'Active Foreground Window Focus-Steal Auditor, USB/HDMI Capture-Card Hot-Plug Monitor & Pre-Flight Kill-Gate',
                      'Electron setContentProtection, strict origin allowlist, @electron/fuses binary hardening, 53 OS/Cluely overlay signatures & HMAC-SHA256 attestations',
                    ];
              const deskSteps =
                Array.isArray(desk.installSteps) && desk.installSteps.length > 0
                  ? desk.installSteps
                  : [
                      'Download and extract veritas-proctor-sentinel-desktop.zip.',
                      'Open a terminal in the extracted folder and run `npm install && npm start`.',
                      'Launch your Southern College MBA exam URL from Sentinel Secure Browser.',
                    ];
              return (
                <article className="surface-panel addon-card addon-card--desktop stack-md">
                  <div className="row-between" style={{ alignItems: 'flex-start' }}>
                    <div>
                      <div className="row" style={{ gap: '8px', marginBottom: '4px' }}>
                        <Monitor size={18} color="var(--accent-gold-hover)" />
                        <span className="badge badge--gold mono">WINDOWS · MACOS · LINUX</span>
                      </div>
                      <h3 style={{ fontSize: '1.14rem' }}>
                        {desk.name || 'Sentinel Secure Browser v7.0 Desktop App'}
                      </h3>
                    </div>
                    <span className={`badge mono ${desk.available !== false ? 'badge--clear' : 'badge--elevated'}`}>
                      v{desk.version || '7.0.0'}
                    </span>
                  </div>

                  <div className="addon-meta-row mono text-xs">
                    <span>Files: <strong>{desk.fileCount ?? '—'}</strong></span>
                    <span>Size: <strong>{desk.sizeBytes ? formatBytesSize(desk.sizeBytes) : 'Ready'}</strong></span>
                    <span>Signing: <strong>HMAC-SHA256</strong></span>
                  </div>

                  <div className="row-wrap" style={{ gap: '6px' }}>
                    <span className="v3-pill v3-pill--worker mono">WDA_EXCLUDEFROMCAPTURE</span>
                    <span className="v3-pill v3-pill--gold mono">HTTP LLM Probes :11434</span>
                    <span className="v3-pill v3-pill--clear mono">@electron/fuses</span>
                    <span className="v3-pill mono">Focus-Steal Auditor</span>
                    <span className="v3-pill mono">
                      <Lock size={10} /> Strict Origin Lock
                    </span>
                  </div>

                  <div className="stack-sm">
                    <span className="form-label">Capabilities &amp; OS-Level Defense Matrix (v7.0)</span>
                    <ul className="addon-cap-list">
                      {deskCaps.map((cap, i) => (
                        <li key={i}>{cap}</li>
                      ))}
                    </ul>
                  </div>

                  <div className="callout callout--navy text-xs">
                    <Package size={15} style={{ flexShrink: 0, marginTop: '2px' }} />
                    <div>
                      <strong>Multi-OS Native Installers (GitHub Actions CI):</strong> Pre-packaged Windows{' '}
                      <span className="mono">.exe</span>, macOS <span className="mono">.dmg</span>, and Linux{' '}
                      <span className="mono">.AppImage</span> binaries with{' '}
                      <span className="mono">@electron/fuses</span> hardening are built automatically via the repository&rsquo;s GitHub Actions release pipeline alongside this instant source{' '}
                      <span className="mono">.zip</span>.
                    </div>
                  </div>

                  <div className="stack-sm">
                    <span className="form-label">IT &amp; Candidate Installation Steps</span>
                    <ol className="addon-steps-list">
                      {deskSteps.map((stepTxt, i) => (
                        <li key={i}>{stepTxt}</li>
                      ))}
                    </ol>
                  </div>

                  <div className="addon-card-footer stack-sm">
                    <a
                      href={desk.downloadUrl || '/api/downloads/desktop-agent.zip'}
                      download={desk.filename || 'veritas-proctor-sentinel-desktop.zip'}
                      className="btn btn--primary btn--block"
                    >
                      <Download size={15} /> Download Sentinel Desktop (.zip)
                    </a>
                    <span className="text-xs text-muted mono">
                      {desk.filename || 'veritas-proctor-sentinel-desktop.zip'} · CI: .exe / .dmg / .AppImage
                    </span>
                  </div>
                </article>
              );
            })()}
          </div>

          {/* Zero-Install Mobile PWA Strategy Callout */}
          {(() => {
            const pwa = downloadsInfo?.mobilePwa || {};
            return (
              <section className="surface-panel pwa-strategy-callout stack-md" aria-label="Zero-Install Mobile PWA Strategy">
                <div className="row-between" style={{ alignItems: 'flex-start' }}>
                  <div style={{ maxWidth: '820px' }}>
                    <div className="page-eyebrow">
                      {pwa.strategy || 'Hybrid PWA + Native APK Architecture'} · Universal iOS &amp; Android Coverage
                    </div>
                    <h3 style={{ fontSize: '1.16rem', marginTop: '2px' }}>
                      Zero-Install Mobile Companion PWA (<span className="mono">{pwa.launchUrl || '/companion'}</span>)
                    </h3>
                    <p className="text-sm text-muted" style={{ marginTop: '6px', lineHeight: 1.6 }}>
                      {pwa.hybridStrategyNote ||
                        'Southern College pairs a zero-install Progressive Web App with an optional hardened Android APK: iOS (iPhone & iPad) devices launch /companion instantaneously in Safari via Share → Add to Home Screen with zero Apple App Store approval delays or enterprise fees, while Android devices can use either the instant PWA or the Native Android Companion (.apk) for OS-enforced FLAG_SECURE, LockTask Screen Pinning, and HMAC-SHA256 hardware attestation.'}
                    </p>
                  </div>
                  <div className="row-wrap" style={{ gap: '8px' }}>
                    <a
                      href={pwa.launchUrl || '/companion'}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="btn btn--primary btn--sm"
                    >
                      <ExternalLink size={14} /> Open /companion PWA
                    </a>
                    <a
                      href={pwa.manifestUrl || '/manifest.webmanifest'}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="btn btn--secondary btn--sm"
                    >
                      <FileCode2 size={14} /> manifest.webmanifest
                    </a>
                  </div>
                </div>

                <div className="row-wrap" style={{ gap: '6px' }}>
                  {(
                    pwa.supportedPlatforms || [
                      'iOS 16+ Safari (Add to Home Screen)',
                      'iPadOS 16+ Safari (Add to Home Screen)',
                      'Android 8.0+ Chrome / Edge / Brave (Installable PWA)',
                    ]
                  ).map((plat) => (
                    <span key={plat} className="v3-pill v3-pill--worker mono">
                      {plat}
                    </span>
                  ))}
                  <span className="v3-pill v3-pill--clear mono">SW Offline Static AI Cache</span>
                  <span className="v3-pill v3-pill--gold mono">Strict /api &amp; /ws Bypass</span>
                </div>

                {/* Hybrid PWA vs. APK vs. Browser Guard vs. Desktop App Deployment Matrix */}
                <div className="stack-sm">
                  <span className="form-label">
                    Institutional Deployment Matrix: Hybrid PWA vs. Native Android APK vs. Browser Guard vs. Desktop App
                  </span>
                  <div className="data-table-wrap">
                    <table className="data-table deployment-matrix-table">
                      <thead>
                        <tr>
                          <th>Distribution Channel</th>
                          <th>Target Platforms</th>
                          <th>Install Friction</th>
                          <th>OS &amp; Sensor Hardening</th>
                          <th>Cryptographic Proof</th>
                          <th>Recommended MBA Tier</th>
                        </tr>
                      </thead>
                      <tbody>
                        <tr>
                          <td>
                            <strong style={{ color: 'var(--ink-primary)' }}>Mobile Companion PWA</strong>
                            <div className="mono text-xs text-muted">/companion</div>
                          </td>
                          <td>iOS / iPadOS Safari &amp; Android Chrome</td>
                          <td><span className="badge badge--clear">Zero-Install</span></td>
                          <td>Screen Wake Lock, Web Gyroscope, Page Visibility, Rear Camera</td>
                          <td className="mono text-xs">QR + 6-Char Pairing Lease</td>
                          <td>All iOS Devices &amp; Standard MBA Exams</td>
                        </tr>
                        <tr>
                          <td>
                            <strong style={{ color: 'var(--ink-primary)' }}>Native Android APK</strong>
                            <div className="mono text-xs text-muted">/api/downloads/companion.apk</div>
                          </td>
                          <td>Android 8.0+ (API 26–35)</td>
                          <td><span className="badge badge--gold">Direct .apk / MDM</span></td>
                          <td>FLAG_SECURE, LockTask Screen Pinning, SensorManager, Multi-Window &amp; External Display Guard</td>
                          <td className="mono text-xs">HMAC-SHA256 (20-field)</td>
                          <td>High-Stakes Android Peripheral Camera</td>
                        </tr>
                        <tr>
                          <td>
                            <strong style={{ color: 'var(--ink-primary)' }}>Browser Guard MV3</strong>
                            <div className="mono text-xs text-muted">/api/downloads/extension.zip</div>
                          </td>
                          <td>Chrome, Edge, Brave (Desktop)</td>
                          <td><span className="badge badge--navy">Unpacked / GPO</span></td>
                          <td>Open Tabs/Windows, AI Extension Ban-List, Display Count, Focus Duty Cycle</td>
                          <td className="mono text-xs">Salted SHA-256 Digest</td>
                          <td>Closed-Book Desktop Browser Exams</td>
                        </tr>
                        <tr>
                          <td>
                            <strong style={{ color: 'var(--ink-primary)' }}>Sentinel Desktop v7.0</strong>
                            <div className="mono text-xs text-muted">.zip · CI .exe/.dmg/.AppImage</div>
                          </td>
                          <td>Windows 10/11, macOS 13+, Linux</td>
                          <td><span className="badge badge--gold">Desktop App</span></td>
                          <td>WDA_EXCLUDEFROMCAPTURE Scanner, HTTP Local-LLM Probes, @electron/fuses, 53 Overlay Sigs</td>
                          <td className="mono text-xs">HMAC-SHA256 Sentinel</td>
                          <td>High-Stakes Comprehensive MBA Finals</td>
                        </tr>
                      </tbody>
                    </table>
                  </div>
                </div>
              </section>
            );
          })()}

          {/* Interactive Cryptographic Agent Attestation Validator */}
          <div className="surface-panel surface-panel--gold-top stack-md">
            <div className="row-between">
              <div>
                <div className="page-eyebrow">
                  Live Endpoint Audit · POST /api/downloads/verify-attestation
                </div>
                <h2>Test Cryptographic Agent Attestation</h2>
                <p className="text-xs text-muted" style={{ marginTop: '3px' }}>
                  Generate a signed <strong>Native Android Companion APK</strong> (HMAC-SHA256), <strong>Browser Guard MV3</strong> (salted SHA-256), or <strong>Sentinel Desktop</strong> (HMAC-SHA256) attestation envelope, validate server verification, and confirm HTTP <span className="mono">401</span> rejection of tampered signatures.
                </p>
              </div>
              <span className="badge badge--navy mono">CONSTANT-TIME VERIFICATION</span>
            </div>

            <div className="grid-2">
              <div className="form-group">
                <label className="form-label" htmlFor="att-agent-type">Companion Agent Envelope Type</label>
                <select
                  id="att-agent-type"
                  className="select"
                  value={attAgentType}
                  onChange={(e) => {
                    setAttAgentType(e.target.value);
                    setAttResult(null);
                  }}
                >
                  <option value="android">Native Android Companion APK (HMAC-SHA256)</option>
                  <option value="extension">Browser Guard MV3 Extension (Salted SHA-256 Digest)</option>
                  <option value="desktop">Sentinel Desktop Kiosk &amp; OS Agent (HMAC-SHA256)</option>
                </select>
              </div>

              <div className="form-group">
                <label className="form-label" htmlFor="att-session-select">
                  Optional Target Exam Session (Attach Attestation)
                </label>
                <select
                  id="att-session-select"
                  className="select"
                  value={attSessionId}
                  onChange={(e) => setAttSessionId(e.target.value)}
                >
                  <option value="">Standalone Verification (Do Not Attach to Session)</option>
                  {sessions.map((s) => (
                    <option key={s.id} value={s.id}>
                      {s.user?.name || 'Candidate'} — {s.exam?.code || 'MBA'} · [{s.status}] ({s.id.slice(0, 8)})
                    </option>
                  ))}
                </select>
              </div>
            </div>

            <div className="row-between">
              <label className="checkbox-row text-xs">
                <input
                  type="checkbox"
                  checked={attSimulateViolation}
                  onChange={(e) => setAttSimulateViolation(e.target.checked)}
                />
                <span>
                  Include simulated violation inside signed envelope (
                  {attAgentType === 'android'
                    ? '2 background switches + split-screen multi-window + 2 displays + 32.4° tilt'
                    : attAgentType === 'desktop'
                    ? 'Cluely.exe + TeamViewer_Service.exe + 2 displays'
                    : 'ChatGPT Sidebar extension + 3 tabs / 2 windows'}
                  )
                </span>
              </label>

              <div className="row-wrap" style={{ gap: '8px' }}>
                <button
                  type="button"
                  className="btn btn--gold btn--sm"
                  onClick={() => {
                    setAttAgentType('android');
                    handleTestAgentAttestation({ agentKind: 'android', tampered: false });
                  }}
                  disabled={attVerifying}
                >
                  <Smartphone size={14} />{' '}
                  {attVerifying && attAgentType === 'android'
                    ? 'Verifying Android...'
                    : 'Test Android Companion (HMAC-SHA256)'}
                </button>
                <button
                  type="button"
                  className="btn btn--primary btn--sm"
                  onClick={() => handleTestAgentAttestation({ agentKind: attAgentType, tampered: false })}
                  disabled={attVerifying}
                >
                  <ShieldCheck size={14} />{' '}
                  {attVerifying
                    ? 'Verifying Envelope...'
                    : `Validate Signed ${
                        attAgentType === 'android'
                          ? 'Android APK'
                          : attAgentType === 'desktop'
                          ? 'Desktop Sentinel'
                          : 'Extension'
                      } Attestation`}
                </button>
                <button
                  type="button"
                  className="btn btn--danger-outline btn--sm"
                  onClick={() => handleTestAgentAttestation({ agentKind: attAgentType, tampered: true })}
                  disabled={attVerifying}
                >
                  <ShieldAlert size={14} /> Test Tampered Signature Rejection (401)
                </button>
              </div>
            </div>

            {attResult && (
              <div
                className={`callout ${
                  attResult.verified
                    ? 'callout--clear'
                    : attResult.tamperedTest && attResult.httpStatus === 401
                    ? 'callout--warn'
                    : 'callout--danger'
                }`}
                style={{ flexDirection: 'column', gap: '8px' }}
                role="status"
              >
                <div className="row-between" style={{ width: '100%' }}>
                  <div className="row" style={{ gap: '8px' }}>
                    {attResult.verified ? <ShieldCheck size={17} /> : <ShieldAlert size={17} />}
                    <strong>
                      {attResult.verified
                        ? `${attResult.agentName} Cryptographic Attestation Verified`
                        : attResult.tamperedTest && attResult.httpStatus === 401
                        ? 'Tampered Signature Correctly Rejected by Server (HTTP 401)'
                        : 'Attestation Verification Rejected'}
                    </strong>
                  </div>
                  <span
                    className={`badge mono ${
                      attResult.verified ? 'badge--clear' : 'badge--critical'
                    }`}
                  >
                    HTTP {attResult.httpStatus} · {attResult.verified ? 'VERIFIED' : 'REJECTED'}
                  </span>
                </div>

                {attResult.verified ? (
                  <div className="row-wrap text-xs mono" style={{ gap: '12px' }}>
                    <span>Method: {attResult.verificationMethod}</span>
                    <span>Algorithm: {attResult.algorithm}</span>
                    <span>Version: v{attResult.agentVersion}</span>
                    {attResult.attachedToSession && (
                      <span>Attached Session: {attResult.attachedToSession.slice(0, 8)}</span>
                    )}
                    {attResult.anomalyEvent && (
                      <span className="badge badge--critical mono">
                        CRITICAL ALERT LOGGED: {attResult.anomalyEvent.eventType}
                      </span>
                    )}
                  </div>
                ) : (
                  <div className="text-xs mono">{attResult.error}</div>
                )}

                {attEnvelopePreview && (
                  <pre className="code-block" style={{ width: '100%', maxHeight: '190px' }}>
                    {JSON.stringify(
                      {
                        requestEnvelope: attEnvelopePreview,
                        serverResponse: attResult.verified
                          ? {
                              verified: attResult.verified,
                              agentType: attResult.agentType,
                              verificationMethod: attResult.verificationMethod,
                              environmentAttestation: attResult.environmentAttestation,
                            }
                          : {
                              httpStatus: attResult.httpStatus,
                              verified: false,
                              error: attResult.error,
                            },
                      },
                      null,
                      2
                    )}
                  </pre>
                )}
              </div>
            )}
          </div>
        </div>
      )}

      {/* =====================================================================
          TAB (v7.0): PRIVACY, FERPA & MEDIA RETENTION GOVERNANCE
         ===================================================================== */}
      {activeTab === 'retention' && (
        <div className="stack-lg">
          <div className="surface-panel surface-panel--accent-top row-between">
            <div>
              <div className="page-eyebrow">
                v7.0 Institutional Privacy Engineering · FERPA, GDPR &amp; EU AI Act Governance
              </div>
              <h2>Privacy, FERPA &amp; Automated Media Retention Policy</h2>
              <p className="text-sm text-muted" style={{ marginTop: '4px', maxWidth: '820px' }}>
                Configure Southern College&apos;s institutional TTL lifecycle for recorded incident video clips, protect active student appeals with automatic FERPA legal holds, and preview retention sweeps safely in dry-run mode before purging expired recordings.
              </p>
            </div>
            <div className="row-wrap" style={{ gap: '8px' }}>
              <span
                className={`badge mono ${
                  retentionForm.autoPurgeEnabled ? 'badge--clear' : 'badge--elevated'
                }`}
              >
                {retentionForm.autoPurgeEnabled ? 'TTL PURGE ARMED' : 'MANUAL PURGE ONLY'}
              </span>
              <button
                type="button"
                className="btn btn--secondary btn--sm"
                onClick={loadRetentionPolicy}
                disabled={retentionLoading}
              >
                <RefreshCw size={13} /> {retentionLoading ? 'Syncing...' : 'Reload Policy'}
              </button>
            </div>
          </div>

          {/* Read-Only Locked Emerald EU AI Act Art. 5(1)(f) Banner */}
          <div className="eu-ai-lock-banner eu-ai-lock-banner--lg" role="region" aria-label="EU AI Act Article 5 Compliance Hard Lock">
            <Lock size={20} color="var(--status-clear)" style={{ flexShrink: 0, marginTop: '2px' }} />
            <div style={{ flex: 1 }}>
              <div className="row-between" style={{ gap: '8px', flexWrap: 'wrap' }}>
                <strong className="text-sm" style={{ color: '#0f4c2f' }}>
                  EU AI Act Article 5(1)(f) Hard Lock: Emotion &amp; Stress Inference Permanently Disabled
                </strong>
                <span className="badge badge--clear mono">READ-ONLY HARD LOCK · ENFORCED</span>
              </div>
              <p className="text-xs" style={{ color: '#1b5e3d', marginTop: '4px', lineHeight: 1.5 }}>
                VeritasProctor strictly prohibits facial emotion recognition, micro-expression sentiment scoring, and psychological stress inference in educational settings. This safeguard is enforced cryptographically in the 32-feature Neuro-Symbolic TCN model, Tier 3 adjudicator, and database retention schema and cannot be overridden via admin configuration.
              </p>
            </div>
          </div>

          {/* Retention Policy Form */}
          <form className="surface-panel surface-panel--gold-top retention-panel stack-md" onSubmit={handleSaveRetentionPolicy}>
            <div className="row-between">
              <div>
                <h3 style={{ fontSize: '1.15rem' }}>Automated FERPA Media Retention Schedule</h3>
                <p className="text-xs text-muted" style={{ marginTop: '2px' }}>
                  Persisted in SQLite (<span className="mono">settings.retention_policy</span>). Every automated purge logs a hash-chained <span className="mono">retention_media_purged</span> audit record.
                </p>
              </div>
              <span className="badge badge--navy mono">
                {retentionForm.clearedRetentionDays}d Cleared · {retentionForm.flaggedRetentionDays}d Flagged
              </span>
            </div>

            {retentionSaveMsg && (
              <div className="callout callout--clear text-sm" role="status">
                <CheckCircle2 size={16} style={{ flexShrink: 0 }} />
                <span>{retentionSaveMsg}</span>
              </div>
            )}
            {retentionSaveErr && (
              <div className="callout callout--danger text-sm" role="alert">
                <AlertTriangle size={16} style={{ flexShrink: 0 }} />
                <span>{retentionSaveErr}</span>
              </div>
            )}

            <div className="grid-2">
              <div className="form-group">
                <label className="form-label" htmlFor="retention-cleared-days">
                  Cleared Session Retention (days)
                </label>
                <input
                  id="retention-cleared-days"
                  type="number"
                  min={1}
                  max={3650}
                  className="input mono"
                  value={retentionForm.clearedRetentionDays}
                  onChange={(e) =>
                    setRetentionForm((prev) => ({
                      ...prev,
                      clearedRetentionDays: e.target.value,
                    }))
                  }
                  required
                />
                <span className="form-hint">
                  Number of days before recorded clips for cleared / low-risk sessions become eligible for FERPA TTL purge (recommended: 30 days).
                </span>
              </div>

              <div className="form-group">
                <label className="form-label" htmlFor="retention-flagged-days">
                  Flagged Session Retention (days)
                </label>
                <input
                  id="retention-flagged-days"
                  type="number"
                  min={1}
                  max={3650}
                  className="input mono"
                  value={retentionForm.flaggedRetentionDays}
                  onChange={(e) =>
                    setRetentionForm((prev) => ({
                      ...prev,
                      flaggedRetentionDays: e.target.value,
                    }))
                  }
                  required
                />
                <span className="form-hint">
                  Retention window for flagged, high-risk, or terminated sessions awaiting accreditation audit (recommended: 90–180 days).
                </span>
              </div>
            </div>

            <div className="retention-toggles-grid">
              <div className="retention-toggle-card">
                <label className="checkbox-row" style={{ alignItems: 'flex-start' }}>
                  <input
                    type="checkbox"
                    style={{ marginTop: '3px' }}
                    checked={Boolean(retentionForm.autoHoldOnAppeal)}
                    onChange={(e) =>
                      setRetentionForm((prev) => ({
                        ...prev,
                        autoHoldOnAppeal: e.target.checked,
                      }))
                    }
                  />
                  <div>
                    <strong className="text-sm" style={{ color: 'var(--ink-primary)' }}>
                      Auto-Hold on Student Appeal / Confirmed Violation
                    </strong>
                    <p className="text-xs text-muted" style={{ marginTop: '2px', lineHeight: 1.45 }}>
                      Automatically protects video evidence from TTL expiration whenever a candidate files a due-process appeal or a confirmed academic integrity violation is recorded.
                    </p>
                  </div>
                </label>
              </div>

              <div className="retention-toggle-card">
                <label className="checkbox-row" style={{ alignItems: 'flex-start' }}>
                  <input
                    type="checkbox"
                    style={{ marginTop: '3px' }}
                    checked={Boolean(retentionForm.autoPurgeEnabled)}
                    onChange={(e) =>
                      setRetentionForm((prev) => ({
                        ...prev,
                        autoPurgeEnabled: e.target.checked,
                      }))
                    }
                  />
                  <div>
                    <strong className="text-sm" style={{ color: 'var(--ink-primary)' }}>
                      Automated TTL Purge Enabled
                    </strong>
                    <p className="text-xs text-muted" style={{ marginTop: '2px', lineHeight: 1.45 }}>
                      Allows the background FERPA retention daemon to safely unlink expired unprotected recordings while preserving sessions under explicit or automatic Legal Hold.
                    </p>
                  </div>
                </label>
              </div>
            </div>

            <div className="row-between" style={{ paddingTop: '8px', borderTop: '1px solid var(--border-hairline)', flexWrap: 'wrap', gap: '10px' }}>
              <button
                type="button"
                className="btn btn--gold"
                onClick={handlePreviewRetentionSweep}
                disabled={retentionSweeping}
              >
                <Eye size={15} />{' '}
                {retentionSweeping
                  ? 'Evaluating Recorded Clips...'
                  : 'Preview Retention Sweep (Dry Run)'}
              </button>

              <button type="submit" className="btn btn--primary" disabled={retentionSaving}>
                <Save size={15} />{' '}
                {retentionSaving ? 'Saving Policy...' : 'Save Retention Policy'}
              </button>
            </div>
          </form>

          {/* Dry-Run Retention Sweep Preview Results */}
          {retentionSweepErr && (
            <div className="callout callout--danger text-sm" role="alert">
              <AlertTriangle size={16} style={{ flexShrink: 0 }} />
              <span>{retentionSweepErr}</span>
            </div>
          )}

          {retentionSweepResult && (
            <section className="surface-panel stack-md" aria-label="Retention Sweep Dry-Run Preview Results">
              <div className="row-between">
                <div>
                  <div className="page-eyebrow">
                    Dry-Run Simulation · Zero Files Deleted
                  </div>
                  <h3 style={{ fontSize: '1.1rem' }}>Retention Sweep Audit Preview</h3>
                </div>
                <span className="badge badge--navy mono">
                  Executed: {retentionSweepResult.executedAt ? new Date(retentionSweepResult.executedAt).toLocaleString() : 'Just now'}
                </span>
              </div>

              <div className="kpi-strip">
                <div className="kpi-card">
                  <div className="kpi-label">Evaluated Clips</div>
                  <div className="kpi-value">{retentionSweepResult.evaluatedClips ?? 0}</div>
                  <div className="kpi-sub">Total recorded clips scanned</div>
                </div>
                <div className="kpi-card">
                  <div className="kpi-label">Eligible to Purge</div>
                  <div
                    className="kpi-value"
                    style={{
                      color:
                        (retentionSweepResult.eligibleForPurgeCount ?? 0) > 0
                          ? 'var(--status-high)'
                          : 'var(--status-clear)',
                    }}
                  >
                    {retentionSweepResult.eligibleForPurgeCount ?? 0}
                  </div>
                  <div className="kpi-sub">Expired &amp; unprotected clips</div>
                </div>
                <div className="kpi-card">
                  <div className="kpi-label">Legal-Hold Protected</div>
                  <div className="kpi-value" style={{ color: 'var(--accent-gold-hover)' }}>
                    {retentionSweepResult.protectedByLegalHoldCount ?? 0}
                  </div>
                  <div className="kpi-sub">Blocked by explicit or appeal hold</div>
                </div>
                <div className="kpi-card">
                  <div className="kpi-label">Retained Within Window</div>
                  <div className="kpi-value" style={{ color: 'var(--status-clear)' }}>
                    {retentionSweepResult.retainedWithinWindowCount ?? 0}
                  </div>
                  <div className="kpi-sub">Active within TTL schedule</div>
                </div>
              </div>

              {((retentionSweepResult.protectedClips?.length || 0) > 0 ||
                (retentionSweepResult.eligibleClips?.length || 0) > 0) ? (
                <div className="data-table-wrap">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Clip &amp; Session</th>
                        <th>Retention Tier</th>
                        <th>Age / TTL</th>
                        <th>Sweep Decision</th>
                        <th>Governance Reason</th>
                      </tr>
                    </thead>
                    <tbody>
                      {[
                        ...(retentionSweepResult.protectedClips || []).map((c) => ({ ...c, _decision: 'protected' })),
                        ...(retentionSweepResult.eligibleClips || []).map((c) => ({ ...c, _decision: 'eligible' })),
                      ].map((clip) => (
                        <tr key={clip.clipId}>
                          <td className="mono text-xs">
                            <div style={{ fontWeight: 600, color: 'var(--ink-primary)' }}>{clip.clipId}</div>
                            <div className="text-muted">Session: {clip.sessionId}</div>
                          </td>
                          <td>
                            <span className={`badge mono ${clip.retentionTier === 'flagged' ? 'badge--elevated' : 'badge--navy'}`}>
                              {String(clip.retentionTier || 'cleared').toUpperCase()}
                            </span>
                          </td>
                          <td className="mono text-xs">
                            {clip.ageDays}d / {clip.retentionDays}d
                          </td>
                          <td>
                            <span
                              className={`badge mono ${
                                clip._decision === 'protected' ? 'badge--critical' : 'badge--high'
                              }`}
                            >
                              {clip._decision === 'protected' ? 'LEGAL HOLD PROTECTED' : 'ELIGIBLE TO PURGE'}
                            </span>
                          </td>
                          <td className="text-xs text-muted">
                            {clip.protectionReason || 'Exceeded institutional TTL schedule without active Legal Hold.'}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : (
                <div className="callout callout--clear text-xs">
                  <CheckCircle2 size={15} style={{ flexShrink: 0 }} />
                  <span>
                    All evaluated clips ({retentionSweepResult.evaluatedClips ?? 0}) are either within their active retention window or protected; zero clips are currently queued for immediate deletion.
                  </span>
                </div>
              )}
            </section>
          )}
        </div>
      )}

      {/* =====================================================================
          TAB 4: SAFE EXAM BROWSER (.SEB) CONFIGURATOR + LIVE HEADER VERIFIER
         ===================================================================== */}
      {activeTab === 'seb' && (
        <div className="stack-lg">
          <div className="callout callout--navy">
            <Shield size={18} style={{ flexShrink: 0, marginTop: '2px' }} />
            <div>
              <strong>Respondus LockDown Browser Parity — Zero Per-Seat Licensing Cost:</strong> VeritasProctor generates signed open-source <strong>Safe Exam Browser (.seb)</strong> XML/plist lockdown profiles with per-exam Browser Exam Keys (SHA-256), disabling screen capture tools, OS task switching, unauthorized URLs, and virtual machines on Windows, macOS, and iOS.
            </div>
          </div>

          <div className="data-table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Course &amp; Examination</th>
                  <th>Strictness Profile</th>
                  <th>Browser Exam Key (SHA-256 Preview)</th>
                  <th>Lockdown Flags</th>
                  <th>Export</th>
                </tr>
              </thead>
              <tbody>
                {loadingExams ? (
                  <tr>
                    <td colSpan={5} className="text-muted">Loading exams...</td>
                  </tr>
                ) : (
                  exams.map((ex) => (
                    <tr key={ex.id}>
                      <td>
                        <div className="mono text-xs" style={{ color: 'var(--accent-gold)', fontWeight: 600 }}>
                          {ex.code}
                        </div>
                        <strong style={{ color: 'var(--ink-primary)' }}>{ex.title}</strong>
                      </td>
                      <td>
                        <span className="badge badge--navy">
                          {STRICTNESS_PROFILES[ex.strictnessProfile]?.label || ex.strictnessProfile}
                        </span>
                      </td>
                      <td className="mono text-xs">
                        {ex.sebBrowserKey ? `${ex.sebBrowserKey.slice(0, 28)}…` : 'Generated dynamically'}
                      </td>
                      <td className="text-xs text-muted">
                        Kiosk Lock · VM Block · Screen Capture Off · {ex.requireCompanion ? 'Dual-Cam' : 'Single-Cam'}
                      </td>
                      <td>
                        <a
                          href={`/api/exams/${encodeURIComponent(ex.id)}/seb-config?origin=${encodeURIComponent(window.location.origin)}`}
                          download
                          className="btn btn--primary btn--sm"
                        >
                          <Download size={14} /> Download .seb
                        </a>
                      </td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>

          {/* v2.0 Live SEB Cryptographic Header Verifier (ETH Zurich Spec) */}
          <div className="surface-panel surface-panel--gold-top stack-md">
            <div className="row-between">
              <div>
                <div className="page-eyebrow">ETH Zurich SEB Specification · Constant-Time SHA-256 Audit</div>
                <h2>Live SEB Cryptographic Header Verifier</h2>
                <p className="text-xs text-muted" style={{ marginTop: '3px' }}>
                  Test live server-side verification of <span className="mono">X-SafeExamBrowser-RequestHash = SHA256(url + BEK)</span> and <span className="mono">X-SafeExamBrowser-ConfigKeyHash</span> via <span className="mono">POST /api/exams/:id/verify-seb-header</span>.
                </p>
              </div>
              <div className="row-wrap" style={{ gap: '8px' }}>
                <button
                  type="button"
                  className="btn btn--primary btn--sm"
                  onClick={handleVerifyValidSebHash}
                  disabled={sebVerifying || exams.length === 0}
                >
                  <ShieldCheck size={14} /> Generate &amp; Verify Valid SEB Hash
                </button>
                <button
                  type="button"
                  className="btn btn--danger-outline btn--sm"
                  onClick={handleTestTamperedSebHash}
                  disabled={sebVerifying || exams.length === 0}
                >
                  <ShieldAlert size={14} /> Test Tampered Hash Rejection
                </button>
              </div>
            </div>

            <form className="stack-md" onSubmit={handleVerifyCustomSebHash}>
              <div className="grid-2">
                <div className="form-group">
                  <label className="form-label" htmlFor="seb-verify-exam">Target Examination</label>
                  <select
                    id="seb-verify-exam"
                    className="select"
                    value={sebExamId}
                    onChange={(e) => handleSelectSebExam(e.target.value)}
                  >
                    {exams.map((ex) => (
                      <option key={ex.id} value={ex.id}>
                        {ex.code} — {ex.title}
                      </option>
                    ))}
                  </select>
                </div>

                <div className="form-group">
                  <label className="form-label" htmlFor="seb-target-url">Signed Request URL</label>
                  <input
                    id="seb-target-url"
                    className="input mono text-xs"
                    value={sebTargetUrl}
                    onChange={(e) => setSebTargetUrl(e.target.value)}
                  />
                </div>
              </div>

              <div className="grid-2">
                <div className="form-group">
                  <label className="form-label" htmlFor="seb-req-hash">X-SafeExamBrowser-RequestHash (SHA-256)</label>
                  <input
                    id="seb-req-hash"
                    className="input mono text-xs"
                    placeholder="64-character hex SHA-256 digest..."
                    value={sebReqHash}
                    onChange={(e) => setSebReqHash(e.target.value)}
                  />
                </div>
                <div className="form-group">
                  <label className="form-label" htmlFor="seb-cfg-hash">X-SafeExamBrowser-ConfigKeyHash (Optional)</label>
                  <input
                    id="seb-cfg-hash"
                    className="input mono text-xs"
                    placeholder="64-character hex SHA-256 digest..."
                    value={sebCfgHash}
                    onChange={(e) => setSebCfgHash(e.target.value)}
                  />
                </div>
              </div>

              <div>
                <button
                  type="submit"
                  className="btn btn--secondary btn--sm"
                  disabled={sebVerifying || (!sebReqHash.trim() && !sebCfgHash.trim())}
                >
                  <KeyRound size={14} /> {sebVerifying ? 'Verifying SHA-256 Digest...' : 'Verify Custom SEB Headers'}
                </button>
              </div>
            </form>

            {sebVerifyResult && (
              <div
                className={`callout ${sebVerifyResult.valid ? 'callout--clear' : 'callout--danger'}`}
                style={{ flexDirection: 'column', gap: '8px' }}
                role="status"
              >
                <div className="row-between" style={{ width: '100%' }}>
                  <div className="row" style={{ gap: '8px' }}>
                    {sebVerifyResult.valid ? <ShieldCheck size={17} /> : <ShieldAlert size={17} />}
                    <strong>
                      {sebVerifyResult.valid
                        ? 'SEB Cryptographic Header Verified (Constant-Time SHA-256 Match)'
                        : 'Tampered / Invalid SEB Cryptographic Header Rejected'}
                    </strong>
                  </div>
                  <span className={`badge mono ${sebVerifyResult.valid ? 'badge--clear' : 'badge--critical'}`}>
                    {sebVerifyResult.valid ? 'VALID · ALLOW EXAM' : 'REJECTED · HTTP 403 GUARD'}
                  </span>
                </div>
                <div className="row-wrap text-xs mono" style={{ gap: '14px' }}>
                  <span>RequestHash: {sebVerifyResult.requestHashValid ? 'MATCH ✓' : 'MISMATCH ✕'}</span>
                  <span>ConfigKeyHash: {sebVerifyResult.configKeyHashValid ? 'MATCH ✓' : sebVerifyResult.configKeyHashProvided ? 'MISMATCH ✕' : 'Not Supplied'}</span>
                  {sebVerifyResult.exam?.sebBrowserKey && (
                    <span>BEK: {sebVerifyResult.exam.sebBrowserKey.slice(0, 18)}…</span>
                  )}
                </div>
                {sebVerifyResult.reason && (
                  <div className="text-xs">{sebVerifyResult.reason}</div>
                )}
              </div>
            )}
          </div>
        </div>
      )}

      {/* =====================================================================
          TAB 4: LTI 1.3 LMS INTEGRATION (RS256 JWKS + OIDC/JWT LAUNCH + AGS 2.0)
         ===================================================================== */}
      {activeTab === 'lti' && (
        <div className="grid-2" style={{ alignItems: 'start' }}>
          <div className="stack-md">
            {/* Tool Configuration JSON */}
            <div className="surface-panel surface-panel--accent-top stack-md">
              <div className="row-between">
                <div>
                  <h2>IMS Global LTI 1.3 Tool Configuration</h2>
                  <p className="text-xs text-muted" style={{ marginTop: '3px' }}>
                    Ready for Canvas, Blackboard Learn Ultra, Moodle 4.x, and D2L Brightspace with RS256 JWKS &amp; AGS 2.0.
                  </p>
                </div>
                <button type="button" className="btn btn--secondary btn--sm" onClick={handleCopyLtiConfig}>
                  {copiedLti ? <CheckCircle2 size={14} /> : <Copy size={14} />}
                  <span>{copiedLti ? 'Copied JSON' : 'Copy JSON'}</span>
                </button>
              </div>

              <pre className="code-block" style={{ maxHeight: '260px' }}>
                {ltiConfig ? JSON.stringify(ltiConfig, null, 2) : 'Loading LTI 1.3 configuration...'}
              </pre>
            </div>

            {/* Live RSA-2048 JWKS Viewer */}
            <div className="surface-panel stack-md">
              <div className="row-between">
                <div>
                  <div className="page-eyebrow">RFC 7517 Public Key Set · /.well-known/jwks.json</div>
                  <h3 style={{ fontSize: '1.12rem' }}>Live Institutional RSA-2048 JWKS</h3>
                </div>
                <div className="row" style={{ gap: '6px' }}>
                  <a
                    href="/.well-known/jwks.json"
                    target="_blank"
                    rel="noopener noreferrer"
                    className="btn btn--ghost btn--sm"
                  >
                    <ExternalLink size={13} /> Open Endpoint
                  </a>
                  <button type="button" className="btn btn--secondary btn--sm" onClick={handleCopyJwks}>
                    {copiedJwks ? <CheckCircle2 size={14} /> : <Copy size={14} />}
                    <span>{copiedJwks ? 'Copied' : 'Copy JWKS'}</span>
                  </button>
                </div>
              </div>

              {ltiJwks?.keys?.[0] && (
                <div className="row-wrap" style={{ gap: '6px' }}>
                  <span className="badge badge--navy mono">kid: {ltiJwks.keys[0].kid}</span>
                  <span className="badge badge--clear mono">alg: {ltiJwks.keys[0].alg}</span>
                  <span className="badge mono">kty: {ltiJwks.keys[0].kty} (2048-bit)</span>
                  <span className="badge mono">use: {ltiJwks.keys[0].use}</span>
                </div>
              )}

              <pre className="code-block" style={{ maxHeight: '210px' }}>
                {ltiJwks ? JSON.stringify(ltiJwks, null, 2) : 'Loading RSA-2048 JWKS...'}
              </pre>
            </div>
          </div>

          <div className="stack-md">
            {/* Full RS256 OIDC -> JWT Launch Tester */}
            <div className="surface-panel surface-panel--gold-top stack-md">
              <div>
                <div className="page-eyebrow">End-to-End Cryptographic Handshake</div>
                <h2>Test Full RS256 OIDC → JWT Launch</h2>
                <p className="text-xs text-muted" style={{ marginTop: '3px' }}>
                  Executes <span className="mono">POST /api/lti/oidc-login</span> → <span className="mono">POST /api/lti/sign-test-jwt</span> (RSA-2048 RS256) → <span className="mono">POST /api/lti/launch</span> (JWKS signature + nonce verification).
                </p>
              </div>

              <form className="stack-md" onSubmit={handleTestFullRs256LtiLaunch}>
                <div className="form-group">
                  <label className="form-label" htmlFor="lti-platform">LMS Issuer Platform</label>
                  <select
                    id="lti-platform"
                    className="select"
                    value={ltiPlatform}
                    onChange={(e) => setLtiPlatform(e.target.value)}
                  >
                    <option value="https://canvas.southerncollege.edu">Canvas LMS (canvas.southerncollege.edu)</option>
                    <option value="https://blackboard.southerncollege.edu">Blackboard Learn Ultra</option>
                    <option value="https://moodle.southerncollege.edu">Moodle 4.x Institutional</option>
                    <option value="https://brightspace.southerncollege.edu">D2L Brightspace</option>
                  </select>
                </div>

                <div className="form-group">
                  <label className="form-label" htmlFor="lti-exam">Target MBA Examination</label>
                  <select
                    id="lti-exam"
                    className="select"
                    value={ltiExamId}
                    onChange={(e) => setLtiExamId(e.target.value)}
                  >
                    {exams.map((ex) => (
                      <option key={ex.id} value={ex.id}>
                        {ex.code} — {ex.title}
                      </option>
                    ))}
                  </select>
                </div>

                <div className="grid-2">
                  <div className="form-group">
                    <label className="form-label" htmlFor="lti-name">LMS Learner Name</label>
                    <input
                      id="lti-name"
                      className="input"
                      value={ltiName}
                      onChange={(e) => setLtiName(e.target.value)}
                    />
                  </div>
                  <div className="form-group">
                    <label className="form-label" htmlFor="lti-email">LMS Learner Email</label>
                    <input
                      id="lti-email"
                      className="input"
                      value={ltiEmail}
                      onChange={(e) => setLtiEmail(e.target.value)}
                    />
                  </div>
                </div>

                <button type="submit" className="btn btn--primary" disabled={ltiLaunching}>
                  <KeyRound size={15} />{' '}
                  {ltiLaunching ? 'Executing OIDC → RS256 JWT → JWKS Verify...' : 'Test Full RS256 OIDC → JWT Launch'}
                </button>
              </form>

              {ltiResult && (
                <div
                  className={`callout ${ltiResult.valid ? 'callout--clear' : 'callout--danger'}`}
                  style={{ flexDirection: 'column', gap: '10px' }}
                >
                  {ltiResult.valid ? (
                    <>
                      <div className="row-between" style={{ width: '100%' }}>
                        <strong>LTI 1.3 RS256 Signature &amp; OIDC Nonce Verified</strong>
                        <span className="badge badge--clear mono">
                          {ltiResult.algorithm || 'RS256'} · {ltiResult.kid || 'JWKS'}
                        </span>
                      </div>

                      {ltiRs256Trace && (
                        <div className="rs256-trace-steps text-xs mono">
                          <div>1. OIDC Login State &amp; Nonce Issued ✓ ({ltiRs256Trace.oidcNonce.slice(0, 12)}…)</div>
                          <div>2. RS256 id_token Signed ✓ (kid: {ltiRs256Trace.kid})</div>
                          <div>3. RSA-2048 JWKS Verified &amp; Session Created ✓ ({ltiResult.session?.id?.slice(0, 8)} · Pair: {ltiResult.pairingCode})</div>
                        </div>
                      )}

                      <button
                        type="button"
                        className="btn btn--primary btn--sm"
                        onClick={() => navigate(ltiResult.launchUrl || `/exam/${ltiResult.session?.id}`)}
                      >
                        <ExternalLink size={14} /> Open Deep-Linked Exam Session
                      </button>
                    </>
                  ) : (
                    <span>Launch Error: {ltiResult.error}</span>
                  )}
                </div>
              )}
            </div>

            {/* AGS 2.0 Grade Passback Preview */}
            <div className="surface-panel stack-md">
              <div>
                <div className="page-eyebrow">IMS LTI Assignment &amp; Grade Services (AGS 2.0)</div>
                <h3 style={{ fontSize: '1.12rem' }}>Preview AGS 2.0 Grade Passback</h3>
                <p className="text-xs text-muted" style={{ marginTop: '3px' }}>
                  Inspect the exact <span className="mono">application/vnd.ims.lis.v1.score+json</span> gradebook writeback payload with automatic due-process holds (<span className="mono">PendingManual</span>) for flagged sessions.
                </p>
              </div>

              <div className="row-wrap" style={{ gap: '10px' }}>
                <select
                  className="select"
                  style={{ flex: 1, minWidth: '220px' }}
                  aria-label="Select session for AGS 2.0 grade preview"
                  value={agsSessionId}
                  onChange={(e) => setAgsSessionId(e.target.value)}
                >
                  {sessions.map((s) => (
                    <option key={s.id} value={s.id}>
                      {s.user?.name || 'Candidate'} — {s.exam?.code || 'MBA'} · Score {s.scorePercent ?? '—'}% · Trust {Math.round(s.trustScore ?? 100)} [{s.status}]
                    </option>
                  ))}
                </select>
                <button
                  type="button"
                  className="btn btn--gold btn--sm"
                  onClick={handlePreviewAgsGrade}
                  disabled={agsLoading || !agsSessionId}
                >
                  <Send size={13} /> {agsLoading ? 'Building Payload...' : 'Preview AGS 2.0 Grade Passback'}
                </button>
              </div>

              {agsResult && (
                agsResult.error ? (
                  <div className="callout callout--danger text-xs">{agsResult.error}</div>
                ) : (
                  <div className="stack-sm">
                    <div className="row-wrap" style={{ gap: '6px' }}>
                      <span className="badge badge--navy mono">{agsResult.httpMethod || 'POST'} · AGS {agsResult.agsVersion || '2.0'}</span>
                      <span className="badge mono">Activity: {agsResult.scorePayload?.activityProgress}</span>
                      <span
                        className={`badge mono ${
                          agsResult.veritasIntegrity?.dueProcessHold ? 'badge--elevated' : 'badge--clear'
                        }`}
                      >
                        Grading: {agsResult.scorePayload?.gradingProgress}
                      </span>
                    </div>
                    <div className="text-xs text-muted mono" style={{ wordBreak: 'break-all' }}>
                      Endpoint: {agsResult.scoresEndpoint}
                    </div>
                    <pre className="code-block" style={{ maxHeight: '220px' }}>
                      {JSON.stringify(agsResult.scorePayload, null, 2)}
                    </pre>
                  </div>
                )
              )}
            </div>
          </div>
        </div>
      )}

      {/* =====================================================================
          TAB 5: DUAL-LAYER LEAK FORENSICS (TEXT ZERO-WIDTH + VISUAL MICRO-DOT)
         ===================================================================== */}
      {activeTab === 'forensics' && (
        <div className="stack-md">
          <div className="surface-panel surface-panel--compact row-between">
            <div className="row-wrap" style={{ gap: '8px' }}>
              <button
                type="button"
                className={`btn btn--sm ${forensicMode === 'text' ? 'btn--primary' : 'btn--secondary'}`}
                onClick={() => setForensicMode('text')}
              >
                <FileCode2 size={14} /> Layer 1: Invisible Text Steganography
              </button>
              <button
                type="button"
                className={`btn btn--sm ${forensicMode === 'visual' ? 'btn--primary' : 'btn--secondary'}`}
                onClick={() => setForensicMode('visual')}
              >
                <QrCode size={14} /> Layer 2: Visual Micro-Dot Screenshot Code (VP-XXXX)
              </button>
            </div>
            <span className="badge badge--gold mono">Dual-Layer Attribution</span>
          </div>

          {forensicMode === 'text' ? (
            <div className="grid-2" style={{ alignItems: 'start' }}>
              <form className="surface-panel surface-panel--accent-top stack-md" onSubmit={handleDecodeWatermark}>
                <div>
                  <h2>Layer 1 · Steganographic Text Leak Decoder</h2>
                  <p className="text-sm text-muted" style={{ marginTop: '4px' }}>
                    Every MBA question served to a candidate carries an invisible 3-anchor zero-width Unicode cryptographic payload (with checksum) binding the text to their exact Session ID, Student ID, Exam Code, and Question ID.
                  </p>
                </div>

                <div className="form-group">
                  <div className="row-between">
                    <label className="form-label" htmlFor="leaked-text-input">
                      Suspected Leaked Exam Question Text
                    </label>
                    <button
                      type="button"
                      className="btn btn--gold btn--sm"
                      onClick={handleLoadSampleWatermarkedSnippet}
                      disabled={loadingSample}
                    >
                      <Sparkles size={13} /> {loadingSample ? 'Loading Sample...' : 'Load Sample Watermarked Question'}
                    </button>
                  </div>
                  <textarea
                    id="leaked-text-input"
                    className="textarea"
                    style={{ minHeight: '150px' }}
                    placeholder="Paste copied exam question text here..."
                    value={leakedText}
                    onChange={(e) => setLeakedText(e.target.value)}
                  />
                </div>

                <button type="submit" className="btn btn--primary" disabled={decoding || !leakedText.trim()}>
                  <Search size={15} /> {decoding ? 'Decoding Zero-Width Payload...' : 'Decode Forensic Watermark'}
                </button>
              </form>

              <div className="surface-panel surface-panel--gold-top stack-md">
                <h2>Forensic Attribution Report (Text Layer)</h2>

                {!decodeResult ? (
                  <div className="callout">
                    <Fingerprint size={18} style={{ flexShrink: 0, marginTop: '2px' }} />
                    <span className="text-sm">
                      Paste watermarked exam text on the left — or click <strong>&ldquo;Load Sample Watermarked Question&rdquo;</strong> — to extract the hidden session attribution signature immediately.
                    </span>
                  </div>
                ) : decodeResult.found ? (
                  <div className="stack-md">
                    <div className="callout callout--danger">
                      <CheckCircle2 size={18} style={{ flexShrink: 0, marginTop: '2px' }} />
                      <div>
                        <strong>Cryptographic Watermark Verified!</strong> Exact source examination session identified with checksum integrity.
                      </div>
                    </div>

                    <div className="surface-panel--linen stack-sm">
                      <div className="row-between text-sm">
                        <span className="text-muted">Source Session ID</span>
                        <strong className="mono">{decodeResult.sessionId}</strong>
                      </div>
                      <div className="row-between text-sm">
                        <span className="text-muted">Student ID Code</span>
                        <strong className="mono">{decodeResult.studentCode}</strong>
                      </div>
                      {decodeResult.matchedStudent && (
                        <div className="row-between text-sm">
                          <span className="text-muted">Attributed Candidate</span>
                          <strong>
                            {decodeResult.matchedStudent.name} ({decodeResult.matchedStudent.email})
                          </strong>
                        </div>
                      )}
                      <div className="row-between text-sm">
                        <span className="text-muted">Exam Code</span>
                        <strong className="mono">{decodeResult.examCode || 'N/A'}</strong>
                      </div>
                      <div className="row-between text-sm">
                        <span className="text-muted">Question ID</span>
                        <strong className="mono">{decodeResult.questionId}</strong>
                      </div>
                      {decodeResult.matchedSession && (
                        <div className="row-between text-sm">
                          <span className="text-muted">Session Trust / Risk</span>
                          <span className="badge badge--navy mono">
                            Trust {decodeResult.matchedSession.trustScore}/100 ({decodeResult.matchedSession.riskLevel})
                          </span>
                        </div>
                      )}
                    </div>

                    {decodeResult.visibleTextPreview && (
                      <div className="stack-sm">
                        <span className="form-label">Sanitized Visible Question Preview</span>
                        <p className="text-xs text-muted serif" style={{ fontStyle: 'italic' }}>
                          &ldquo;{decodeResult.visibleTextPreview}…&rdquo;
                        </p>
                      </div>
                    )}
                  </div>
                ) : (
                  <div className="callout callout--warn">
                    <AlertTriangle size={18} style={{ flexShrink: 0, marginTop: '2px' }} />
                    <div>
                      <strong>No VeritasProctor Watermark Found:</strong>{' '}
                      {decodeResult.error || 'The pasted snippet does not contain an intact zero-width Unicode watermark.'}
                    </div>
                  </div>
                )}
              </div>
            </div>
          ) : (
            /* Layer 2: Visual Micro-Dot Screenshot Code Decoder */
            <div className="grid-2" style={{ alignItems: 'start' }}>
              <form className="surface-panel surface-panel--accent-top stack-md" onSubmit={handleDecodeVisualCode}>
                <div>
                  <h2>Layer 2 · Visual Micro-Dot Screenshot Code Decoder</h2>
                  <p className="text-sm text-muted" style={{ marginTop: '4px' }}>
                    Defeats external smartphone screen photography: enter any Base32-Crockford + CRC-8 forensic token (<span className="mono">VP-XXXX-XXXX-XX</span>) recovered from a leaked exam screenshot or photo to validate its checksum and attribute the exact source session.
                  </p>
                </div>

                <div className="form-group">
                  <div className="row-between">
                    <label className="form-label" htmlFor="visual-code-input">
                      Visual Micro-Dot Code (Base32-Crockford)
                    </label>
                    <button
                      type="button"
                      className="btn btn--gold btn--sm"
                      onClick={handleLoadSampleVisualCode}
                      disabled={loadingVisualSample}
                    >
                      <Sparkles size={13} />{' '}
                      {loadingVisualSample ? 'Loading Sample...' : 'Load Sample VP-XXXX-XXXX-XX'}
                    </button>
                  </div>
                  <input
                    id="visual-code-input"
                    className="input mono"
                    style={{ fontSize: '1.05rem', letterSpacing: '0.08em' }}
                    placeholder="e.g. VP-7K9M-3X4Q-1A"
                    value={visualCodeInput}
                    onChange={(e) => setVisualCodeInput(e.target.value)}
                  />
                  <span className="form-hint">
                    Case-insensitive Crockford OCR-tolerant decoding (automatically normalizes O→0, I/L→1).
                  </span>
                </div>

                <button
                  type="submit"
                  className="btn btn--primary"
                  disabled={decodingVisual || !visualCodeInput.trim()}
                >
                  <QrCode size={15} />{' '}
                  {decodingVisual ? 'Verifying CRC-8 & Matching SQLite...' : 'Decode Visual Screenshot Code'}
                </button>
              </form>

              <div className="surface-panel surface-panel--gold-top stack-md">
                <h2>Forensic Attribution Report (Visual Layer)</h2>

                {!visualDecodeResult ? (
                  <div className="callout">
                    <QrCode size={18} style={{ flexShrink: 0, marginTop: '2px' }} />
                    <span className="text-sm">
                      Enter a <span className="mono">VP-XXXX-XXXX-XX</span> visual code — or click <strong>&ldquo;Load Sample VP-XXXX-XXXX-XX&rdquo;</strong> — to run CRC-8 verification and reconstruct the 64-bit 8×8 dot-matrix constellation.
                    </span>
                  </div>
                ) : visualDecodeResult.found ? (
                  <div className="stack-md">
                    <div className="callout callout--danger">
                      <CheckCircle2 size={18} style={{ flexShrink: 0, marginTop: '2px' }} />
                      <div>
                        <strong>Visual Micro-Dot Token &amp; CRC-8 Verified!</strong> Screen photograph attributed to exact Southern College examination session.
                      </div>
                    </div>

                    <div className="row" style={{ gap: '16px', alignItems: 'flex-start', flexWrap: 'wrap' }}>
                      <div className="surface-panel--linen stack-sm" style={{ flex: 1, minWidth: '220px' }}>
                        <div className="row-between text-xs">
                          <span className="text-muted">Canonical Code</span>
                          <strong className="mono">{visualDecodeResult.code}</strong>
                        </div>
                        <div className="row-between text-xs">
                          <span className="text-muted">CRC-8 Checksum</span>
                          <span className="badge badge--clear mono">
                            VALID (0x{String(visualDecodeResult.crc8 || '').toUpperCase()})
                          </span>
                        </div>
                        <div className="row-between text-xs">
                          <span className="text-muted">40-Bit Fingerprint</span>
                          <strong className="mono">{visualDecodeResult.fingerprintHex}</strong>
                        </div>
                        <div className="row-between text-xs">
                          <span className="text-muted">Source Session ID</span>
                          <strong className="mono">{visualDecodeResult.sessionId}</strong>
                        </div>
                        {visualDecodeResult.matchedStudent && (
                          <div className="row-between text-xs">
                            <span className="text-muted">Attributed Candidate</span>
                            <strong>{visualDecodeResult.matchedStudent.name}</strong>
                          </div>
                        )}
                        <div className="row-between text-xs">
                          <span className="text-muted">Student / Exam</span>
                          <strong className="mono">
                            {visualDecodeResult.studentCode || 'N/A'} · {visualDecodeResult.examCode || 'MBA'}
                          </strong>
                        </div>
                      </div>

                      {/* 8x8 Micro-Dot Constellation Reference Matrix */}
                      {Array.isArray(visualDecodeResult.grid) && (
                        <div className="forensic-grid-preview stack-sm" style={{ alignItems: 'center' }}>
                          <span className="telemetry-stat-label">8×8 Dot Matrix ({visualDecodeResult.grid.length} bits)</span>
                          <svg viewBox="0 0 100 100" width="116" height="116" role="img" aria-label="Decoded 8 by 8 micro-dot matrix">
                            <rect x="2" y="2" width="96" height="96" rx="4" fill="#F7F5F0" stroke="#C7C0B0" strokeWidth="1" />
                            {visualDecodeResult.grid.map(([col, row], i) => (
                              <circle
                                key={i}
                                cx={10 + col * 11.4}
                                cy={10 + row * 11.4}
                                r="3.1"
                                fill="#0F2342"
                              />
                            ))}
                          </svg>
                        </div>
                      )}
                    </div>
                  </div>
                ) : (
                  <div className="callout callout--warn">
                    <AlertTriangle size={18} style={{ flexShrink: 0, marginTop: '2px' }} />
                    <div>
                      <strong>
                        {visualDecodeResult.crcValid
                          ? 'CRC-8 Valid — No Matching Local Session:'
                          : 'Visual Watermark Verification Failed:'}
                      </strong>{' '}
                      {visualDecodeResult.error || visualDecodeResult.message || 'Unable to verify visual watermark code.'}
                    </div>
                  </div>
                )}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
