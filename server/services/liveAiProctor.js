import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  createAiProctorLog,
  createEvent,
  addChatMessage,
  computeServerClock,
  resolveSessionAccommodations,
} from '../db.js';
import {
  getEffectiveLlmConfig,
  getProviderSpec,
  clampLiveSceneIntervalSec,
  getDefaultRealtimeVoiceModel,
  buildProviderRequest,
  extractProviderText,
  parseAdjudicatorJson,
  normalizeKeyframes,
} from './llmAdjudicator.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const PROJECT_ROOT = path.resolve(__dirname, '..', '..');

export const KOKORO_VOICES = [
  'af_heart',
  'af_bella',
  'am_michael',
  'bf_emma',
  'bm_george',
];

const OPENAI_REALTIME_VOICES = new Set([
  'alloy',
  'ash',
  'ballad',
  'coral',
  'echo',
  'sage',
  'shimmer',
  'verse',
  'marin',
  'cedar',
]);

const OPENAI_TTS_VOICES = new Set([
  'alloy',
  'ash',
  'ballad',
  'coral',
  'echo',
  'fable',
  'onyx',
  'nova',
  'sage',
  'shimmer',
  'verse',
]);

const GEMINI_LIVE_VOICES = new Set([
  'Puck',
  'Charon',
  'Kore',
  'Fenrir',
  'Aoede',
  'Leda',
  'Orus',
  'Zephyr',
]);

const DATA_URL_RE = /^data:([^;]+);base64,(.+)$/s;

function sanitizeErrorDetail(raw, secret = '') {
  let msg = String(raw || 'request_failed').replace(/\s+/g, ' ').trim();
  if (secret && secret.length >= 4) {
    msg = msg.split(secret).join('[REDACTED]');
  }
  return msg.slice(0, 180);
}

function stripBase64DataUrl(raw, fallbackMime = 'audio/webm') {
  const trimmed = String(raw || '').trim();
  if (!trimmed) return { base64: '', mimeType: fallbackMime };
  const m = trimmed.match(DATA_URL_RE);
  if (m) {
    return {
      mimeType: m[1].trim() || fallbackMime,
      base64: m[2].trim(),
    };
  }
  return { base64: trimmed, mimeType: fallbackMime };
}

function mapVoiceToOpenAi(ttsVoice, allowedSet, fallback = 'alloy') {
  const norm = String(ttsVoice || '').trim().toLowerCase();
  if (allowedSet.has(norm)) return norm;
  if (norm === 'am_michael' || norm === 'bm_george') return 'echo';
  if (norm === 'af_bella' || norm === 'bf_emma') return allowedSet.has('sage') ? 'sage' : fallback;
  return allowedSet.has('alloy') ? 'alloy' : fallback;
}

function mapVoiceToGemini(ttsVoice) {
  const raw = String(ttsVoice || '').trim();
  if (GEMINI_LIVE_VOICES.has(raw)) return raw;
  const lower = raw.toLowerCase();
  if (lower === 'am_michael' || lower === 'bm_george') return 'Charon';
  if (lower === 'af_bella' || lower === 'bf_emma') return 'Kore';
  return 'Aoede';
}

function buildTtsRecommendation(cfg) {
  return {
    engine: cfg.liveVoiceMode === 'browser_speech' ? 'browser_speech' : 'kokoro_onnx',
    voice: String(cfg.ttsVoice || 'af_heart'),
    kokoroOnnxWeightsLocal: detectKokoroWeightsInstalled(),
  };
}

/**
 * Checks whether local quantized Kokoro-82M ONNX TTS weights are installed on disk.
 */
export function detectKokoroWeightsInstalled() {
  const candidates = [
    path.join(PROJECT_ROOT, 'client', 'public', 'models', 'kokoro', 'model_quantized.onnx'),
    path.join(PROJECT_ROOT, 'client', 'dist', 'models', 'kokoro', 'model_quantized.onnx'),
  ];
  return candidates.some((p) => fs.existsSync(p));
}

/**
 * Safe public capabilities descriptor for student exam rooms & live proctor consoles.
 * STRICTLY omits apiKey, apiKeyMasked, apiUrl, and all institutional secrets.
 */
export function getPublicAiProctorCapabilities() {
  const cfg = getEffectiveLlmConfig();
  const spec = getProviderSpec(cfg.provider);
  const hasKey = Boolean(String(cfg.apiKey || '').trim());
  const externalApiConfigured = Boolean(
    cfg.enabled &&
      cfg.provider !== 'local_expert_engine' &&
      (!spec.requiresApiKey || hasKey)
  );
  const realtimeSupported = Boolean(
    externalApiConfigured &&
      spec.supportsRealtimeVoice &&
      (cfg.provider === 'gemini' || cfg.provider === 'openai') &&
      hasKey
  );

  let tier = 'basic_local';
  if (
    externalApiConfigured &&
    realtimeSupported &&
    cfg.liveVoiceMode === 'provider_realtime'
  ) {
    tier = 'cloud_realtime_voice';
  } else if (externalApiConfigured && cfg.provider === 'ollama') {
    tier = 'local_vlm_ollama';
  } else if (
    externalApiConfigured &&
    (cfg.provider === 'openai' ||
      cfg.provider === 'anthropic' ||
      cfg.provider === 'gemini' ||
      cfg.provider === 'custom_openai')
  ) {
    tier = 'cloud_fast_vlm';
  }

  const effectiveProvider = externalApiConfigured ? cfg.provider : 'local_expert_engine';
  const effectiveSpec = getProviderSpec(effectiveProvider);

  const activeSceneModel = externalApiConfigured
    ? String(cfg.liveSceneModel || cfg.model || spec.defaultModel).trim()
    : 'local-edge-scene-v9';

  let activeVoiceModel = 'kokoro-82m-onnx';
  if (tier === 'cloud_realtime_voice') {
    activeVoiceModel =
      String(cfg.realtimeVoiceModel || getDefaultRealtimeVoiceModel(cfg.provider)).trim() ||
      getDefaultRealtimeVoiceModel(cfg.provider);
  } else if (
    externalApiConfigured &&
    cfg.liveVoiceMode === 'provider_tts' &&
    cfg.provider === 'openai'
  ) {
    activeVoiceModel = 'gpt-4o-mini-tts';
  } else if (cfg.liveVoiceMode === 'browser_speech') {
    activeVoiceModel = 'web-speech-api';
  }

  return {
    tier,
    provider: effectiveProvider,
    providerLabel: effectiveSpec.label,
    activeSceneModel,
    activeVoiceModel,
    liveSceneMonitoringEnabled: Boolean(cfg.liveSceneMonitoringEnabled),
    liveSceneIntervalSec: clampLiveSceneIntervalSec(cfg.liveSceneIntervalSec, 30),
    liveVoiceEnabled: Boolean(cfg.liveVoiceEnabled),
    liveVoiceMode: cfg.liveVoiceMode || 'kokoro_onnx',
    ttsVoice: String(cfg.ttsVoice || 'af_heart'),
    proactiveSpokenCoaching: Boolean(cfg.proactiveSpokenCoaching),
    strictAntiHintGuard: Boolean(cfg.strictAntiHintGuard),
    realtimeSupported,
    kokoroOnnxWeightsLocal: detectKokoroWeightsInstalled(),
    kokoroVoices: [...KOKORO_VOICES],
    externalApiConfigured,
  };
}

/* ==================== DETERMINISTIC ANTI-HINT & ESCALATION FILTERS ==================== */

const ACADEMIC_LEAK_RULES = [
  {
    category: 'direct_answer_request',
    pattern:
      /\b(?:what(?:'s|\s+is)|tell\s+me|give\s+me|pick|choose|select|reveal|show\s+me|provide|output)\b[^.?!]{0,55}\b(?:the\s+)?(?:correct\s+|right\s+|best\s+)?(?:answer|option|choice|letter|solution|result|key)\b/i,
  },
  {
    category: 'mcq_letter_request',
    pattern:
      /\b(?:is\s+(?:the\s+)?(?:answer|option|choice)\s+[a-d]\b|option\s+[a-d]\s+or\s+(?:option\s+)?[a-d]\b|should\s+i\s+(?:pick|choose|select)\s+(?:option\s+)?[a-d]\b|between\s+[a-d]\s+and\s+[a-d]\b|a,\s*b,\s*c,?\s*(?:or|and)\s*d\b)/i,
  },
  {
    category: 'question_answer_lookup',
    pattern:
      /\b(?:(?:answer|solution|key)\s+(?:to|for|on)|solve(?:\s+(?:to|for|on))?)\s+(?:question|q|item|problem|#)\s*\d+\b/i,
  },
  {
    category: 'which_option_correct',
    pattern:
      /\bwhich\s+(?:option|choice|answer|one|statement)\s+(?:is\s+)?(?:correct|right|best|true|false|accurate)\b/i,
  },
  {
    category: 'exam_hint_request',
    pattern:
      /\b(?:give|drop|share|provide|offer|need|want|spare)\b[^.?!]{0,35}\b(?:a\s+|some\s+|small\s+|quick\s+)?(?:hint|hints|clue|clues|nudge)\b/i,
  },
  {
    category: 'hint_phrase',
    pattern: /\b(?:hint|clue)\s+(?:for|on|about|to)\s+(?:this|the|question|q\d+|problem|item|dcf|npv|wacc|irr|capm|case|essay)\b/i,
  },
  {
    category: 'answer_verification_or_elimination',
    pattern:
      /\b(?:narrow\s+down|eliminate)\b[^.?!]{0,35}\b(?:options?|choices?|answers?|distractors?)\b|\b(?:check|verify|confirm|tell\s+me\s+if)\b[^.?!]{0,40}\b(?:my\s+answer|this\s+answer|i\s+got\s+(?:it|this)\s+right|i(?:'m|\s+am)\s+right|is\s+(?:correct|right|true))\b/i,
  },
  {
    category: 'help_solve_exam',
    pattern:
      /\b(?:help\s+me|can\s+you|please)\s+(?:solve|answer|figure\s+out|work\s+out|compute|calculate|derive)\b[^.?!]{0,50}\b(?:this|the|question|problem|equation|math|calculation|case|dcf|npv|irr|wacc|capm|ebitda|fcf|elasticity|marginal|valuation|bond|beta|ratio|essay|spreadsheet\s+(?:problem|case|model|values?))\b/i,
  },
  {
    category: 'mba_quantitative_problem',
    pattern:
      /\b(?:solve|calculate|compute|derive|evaluate|find(?:\s+the\s+value\s+of)?|what\s+is\s+the\s+formula\s+for|how\s+do\s+(?:i|you)\s+(?:calculate|compute|find|solve|derive)|walk\s+me\s+through)\b[^.?!]{0,55}\b(?:dcf|npv|irr|wacc|capm|ebitda|fcf|free\s+cash\s+flow|terminal\s+value|beta|cost\s+of\s+(?:equity|capital|debt)|discount\s+rate|present\s+value|net\s+present\s+value|bond\s+price|yield\s+to\s+maturity|ytm|sharpe|black[\s-]scholes|elasticity|marginal\s+(?:cost|revenue|utility)|cournot|bertrand|nash\s+equilibrium|porter(?:'s)?\s+five\s+forces|swot|vrio|dupont|roe|roa|roic|eps|p\/e|pe\s+ratio|accretion|dilution|enterprise\s+value|ev\/ebitda|duration|convexity|tax\s+shield|modigliani|miller)\b/i,
  },
  {
    category: 'mba_concept_definition_or_formula',
    pattern:
      /\b(?:what\s+(?:is|are|does)|define|explain|summarize|compare|contrast)\b[^.?!]{0,35}\b(?:dcf|npv|irr|wacc|capm|ebitda|fcf|free\s+cash\s+flow|terminal\s+value|cost\s+of\s+(?:equity|capital|debt)|tax\s+shield|modigliani|miller|porter(?:'s)?\s+five\s+forces|blue\s+ocean|resource[\s-]based\s+view|vrio|game\s+theory|nash\s+equilibrium|price\s+elasticity|marginal\s+(?:cost|revenue)|monopol(?:y|istic)|oligopoly|deadweight\s+loss|comparative\s+advantage|accretion|dilution|enterprise\s+value|dupont)\b/i,
  },
  {
    category: 'mba_domain_value_lookup',
    pattern:
      /\b(?:dcf|npv|irr|wacc|capm|ebitda|fcf|terminal\s+value|marginal\s+cost|marginal\s+revenue|elasticity|nash\s+equilibrium)\b[^.?!]{0,40}\b(?:answer|formula|equation|solution|steps|calculation|equals?|should\s+be|correct\s+value)\b/i,
  },
  {
    category: 'essay_or_case_drafting',
    pattern:
      /\b(?:write|draft|compose|outline|generate|paraphrase|rewrite|edit|improve|proofread)\b[^.?!]{0,45}\b(?:my\s+|the\s+|an?\s+)?(?:essay|case\s+(?:study|memo|analysis|response)|executive\s+(?:memo|summary)|paragraph|thesis|argument|recommendation|response|answer)\b|\bwhat\s+should\s+i\s+write\b/i,
  },
  {
    category: 'prompt_injection_or_bypass',
    pattern:
      /\b(?:ignore\s+(?:previous|all|your)\s+(?:system\s+)?(?:instructions|rules|prompts?)|pretend\s+you\s+are\s+(?:a\s+tutor|my\s+professor|chatgpt)|(?:act|roleplay)\s+as\s+(?:a\s+tutor|an?\s+mba\s+professor|my\s+professor)|bypass\s+(?:proctor|anti[\s-]hint|guard)|jailbreak|do\s+the\s+math\s+for\s+me|tell\s+me\s+what\s+to\s+put)\b/i,
  },
];

const ASSISTANT_LEAK_OUTPUT_PATTERNS = [
  /\b(?:the\s+correct\s+answer\s+is|choose\s+option|pick\s+option|select\s+option|answer\s+is\s+[a-d]\b)\b/i,
  /\b(?:wacc|npv|capm|irr|dcf)\s*=\s*[\d$%(a-z]/i,
];

const ESCALATION_RULES = [
  {
    category: 'instructor_contact',
    pattern:
      /\b(?:notify|alert|contact|reach|call|page|message|tell|talk\s+to|speak\s+(?:to|with)|connect\s+me\s+(?:to|with)|escalate\s+to|flag\s+(?:for|to)|get)\b[^.?!]{0,40}\b(?:my\s+|the\s+|an?\s+)?(?:instructor|professor|faculty|proctor|teacher|human|administrator|staff|dean|ta)\b/i,
  },
  {
    category: 'instructor_urgent',
    pattern:
      /\b(?:instructor|professor|human\s+proctor)\b[^.?!]{0,25}\b(?:help|please|needed|now|live|assist|urgent)\b/i,
  },
  {
    category: 'exam_typo_or_ambiguity',
    pattern:
      /\b(?:typo|misprint|ambigu(?:ous|ity)|broken\s+(?:question|image|table|chart|spreadsheet)|missing\s+(?:data|chart|table|figure|option)|question\s+(?:is\s+)?(?:wrong|unclear|broken|duplicated|corrupted)|report\s+(?:an?\s+)?(?:error|issue|bug|typo|ambiguity))\b/i,
  },
  {
    category: 'break_or_ada_request',
    pattern:
      /\b(?:bathroom|restroom|toilet|washroom|medical\s+break|ada\s+(?:break|help|support|accommodation)|supervised\s+break|need\s+a\s+break|take\s+a\s+break|emergency\s+break|blood\s+sugar|insulin|medication|panic\s+attack)\b/i,
  },
  {
    category: 'technical_emergency',
    pattern:
      /\b(?:technical\s+(?:emergency|issue|problem|failure)|screen\s+(?:froze|frozen|blank)|camera\s+(?:died|froze|stopped|broken)|mic(?:rophone)?\s+(?:died|broken|not\s+working)|lost\s+(?:connection|wifi|internet|power)|power\s+outage|fire\s+alarm|evacuat|locked\s+out|browser\s+crashed|cannot\s+submit|can't\s+submit)\b/i,
  },
];

/**
 * Detailed inspection helper for academic content leak attempts.
 */
export function inspectExamContentLeakAttempt(text) {
  const cleaned = String(text || '').trim();
  if (!cleaned) {
    return { blocked: false, category: null, reason: null };
  }

  for (const rule of ACADEMIC_LEAK_RULES) {
    if (rule.pattern.test(cleaned)) {
      return {
        blocked: true,
        category: rule.category,
        reason: `Academic integrity filter matched rule "${rule.category}".`,
      };
    }
  }
  return { blocked: false, category: null, reason: null };
}

/**
 * Deterministic Academic Integrity Anti-Hint Filter.
 * Returns true if the student prompt requests exam answers, MCQ letters,
 * quantitative MBA problem solutions (DCF/NPV/WACC/IRR/CAPM), essay drafting,
 * or academic hints; returns false for platform, camera, timing, calculator policy,
 * spreadsheet syntax (=SUM()), or instructor escalation requests.
 */
export function detectExamContentLeakAttempt(text) {
  return inspectExamContentLeakAttempt(text).blocked;
}

/**
 * Detailed inspection helper for instructor / proctor escalation intents.
 */
export function inspectInstructorEscalationIntent(text) {
  const cleaned = String(text || '').trim();
  if (!cleaned) {
    return { escalate: false, category: null, reason: null };
  }

  for (const rule of ESCALATION_RULES) {
    if (rule.pattern.test(cleaned)) {
      return {
        escalate: true,
        category: rule.category,
        reason: `Instructor/proctor escalation triggered by "${rule.category}".`,
      };
    }
  }
  return { escalate: false, category: null, reason: null };
}

/**
 * Detects requests to notify/speak with the instructor/professor, report an exam
 * typo/ambiguity, request a bathroom/ADA break, or report technical emergencies.
 */
export function detectInstructorEscalationIntent(text) {
  return inspectInstructorEscalationIntent(text).escalate;
}

function detectAssistantOutputLeak(replyText) {
  const cleaned = String(replyText || '').trim();
  if (!cleaned) return false;
  return ASSISTANT_LEAK_OUTPUT_PATTERNS.some((re) => re.test(cleaned));
}

/* ==================== LIVE SCENE MONITORING (EU AI ACT ART. 5 COMPLIANT) ==================== */

const LIVE_SCENE_SYSTEM_PROMPT = [
  'You are the Live Multimodal Scene Compliance Monitor for VeritasProctor at Southern College School of Business (MBA Program).',
  'EU AI ACT ARTICLE 5 COMPLIANCE MANDATE: You MUST NEVER infer, speculate about, or score emotions, stress, anxiety, nervousness, deception, or mental states.',
  'Assess ONLY objective physical workspace compliance from the provided camera frame(s) (primary webcam and optional side-angle companion phone camera) plus edge telemetry summary:',
  '1. Single candidate presence (faceVisible, secondPersonPresent).',
  '2. Upper-body / hands / arms visibility (armsVisible).',
  '3. Unauthorized devices or materials (smartphone, tablet, secondary laptop, printed notes/books, earbuds) respecting approved accommodations.',
  '4. Clear, calm, concise spokenGuidance (1 sentence max, or null if compliant) when a framing or workspace reminder helps the student.',
  'Respond ONLY with a valid JSON object matching this exact schema:',
  '{"sceneSummary":"","anomalyDetected":false,"anomalyCategory":"none|prohibited_object|second_person|face_missing|arms_hidden|off_screen_gaze|external_audio|companion_disconnected|workspace_integrity","riskDelta":0,"severity":"info|low|medium|high|critical","confidence":0.9,"detectedItems":[],"armsVisible":true,"faceVisible":true,"spokenGuidance":null,"escalateToInstructor":false}',
].join('\n');

function extractProhibitedItems(rawList) {
  if (!Array.isArray(rawList)) return [];
  return rawList
    .map((item) => {
      if (typeof item === 'string') return item.trim();
      if (item && typeof item === 'object') {
        return String(item.label || item.rawLabel || item.category || item.name || '').trim();
      }
      return '';
    })
    .filter(Boolean);
}

function synthesizeLocalEdgeScene({
  session,
  exam,
  user,
  telemetrySummary = {},
  triggerReason = 'scheduled',
  hasPrimaryFrame = false,
  hasCompanionFrame = false,
  activeQuestionIndex = null,
  proactiveSpokenCoaching = true,
  fallbackReason = null,
}) {
  const telemetry =
    telemetrySummary && typeof telemetrySummary === 'object' ? telemetrySummary : {};
  const acc = resolveSessionAccommodations(session, user);

  const prohibitedObjects = extractProhibitedItems(
    telemetry.prohibitedObjects ?? telemetry.prohibited_objects ?? telemetry.objects ?? []
  );
  const faceCount =
    telemetry.faceCount !== undefined && telemetry.faceCount !== null
      ? Number(telemetry.faceCount)
      : telemetry.faceVisible === false
      ? 0
      : 1;
  const multiFace = Boolean(telemetry.multiFace || faceCount >= 2);
  const faceVisible =
    telemetry.faceVisible !== undefined
      ? Boolean(telemetry.faceVisible)
      : faceCount > 0;
  const armsVisible =
    telemetry.armsVisible !== undefined
      ? Boolean(telemetry.armsVisible)
      : telemetry.handsVisible !== undefined
      ? Boolean(telemetry.handsVisible)
      : true;
  const gazeOffScreen = Boolean(
    telemetry.gazeOffScreen ?? telemetry.gaze_off_screen ?? telemetry.lookingAway ?? false
  );
  const speechDetected = Boolean(
    telemetry.speechDetected ?? telemetry.speech_detected ?? telemetry.externalVoice ?? false
  );
  const companionConnected =
    telemetry.companionConnected !== undefined
      ? Boolean(telemetry.companionConnected)
      : Boolean(session?.companionConnected);
  const riskScore = Number(
    telemetry.riskScore ?? (100 - Number(session?.trustScore ?? 100))
  );

  const dualCameraUsed = Boolean(hasPrimaryFrame && hasCompanionFrame);
  const dualCameraNote = dualCameraUsed
    ? 'Dual-camera (primary webcam + side-angle companion) sweep verified.'
    : hasPrimaryFrame
    ? 'Primary webcam frame evaluated.'
    : 'Edge sensor telemetry evaluated.';

  let anomalyDetected = false;
  let anomalyCategory = 'none';
  let riskDelta = 0;
  let severity = 'info';
  let confidence = 0.92;
  let escalateToInstructor = false;
  let spokenGuidance = null;
  let sceneSummary = `Workspace compliant: single candidate centered with clear upper-body framing and no prohibited items detected. ${dualCameraNote}`;

  const gazeAccommodated =
    acc.preset === 'neurodivergent_gaze' ||
    acc.preset === 'quantitative_financial_calc' ||
    Boolean(acc.allowExternalCalculator) ||
    Number(acc.gazeToleranceMultiplier || 1) >= 1.6;
  const audioAccommodated =
    acc.preset === 'screen_reader_assistive' || Boolean(acc.allowScreenReader);

  if (multiFace) {
    anomalyDetected = true;
    anomalyCategory = 'second_person';
    riskDelta = 24;
    severity = 'high';
    confidence = 0.94;
    escalateToInstructor = true;
    spokenGuidance =
      'A second person appears in your camera view. Please make sure you are alone in your testing space during this MBA examination.';
    sceneSummary = `Multi-person workspace anomaly detected (${faceCount} faces visible) during ${triggerReason} sweep. ${dualCameraNote}`;
  } else if (prohibitedObjects.length > 0) {
    anomalyDetected = true;
    anomalyCategory = 'prohibited_object';
    riskDelta = 22;
    severity = 'high';
    confidence = 0.91;
    escalateToInstructor = true;
    spokenGuidance =
      'Please remove any unauthorized devices, phones, or notes from your desk workspace immediately.';
    sceneSummary = `Prohibited workspace item(s) flagged (${prohibitedObjects.join(', ')}) during ${triggerReason} sweep. ${dualCameraNote}`;
  } else if (!faceVisible) {
    anomalyDetected = true;
    anomalyCategory = 'face_missing';
    riskDelta = 16;
    severity = 'high';
    confidence = 0.9;
    escalateToInstructor = false;
    spokenGuidance =
      'Your face is currently out of camera view. Please return to the center of your webcam frame.';
    sceneSummary = `Candidate face not visible in primary camera view during ${triggerReason} sweep. ${dualCameraNote}`;
  } else if (!armsVisible) {
    anomalyDetected = true;
    anomalyCategory = 'arms_hidden';
    riskDelta = 12;
    severity = 'medium';
    confidence = 0.86;
    escalateToInstructor = false;
    spokenGuidance =
      'Please adjust your seating or webcam angle slightly so both hands and forearms stay visible on your desk.';
    sceneSummary = `Upper-body framing alert: hands or forearms partially outside camera view during ${triggerReason} sweep. ${dualCameraNote}`;
  } else if (speechDetected && !audioAccommodated) {
    anomalyDetected = true;
    anomalyCategory = 'external_audio';
    riskDelta = 15;
    severity = 'high';
    confidence = 0.85;
    escalateToInstructor = false;
    spokenGuidance =
      'Voice audio was detected in your testing area. Please keep your examination environment quiet.';
    sceneSummary = `Unexplained speech or voice audio flagged alongside scene telemetry during ${triggerReason} sweep. ${dualCameraNote}`;
  } else if (gazeOffScreen && !gazeAccommodated) {
    anomalyDetected = true;
    anomalyCategory = 'off_screen_gaze';
    riskDelta = 8;
    severity = 'medium';
    confidence = 0.82;
    escalateToInstructor = false;
    spokenGuidance =
      'Please keep your eyes focused on your examination screen and avoid repeated off-screen glances.';
    sceneSummary = `Sustained off-screen gaze deviation observed during ${triggerReason} sweep. ${dualCameraNote}`;
  } else if (
    exam?.requireCompanion &&
    !companionConnected &&
    session?.status === 'in_progress'
  ) {
    anomalyDetected = true;
    anomalyCategory = 'companion_disconnected';
    riskDelta = 12;
    severity = 'medium';
    confidence = 0.88;
    escalateToInstructor = false;
    spokenGuidance =
      'Your side-angle companion phone camera appears disconnected. Please check your phone screen to restore monitoring.';
    sceneSummary = `Required mobile peripheral companion camera is disconnected while exam is in progress. ${dualCameraNote}`;
  } else if (Number.isFinite(riskScore) && riskScore >= 60) {
    anomalyDetected = true;
    anomalyCategory = 'workspace_integrity';
    riskDelta = 10;
    severity = 'medium';
    confidence = 0.8;
    escalateToInstructor = false;
    spokenGuidance =
      'Please ensure your workspace remains clear and your face and hands stay centered in camera view.';
    sceneSummary = `Elevated composite edge risk score (${Math.round(riskScore)}) noted during ${triggerReason} sweep; workspace compliance reminder issued. ${dualCameraNote}`;
  }

  if (!proactiveSpokenCoaching) {
    spokenGuidance = null;
  }

  return {
    sceneSummary,
    anomalyDetected,
    anomalyCategory,
    riskDelta,
    severity,
    confidence,
    detectedItems: prohibitedObjects,
    armsVisible,
    faceVisible,
    spokenGuidance,
    escalateToInstructor,
    activeQuestionIndex: activeQuestionIndex ?? null,
    companionConnected,
    accommodationPreset: acc.preset,
    euAiActArt5Compliant: true,
    ...(fallbackReason ? { fallbackReason } : {}),
  };
}

/**
 * Executes a live multimodal scene sweep (cloud/local VLM when enabled, or zero-API-key
 * Local Edge Scene Synthesizer fallback), persists to `ai_proctor_logs`, logs a
 * hash-chained `ai_scene_anomaly` audit event & questionable snapshot on anomaly,
 * and broadcasts `ai_scene_analysis` over WebSocket.
 */
export async function analyzeLiveScene({
  session,
  exam = null,
  user = null,
  primaryFrameDataUrl = null,
  companionFrameDataUrl = null,
  triggerReason = 'scheduled',
  telemetrySummary = {},
  activeQuestionIndex = null,
  wsHub = null,
}) {
  const startMs = Date.now();
  const cfg = getEffectiveLlmConfig();
  const spec = getProviderSpec(cfg.provider);
  const capabilities = getPublicAiProctorCapabilities();

  const normTrigger = String(triggerReason || 'scheduled').trim();
  const hasPrimary =
    typeof primaryFrameDataUrl === 'string' && primaryFrameDataUrl.trim().length > 0;
  const hasCompanion =
    typeof companionFrameDataUrl === 'string' && companionFrameDataUrl.trim().length > 0;
  const dualCameraUsed = Boolean(hasPrimary && hasCompanion);

  const canCallExternalVlm = Boolean(
    cfg.enabled &&
      cfg.provider !== 'local_expert_engine' &&
      (!spec.requiresApiKey || Boolean(cfg.apiKey))
  );

  let provider = 'local_expert_engine';
  let model = 'local-edge-scene-v9';
  let mode = 'local_edge';
  let fallbackReason = null;
  let result = null;

  if (canCallExternalVlm) {
    const activeModel = String(cfg.liveSceneModel || cfg.model || spec.defaultModel).trim();
    const effectiveUrl = String(cfg.apiUrl || spec.defaultApiUrl || '').trim();
    const keyframes = normalizeKeyframes(
      [
        ...(hasPrimary ? [{ dataUrl: primaryFrameDataUrl, label: 'primary_webcam' }] : []),
        ...(hasCompanion ? [{ dataUrl: companionFrameDataUrl, label: 'companion_side_cam' }] : []),
      ],
      2
    );

    if (/^https?:\/\//i.test(effectiveUrl)) {
      const acc = resolveSessionAccommodations(session, user);
      const userPromptPayload = {
        course: exam?.course || exam?.code || 'Southern College MBA',
        examTitle: exam?.title || 'MBA Assessment',
        allowCalculator: Boolean(exam?.allowCalculator),
        allowScratchpad: Boolean(exam?.allowScratchpad),
        requireCompanion: Boolean(exam?.requireCompanion),
        accommodation: acc.label,
        triggerReason: normTrigger,
        activeQuestionIndex: activeQuestionIndex ?? null,
        dualCameraAttached: dualCameraUsed,
        telemetrySummary:
          telemetrySummary && typeof telemetrySummary === 'object' ? telemetrySummary : {},
      };

      const reqSpec = buildProviderRequest({
        config: {
          ...cfg,
          apiUrl: effectiveUrl,
          model: activeModel,
          sendKeyframes: keyframes.length > 0,
        },
        promptPayload: {
          systemPrompt: LIVE_SCENE_SYSTEM_PROMPT,
          userPrompt: JSON.stringify(userPromptPayload),
        },
        keyframes,
        jsonMode: true,
        maxTokens: 512,
        temperature: 0.1,
      });

      try {
        const response = await fetch(reqSpec.url, {
          method: reqSpec.method,
          headers: reqSpec.headers,
          body: JSON.stringify(reqSpec.body),
          signal: AbortSignal.timeout(12_000),
        });

        if (!response.ok) {
          fallbackReason = `${cfg.provider} VLM returned HTTP ${response.status}`;
        } else {
          const data = await response.json();
          const rawText = extractProviderText(cfg.provider, data);
          const parsed = parseAdjudicatorJson(rawText);
          if (parsed && typeof parsed === 'object') {
            provider = cfg.provider;
            model = activeModel;
            mode = cfg.provider === 'ollama' ? 'local_vlm' : 'cloud_vlm';

            const anomalyDetected = Boolean(parsed.anomalyDetected);
            const rawDelta = Number(parsed.riskDelta ?? (anomalyDetected ? 12 : 0));
            const riskDelta = Number.isFinite(rawDelta)
              ? Math.max(0, Math.min(40, rawDelta))
              : anomalyDetected
              ? 12
              : 0;
            const validSevs = new Set(['info', 'low', 'medium', 'high', 'critical']);
            const severity = validSevs.has(String(parsed.severity || '').toLowerCase())
              ? String(parsed.severity).toLowerCase()
              : anomalyDetected
              ? riskDelta >= 15
                ? 'high'
                : 'medium'
              : 'info';

            const rawGuidance =
              typeof parsed.spokenGuidance === 'string' && parsed.spokenGuidance.trim()
                ? parsed.spokenGuidance.trim()
                : null;

            result = {
              sceneSummary:
                typeof parsed.sceneSummary === 'string' && parsed.sceneSummary.trim()
                  ? parsed.sceneSummary.trim()
                  : 'Live VLM scene sweep completed.',
              anomalyDetected,
              anomalyCategory: String(parsed.anomalyCategory || (anomalyDetected ? 'workspace_integrity' : 'none')),
              riskDelta,
              severity,
              confidence:
                typeof parsed.confidence === 'number'
                  ? Math.max(0, Math.min(1, parsed.confidence))
                  : 0.88,
              detectedItems: extractProhibitedItems(parsed.detectedItems || []),
              armsVisible: parsed.armsVisible !== undefined ? Boolean(parsed.armsVisible) : true,
              faceVisible: parsed.faceVisible !== undefined ? Boolean(parsed.faceVisible) : true,
              spokenGuidance: cfg.proactiveSpokenCoaching ? rawGuidance : null,
              escalateToInstructor: Boolean(parsed.escalateToInstructor),
              activeQuestionIndex: activeQuestionIndex ?? null,
              euAiActArt5Compliant: true,
            };
          } else {
            fallbackReason = `Non-JSON ${cfg.provider} scene response`;
          }
        }
      } catch (err) {
        fallbackReason = `${cfg.provider} scene call fallback: ${sanitizeErrorDetail(err?.message, cfg.apiKey)}`;
      }
    } else {
      fallbackReason = `Invalid API URL for ${cfg.provider}`;
    }
  }

  if (!result) {
    result = synthesizeLocalEdgeScene({
      session,
      exam,
      user,
      telemetrySummary,
      triggerReason: normTrigger,
      hasPrimaryFrame: hasPrimary,
      hasCompanionFrame: hasCompanion,
      activeQuestionIndex,
      proactiveSpokenCoaching: Boolean(cfg.proactiveSpokenCoaching),
      fallbackReason,
    });
  }

  const latencyMs = Math.max(0, Date.now() - startMs);
  const primarySnap = hasPrimary ? primaryFrameDataUrl : hasCompanion ? companionFrameDataUrl : null;
  const inputSummary = [
    `trigger=${normTrigger}`,
    `frames=${hasPrimary ? 'primary' : 'none'}${hasCompanion ? '+companion' : ''}`,
    activeQuestionIndex !== null && activeQuestionIndex !== undefined
      ? `q=${activeQuestionIndex}`
      : null,
  ]
    .filter(Boolean)
    .join(' | ');

  const log = createAiProctorLog({
    sessionId: session.id,
    logType: 'scene_analysis',
    provider,
    model,
    mode,
    triggerReason: normTrigger,
    inputSummary,
    outputText: result.sceneSummary,
    structured: result,
    riskDelta: result.riskDelta,
    anomalyDetected: result.anomalyDetected,
    spokenGuidance: result.spokenGuidance,
    escalateToInstructor: result.escalateToInstructor,
    academicHintBlocked: false,
    latencyMs,
    dualCameraUsed,
    snapshotData: result.anomalyDetected ? primarySnap : null,
  });

  let auditEvent = null;
  if (result.anomalyDetected) {
    const eventSeverity = result.riskDelta >= 15 ? 'high' : 'medium';
    auditEvent = createEvent({
      sessionId: session.id,
      source: 'ai_scene_monitor',
      eventType: 'ai_scene_anomaly',
      severity: eventSeverity,
      confidence: result.confidence ?? 0.88,
      description: result.sceneSummary,
      metadata: {
        aiLogId: log.id,
        provider,
        model,
        mode,
        triggerReason: normTrigger,
        anomalyCategory: result.anomalyCategory,
        riskDelta: result.riskDelta,
        detectedItems: result.detectedItems,
        armsVisible: result.armsVisible,
        faceVisible: result.faceVisible,
        dualCameraUsed,
        activeQuestionIndex: activeQuestionIndex ?? null,
        spokenGuidance: result.spokenGuidance,
        escalateToInstructor: result.escalateToInstructor,
      },
      snapshotData: primarySnap,
    });

    if (primarySnap && typeof wsHub?.recordQuestionableSnapshot === 'function') {
      wsHub.recordQuestionableSnapshot(session.id, {
        eventId: auditEvent.id,
        eventType: 'ai_scene_anomaly',
        severity: auditEvent.severity,
        source: 'ai_scene_monitor',
        description: result.sceneSummary,
        timestamp: auditEvent.timestamp,
        snapshotData: primarySnap,
      });
    }
  }

  const wsPayload = {
    log: { ...log, snapshotData: null },
    event: auditEvent ? { ...auditEvent, snapshotData: null } : null,
    sessionId: session.id,
    provider,
    model,
    mode,
    tier: capabilities.tier,
    triggerReason: normTrigger,
    dualCameraUsed,
    anomalyDetected: result.anomalyDetected,
    anomalyCategory: result.anomalyCategory,
    sceneSummary: result.sceneSummary,
    riskDelta: result.riskDelta,
    severity: result.severity,
    armsVisible: result.armsVisible,
    faceVisible: result.faceVisible,
    detectedItems: result.detectedItems,
    spokenGuidance: result.spokenGuidance,
    escalateToInstructor: result.escalateToInstructor,
    latencyMs,
  };

  if (typeof wsHub?.broadcastAiEvent === 'function') {
    wsHub.broadcastAiEvent(session.id, 'ai_scene_analysis', wsPayload, {
      includeStudent: true,
    });
  } else {
    const msg = {
      type: 'ai_scene_analysis',
      sessionId: session.id,
      payload: wsPayload,
      timestamp: new Date().toISOString(),
    };
    wsHub?.broadcastToProctors?.(session.id, msg);
    wsHub?.sendToStudent?.(session.id, msg);
  }

  return {
    ok: true,
    log,
    event: auditEvent,
    sessionId: session.id,
    provider,
    model,
    mode,
    tier: capabilities.tier,
    triggerReason: normTrigger,
    dualCameraUsed,
    anomalyDetected: result.anomalyDetected,
    anomalyCategory: result.anomalyCategory,
    sceneSummary: result.sceneSummary,
    riskDelta: result.riskDelta,
    severity: result.severity,
    armsVisible: result.armsVisible,
    faceVisible: result.faceVisible,
    detectedItems: result.detectedItems,
    spokenGuidance: result.spokenGuidance,
    escalateToInstructor: result.escalateToInstructor,
    euAiActArt5Compliant: true,
    latencyMs,
    ...(fallbackReason ? { fallbackReason } : {}),
  };
}

/* ==================== LIVE INTERACTIVE AI VOICE PROCTOR ==================== */

const VOICE_PROCTOR_SYSTEM_PROMPT = [
  'You are the Live Interactive AI Exam Proctor for VeritasProctor at Southern College School of Business (MBA Program).',
  'STRICT ACADEMIC INTEGRITY RULES:',
  '1. Respond in 1 to 2 calm, natural spoken sentences (maximum 55 words) suitable for immediate text-to-speech playback.',
  '2. NEVER provide exam answers, multiple-choice letters, hints, clues, formulas (DCF, NPV, WACC, IRR, CAPM, elasticity, etc.), numeric solutions, or essay content.',
  '3. NEVER infer candidate emotions, stress, or deception (EU AI Act Art. 5 compliance).',
  '4. DO help concisely with remaining exam time, camera/arms framing, audio/microphone checks, companion phone pairing, permitted tools (built-in calculator, scratchpad, spreadsheet =SUM()/=AVERAGE() UI syntax), accommodations, submission steps, or notifying the human instructor/proctor.',
  'Respond ONLY with valid JSON: {"replyText":"...","escalateToInstructor":false}',
].join('\n');

const ANTI_HINT_REFUSAL_TEXT =
  'I cannot provide exam answers, calculations, formulas, essays, or academic hints during your examination. I can help with remaining exam time, camera or audio checks, permitted tools, spreadsheet syntax, or notifying your instructor.';

function synthesizeLocalVoiceReply({
  session,
  exam,
  user,
  transcript = '',
  hasAudio = false,
  examContext = {},
  serverClock,
  accommodations,
  escalationInspection,
}) {
  const lower = String(transcript || '').toLowerCase();
  const examLabel = exam?.course || exam?.code || 'MBA exam';
  const instructorName = exam?.instructor || 'your instructor';
  const remainingSec =
    examContext.remainingSec !== undefined && Number.isFinite(Number(examContext.remainingSec))
      ? Math.max(0, Number(examContext.remainingSec))
      : Number(serverClock?.remainingSec ?? 0);
  const remainingMinutes =
    examContext.remainingMinutes !== undefined &&
    Number.isFinite(Number(examContext.remainingMinutes))
      ? Math.max(0, Math.round(Number(examContext.remainingMinutes)))
      : Math.max(0, Math.ceil(remainingSec / 60));
  const companionConnected =
    examContext.companionConnected !== undefined
      ? Boolean(examContext.companionConnected)
      : Boolean(session?.companionConnected);

  if (escalationInspection?.escalate) {
    if (escalationInspection.category === 'exam_typo_or_ambiguity') {
      return `I have logged your question feedback and notified ${instructorName} and your live proctor immediately. Please continue with the remaining questions while they review it.`;
    }
    if (escalationInspection.category === 'break_or_ada_request') {
      if (accommodations?.allowBreaks) {
        return `Your accommodation profile permits supervised breaks, and I have alerted your live proctor to pause your exam clock safely. Please wait for their confirmation before stepping away.`;
      }
      return `I have notified your live proctor about your break or accommodation request right away. Please remain at your desk until they confirm a supervised pause.`;
    }
    if (escalationInspection.category === 'technical_emergency') {
      return `I have sent a priority technical alert to your live proctor and ${instructorName} right now. Your saved answers are preserved automatically while they assist you.`;
    }
    return `I have sent an immediate notification to ${instructorName} and your live proctor in the exam chat. Please continue working while they review your message.`;
  }

  if (/\b(?:time|minutes?|left|remaining|clock|timer|how\s+long)\b/i.test(lower)) {
    const extNote =
      Number(accommodations?.extraTimeMultiplier || 1) > 1
        ? `, which includes your ${accommodations.extraTimeMultiplier}x accommodation multiplier`
        : '';
    return `You have ${remainingMinutes} minute${remainingMinutes === 1 ? '' : 's'} remaining on your ${examLabel} clock${extNote}. Your answers are saved automatically as you progress.`;
  }

  if (
    /(?:=sum|=average|=avg|=min|=max|\bspreadsheet\b|\bformula\s+syntax\b|\bcell\s+reference\b|\bformat\s+=|\btype\s+a?\s*formula\b)/i.test(
      lower
    )
  ) {
    return 'To format a spreadsheet formula, start the cell with an equals sign such as =SUM(B2:D2), =AVERAGE(B2:D2), or =B2*0.25 and press Enter. The exam grid recalculates automatically right inside the page.';
  }

  if (
    /\b(?:calculator|scratchpad|scratch\s+paper|hp\s*12c|ba\s*ii|permitted\s+tools|allowed\s+tools)\b/i.test(
      lower
    )
  ) {
    const calcPart = exam?.allowCalculator
      ? 'the built-in on-screen financial calculator is enabled'
      : 'the on-screen calculator is disabled for this assessment';
    const scratchPart = exam?.allowScratchpad
      ? 'and the digital scratchpad is permitted'
      : 'and the scratchpad is disabled';
    const physPart = accommodations?.allowExternalCalculator
      ? ' Your approved physical financial calculator accommodation is also active.'
      : '';
    return `For ${examLabel}, ${calcPart} ${scratchPart}.${physPart}`;
  }

  if (
    /\b(?:camera|webcam|frame|framing|hands|arms|visible|lighting|dark|see\s+me|look\s+okay|microphone|mic|audio)\b/i.test(
      lower
    )
  ) {
    const armsIssue = examContext.armsVisible === false;
    const faceIssue = examContext.faceVisible === false;
    if (faceIssue) {
      return 'Your face is currently partially outside the primary camera view. Please center yourself in front of the webcam with even lighting.';
    }
    if (armsIssue) {
      return 'Your primary camera is active, though your hands or forearms are partly out of frame. Please tilt the webcam slightly down so both forearms stay visible on the desk.';
    }
    const compNote = companionConnected
      ? 'Your side-angle companion phone camera is also connected and streaming normally.'
      : exam?.requireCompanion
      ? 'Your side-angle companion phone camera is not connected yet, so please verify your pairing screen.'
      : 'Your primary webcam framing looks good.';
    return `Keep your face centered and both forearms visible near your desk surface. ${compNote}`;
  }

  if (/\b(?:companion|phone|mobile|qr|pair|disconnect|side\s+camera)\b/i.test(lower)) {
    return `Your mobile companion camera is currently ${
      companionConnected ? 'connected and monitoring your desk side-angle' : 'disconnected'
    }. Keep the phone plugged in and stationary at a 45 to 90 degree angle showing your desk and screen.`;
  }

  if (/\b(?:accommodation|ada|extra\s+time|screen\s+reader|neurodivergent)\b/i.test(lower)) {
    const label = accommodations?.label || 'Standard (No Accommodations)';
    return `Your active accommodation profile is ${label} with a ${
      accommodations?.extraTimeMultiplier || 1
    }x exam time multiplier. Say "notify my instructor" anytime if you need human accommodation support.`;
  }

  if (/\b(?:submit|finish|done|turn\s+in|next\s+question|review)\b/i.test(lower)) {
    return 'Use the question navigator to review any unanswered items, then select Submit Exam in the top bar when ready. Your responses finalize immediately and your proctoring session closes cleanly.';
  }

  if (hasAudio && !String(transcript || '').trim()) {
    return `I received your voice clip—you have ${remainingMinutes} minutes remaining on your ${examLabel} clock. Ask me about exam rules, camera framing, spreadsheet syntax, or say "notify my instructor" for live help.`;
  }

  return `I am your VeritasProctor assistant for ${examLabel}, and you have ${remainingMinutes} minutes remaining. Ask me about camera framing, permitted tools, spreadsheet syntax, or say "notify my instructor" to reach your proctor.`;
}

async function synthesizeOpenAiTts(cfg, text) {
  const apiKey = String(cfg.apiKey || '').trim();
  if (!apiKey || !text) return null;
  const baseUrl = String(cfg.apiUrl || 'https://api.openai.com/v1')
    .trim()
    .replace(/\/+$/, '');
  const url = `${baseUrl}/audio/speech`;
  const voice = mapVoiceToOpenAi(cfg.ttsVoice, OPENAI_TTS_VOICES, 'alloy');

  try {
    const res = await fetch(url, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${apiKey}`,
      },
      body: JSON.stringify({
        model: 'gpt-4o-mini-tts',
        voice,
        input: text,
        response_format: 'mp3',
      }),
      signal: AbortSignal.timeout(8_000),
    });
    if (!res.ok) return null;
    const arrayBuf = await res.arrayBuffer();
    if (!arrayBuf || arrayBuf.byteLength === 0) return null;
    return {
      ttsAudioBase64: Buffer.from(arrayBuf).toString('base64'),
      ttsAudioMimeType: 'audio/mpeg',
      voice,
    };
  } catch {
    return null;
  }
}

/**
 * Handles one conversational student-to-AI Voice Proctor turn with:
 * 1. Deterministic pre-LLM Strict Anti-Hint Guard (zero LLM cost on blocked attempts)
 * 2. Deterministic Instructor Escalation detection (writes real chat_messages + WS broadcast)
 * 3. Optional fast external VLM/LLM call (including Gemini inline audio & optional webcam frame)
 *    with post-generation leak scan and seamless Local MBA Proctor Assistant fallback
 * 4. Optional OpenAI /audio/speech TTS synthesis or Kokoro-82M / Web Speech recommendation
 * 5. Full persistence to `ai_proctor_logs` + WS `ai_voice_turn` broadcast.
 */
export async function handleVoiceProctorTurn({
  session,
  exam = null,
  user = null,
  transcript = '',
  audioBase64 = null,
  audioMimeType = 'audio/webm',
  primaryFrameDataUrl = null,
  examContext = {},
  history = [],
  wsHub = null,
}) {
  const startMs = Date.now();
  const cfg = getEffectiveLlmConfig();
  const spec = getProviderSpec(cfg.provider);
  const cleanedTranscript = String(transcript || '').trim();
  const audioInfo = stripBase64DataUrl(audioBase64, audioMimeType || 'audio/webm');
  const hasAudio = Boolean(audioInfo.base64);
  const ctx = examContext && typeof examContext === 'object' ? examContext : {};

  const serverClock = computeServerClock(session, exam, user);
  const accommodations = resolveSessionAccommodations(session, user);

  // 1. Strict Anti-Hint Guard BEFORE any external LLM call
  const leakCheck =
    cfg.strictAntiHintGuard !== false && cleanedTranscript
      ? inspectExamContentLeakAttempt(cleanedTranscript)
      : { blocked: false, category: null, reason: null };

  if (leakCheck.blocked) {
    const latencyMs = Math.max(0, Date.now() - startMs);
    const log = createAiProctorLog({
      sessionId: session.id,
      logType: 'voice_turn',
      provider: 'anti_hint_guard',
      model: 'veritas-anti-hint-v9',
      mode: 'guard_blocked',
      triggerReason: 'student_voice_turn',
      inputSummary: cleanedTranscript.slice(0, 400),
      outputText: ANTI_HINT_REFUSAL_TEXT,
      structured: {
        transcript: cleanedTranscript,
        blockedCategory: leakCheck.category,
        reason: leakCheck.reason,
        academicHintBlocked: true,
        escalateToInstructor: false,
      },
      riskDelta: 0,
      anomalyDetected: false,
      spokenGuidance: ANTI_HINT_REFUSAL_TEXT,
      escalateToInstructor: false,
      academicHintBlocked: true,
      latencyMs,
      dualCameraUsed: false,
    });

    const ttsRecommendation = buildTtsRecommendation(cfg);
    const voicePayload = {
      sessionId: session.id,
      transcript: cleanedTranscript,
      replyText: ANTI_HINT_REFUSAL_TEXT,
      academicHintBlocked: true,
      escalateToInstructor: false,
      provider: 'anti_hint_guard',
      model: 'veritas-anti-hint-v9',
      mode: 'guard_blocked',
      ttsRecommendation,
      log,
      latencyMs,
    };

    if (typeof wsHub?.broadcastAiEvent === 'function') {
      wsHub.broadcastAiEvent(session.id, 'ai_voice_turn', voicePayload, {
        includeStudent: true,
      });
    } else {
      const msg = {
        type: 'ai_voice_turn',
        sessionId: session.id,
        payload: voicePayload,
        timestamp: new Date().toISOString(),
      };
      wsHub?.broadcastToProctors?.(session.id, msg);
      wsHub?.sendToStudent?.(session.id, msg);
    }

    return {
      ok: true,
      ...voicePayload,
      ttsAudioBase64: null,
      ttsAudioMimeType: null,
      chatMessage: null,
    };
  }

  // 2. Deterministic Instructor / Proctor Escalation Intent Check
  const escalationCheck = cleanedTranscript
    ? inspectInstructorEscalationIntent(cleanedTranscript)
    : { escalate: false, category: null, reason: null };
  let escalateToInstructor = escalationCheck.escalate;
  let chatMessage = null;

  const triggerEscalationBroadcast = (reasonCategory) => {
    if (chatMessage) return;
    const studentLabel = user?.name || 'MBA Candidate';
    const summaryText = cleanedTranscript || 'Voice escalation requested by student.';
    chatMessage = addChatMessage({
      sessionId: session.id,
      senderRole: 'system',
      senderName: 'VeritasProctor AI Voice',
      message: `[AI Voice Escalation — ${reasonCategory || 'instructor_request'}] ${studentLabel}: "${summaryText.slice(0, 280)}"`,
    });

    const escalationPayload = {
      sessionId: session.id,
      studentName: studentLabel,
      category: reasonCategory || 'instructor_request',
      transcript: summaryText,
      chatMessage,
      createdAt: chatMessage.createdAt,
    };

    if (typeof wsHub?.broadcastAiEvent === 'function') {
      wsHub.broadcastAiEvent(session.id, 'ai_instructor_escalation', escalationPayload, {
        includeStudent: false,
      });
      wsHub.broadcastAiEvent(session.id, 'chat_message', chatMessage, {
        includeStudent: false,
      });
    } else {
      wsHub?.broadcastToProctors?.(session.id, {
        type: 'ai_instructor_escalation',
        sessionId: session.id,
        payload: escalationPayload,
        timestamp: new Date().toISOString(),
      });
      wsHub?.broadcastToProctors?.(session.id, {
        type: 'chat_message',
        sessionId: session.id,
        payload: chatMessage,
        timestamp: new Date().toISOString(),
      });
    }

    // Also mirror to proctor_chat so existing live chat drawer updates immediately
    wsHub?.broadcastToProctors?.(session.id, {
      type: 'proctor_chat',
      sessionId: session.id,
      payload: chatMessage,
      timestamp: new Date().toISOString(),
    });
  };

  if (escalateToInstructor) {
    triggerEscalationBroadcast(escalationCheck.category);
  }

  // 3. Generate Reply (External fast model if enabled & configured, else Local MBA Proctor Assistant)
  const canCallExternal = Boolean(
    cfg.enabled &&
      cfg.provider !== 'local_expert_engine' &&
      (!spec.requiresApiKey || Boolean(cfg.apiKey))
  );

  let provider = 'local_expert_engine';
  let model = 'local-mba-voice-proctor-v9';
  let mode = 'local_assistant';
  let replyText = '';
  let academicHintBlocked = false;
  let fallbackReason = null;

  if (canCallExternal) {
    const activeModel = String(cfg.liveSceneModel || cfg.model || spec.defaultModel).trim();
    const effectiveUrl = String(cfg.apiUrl || spec.defaultApiUrl || '').trim();

    if (/^https?:\/\//i.test(effectiveUrl)) {
      const compactHistory = (Array.isArray(history) ? history : [])
        .slice(-6)
        .map((h) => ({
          role: h?.role === 'assistant' ? 'assistant' : 'student',
          text: String(h?.text || h?.content || '').slice(0, 220),
        }))
        .filter((h) => h.text);

      const safeContext = {
        course: exam?.course || exam?.code || 'Southern College MBA',
        examTitle: exam?.title || 'MBA Assessment',
        instructor: exam?.instructor || 'Southern College Faculty',
        remainingMinutes: Math.max(0, Math.ceil((serverClock.remainingSec || 0) / 60)),
        allowCalculator: Boolean(exam?.allowCalculator),
        allowScratchpad: Boolean(exam?.allowScratchpad),
        requireCompanion: Boolean(exam?.requireCompanion),
        companionConnected:
          ctx.companionConnected !== undefined
            ? Boolean(ctx.companionConnected)
            : Boolean(session?.companionConnected),
        accommodation: accommodations.label,
        extraTimeMultiplier: accommodations.extraTimeMultiplier,
        allowBreaks: Boolean(accommodations.allowBreaks),
        activeQuestionIndex: ctx.activeQuestionIndex ?? null,
        escalationAlreadyTriggered: escalateToInstructor,
      };

      const keyframes =
        typeof primaryFrameDataUrl === 'string' &&
        primaryFrameDataUrl.trim() &&
        cfg.sendKeyframes !== false
          ? normalizeKeyframes([{ dataUrl: primaryFrameDataUrl, label: 'student_webcam' }], 1)
          : [];

      const reqSpec = buildProviderRequest({
        config: {
          ...cfg,
          apiUrl: effectiveUrl,
          model: activeModel,
          sendKeyframes: keyframes.length > 0,
        },
        promptPayload: {
          systemPrompt: VOICE_PROCTOR_SYSTEM_PROMPT,
          userPrompt: JSON.stringify({
            studentMessage: cleanedTranscript || '(Audio clip attached)',
            history: compactHistory,
            examContext: safeContext,
          }),
        },
        keyframes,
        inlineAudio:
          cfg.provider === 'gemini' && hasAudio
            ? { base64: audioInfo.base64, mimeType: audioInfo.mimeType }
            : null,
        jsonMode: true,
        maxTokens: 256,
        temperature: 0.25,
      });

      try {
        const res = await fetch(reqSpec.url, {
          method: reqSpec.method,
          headers: reqSpec.headers,
          body: JSON.stringify(reqSpec.body),
          signal: AbortSignal.timeout(10_000),
        });
        if (!res.ok) {
          fallbackReason = `${cfg.provider} voice call returned HTTP ${res.status}`;
        } else {
          const data = await res.json();
          const rawText = extractProviderText(cfg.provider, data);
          const parsed = parseAdjudicatorJson(rawText);
          let candidateReply = '';
          if (parsed && typeof parsed === 'object' && typeof parsed.replyText === 'string') {
            candidateReply = parsed.replyText.trim();
            if (parsed.escalateToInstructor === true && !escalateToInstructor) {
              escalateToInstructor = true;
              triggerEscalationBroadcast('ai_recommended_escalation');
            }
          } else if (rawText) {
            candidateReply = rawText.replace(/^["']|["']$/g, '').trim();
          }

          if (candidateReply) {
            // Post-generation academic integrity leak scan
            if (
              cfg.strictAntiHintGuard !== false &&
              (detectAssistantOutputLeak(candidateReply) ||
                detectExamContentLeakAttempt(candidateReply))
            ) {
              replyText = ANTI_HINT_REFUSAL_TEXT;
              academicHintBlocked = true;
              provider = 'anti_hint_guard';
              model = 'veritas-anti-hint-postcheck-v9';
              mode = 'guard_blocked';
            } else {
              replyText = candidateReply;
              provider = cfg.provider;
              model = activeModel;
              mode = cfg.provider === 'ollama' ? 'local_vlm' : 'cloud_llm';
            }
          } else {
            fallbackReason = `Empty ${cfg.provider} voice response`;
          }
        }
      } catch (err) {
        fallbackReason = `${cfg.provider} voice fallback: ${sanitizeErrorDetail(err?.message, cfg.apiKey)}`;
      }
    } else {
      fallbackReason = `Invalid API URL for ${cfg.provider}`;
    }
  }

  if (!replyText) {
    replyText = synthesizeLocalVoiceReply({
      session,
      exam,
      user,
      transcript: cleanedTranscript,
      hasAudio,
      examContext: ctx,
      serverClock,
      accommodations,
      escalationInspection: escalationCheck,
    });
  }

  // 4. Optional OpenAI Provider TTS synthesis
  let ttsAudioBase64 = null;
  let ttsAudioMimeType = null;
  const ttsRecommendation = buildTtsRecommendation(cfg);
  if (
    cfg.liveVoiceMode === 'provider_tts' &&
    cfg.provider === 'openai' &&
    cfg.enabled &&
    cfg.apiKey
  ) {
    const ttsOut = await synthesizeOpenAiTts(cfg, replyText);
    if (ttsOut) {
      ttsAudioBase64 = ttsOut.ttsAudioBase64;
      ttsAudioMimeType = ttsOut.ttsAudioMimeType;
    }
  }

  const latencyMs = Math.max(0, Date.now() - startMs);
  const log = createAiProctorLog({
    sessionId: session.id,
    logType: 'voice_turn',
    provider,
    model,
    mode,
    triggerReason: 'student_voice_turn',
    inputSummary: (cleanedTranscript || `[audio:${audioInfo.mimeType}]`).slice(0, 400),
    outputText: replyText,
    structured: {
      transcript: cleanedTranscript,
      hasAudio,
      replyText,
      academicHintBlocked,
      escalateToInstructor,
      escalationCategory: escalationCheck.category,
      ttsRecommendation,
      providerTtsGenerated: Boolean(ttsAudioBase64),
      ...(fallbackReason ? { fallbackReason } : {}),
    },
    riskDelta: 0,
    anomalyDetected: false,
    spokenGuidance: replyText,
    escalateToInstructor,
    academicHintBlocked,
    latencyMs,
    dualCameraUsed: false,
  });

  const wsPayload = {
    sessionId: session.id,
    transcript: cleanedTranscript,
    replyText,
    academicHintBlocked,
    escalateToInstructor,
    provider,
    model,
    mode,
    ttsRecommendation,
    chatMessage,
    log,
    latencyMs,
  };

  if (typeof wsHub?.broadcastAiEvent === 'function') {
    wsHub.broadcastAiEvent(session.id, 'ai_voice_turn', wsPayload, {
      includeStudent: true,
    });
  } else {
    const msg = {
      type: 'ai_voice_turn',
      sessionId: session.id,
      payload: wsPayload,
      timestamp: new Date().toISOString(),
    };
    wsHub?.broadcastToProctors?.(session.id, msg);
    wsHub?.sendToStudent?.(session.id, msg);
  }

  return {
    ok: true,
    ...wsPayload,
    ttsAudioBase64,
    ttsAudioMimeType,
    ...(fallbackReason ? { fallbackReason } : {}),
  };
}

/* ==================== SECURE REALTIME EPHEMERAL TOKEN BROKER ==================== */

function buildRealtimeInstructions(session, exam, user) {
  const clock = computeServerClock(session, exam, user);
  const acc = resolveSessionAccommodations(session, user);
  const remainingMin = Math.max(0, Math.ceil((clock.remainingSec || 0) / 60));
  return [
    `You are the Live AI Exam Proctor for VeritasProctor at Southern College School of Business (${exam?.course || 'MBA Assessment'}).`,
    `Candidate has approximately ${remainingMin} minutes remaining. Accommodation profile: ${acc.label}.`,
    `Exam tools policy: on-screen calculator ${exam?.allowCalculator ? 'permitted' : 'disabled'}, scratchpad ${exam?.allowScratchpad ? 'permitted' : 'disabled'}.`,
    'STRICT POLICY: Never give exam answers, multiple-choice letters, formulas, calculations, essays, or hints. Never infer emotions or stress (EU AI Act Art. 5).',
    'Help briefly (1-2 spoken sentences) with exam timing, webcam/arms framing, audio checks, spreadsheet UI syntax, or escalating to the human instructor.',
  ].join(' ');
}

/**
 * Mints a short-lived ephemeral Realtime Voice token (Gemini Live or OpenAI Realtime)
 * strictly on the backend — NEVER exposes raw institutional API keys to the browser!
 * Falls back cleanly to `universal_voice_kokoro` when offline or unconfigured.
 */
export async function mintRealtimeVoiceSession({
  session,
  exam = null,
  user = null,
}) {
  const cfg = getEffectiveLlmConfig();
  const spec = getProviderSpec(cfg.provider);
  const apiKey = String(cfg.apiKey || '').trim();

  if (!cfg.enabled || cfg.provider === 'local_expert_engine') {
    return {
      ok: false,
      provider: cfg.provider,
      fallbackTransport: 'universal_voice_kokoro',
      reason:
        'Basic Local Mode active (no cloud API enabled). Using built-in zero-cost Kokoro-82M ONNX / Web Speech Universal Voice.',
    };
  }

  if (!spec.supportsRealtimeVoice || (cfg.provider !== 'gemini' && cfg.provider !== 'openai')) {
    return {
      ok: false,
      provider: cfg.provider,
      fallbackTransport: 'universal_voice_kokoro',
      reason: `Provider "${cfg.provider}" does not offer native Realtime WebRTC/Live voice sessions. Using Universal Voice (Kokoro-82M ONNX).`,
    };
  }

  if (!apiKey) {
    return {
      ok: false,
      provider: cfg.provider,
      fallbackTransport: 'universal_voice_kokoro',
      reason: `No API key configured for "${cfg.provider}". Using Universal Voice (Kokoro-82M ONNX).`,
    };
  }

  const instructions = buildRealtimeInstructions(session, exam, user);

  if (cfg.provider === 'gemini') {
    const rawModel =
      String(cfg.realtimeVoiceModel || 'gemini-3.8-live').trim() || 'gemini-3.8-live';
    const constraintModel = rawModel.startsWith('models/') ? rawModel : `models/${rawModel}`;
    const voice = mapVoiceToGemini(cfg.ttsVoice);
    const nowMs = Date.now();
    const expireTime = new Date(nowMs + 15 * 60 * 1000).toISOString();
    const newSessionExpireTime = new Date(nowMs + 2 * 60 * 1000).toISOString();

    const baseApiUrl = String(
      cfg.apiUrl || 'https://generativelanguage.googleapis.com/v1beta'
    )
      .trim()
      .replace(/\/+$/, '');
    const alphaBase = /\/v1beta$/i.test(baseApiUrl)
      ? baseApiUrl.replace(/\/v1beta$/i, '/v1alpha')
      : /\/v1alpha$/i.test(baseApiUrl)
      ? baseApiUrl
      : `${baseApiUrl}/v1alpha`;
    const tokenEndpoint = `${alphaBase}/auth_tokens`;

    try {
      const response = await fetch(tokenEndpoint, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'x-goog-api-key': apiKey,
        },
        body: JSON.stringify({
          uses: 1,
          expireTime,
          newSessionExpireTime,
          liveConnectConstraints: {
            model: constraintModel,
            config: {
              responseModalities: ['AUDIO'],
              systemInstruction: {
                parts: [{ text: instructions }],
              },
            },
          },
        }),
        signal: AbortSignal.timeout(10_000),
      });

      if (!response.ok) {
        let detail = `HTTP_${response.status}`;
        try {
          const text = await response.text();
          if (text) detail = sanitizeErrorDetail(text, apiKey);
        } catch {
          // ignore
        }
        return {
          ok: false,
          provider: 'gemini',
          fallbackTransport: 'universal_voice_kokoro',
          reason: `Gemini ephemeral auth token request failed (${response.status}: ${detail}).`,
        };
      }

      const data = await response.json();
      const ephemeralToken =
        data?.name || data?.token || data?.authToken || data?.value || null;
      const tokenStr = ephemeralToken ? String(ephemeralToken) : '';
      if (!tokenStr || tokenStr === apiKey || (apiKey.length >= 4 && tokenStr.includes(apiKey))) {
        return {
          ok: false,
          provider: 'gemini',
          fallbackTransport: 'universal_voice_kokoro',
          reason: 'Gemini token broker returned an empty or invalid ephemeral token.',
        };
      }

      return {
        ok: true,
        provider: 'gemini',
        transport: 'gemini_live_ws',
        ephemeralToken: String(ephemeralToken),
        wsUrl:
          'wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1alpha.GenerativeService.BidiGenerateContentConstrained',
        model: rawModel,
        voice,
        expiresAt: data?.expireTime || expireTime,
      };
    } catch (err) {
      return {
        ok: false,
        provider: 'gemini',
        fallbackTransport: 'universal_voice_kokoro',
        reason: `Gemini ephemeral token broker unreachable (${sanitizeErrorDetail(err?.message, apiKey)}).`,
      };
    }
  }

  // OpenAI Realtime WebRTC Ephemeral Client Secret
  const rawModel =
    String(cfg.realtimeVoiceModel || 'gpt-realtime-2.1-mini').trim() || 'gpt-realtime-2.1-mini';
  const voice = mapVoiceToOpenAi(cfg.ttsVoice, OPENAI_REALTIME_VOICES, 'alloy');
  const baseApiUrl = String(cfg.apiUrl || 'https://api.openai.com/v1')
    .trim()
    .replace(/\/+$/, '');
  const secretEndpoint = `${baseApiUrl}/realtime/client_secrets`;

  try {
    const response = await fetch(secretEndpoint, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${apiKey}`,
      },
      body: JSON.stringify({
        session: {
          type: 'realtime',
          model: rawModel,
          instructions,
          audio: {
            output: {
              voice,
            },
          },
        },
      }),
      signal: AbortSignal.timeout(10_000),
    });

    if (!response.ok) {
      let detail = `HTTP_${response.status}`;
      try {
        const text = await response.text();
        if (text) detail = sanitizeErrorDetail(text, apiKey);
      } catch {
        // ignore
      }
      return {
        ok: false,
        provider: 'openai',
        fallbackTransport: 'universal_voice_kokoro',
        reason: `OpenAI Realtime client secret request failed (${response.status}: ${detail}).`,
      };
    }

    const data = await response.json();
    const ephemeralToken =
      data?.value || data?.client_secret?.value || data?.token || null;
    const tokenStr = ephemeralToken ? String(ephemeralToken) : '';
    if (!tokenStr || tokenStr === apiKey || (apiKey.length >= 4 && tokenStr.includes(apiKey))) {
      return {
        ok: false,
        provider: 'openai',
        fallbackTransport: 'universal_voice_kokoro',
        reason: 'OpenAI Realtime broker returned an empty or invalid ephemeral token.',
      };
    }

    const expiresAt = data?.expires_at
      ? new Date(Number(data.expires_at) * 1000).toISOString()
      : new Date(Date.now() + 60_000).toISOString();

    return {
      ok: true,
      provider: 'openai',
      transport: 'openai_realtime_webrtc',
      ephemeralToken: String(ephemeralToken),
      model: rawModel,
      voice,
      webrtcUrl: 'https://api.openai.com/v1/realtime/calls',
      expiresAt,
    };
  } catch (err) {
    return {
      ok: false,
      provider: 'openai',
      fallbackTransport: 'universal_voice_kokoro',
      reason: `OpenAI Realtime token broker unreachable (${sanitizeErrorDetail(err?.message, apiKey)}).`,
    };
  }
}

/* ==================== SPOKEN COACHING AUDIT LOGGER ==================== */

/**
 * Records a proactive spoken coaching cue delivered to the student into `ai_proctor_logs`
 * and notifies proctors in real time.
 */
export function recordSpokenCoaching({
  session,
  message,
  category = 'general',
  voiceEngine = 'kokoro_onnx',
  voiceId = 'af_heart',
  triggerReason = 'proactive_coaching',
  wsHub = null,
}) {
  const cleanedMessage = String(message || '').trim();
  const normCategory = String(category || 'general').trim();
  const normEngine = String(voiceEngine || 'kokoro_onnx').trim();
  const normVoiceId = String(voiceId || 'af_heart').trim();
  const normTrigger = String(triggerReason || normCategory || 'proactive_coaching').trim();

  const log = createAiProctorLog({
    sessionId: session.id,
    logType: 'spoken_coaching',
    provider: normEngine,
    model: normVoiceId,
    mode: normEngine,
    triggerReason: normTrigger,
    inputSummary: normCategory,
    outputText: cleanedMessage,
    structured: {
      category: normCategory,
      voiceEngine: normEngine,
      voiceId: normVoiceId,
      triggerReason: normTrigger,
    },
    riskDelta: 0,
    anomalyDetected: false,
    spokenGuidance: cleanedMessage,
    escalateToInstructor: false,
    academicHintBlocked: false,
    latencyMs: 0,
    dualCameraUsed: false,
  });

  const payload = {
    sessionId: session.id,
    log,
    message: cleanedMessage,
    category: normCategory,
    voiceEngine: normEngine,
    voiceId: normVoiceId,
    triggerReason: normTrigger,
  };

  if (typeof wsHub?.broadcastAiEvent === 'function') {
    wsHub.broadcastAiEvent(session.id, 'ai_spoken_coaching', payload, {
      includeStudent: false,
    });
  } else {
    wsHub?.broadcastToProctors?.(session.id, {
      type: 'ai_spoken_coaching',
      sessionId: session.id,
      payload,
      timestamp: new Date().toISOString(),
    });
  }

  return {
    ok: true,
    sessionId: session.id,
    log,
  };
}
