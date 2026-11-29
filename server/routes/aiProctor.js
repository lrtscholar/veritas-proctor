import { Router } from 'express';
import {
  getSessionById,
  getExamById,
  getUserById,
  createAiProctorLog,
  addChatMessage,
  getAiProctorLogsBySession,
  getAiProctorSummaryBySession,
} from '../db.js';
import {
  getPublicAiProctorCapabilities,
  analyzeLiveScene,
  handleVoiceProctorTurn,
  mintRealtimeVoiceSession,
  recordSpokenCoaching,
} from '../services/liveAiProctor.js';

export function createAiProctorRouter(wsHub) {
  const router = Router();

  /**
   * GET /api/ai-proctor/capabilities
   * Safe public capabilities descriptor (zero API keys, zero apiUrl, zero secrets).
   */
  router.get('/capabilities', (_req, res) => {
    return res.json(getPublicAiProctorCapabilities());
  });

  /**
   * POST /api/ai-proctor/sessions/:id/analyze-scene
   * Runs a live multimodal scene sweep (fast cloud/local VLM when enabled, or
   * Local Edge Scene Synthesizer fallback), persists to `ai_proctor_logs`,
   * records hash-chained anomaly event + snapshot on anomaly, and broadcasts over WS.
   */
  router.post('/sessions/:id/analyze-scene', async (req, res, next) => {
    try {
      const session = getSessionById(req.params.id);
      if (!session) {
        return res.status(404).json({ error: `Session "${req.params.id}" not found.` });
      }

      const body = req.body && typeof req.body === 'object' ? req.body : {};
      const exam = getExamById(session.examId);
      const user = getUserById(session.userId);

      const result = await analyzeLiveScene({
        session,
        exam,
        user,
        primaryFrameDataUrl:
          body.primaryFrameDataUrl ?? body.primary_frame_data_url ?? null,
        companionFrameDataUrl:
          body.companionFrameDataUrl ?? body.companion_frame_data_url ?? null,
        triggerReason: body.triggerReason ?? body.trigger_reason ?? 'scheduled',
        telemetrySummary:
          body.telemetrySummary ?? body.telemetry_summary ?? {},
        activeQuestionIndex:
          body.activeQuestionIndex ?? body.active_question_index ?? null,
        wsHub,
      });

      return res.json(result);
    } catch (err) {
      return next(err);
    }
  });

  /**
   * POST /api/ai-proctor/sessions/:id/voice-turn
   * Handles one interactive student-to-AI voice proctor turn with deterministic
   * anti-hint guard, instructor escalation detection, optional external VLM/LLM + TTS,
   * and seamless Local MBA Proctor Assistant fallback.
   */
  router.post('/sessions/:id/voice-turn', async (req, res, next) => {
    try {
      const session = getSessionById(req.params.id);
      if (!session) {
        return res.status(404).json({ error: `Session "${req.params.id}" not found.` });
      }

      const body = req.body && typeof req.body === 'object' ? req.body : {};
      const transcript = String(body.transcript ?? body.message ?? '').trim();
      const audioBase64 =
        typeof (body.audioBase64 ?? body.audio_base64) === 'string'
          ? String(body.audioBase64 ?? body.audio_base64).trim()
          : '';

      if (!transcript && !audioBase64) {
        return res.status(400).json({
          error: 'Either a non-empty transcript or audioBase64 payload is required.',
        });
      }

      const exam = getExamById(session.examId);
      const user = getUserById(session.userId);

      const result = await handleVoiceProctorTurn({
        session,
        exam,
        user,
        transcript,
        audioBase64: audioBase64 || null,
        audioMimeType: body.audioMimeType ?? body.audio_mime_type ?? 'audio/webm',
        primaryFrameDataUrl:
          body.primaryFrameDataUrl ?? body.primary_frame_data_url ?? null,
        examContext: body.examContext ?? body.exam_context ?? {},
        history: Array.isArray(body.history) ? body.history : [],
        wsHub,
      });

      return res.json(result);
    } catch (err) {
      return next(err);
    }
  });

  /**
   * POST /api/ai-proctor/sessions/:id/realtime-session
   * Secure Realtime Ephemeral Token Broker for Gemini Live WS or OpenAI Realtime WebRTC.
   * Never exposes raw institutional API keys to the client; falls back cleanly to
   * universal Kokoro-82M voice when offline or unconfigured.
   */
  router.post('/sessions/:id/realtime-session', async (req, res, next) => {
    try {
      const session = getSessionById(req.params.id);
      if (!session) {
        return res.status(404).json({ error: `Session "${req.params.id}" not found.` });
      }

      const exam = getExamById(session.examId);
      const user = getUserById(session.userId);

      const result = await mintRealtimeVoiceSession({
        session,
        exam,
        user,
      });

      return res.json(result);
    } catch (err) {
      return next(err);
    }
  });

  /**
   * POST /api/ai-proctor/sessions/:id/spoken-coaching
   * Logs a proactive spoken coaching cue delivered to the candidate.
   */
  router.post('/sessions/:id/spoken-coaching', (req, res) => {
    const session = getSessionById(req.params.id);
    if (!session) {
      return res.status(404).json({ error: `Session "${req.params.id}" not found.` });
    }

    const body = req.body && typeof req.body === 'object' ? req.body : {};
    const message = String(body.message || '').trim();
    if (!message) {
      return res.status(400).json({
        error: 'Non-empty message is required for spoken coaching log.',
      });
    }

    const result = recordSpokenCoaching({
      session,
      message,
      category: body.category || 'general',
      voiceEngine: body.voiceEngine ?? body.voice_engine ?? 'kokoro_onnx',
      voiceId: body.voiceId ?? body.voice_id ?? 'af_heart',
      triggerReason: body.triggerReason ?? body.trigger_reason ?? 'proactive_coaching',
      wsHub,
    });

    return res.json(result);
  });

  /**
   * POST /api/ai-proctor/sessions/:id/proctor-speak
   * Allows a proctor/admin to send a live spoken voice announcement directly
   * to the student exam room, logging to both `ai_proctor_logs` and `chat_messages`
   * and pushing WS `proctor_speak` to the student.
   */
  router.post('/sessions/:id/proctor-speak', (req, res) => {
    const session = getSessionById(req.params.id);
    if (!session) {
      return res.status(404).json({ error: `Session "${req.params.id}" not found.` });
    }

    const body = req.body && typeof req.body === 'object' ? req.body : {};
    const message = String(body.message || '').trim();
    if (!message) {
      return res.status(400).json({
        error: 'Non-empty message is required for proctor voice announcement.',
      });
    }

    const proctorName = String(
      body.proctorName ?? body.proctor_name ?? 'Southern College Proctor'
    ).trim();
    const voice = String(body.voice ?? body.voiceId ?? body.voice_id ?? '').trim() || null;
    const priority = String(body.priority || 'normal').trim();
    const category = String(body.category || 'proctor_announcement').trim();

    if (typeof wsHub?.handleProctorSpeak === 'function') {
      const result = wsHub.handleProctorSpeak(session.id, {
        message,
        proctorName,
        voice,
        priority,
        category,
      });
      if (!result) {
        return res.status(500).json({ error: 'Failed to dispatch proctor voice announcement.' });
      }
      return res.json({ ok: true, ...result });
    }

    const log = createAiProctorLog({
      sessionId: session.id,
      logType: 'proctor_speak',
      provider: 'human_proctor',
      model: voice || 'kokoro_onnx',
      mode: 'proctor_speak',
      triggerReason: 'proctor_announcement',
      inputSummary: proctorName,
      outputText: message,
      structured: { proctorName, voice, priority, category },
      spokenGuidance: message,
    });

    const chatMessage = addChatMessage({
      sessionId: session.id,
      senderRole: 'proctor',
      senderName: proctorName,
      message,
    });

    return res.json({
      ok: true,
      sessionId: session.id,
      message,
      proctorName,
      voice,
      priority,
      category,
      deliveredToStudent: false,
      log,
      chatMessage,
    });
  });

  /**
   * GET /api/ai-proctor/sessions/:id/logs
   * Returns aggregated AI proctor summary counters and chronological audit logs for a session.
   */
  router.get('/sessions/:id/logs', (req, res) => {
    const session = getSessionById(req.params.id);
    if (!session) {
      return res.status(404).json({ error: `Session "${req.params.id}" not found.` });
    }

    const limit = Number(req.query?.limit || 50);
    const logType = req.query?.logType || req.query?.log_type || req.query?.type || null;

    const summary = getAiProctorSummaryBySession(session.id);
    const logs = getAiProctorLogsBySession(session.id, { limit, logType });

    return res.json({
      sessionId: session.id,
      summary,
      logs,
    });
  });

  return router;
}
