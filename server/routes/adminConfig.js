import { Router } from 'express';
import { setSetting } from '../db.js';
import {
  LLM_CONFIG_SETTING_KEY,
  VALID_LLM_PROVIDERS,
  VALID_LIVE_VOICE_MODES,
  clampLiveSceneIntervalSec,
  getEffectiveLlmConfig,
  sanitizeLlmConfig,
  testLlmConfig,
} from '../services/llmAdjudicator.js';
import {
  getRetentionPolicy,
  setRetentionPolicy,
  runRetentionSweep,
} from '../services/retentionDaemon.js';

export function createAdminConfigRouter() {
  const router = Router();

  /**
   * GET /api/admin/llm-config
   * Returns sanitized active VLM/LLM adjudicator & v9.0 live AI proctor configuration
   * (never exposes plaintext apiKey).
   */
  router.get('/llm-config', (_req, res) => {
    const effective = getEffectiveLlmConfig();
    return res.json(sanitizeLlmConfig(effective));
  });

  /**
   * PUT /api/admin/llm-config
   * Persists VLM/LLM adjudicator & v9.0 Live Scene/Voice settings to SQLite settings['llm_config'].
   * Preserves existing apiKey when omitted or '__KEEP__'; clears when clearApiKey: true.
   */
  router.put('/llm-config', (req, res) => {
    const body = req.body || {};
    if (body.provider !== undefined && body.provider !== null) {
      const candidate = String(body.provider).trim().toLowerCase();
      if (!VALID_LLM_PROVIDERS.has(candidate)) {
        return res.status(400).json({
          error: `Unsupported LLM provider "${body.provider}". Supported providers: ${[
            ...VALID_LLM_PROVIDERS,
          ].join(', ')}.`,
        });
      }
    }

    const rawVoiceMode = body.liveVoiceMode ?? body.live_voice_mode;
    if (rawVoiceMode !== undefined && rawVoiceMode !== null && String(rawVoiceMode).trim() !== '') {
      const normalizedMode = String(rawVoiceMode).trim().toLowerCase();
      if (!VALID_LIVE_VOICE_MODES.has(normalizedMode)) {
        return res.status(400).json({
          error: `Unsupported liveVoiceMode "${rawVoiceMode}". Supported modes: ${[
            ...VALID_LIVE_VOICE_MODES,
          ].join(', ')}.`,
        });
      }
    }

    const rawLiveSceneMonitoringEnabled =
      body.liveSceneMonitoringEnabled ?? body.live_scene_monitoring_enabled;
    const rawLiveSceneIntervalSec =
      body.liveSceneIntervalSec ?? body.live_scene_interval_sec;
    const rawLiveSceneModel = body.liveSceneModel ?? body.live_scene_model;
    const rawLiveVoiceEnabled = body.liveVoiceEnabled ?? body.live_voice_enabled;
    const rawRealtimeVoiceModel =
      body.realtimeVoiceModel ?? body.realtime_voice_model;
    const rawTtsVoice = body.ttsVoice ?? body.tts_voice;
    const rawProactiveSpokenCoaching =
      body.proactiveSpokenCoaching ?? body.proactive_spoken_coaching;
    const rawStrictAntiHintGuard =
      body.strictAntiHintGuard ?? body.strict_anti_hint_guard;

    const nextConfig = getEffectiveLlmConfig({
      ...(body.provider !== undefined ? { provider: body.provider } : {}),
      ...(body.apiUrl !== undefined ? { apiUrl: body.apiUrl } : {}),
      ...(body.apiKey !== undefined ? { apiKey: body.apiKey } : {}),
      ...(body.clearApiKey !== undefined ? { clearApiKey: Boolean(body.clearApiKey) } : {}),
      ...(body.model !== undefined ? { model: body.model } : {}),
      ...(body.sendKeyframes !== undefined ? { sendKeyframes: Boolean(body.sendKeyframes) } : {}),
      ...(body.enabled !== undefined ? { enabled: Boolean(body.enabled) } : {}),
      ...(rawLiveSceneMonitoringEnabled !== undefined
        ? { liveSceneMonitoringEnabled: Boolean(rawLiveSceneMonitoringEnabled) }
        : {}),
      ...(rawLiveSceneIntervalSec !== undefined
        ? { liveSceneIntervalSec: clampLiveSceneIntervalSec(rawLiveSceneIntervalSec, 30) }
        : {}),
      ...(rawLiveSceneModel !== undefined ? { liveSceneModel: String(rawLiveSceneModel) } : {}),
      ...(rawLiveVoiceEnabled !== undefined
        ? { liveVoiceEnabled: Boolean(rawLiveVoiceEnabled) }
        : {}),
      ...(rawVoiceMode !== undefined && rawVoiceMode !== null && String(rawVoiceMode).trim() !== ''
        ? { liveVoiceMode: String(rawVoiceMode).trim().toLowerCase() }
        : {}),
      ...(rawRealtimeVoiceModel !== undefined
        ? { realtimeVoiceModel: String(rawRealtimeVoiceModel) }
        : {}),
      ...(rawTtsVoice !== undefined ? { ttsVoice: String(rawTtsVoice) } : {}),
      ...(rawProactiveSpokenCoaching !== undefined
        ? { proactiveSpokenCoaching: Boolean(rawProactiveSpokenCoaching) }
        : {}),
      ...(rawStrictAntiHintGuard !== undefined
        ? { strictAntiHintGuard: Boolean(rawStrictAntiHintGuard) }
        : {}),
    });

    setSetting(LLM_CONFIG_SETTING_KEY, nextConfig);
    return res.json(sanitizeLlmConfig(nextConfig));
  });

  /**
   * POST /api/admin/llm-config/test
   * Tests active (or request-supplied) VLM/LLM configuration without crashing if offline or missing key.
   */
  router.post('/llm-config/test', async (req, res) => {
    const body = req.body && typeof req.body === 'object' ? req.body : {};
    if (body.provider !== undefined && body.provider !== null) {
      const candidate = String(body.provider).trim().toLowerCase();
      if (!VALID_LLM_PROVIDERS.has(candidate)) {
        return res.status(400).json({
          ok: false,
          error: `Unsupported LLM provider "${body.provider}".`,
        });
      }
    }

    const override = Object.keys(body).length > 0 ? body : null;
    const result = await testLlmConfig(override);
    return res.json(result);
  });

  /**
   * GET /api/admin/retention-policy
   * Returns active institutional FERPA/GDPR media retention & EU AI Act Art. 5 governance policy.
   */
  router.get('/retention-policy', (_req, res) => {
    const policy = getRetentionPolicy();
    return res.json(policy);
  });

  /**
   * PUT /api/admin/retention-policy
   * Validates and persists institutional media retention settings to SQLite settings['retention_policy'].
   */
  router.put('/retention-policy', (req, res) => {
    const body = req.body && typeof req.body === 'object' ? req.body : {};
    try {
      const updated = setRetentionPolicy(body);
      return res.json(updated);
    } catch (err) {
      return res.status(err.status || 400).json({
        error: err.message || 'Invalid retention policy configuration.',
      });
    }
  });

  /**
   * POST /api/admin/retention-purge
   * Executes a dry-run preview (`dryRun: true`, default) or live FERPA retention purge
   * (`dryRun: false`) of expired, unprotected recorded video clips.
   */
  router.post('/retention-purge', (req, res, next) => {
    try {
      const body = req.body && typeof req.body === 'object' ? req.body : {};
      const dryRun = body.dryRun !== undefined ? Boolean(body.dryRun) : true;
      const rawNow = body.nowMs ?? body.nowIso ?? body.asOf;
      let nowMs = Date.now();
      if (rawNow !== undefined && rawNow !== null) {
        const parsed = typeof rawNow === 'number' ? rawNow : Date.parse(String(rawNow));
        if (!Number.isFinite(parsed)) {
          return res.status(400).json({
            error: 'Invalid nowMs / asOf timestamp provided for retention sweep.',
          });
        }
        nowMs = parsed;
      }
      const actorName = String(
        body.actorName || body.actor_name || req.get('x-veritas-actor') || 'Institutional Privacy Officer'
      ).trim();

      const report = runRetentionSweep({ dryRun, nowMs, actorName });
      return res.json(report);
    } catch (err) {
      return next(err);
    }
  });

  return router;
}
