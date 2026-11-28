import { Router } from 'express';
import { setSetting } from '../db.js';
import {
  LLM_CONFIG_SETTING_KEY,
  VALID_LLM_PROVIDERS,
  getEffectiveLlmConfig,
  sanitizeLlmConfig,
  testLlmConfig,
} from '../services/llmAdjudicator.js';

export function createAdminConfigRouter() {
  const router = Router();

  /**
   * GET /api/admin/llm-config
   * Returns sanitized active VLM/LLM adjudicator configuration (never exposes plaintext apiKey).
   */
  router.get('/llm-config', (_req, res) => {
    const effective = getEffectiveLlmConfig();
    return res.json(sanitizeLlmConfig(effective));
  });

  /**
   * PUT /api/admin/llm-config
   * Persists VLM/LLM adjudicator settings to SQLite settings['llm_config'].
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

    const nextConfig = getEffectiveLlmConfig({
      ...(body.provider !== undefined ? { provider: body.provider } : {}),
      ...(body.apiUrl !== undefined ? { apiUrl: body.apiUrl } : {}),
      ...(body.apiKey !== undefined ? { apiKey: body.apiKey } : {}),
      ...(body.clearApiKey !== undefined ? { clearApiKey: Boolean(body.clearApiKey) } : {}),
      ...(body.model !== undefined ? { model: body.model } : {}),
      ...(body.sendKeyframes !== undefined ? { sendKeyframes: Boolean(body.sendKeyframes) } : {}),
      ...(body.enabled !== undefined ? { enabled: Boolean(body.enabled) } : {}),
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

  return router;
}
