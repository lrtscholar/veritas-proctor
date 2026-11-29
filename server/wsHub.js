import crypto from 'node:crypto';
import { WebSocketServer, WebSocket } from 'ws';
import {
  getSessionById,
  getSessionByPairingCode,
  getExamById,
  getUserById,
  updateSession,
  createEvent,
  addChatMessage,
  createAiProctorLog,
  computeServerClock,
} from './db.js';
import { computeRiskLevel } from '../shared/constants.js';

const WEBRTC_SIGNAL_TYPES = new Set([
  'webrtc_call_request',
  'webrtc_offer',
  'webrtc_answer',
  'webrtc_ice_candidate',
  'webrtc_hangup',
]);

function isPrivilegedRoleName(role) {
  return role === 'proctor' || role === 'admin';
}

function sendJson(ws, data) {
  if (!ws || ws.readyState !== WebSocket.OPEN) return false;
  try {
    ws.send(JSON.stringify(data));
    return true;
  } catch {
    return false;
  }
}

function envelope(type, sessionId, payload = {}) {
  return {
    type,
    sessionId: sessionId || null,
    payload,
    timestamp: new Date().toISOString(),
  };
}

export function createWsHub(httpServer, options = {}) {
  const envGrace =
    process.env.COMPANION_GRACE_MS !== undefined
      ? Number(process.env.COMPANION_GRACE_MS)
      : 12000;
  const companionGraceMs =
    options.companionGraceMs !== undefined && options.companionGraceMs !== null
      ? Math.max(0, Number(options.companionGraceMs))
      : Number.isFinite(envGrace)
      ? Math.max(0, envGrace)
      : 12000;

  const wss = new WebSocketServer({
    noServer: true,
    maxPayload: 2 * 1024 * 1024,
  });

  const handleUpgrade = (req, socket, head) => {
    try {
      const parsed = new URL(req.url || '/', 'http://localhost');
      if (parsed.pathname !== '/ws') {
        socket.write('HTTP/1.1 404 Not Found\r\nConnection: close\r\n\r\n');
        socket.destroy();
        return;
      }
      wss.handleUpgrade(req, socket, head, (ws) => {
        wss.emit('connection', ws, req);
      });
    } catch {
      try {
        socket.destroy();
      } catch {
        // ignore
      }
    }
  };
  httpServer.on('upgrade', handleUpgrade);

  /**
   * @type {Map<string, {
   *   student: WebSocket|null,
   *   companion: WebSocket|null,
   *   proctors: Set<WebSocket>,
   *   lastPrimaryFrame: any,
   *   lastCompanionTelemetry: any,
   *   latestTelemetry: { tcnAttention: any },
   *   activeCalls: Map<string, { callId: string, proctorWs: WebSocket, proctorClientId: string, targetRole: string, startedAt: string }>,
   *   lastWebrtcProctor: WebSocket|null,
   * }>}
   */
  const rooms = new Map();
  /** @type {Set<WebSocket>} */
  const fleetProctors = new Set();
  /** @type {Map<string, { tcnAttention: any, updatedAt: string }>} */
  const latestTelemetry = new Map();
  /** @type {Map<string, Array<{ eventId: string|null, eventType: string, severity: string, source: string, description: string, timestamp: string, snapshotData: string }>>} */
  const latestSnapshots = new Map();
  const MAX_CACHED_SNAPSHOTS_PER_SESSION = 20;
  /** @type {Map<string, { timer: NodeJS.Timeout, disconnectedAt: string, graceMs: number }>} */
  const companionGraceTimers = new Map();

  function getRecentSnapshots(sessionId) {
    if (!sessionId) return [];
    return [...(latestSnapshots.get(sessionId) || [])];
  }

  function recordQuestionableSnapshot(sessionId, payload, excludeWs = null) {
    if (!sessionId || !payload || typeof payload.snapshotData !== 'string' || !payload.snapshotData.trim()) {
      return null;
    }

    const snap = {
      eventId: payload.eventId || payload.id || null,
      eventType: String(payload.eventType || payload.event_type || 'questionable_snapshot'),
      severity: String(payload.severity || 'medium').toLowerCase(),
      source: String(payload.source || 'primary_cam'),
      description: String(payload.description || ''),
      timestamp: payload.timestamp || new Date().toISOString(),
      snapshotData: payload.snapshotData,
    };

    const existing = latestSnapshots.get(sessionId) || [];
    const deduped = snap.eventId
      ? existing.filter((item) => item.eventId !== snap.eventId)
      : existing;
    deduped.push(snap);
    if (deduped.length > MAX_CACHED_SNAPSHOTS_PER_SESSION) {
      deduped.splice(0, deduped.length - MAX_CACHED_SNAPSHOTS_PER_SESSION);
    }
    latestSnapshots.set(sessionId, deduped);

    const out = envelope('questionable_snapshot', sessionId, snap);
    broadcastToProctors(sessionId, out, excludeWs);
    return snap;
  }

  function cancelCompanionGraceTimer(sessionId) {
    const pending = companionGraceTimers.get(sessionId);
    if (!pending) return null;
    clearTimeout(pending.timer);
    companionGraceTimers.delete(sessionId);
    return pending;
  }

  function getOrCreateRoom(sessionId) {
    if (!rooms.has(sessionId)) {
      rooms.set(sessionId, {
        student: null,
        companion: null,
        proctors: new Set(),
        lastPrimaryFrame: null,
        lastCompanionTelemetry: null,
        latestTelemetry: {
          tcnAttention: latestTelemetry.get(sessionId)?.tcnAttention || null,
        },
        activeCalls: new Map(),
        lastWebrtcProctor: null,
      });
    }
    return rooms.get(sessionId);
  }

  function cleanupRoomIfEmpty(sessionId) {
    const room = rooms.get(sessionId);
    if (!room) return;
    if (!room.student && !room.companion && room.proctors.size === 0) {
      rooms.delete(sessionId);
    }
  }

  function getPresence(sessionId) {
    const room = rooms.get(sessionId);
    return {
      studentConnected: Boolean(room?.student && room.student.readyState === WebSocket.OPEN),
      companionConnected: Boolean(
        room?.companion && room.companion.readyState === WebSocket.OPEN
      ),
      proctorCount: room ? room.proctors.size : 0,
      fleetProctorsCount: fleetProctors.size,
      activeWebrtcCalls: room ? room.activeCalls.size : 0,
    };
  }

  function broadcastToProctors(sessionId, messageObj, excludeWs = null) {
    const targets = new Set(fleetProctors);
    if (sessionId && rooms.has(sessionId)) {
      for (const p of rooms.get(sessionId).proctors) {
        targets.add(p);
      }
    }
    let delivered = 0;
    for (const ws of targets) {
      if (ws === excludeWs) continue;
      if (sendJson(ws, messageObj)) delivered += 1;
    }
    return delivered;
  }

  function sendToStudent(sessionId, messageObj) {
    const room = rooms.get(sessionId);
    if (!room?.student) return false;
    return sendJson(room.student, messageObj);
  }

  function sendToCompanion(sessionId, messageObj) {
    const room = rooms.get(sessionId);
    if (!room?.companion) return false;
    return sendJson(room.companion, messageObj);
  }

  function broadcastToSession(sessionId, messageObj, excludeWs = null) {
    const targets = new Set(fleetProctors);
    const room = rooms.get(sessionId);
    if (room) {
      if (room.student) targets.add(room.student);
      if (room.companion) targets.add(room.companion);
      for (const p of room.proctors) targets.add(p);
    }
    let delivered = 0;
    for (const ws of targets) {
      if (ws === excludeWs) continue;
      if (sendJson(ws, messageObj)) delivered += 1;
    }
    return delivered;
  }

  function broadcastAiEvent(sessionId, type, payload = {}, options = {}) {
    if (!sessionId || !type) {
      return { deliveredToProctors: 0, deliveredToStudent: false };
    }
    const includeStudent = options.includeStudent !== false;
    const excludeWs = options.excludeWs || null;
    const msg = envelope(type, sessionId, payload || {});
    const deliveredToProctors = broadcastToProctors(sessionId, msg, excludeWs);
    const deliveredToStudent = includeStudent
      ? sendToStudent(
          sessionId,
          options.studentPayload
            ? envelope(type, sessionId, options.studentPayload)
            : msg
        )
      : false;
    return { deliveredToProctors, deliveredToStudent };
  }

  function handleProctorSpeak(sessionId, payload = {}, originWs = null) {
    if (!sessionId) return null;
    const message = String(payload?.message || '').trim();
    if (!message) return null;
    const session = getSessionById(sessionId);
    if (!session) return null;

    const proctorName = String(
      payload?.proctorName || payload?.proctor_name || 'Southern College Proctor'
    ).trim();
    const voice =
      String(payload?.voice || payload?.voiceId || payload?.voice_id || '').trim() || null;
    const priority = String(payload?.priority || 'normal').trim();
    const category = String(payload?.category || 'proctor_announcement').trim();

    const log = createAiProctorLog({
      sessionId,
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
      sessionId,
      senderRole: 'proctor',
      senderName: proctorName,
      message,
    });

    const speakEnv = envelope('proctor_speak', sessionId, {
      message,
      proctorName,
      voice,
      priority,
      category,
      log,
      chatMessage,
    });

    const deliveredToStudent = sendToStudent(sessionId, speakEnv);
    broadcastToProctors(sessionId, speakEnv, originWs);

    const chatEnv = envelope('proctor_chat', sessionId, chatMessage);
    sendToStudent(sessionId, chatEnv);
    broadcastToProctors(sessionId, chatEnv, originWs);

    return {
      sessionId,
      message,
      proctorName,
      voice,
      priority,
      category,
      deliveredToStudent,
      log,
      chatMessage,
    };
  }

  function hydrateProctorSession(ws, sessionId) {
    if (!sessionId) return;
    const room = rooms.get(sessionId);
    if (room?.lastPrimaryFrame) {
      sendJson(ws, envelope('primary_frame', sessionId, room.lastPrimaryFrame));
    }
    if (room?.lastCompanionTelemetry) {
      sendJson(
        ws,
        envelope('companion_telemetry', sessionId, room.lastCompanionTelemetry)
      );
    }
    const cachedTcn =
      room?.latestTelemetry?.tcnAttention || latestTelemetry.get(sessionId)?.tcnAttention;
    if (cachedTcn) {
      sendJson(ws, envelope('tcn_attention_update', sessionId, cachedTcn));
    }
    const cachedSnaps = latestSnapshots.get(sessionId);
    if (cachedSnaps && cachedSnaps.length > 0) {
      for (const snap of cachedSnaps) {
        sendJson(ws, envelope('questionable_snapshot', sessionId, snap));
      }
    }
  }

  function handleProctorControl(sessionId, payload, originWs = null) {
    const action = String(payload?.action || '').toLowerCase();
    const validActions = new Set(['pause', 'resume', 'terminate', 'warn']);
    if (!sessionId || !validActions.has(action)) return null;

    const session = getSessionById(sessionId);
    if (!session) return null;

    const proctorName = payload?.proctorName || 'Southern College Proctor';
    const rawWarningCategory =
      payload?.warningCategory ?? payload?.warning_category ?? payload?.category ?? null;
    const warningCategory = rawWarningCategory
      ? String(rawWarningCategory).trim().toLowerCase()
      : null;

    const defaultCategoryMessages = {
      body_visibility:
        'Please adjust your webcam framing so your face, shoulders, and both hands remain clearly visible.',
      gaze:
        'Please keep your eyes focused on your examination screen and avoid repeated off-screen glances.',
      device:
        'Please ensure all unauthorized electronic devices, phones, and notes are removed from your testing workspace.',
    };

    const message =
      String(payload?.message || '').trim() ||
      (action === 'warn' && warningCategory && defaultCategoryMessages[warningCategory]
        ? defaultCategoryMessages[warningCategory]
        : '');
    const nowMs = Date.now();
    const nowIso = new Date(nowMs).toISOString();

    let nextStatus = session.status;
    const updatePatch = {};

    if (action === 'pause') {
      nextStatus = 'paused';
      cancelCompanionGraceTimer(sessionId);
      if (!session.pausedAt) {
        updatePatch.pausedAt = nowIso;
      }
    } else if (action === 'resume') {
      nextStatus = 'in_progress';
      if (session.pausedAt) {
        const pauseDeltaMs = Math.max(0, nowMs - new Date(session.pausedAt).getTime());
        updatePatch.accumulatedPauseMs = (session.accumulatedPauseMs || 0) + pauseDeltaMs;
        updatePatch.pausedAt = null;
      }
    } else if (action === 'terminate') {
      nextStatus = 'terminated';
      cancelCompanionGraceTimer(sessionId);
      if (session.pausedAt) {
        const pauseDeltaMs = Math.max(0, nowMs - new Date(session.pausedAt).getTime());
        updatePatch.accumulatedPauseMs = (session.accumulatedPauseMs || 0) + pauseDeltaMs;
        updatePatch.pausedAt = null;
      }
    }

    if (nextStatus !== session.status) {
      updatePatch.status = nextStatus;
    }

    const updatedSession =
      Object.keys(updatePatch).length > 0
        ? updateSession(sessionId, updatePatch)
        : session;

    const exam = getExamById(session.examId);
    const user = getUserById(session.userId);
    const serverClock = computeServerClock(updatedSession, exam, user, nowMs);

    const severityMap = {
      warn: 'medium',
      pause: 'high',
      resume: 'info',
      terminate: 'critical',
    };

    const event = createEvent({
      sessionId,
      source: 'proctor',
      eventType: `proctor_${action}`,
      severity: severityMap[action] || 'medium',
      confidence: 1.0,
      description:
        message ||
        `Proctor ${proctorName} issued live "${action}" control action on session.`,
      metadata: {
        action,
        proctorName,
        ...(warningCategory ? { warningCategory } : {}),
        previousStatus: session.status,
        nextStatus: updatedSession.status,
        accumulatedPauseMs: updatedSession.accumulatedPauseMs,
      },
    });

    let chatMessage = null;
    if (message) {
      chatMessage = addChatMessage({
        sessionId,
        senderRole: 'proctor',
        senderName: proctorName,
        message,
      });
    }

    const controlMsg = envelope('proctor_control', sessionId, {
      action,
      message,
      proctorName,
      ...(warningCategory ? { warningCategory } : {}),
      status: updatedSession.status,
      serverClock,
      event,
      chatMessage,
    });

    const deliveredToStudent = sendToStudent(sessionId, controlMsg);
    sendToCompanion(sessionId, controlMsg);
    broadcastToProctors(sessionId, controlMsg, originWs);

    if (action === 'warn' && warningCategory === 'body_visibility') {
      const bodyWarnMsg = envelope('body_part_warning', sessionId, {
        warningCategory,
        message,
        proctorName,
        missingParts: Array.isArray(payload?.missingParts) ? payload.missingParts : [],
        event,
      });
      sendToStudent(sessionId, bodyWarnMsg);
      broadcastToProctors(sessionId, bodyWarnMsg, originWs);
    }

    if (chatMessage) {
      const chatEnv = envelope('proctor_chat', sessionId, chatMessage);
      sendToStudent(sessionId, chatEnv);
      broadcastToProctors(sessionId, chatEnv, originWs);
    }

    return {
      session: updatedSession,
      action,
      ...(warningCategory ? { warningCategory } : {}),
      deliveredToStudent,
      serverClock,
      event,
      chatMessage,
    };
  }

  function finalizeCompanionDisconnect(closedSessionId, disconnectedAt) {
    const room = rooms.get(closedSessionId);
    if (room?.companion && room.companion.readyState === WebSocket.OPEN) {
      return;
    }

    const session = getSessionById(closedSessionId);
    if (!session) {
      cleanupRoomIfEmpty(closedSessionId);
      return;
    }

    const isActiveExam = session.status === 'in_progress';
    const nextCompanionStatus = {
      ...(session.companionStatus || {}),
      connected: false,
      status: 'disconnected',
      disconnectedAt,
    };

    const nextTrust = isActiveExam
      ? Math.max(0, Math.round(session.trustScore - 18))
      : session.trustScore;

    updateSession(closedSessionId, {
      companionConnected: false,
      companionStatus: nextCompanionStatus,
      ...(isActiveExam
        ? { trustScore: nextTrust, riskLevel: computeRiskLevel(nextTrust) }
        : {}),
    });

    const disconnectEnv = envelope('companion_disconnected', closedSessionId, {
      reason: isActiveExam
        ? 'Mobile peripheral camera disconnected during active exam'
        : 'Companion camera disconnected',
      activeExamInterrupt: isActiveExam,
      graceExpired: isActiveExam && companionGraceMs > 0,
      presence: getPresence(closedSessionId),
    });
    sendToStudent(closedSessionId, disconnectEnv);
    broadcastToProctors(closedSessionId, disconnectEnv);

    if (isActiveExam) {
      const alertEvent = createEvent({
        sessionId: closedSessionId,
        source: 'companion_cam',
        eventType: 'companion_disconnected',
        severity: 'high',
        confidence: 1.0,
        description:
          companionGraceMs > 0
            ? `Mobile peripheral companion camera failed to reconnect within ${Math.round(companionGraceMs / 1000)}s grace window while exam was in progress (possible device pickup or app backgrounding).`
            : 'Mobile peripheral companion camera socket disconnected while exam was in progress (possible device pickup or app backgrounding).',
        metadata: {
          pairingCode: session.pairingCode,
          previousTrustScore: session.trustScore,
          updatedTrustScore: nextTrust,
          graceMs: companionGraceMs,
        },
      });

      const alertEnv = envelope('telemetry_alert', closedSessionId, {
        event: alertEvent,
        trustScore: nextTrust,
        riskLevel: computeRiskLevel(nextTrust),
      });
      sendToStudent(closedSessionId, alertEnv);
      broadcastToProctors(closedSessionId, alertEnv);
    }

    cleanupRoomIfEmpty(closedSessionId);
  }

  function handleWebRtcSignal(ws, type, msg, targetSessionId, payload) {
    const isPrivilegedRole = isPrivilegedRoleName(ws.meta.role);

    // Strict RBAC: ONLY proctor/admin may initiate live WebRTC pop-in calls or offers
    if ((type === 'webrtc_call_request' || type === 'webrtc_offer') && !isPrivilegedRole) {
      sendJson(
        ws,
        envelope('error', ws.meta.sessionId || null, {
          code: 'FORBIDDEN',
          message: `Only authorized proctor or admin connections may initiate ${type}.`,
        })
      );
      return;
    }

    // Strict session isolation: non-privileged peers cannot spoof a foreign sessionId
    if (!isPrivilegedRole && msg?.sessionId && msg.sessionId !== ws.meta.sessionId) {
      sendJson(
        ws,
        envelope('error', ws.meta.sessionId || null, {
          code: 'FORBIDDEN',
          message: 'Cross-session WebRTC signaling is strictly prohibited.',
        })
      );
      return;
    }

    if (!targetSessionId) return;

    const room = getOrCreateRoom(targetSessionId);
    const callId = payload?.callId || (type === 'webrtc_call_request' ? crypto.randomUUID() : null);

    if (isPrivilegedRole) {
      const existingCall = callId ? room.activeCalls.get(callId) : null;
      const requestedTarget = String(
        payload?.targetRole || payload?.target || existingCall?.targetRole || 'student'
      ).toLowerCase();
      const targetRole = requestedTarget === 'companion' ? 'companion' : 'student';

      if (type === 'webrtc_call_request' || type === 'webrtc_offer') {
        room.lastWebrtcProctor = ws;
        if (callId) {
          room.activeCalls.set(callId, {
            callId,
            proctorWs: ws,
            proctorClientId: ws.clientId,
            targetRole,
            startedAt: existingCall?.startedAt || new Date().toISOString(),
          });
        }
      } else if (type === 'webrtc_hangup') {
        if (callId) {
          room.activeCalls.delete(callId);
        } else {
          for (const [cid, rec] of room.activeCalls.entries()) {
            if (rec.proctorWs === ws || rec.targetRole === targetRole) {
              room.activeCalls.delete(cid);
            }
          }
        }
        if (room.activeCalls.size === 0 && room.lastWebrtcProctor === ws) {
          room.lastWebrtcProctor = null;
        }
      }

      const out = envelope(type, targetSessionId, {
        ...payload,
        ...(callId ? { callId } : {}),
        targetRole,
        fromRole: ws.meta.role,
        fromClientId: ws.clientId,
        ...(type === 'webrtc_call_request'
          ? { proctorName: payload?.proctorName || 'Southern College Proctor' }
          : {}),
      });

      const delivered =
        targetRole === 'companion'
          ? sendToCompanion(targetSessionId, out)
          : sendToStudent(targetSessionId, out);

      if (!delivered && type === 'webrtc_call_request') {
        if (callId) room.activeCalls.delete(callId);
        sendJson(
          ws,
          envelope('webrtc_peer_offline', targetSessionId, {
            callId,
            targetRole,
            reason: `Target ${targetRole} peer is not currently connected.`,
          })
        );
      }
      return;
    }

    // Student or companion peer -> ALWAYS routes strictly to proctor(s) of ws.meta.sessionId
    const out = envelope(type, targetSessionId, {
      ...payload,
      ...(callId ? { callId } : {}),
      fromRole: ws.meta.role,
      fromClientId: ws.clientId,
      targetRole: 'proctor',
    });

    const callRec = callId ? room.activeCalls.get(callId) : null;
    if (type === 'webrtc_hangup') {
      if (callId) {
        room.activeCalls.delete(callId);
      } else {
        for (const [cid, rec] of room.activeCalls.entries()) {
          if (rec.targetRole === ws.meta.role) {
            room.activeCalls.delete(cid);
          }
        }
      }
    }

    if (callRec?.proctorWs && callRec.proctorWs.readyState === WebSocket.OPEN) {
      sendJson(callRec.proctorWs, out);
      return;
    }
    if (room.lastWebrtcProctor && room.lastWebrtcProctor.readyState === WebSocket.OPEN) {
      sendJson(room.lastWebrtcProctor, out);
      return;
    }
    broadcastToProctors(targetSessionId, out, ws);
  }

  wss.on('connection', (ws, req) => {
    ws.isAlive = true;
    ws.clientId = crypto.randomUUID();
    ws.on('pong', () => {
      ws.isAlive = true;
    });

    const url = new URL(req.url || '/ws', 'http://localhost');
    const role = (url.searchParams.get('role') || 'proctor').toLowerCase();
    let sessionId = url.searchParams.get('sessionId') || '';
    const code = url.searchParams.get('code') || '';

    if (!sessionId && code) {
      const found = getSessionByPairingCode(code);
      if (found) sessionId = found.id;
    }

    ws.meta = { role, sessionId, code };

    if (isPrivilegedRoleName(role)) {
      fleetProctors.add(ws);
      if (sessionId) {
        const room = getOrCreateRoom(sessionId);
        room.proctors.add(ws);
      }
    } else if (role === 'student' && sessionId) {
      const room = getOrCreateRoom(sessionId);
      room.student = ws;
    } else if (role === 'companion' && sessionId) {
      const room = getOrCreateRoom(sessionId);
      room.companion = ws;
      const pendingGrace = cancelCompanionGraceTimer(sessionId);

      const existingSession = getSessionById(sessionId);
      if (existingSession) {
        const nowIso = new Date().toISOString();
        const nextCompanionStatus = {
          ...(existingSession.companionStatus || {}),
          connected: true,
          pairedAt: existingSession.companionStatus?.pairedAt || nowIso,
          lastHeartbeat: nowIso,
          status: 'paired_monitoring',
          ...(pendingGrace ? { reconnectedAt: nowIso } : {}),
        };
        updateSession(sessionId, {
          companionConnected: true,
          companionStatus: nextCompanionStatus,
        });

        if (pendingGrace) {
          const downtimeMs = Math.max(
            0,
            Date.now() - new Date(pendingGrace.disconnectedAt).getTime()
          );
          const reconnectedMsg = envelope('companion_reconnected', sessionId, {
            pairingCode: existingSession.pairingCode,
            downtimeMs,
            graceMs: pendingGrace.graceMs,
            penaltyApplied: false,
            companionStatus: nextCompanionStatus,
            presence: getPresence(sessionId),
          });
          sendToStudent(sessionId, reconnectedMsg);
          broadcastToProctors(sessionId, reconnectedMsg);
        }

        const pairedMsg = envelope('companion_paired', sessionId, {
          pairingCode: existingSession.pairingCode,
          companionStatus: nextCompanionStatus,
          presence: getPresence(sessionId),
          recoveredWithinGrace: Boolean(pendingGrace),
        });
        sendToStudent(sessionId, pairedMsg);
        broadcastToProctors(sessionId, pairedMsg);
      }
    }

    const joinedPresence = sessionId
      ? getPresence(sessionId)
      : { studentConnected: false, companionConnected: false, proctorCount: fleetProctors.size };

    sendJson(
      ws,
      envelope('session_joined', sessionId, {
        role,
        sessionId: sessionId || null,
        presence: joinedPresence,
      })
    );

    // Immediately hydrate late-joining proctor/admin with cached frames, TCN attention & questionable snapshots
    if (isPrivilegedRoleName(role)) {
      if (sessionId) {
        hydrateProctorSession(ws, sessionId);
      } else {
        for (const [sid, entry] of latestTelemetry.entries()) {
          if (entry?.tcnAttention) {
            sendJson(ws, envelope('tcn_attention_update', sid, entry.tcnAttention));
          }
        }
        for (const [sid, snaps] of latestSnapshots.entries()) {
          for (const snap of snaps) {
            sendJson(ws, envelope('questionable_snapshot', sid, snap));
          }
        }
      }
    }

    ws.on('message', (raw) => {
      let msg;
      try {
        msg = JSON.parse(raw.toString('utf8'));
      } catch {
        return;
      }

      const type = msg?.type;
      const isPrivilegedRole = isPrivilegedRoleName(ws.meta.role);
      const targetSessionId = isPrivilegedRole
        ? msg?.sessionId || ws.meta.sessionId
        : ws.meta.sessionId;
      const payload = msg?.payload || {};

      if (type === 'ping') {
        sendJson(ws, envelope('pong', targetSessionId, { ok: true }));
        return;
      }

      if (type === 'subscribe_session' && isPrivilegedRole && targetSessionId) {
        if (ws.meta.sessionId && rooms.has(ws.meta.sessionId)) {
          rooms.get(ws.meta.sessionId).proctors.delete(ws);
          cleanupRoomIfEmpty(ws.meta.sessionId);
        }
        ws.meta.sessionId = targetSessionId;
        const room = getOrCreateRoom(targetSessionId);
        room.proctors.add(ws);
        sendJson(
          ws,
          envelope('session_joined', targetSessionId, {
            role: ws.meta.role,
            sessionId: targetSessionId,
            presence: getPresence(targetSessionId),
          })
        );
        hydrateProctorSession(ws, targetSessionId);
        return;
      }

      // RBAC-hardened WebRTC live pop-in signaling relay
      if (WEBRTC_SIGNAL_TYPES.has(type)) {
        handleWebRtcSignal(ws, type, msg, targetSessionId, payload);
        return;
      }

      if (!targetSessionId) return;

      // Tier 2 Temporal Convolutional Network (TCN) attention telemetry & CheatBench state
      if (type === 'tcn_attention_update') {
        if (ws.meta.role !== 'student' && !isPrivilegedRole) {
          sendJson(
            ws,
            envelope('error', targetSessionId, {
              code: 'FORBIDDEN',
              message: 'Only student or authorized proctor sockets may emit tcn_attention_update.',
            })
          );
          return;
        }

        const cachedTcn = {
          ...payload,
          attentionWeights: Array.isArray(payload.attentionWeights)
            ? payload.attentionWeights
            : [],
          peakSecondOffset: payload.peakSecondOffset ?? null,
          cheatBenchState: payload.cheatBenchState ?? 'benign',
          trustScore: payload.trustScore ?? null,
          riskLevel: payload.riskLevel ?? null,
          modelArch: payload.modelArch ?? 'integrity_temporal_tcn',
          updatedAt: new Date().toISOString(),
        };

        const room = getOrCreateRoom(targetSessionId);
        room.latestTelemetry = {
          ...(room.latestTelemetry || {}),
          tcnAttention: cachedTcn,
        };
        latestTelemetry.set(targetSessionId, {
          ...(latestTelemetry.get(targetSessionId) || {}),
          tcnAttention: cachedTcn,
          updatedAt: cachedTcn.updatedAt,
        });

        const out = envelope('tcn_attention_update', targetSessionId, cachedTcn);
        broadcastToProctors(targetSessionId, out, ws);
        return;
      }

      if (type === 'companion_telemetry') {
        if (ws.meta.role !== 'companion' && !isPrivilegedRole) {
          sendJson(
            ws,
            envelope('error', targetSessionId, {
              code: 'FORBIDDEN',
              message: 'Only paired companion or authorized proctor sockets may emit companion_telemetry.',
            })
          );
          return;
        }
        const room = getOrCreateRoom(targetSessionId);
        room.lastCompanionTelemetry = payload;

        const existing = getSessionById(targetSessionId);
        if (existing) {
          const { thumbnailDataUrl, ...compactMetrics } = payload;
          updateSession(targetSessionId, {
            companionConnected: true,
            companionStatus: {
              ...(existing.companionStatus || {}),
              ...compactMetrics,
              connected: true,
              hasThumbnail: Boolean(thumbnailDataUrl),
              lastHeartbeat: new Date().toISOString(),
            },
          });
        }

        const out = envelope('companion_telemetry', targetSessionId, payload);
        sendToStudent(targetSessionId, out);
        broadcastToProctors(targetSessionId, out, ws);
        return;
      }

      if (type === 'primary_frame') {
        if (ws.meta.role !== 'student' && !isPrivilegedRole) {
          sendJson(
            ws,
            envelope('error', targetSessionId, {
              code: 'FORBIDDEN',
              message: 'Only student or authorized proctor sockets may emit primary_frame.',
            })
          );
          return;
        }
        const room = getOrCreateRoom(targetSessionId);
        room.lastPrimaryFrame = payload;
        const out = envelope('primary_frame', targetSessionId, payload);
        broadcastToProctors(targetSessionId, out, ws);
        return;
      }

      if (type === 'telemetry_alert') {
        const out = envelope('telemetry_alert', targetSessionId, payload);
        broadcastToProctors(targetSessionId, out, ws);
        if (ws.meta.role !== 'student') {
          sendToStudent(targetSessionId, out);
        }
        return;
      }

      if (type === 'proctor_chat') {
        const text = String(payload?.message || '').trim();
        if (!text) return;
        const senderRole =
          ws.meta.role === 'student'
            ? 'student'
            : ws.meta.role === 'companion'
            ? 'companion'
            : 'proctor';
        const senderName =
          payload?.senderName ||
          (senderRole === 'student' ? 'MBA Candidate' : 'Southern College Proctor');

        const saved = addChatMessage({
          sessionId: targetSessionId,
          senderRole,
          senderName,
          message: text,
        });

        const out = envelope('proctor_chat', targetSessionId, saved);
        sendToStudent(targetSessionId, out);
        broadcastToProctors(targetSessionId, out);
        return;
      }

      if (type === 'questionable_snapshot') {
        if (ws.meta.role !== 'student' && ws.meta.role !== 'companion' && !isPrivilegedRole) {
          sendJson(
            ws,
            envelope('error', ws.meta.sessionId || null, {
              code: 'FORBIDDEN',
              message: 'Unauthorized role cannot emit questionable_snapshot.',
            })
          );
          return;
        }
        // Strict session isolation: student/companion sockets can NEVER spoof a foreign sessionId
        if (!isPrivilegedRole && msg?.sessionId && msg.sessionId !== ws.meta.sessionId) {
          sendJson(
            ws,
            envelope('error', ws.meta.sessionId || null, {
              code: 'FORBIDDEN',
              message: 'Cross-session questionable_snapshot emission is strictly prohibited.',
            })
          );
          return;
        }
        const boundSessionId = isPrivilegedRole ? targetSessionId : ws.meta.sessionId;
        if (!boundSessionId || typeof payload?.snapshotData !== 'string' || !payload.snapshotData.trim()) {
          return;
        }
        recordQuestionableSnapshot(
          boundSessionId,
          {
            eventId: payload.eventId || null,
            eventType: payload.eventType || 'questionable_snapshot',
            severity: payload.severity || 'medium',
            source:
              payload.source ||
              (ws.meta.role === 'companion' ? 'companion_cam' : 'primary_cam'),
            description: payload.description || '',
            timestamp: payload.timestamp || new Date().toISOString(),
            snapshotData: payload.snapshotData,
          },
          ws
        );
        return;
      }

      if (type === 'body_part_warning') {
        if (isPrivilegedRole) {
          handleProctorControl(
            targetSessionId,
            {
              ...payload,
              action: 'warn',
              warningCategory: payload?.warningCategory || 'body_visibility',
              message:
                payload?.message ||
                'Please keep your face, shoulders, and both hands clearly visible inside the camera frame.',
            },
            ws
          );
          return;
        }
        if (ws.meta.role === 'student') {
          if (msg?.sessionId && msg.sessionId !== ws.meta.sessionId) {
            sendJson(
              ws,
              envelope('error', ws.meta.sessionId || null, {
                code: 'FORBIDDEN',
                message: 'Cross-session body_part_warning emission is strictly prohibited.',
              })
            );
            return;
          }
          const boundSessionId = ws.meta.sessionId;
          if (!boundSessionId) return;
          const out = envelope('body_part_warning', boundSessionId, {
            ...payload,
            source: payload?.source || 'primary_cam',
            warningCategory: payload?.warningCategory || 'body_visibility',
          });
          broadcastToProctors(boundSessionId, out, ws);
        }
        return;
      }

      if (type === 'send_student_warning') {
        if (!isPrivilegedRole) {
          sendJson(
            ws,
            envelope('error', targetSessionId, {
              code: 'FORBIDDEN',
              message: 'Only authorized proctor connections may emit send_student_warning.',
            })
          );
          return;
        }
        handleProctorControl(
          targetSessionId,
          {
            ...payload,
            action: 'warn',
            warningCategory:
              payload?.warningCategory || payload?.warning_category || payload?.category || 'general',
          },
          ws
        );
        return;
      }

      if (type === 'proctor_speak') {
        if (!isPrivilegedRole) {
          sendJson(
            ws,
            envelope('error', targetSessionId, {
              code: 'FORBIDDEN',
              message: 'Only authorized proctor or admin connections may emit proctor_speak.',
            })
          );
          return;
        }
        handleProctorSpeak(targetSessionId, payload, ws);
        return;
      }

      if (type === 'request_live_scene_scan') {
        if (!isPrivilegedRole) {
          sendJson(
            ws,
            envelope('error', targetSessionId, {
              code: 'FORBIDDEN',
              message:
                'Only authorized proctor or admin connections may emit request_live_scene_scan.',
            })
          );
          return;
        }
        const scanEnv = envelope('request_live_scene_scan', targetSessionId, {
          reason: String(payload?.reason || 'proctor_requested'),
          proctorName: String(
            payload?.proctorName || payload?.proctor_name || 'Southern College Proctor'
          ),
          includeCompanion: payload?.includeCompanion !== false,
          requestedAt: new Date().toISOString(),
        });
        sendToStudent(targetSessionId, scanEnv);
        broadcastToProctors(targetSessionId, scanEnv, ws);
        return;
      }

      if (type === 'proctor_control') {
        if (!isPrivilegedRole) {
          sendJson(
            ws,
            envelope('error', targetSessionId, {
              code: 'FORBIDDEN',
              message: 'Only authorized proctor connections may issue proctor_control commands.',
            })
          );
          return;
        }
        handleProctorControl(targetSessionId, payload, ws);
      }
    });

    ws.on('close', () => {
      const { role: closedRole, sessionId: closedSessionId } = ws.meta || {};
      if (isPrivilegedRoleName(closedRole)) {
        fleetProctors.delete(ws);

        // Terminate any active WebRTC calls initiated by this disconnecting proctor
        for (const [sid, room] of rooms.entries()) {
          for (const [cid, rec] of room.activeCalls.entries()) {
            if (rec.proctorWs === ws) {
              room.activeCalls.delete(cid);
              const hangupMsg = envelope('webrtc_hangup', sid, {
                callId: cid,
                reason: 'proctor_disconnected',
                fromRole: closedRole,
                targetRole: rec.targetRole,
              });
              if (rec.targetRole === 'companion') sendToCompanion(sid, hangupMsg);
              else sendToStudent(sid, hangupMsg);
            }
          }
          if (room.lastWebrtcProctor === ws) {
            room.lastWebrtcProctor = null;
          }
        }

        if (closedSessionId && rooms.has(closedSessionId)) {
          rooms.get(closedSessionId).proctors.delete(ws);
          cleanupRoomIfEmpty(closedSessionId);
        }
        return;
      }

      if (!closedSessionId || !rooms.has(closedSessionId)) return;
      const room = rooms.get(closedSessionId);

      // Notify proctor if a student/companion drops mid-WebRTC call
      for (const [cid, rec] of room.activeCalls.entries()) {
        if (rec.targetRole === closedRole) {
          room.activeCalls.delete(cid);
          const hangupMsg = envelope('webrtc_hangup', closedSessionId, {
            callId: cid,
            reason: `${closedRole}_disconnected`,
            fromRole: closedRole,
            targetRole: 'proctor',
          });
          if (rec.proctorWs && rec.proctorWs.readyState === WebSocket.OPEN) {
            sendJson(rec.proctorWs, hangupMsg);
          } else {
            broadcastToProctors(closedSessionId, hangupMsg);
          }
        }
      }

      if (closedRole === 'student' && room.student === ws) {
        room.student = null;
        cleanupRoomIfEmpty(closedSessionId);
        return;
      }

      if (closedRole === 'companion' && room.companion === ws) {
        room.companion = null;
        const session = getSessionById(closedSessionId);
        const disconnectedAt = new Date().toISOString();

        if (!session) {
          cleanupRoomIfEmpty(closedSessionId);
          return;
        }

        const isActiveExam = session.status === 'in_progress';
        if (isActiveExam && companionGraceMs > 0) {
          cancelCompanionGraceTimer(closedSessionId);
          updateSession(closedSessionId, {
            companionStatus: {
              ...(session.companionStatus || {}),
              status: 'reconnecting',
              disconnectedAt,
              graceMs: companionGraceMs,
            },
          });

          const reconnectingEnv = envelope('companion_reconnecting', closedSessionId, {
            graceMs: companionGraceMs,
            disconnectedAt,
            reason:
              'Mobile peripheral camera socket interrupted; waiting for reconnect within grace window.',
            presence: getPresence(closedSessionId),
          });
          sendToStudent(closedSessionId, reconnectingEnv);
          broadcastToProctors(closedSessionId, reconnectingEnv);

          const timer = setTimeout(() => {
            companionGraceTimers.delete(closedSessionId);
            finalizeCompanionDisconnect(closedSessionId, disconnectedAt);
          }, companionGraceMs);
          if (typeof timer.unref === 'function') {
            timer.unref();
          }
          companionGraceTimers.set(closedSessionId, {
            timer,
            disconnectedAt,
            graceMs: companionGraceMs,
          });
        } else {
          finalizeCompanionDisconnect(closedSessionId, disconnectedAt);
        }
      }
    });
  });

  const heartbeatInterval = setInterval(() => {
    for (const client of wss.clients) {
      if (client.isAlive === false) {
        client.terminate();
        continue;
      }
      client.isAlive = false;
      client.ping();
    }
  }, 25000);
  heartbeatInterval.unref();

  return {
    wss,
    companionGraceMs,
    latestTelemetry,
    latestSnapshots,
    getPresence,
    getLatestTelemetry(sessionId) {
      return latestTelemetry.get(sessionId) || null;
    },
    getRecentSnapshots,
    recordQuestionableSnapshot,
    broadcastToProctors,
    broadcastToSession,
    broadcastAiEvent,
    sendToStudent,
    sendToCompanion,
    handleProctorControl,
    handleProctorSpeak,
    cancelCompanionGraceTimer,
    getActiveConnectionStats() {
      return {
        totalClients: wss.clients.size,
        activeRooms: rooms.size,
        fleetProctors: fleetProctors.size,
        cachedTcnSessions: latestTelemetry.size,
        cachedSnapshotSessions: latestSnapshots.size,
        pendingCompanionGraceTimers: companionGraceTimers.size,
      };
    },
    close() {
      clearInterval(heartbeatInterval);
      for (const pending of companionGraceTimers.values()) {
        clearTimeout(pending.timer);
      }
      companionGraceTimers.clear();
      httpServer.off('upgrade', handleUpgrade);
      for (const client of wss.clients) {
        try {
          client.terminate();
        } catch {
          // ignore
        }
      }
      rooms.clear();
      fleetProctors.clear();
      latestTelemetry.clear();
      latestSnapshots.clear();
      return new Promise((resolve) => {
        wss.close(() => resolve());
      });
    },
  };
}

export function attachWsHub(httpServer, options = {}) {
  return createWsHub(httpServer, options);
}
