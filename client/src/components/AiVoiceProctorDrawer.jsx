import React, { useState, useEffect, useRef, useCallback } from 'react';
import {
  X,
  Mic,
  MicOff,
  Volume2,
  VolumeX,
  Radio,
  Send,
  Camera,
  ShieldCheck,
  ShieldAlert,
  AlertTriangle,
  RefreshCw,
  Sparkles,
  Headphones,
  BellRing,
  Cpu,
} from 'lucide-react';
import { api } from '../engines/apiClient.js';

const QUICK_ASK_CHIPS = [
  'Check my camera & framing',
  'How much time is left?',
  'Spreadsheet formula help',
  'Notify my instructor',
];

function getTierBadgeMeta(capabilities) {
  const tier = capabilities?.tier || 'basic_local';
  if (tier === 'cloud_realtime_voice') {
    return { label: 'Realtime Voice & Vision', className: 'badge badge--gold' };
  }
  if (tier === 'cloud_fast_vlm') {
    return { label: 'Fast Cloud Vision + Kokoro', className: 'badge badge--navy' };
  }
  if (tier === 'local_vlm_ollama') {
    return { label: 'Local VLM (Ollama)', className: 'badge badge--navy' };
  }
  return { label: 'Basic Local + Kokoro ONNX', className: 'badge badge--clear' };
}

function getTtsBadgeMeta(capabilities, voiceState) {
  if (
    voiceState?.realtimeStatus === 'connected' ||
    (capabilities?.liveVoiceMode === 'provider_realtime' && capabilities?.realtimeSupported)
  ) {
    return { label: 'Provider Realtime', className: 'badge badge--gold' };
  }
  const activeEngine = voiceState?.activeTtsEngine || '';
  if (activeEngine === 'provider_native_audio') {
    return { label: 'Provider Neural TTS', className: 'badge badge--navy' };
  }
  if (
    activeEngine === 'kokoro_onnx' ||
    voiceState?.kokoroLocalWeightsReady ||
    capabilities?.kokoroOnnxWeightsLocal
  ) {
    return { label: 'Kokoro-82M ONNX', className: 'badge badge--clear' };
  }
  if (
    activeEngine === 'browser_speech_kokoro_ready' ||
    capabilities?.liveVoiceMode === 'kokoro_onnx'
  ) {
    return { label: 'Kokoro-Ready Speech', className: 'badge badge--navy' };
  }
  return { label: 'Kokoro-Ready Speech', className: 'badge' };
}

export default function AiVoiceProctorDrawer({
  open,
  onClose,
  sessionId,
  exam,
  session,
  capabilities,
  voiceEngine,
  voiceState,
  lastSceneScan,
  onRunSceneCheck,
  capturePrimaryFrame,
  activeQuestionIndex = 0,
  remainingSeconds = 0,
  realtimeTranscripts = [],
}) {
  const [messages, setMessages] = useState([]);
  const [draft, setDraft] = useState('');
  const [sending, setSending] = useState(false);
  const [scanningScene, setScanningScene] = useState(false);
  const [interimTranscript, setInterimTranscript] = useState('');
  const [micNote, setMicNote] = useState('');
  const [realtimeBusy, setRealtimeBusy] = useState(false);
  const [realtimeNote, setRealtimeNote] = useState('');
  const [turnError, setTurnError] = useState('');

  const messagesEndRef = useRef(null);
  const inputRef = useRef(null);
  const messagesRef = useRef(messages);

  useEffect(() => {
    messagesRef.current = messages;
  }, [messages]);

  // Append finalized realtime transcripts cleanly into the drawer transcript list
  useEffect(() => {
    if (!Array.isArray(realtimeTranscripts) || realtimeTranscripts.length === 0) return;
    setMessages((prev) => {
      const existingIds = new Set(prev.map((m) => m.id));
      const additions = realtimeTranscripts.filter((t) => t?.id && !existingIds.has(t.id));
      if (additions.length === 0) return prev;
      return [...prev, ...additions];
    });
  }, [realtimeTranscripts]);

  useEffect(() => {
    if (open && messagesEndRef.current) {
      messagesEndRef.current.scrollIntoView({ behavior: 'smooth' });
    }
  }, [open, messages.length, interimTranscript]);

  useEffect(() => {
    if (!open) return;
    const handleKeyDown = (e) => {
      if (e.key === 'Escape') {
        onClose?.();
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [open, onClose]);

  const submitVoiceTurn = useCallback(
    async (rawText) => {
      const transcript = String(rawText || '').trim();
      if (!transcript || !sessionId || sending) return;

      setTurnError('');
      setSending(true);

      const userTurn = {
        id: `student-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
        role: 'student',
        text: transcript,
        createdAt: new Date().toISOString(),
      };

      const historyPayload = messagesRef.current.slice(-6).map((m) => ({
        role: m.role === 'assistant' ? 'assistant' : 'student',
        text: m.text,
      }));

      setMessages((prev) => [...prev, userTurn]);

      try {
        let primaryFrameDataUrl = null;
        try {
          primaryFrameDataUrl =
            typeof capturePrimaryFrame === 'function' ? capturePrimaryFrame() : null;
        } catch {
          primaryFrameDataUrl = null;
        }

        const safeRemainingSec = Math.max(0, Number(remainingSeconds) || 0);
        const examContext = {
          activeQuestionIndex: Number.isFinite(Number(activeQuestionIndex))
            ? Number(activeQuestionIndex)
            : 0,
          remainingSec: safeRemainingSec,
          remainingMinutes: Math.max(0, Math.ceil(safeRemainingSec / 60)),
          companionConnected: Boolean(session?.companionConnected),
          examCode: exam?.code || 'MBA',
          examTitle: exam?.title || 'MBA Assessment',
        };

        const res = await api.sendAiVoiceTurn(sessionId, {
          transcript,
          primaryFrameDataUrl,
          examContext,
          history: historyPayload,
        });

        const replyText =
          String(res?.replyText || '').trim() ||
          'I have received your message. Please continue your examination or notify your instructor if you need direct assistance.';

        const assistantTurn = {
          id: res?.log?.id || `assistant-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
          role: 'assistant',
          text: replyText,
          academicHintBlocked: Boolean(res?.academicHintBlocked),
          escalateToInstructor: Boolean(res?.escalateToInstructor),
          provider: res?.provider || capabilities?.provider || 'local_expert_engine',
          model: res?.model || capabilities?.activeVoiceModel || 'local-mba-voice-proctor-v9',
          latencyMs: res?.latencyMs ?? null,
          createdAt: res?.log?.createdAt || new Date().toISOString(),
        };

        setMessages((prev) => [...prev, assistantTurn]);

        if (voiceEngine && typeof voiceEngine.speak === 'function') {
          voiceEngine
            .speak(replyText, {
              audioBase64: res?.ttsAudioBase64 || null,
              audioMimeType: res?.ttsAudioMimeType || null,
              voiceId: res?.ttsRecommendation?.voice || capabilities?.ttsVoice || 'af_heart',
            })
            .catch(() => {});
        }
      } catch (err) {
        setTurnError(err?.message || 'Unable to reach AI Voice Proctor right now. Please retry.');
      } finally {
        setSending(false);
      }
    },
    [
      sessionId,
      sending,
      capturePrimaryFrame,
      remainingSeconds,
      activeQuestionIndex,
      session?.companionConnected,
      exam?.code,
      exam?.title,
      capabilities?.provider,
      capabilities?.activeVoiceModel,
      capabilities?.ttsVoice,
      voiceEngine,
    ]
  );

  const handleFormSubmit = (e) => {
    e.preventDefault();
    const cleaned = draft.trim();
    if (!cleaned || sending) return;
    setDraft('');
    submitVoiceTurn(cleaned);
  };

  const handleQuickChip = (promptText) => {
    if (sending) return;
    submitVoiceTurn(promptText);
  };

  const handleToggleMic = () => {
    setMicNote('');
    if (!voiceEngine) {
      setMicNote('Voice input is initializing — you can type your question below at any time.');
      return;
    }

    if (voiceState?.isListening) {
      voiceEngine.stopListening();
      setInterimTranscript('');
      return;
    }

    // Pause AI speech playback when the candidate taps Push-to-Talk
    if (voiceState?.isSpeaking) {
      voiceEngine.cancelSpeech();
    }

    const res = voiceEngine.startListening({
      continuous: false,
      onInterim: (text) => {
        setInterimTranscript(text || '');
      },
      onFinal: (finalText) => {
        setInterimTranscript('');
        if (finalText && finalText.trim()) {
          submitVoiceTurn(finalText.trim());
        }
      },
      onError: (errObj) => {
        setInterimTranscript('');
        if (!errObj?.benign) {
          setMicNote(
            errObj?.message ||
              'Voice recognition paused — you can type your question below or use a quick-ask chip.'
          );
        }
      },
    });

    if (!res?.supported) {
      setMicNote(
        'Browser speech recognition is unavailable here — type your question below or tap any Quick-Ask chip for instant spoken & text help.'
      );
    }
  };

  const handleToggleRealtime = async () => {
    if (!sessionId || !voiceEngine || realtimeBusy) return;
    setRealtimeNote('');

    const isConnectedOrConnecting =
      voiceState?.realtimeStatus === 'connected' || voiceState?.realtimeStatus === 'connecting';
    if (isConnectedOrConnecting) {
      setRealtimeBusy(true);
      try {
        await voiceEngine.stopRealtimeSession();
        setRealtimeNote('Disconnected from Live Realtime Voice. Universal Kokoro voice remains ready.');
      } finally {
        setRealtimeBusy(false);
      }
      return;
    }

    setRealtimeBusy(true);
    try {
      const res = await api.requestRealtimeVoiceSession(sessionId, {});
      if (res?.ok && res?.transport) {
        const started = await voiceEngine.startRealtimeSession(res);
        if (started?.connected) {
          setRealtimeNote(
            `Live Realtime Voice connected (${res.provider?.toUpperCase()} · ${res.model || 'realtime'}). Speak naturally anytime.`
          );
          try {
            const frame = capturePrimaryFrame?.();
            if (frame) voiceEngine.sendRealtimeVideoFrame(frame);
          } catch {
            // non-fatal
          }
        } else {
          setRealtimeNote(
            started?.error ||
              'Realtime audio transport could not connect — Universal Kokoro Voice remains active below.'
          );
        }
      } else {
        const fallbackLabel =
          res?.fallbackTransport === 'universal_voice_kokoro'
            ? 'Universal Voice (Kokoro-82M) active'
            : 'Universal Voice fallback active';
        setRealtimeNote(
          `${fallbackLabel}: ${res?.reason || 'Realtime ephemeral session unavailable in this environment.'}`
        );
      }
    } catch (err) {
      setRealtimeNote(
        `Universal Voice (Kokoro-82M) active: ${err?.message || 'Realtime broker unreachable.'}`
      );
    } finally {
      setRealtimeBusy(false);
    }
  };

  const handleManualSceneScan = async () => {
    if (scanningScene || typeof onRunSceneCheck !== 'function') return;
    setScanningScene(true);
    try {
      await onRunSceneCheck('student_manual_scan');
    } finally {
      setScanningScene(false);
    }
  };

  if (!open) return null;

  const tierMeta = getTierBadgeMeta(capabilities);
  const ttsMeta = getTtsBadgeMeta(capabilities, voiceState);
  const isMuted = Boolean(voiceState?.muted);
  const isSpeaking = Boolean(voiceState?.isSpeaking);
  const isListening = Boolean(voiceState?.isListening);
  const realtimeStatus = voiceState?.realtimeStatus || 'idle';
  const showRealtimeBtn = Boolean(
    capabilities?.realtimeSupported ||
      realtimeStatus === 'connected' ||
      realtimeStatus === 'connecting'
  );
  const sceneHasGuidance = Boolean(lastSceneScan?.anomalyDetected || lastSceneScan?.spokenGuidance);
  const sceneDualCam = Boolean(lastSceneScan?.dualCameraUsed || session?.companionConnected);
  const sceneTimestamp =
    lastSceneScan?.scannedAt || lastSceneScan?.log?.createdAt || lastSceneScan?.createdAt || null;

  return (
    <div
      className="drawer-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label="VeritasProctor Live AI Voice Assistant"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose?.();
      }}
    >
      <div className="drawer-panel ai-voice-drawer" data-testid="ai-voice-drawer">
        {/* Drawer Header */}
        <div className="drawer-header ai-voice-drawer-header">
          <div className="stack-sm" style={{ gap: '6px', flex: 1, minWidth: 0 }}>
            <div className="row" style={{ gap: '8px' }}>
              <Headphones size={18} color="var(--accent-navy)" style={{ flexShrink: 0 }} />
              <h3 style={{ fontSize: '1.05rem', margin: 0 }}>VeritasProctor Live Assistant</h3>
              {(isSpeaking || isListening || realtimeStatus === 'connected') && (
                <span
                  className={`voice-pulse-dot ${
                    isListening
                      ? 'voice-pulse-dot--listening'
                      : realtimeStatus === 'connected'
                      ? 'voice-pulse-dot--realtime'
                      : 'voice-pulse-dot--speaking'
                  }`}
                  aria-label={
                    isListening
                      ? 'Listening to candidate'
                      : isSpeaking
                      ? 'AI proctor speaking'
                      : 'Realtime voice connected'
                  }
                />
              )}
            </div>

            <div className="row-wrap" style={{ gap: '5px' }}>
              <span className={`${tierMeta.className} mono ai-voice-pill`}>
                {tierMeta.label}
              </span>
              <span className="badge mono ai-voice-pill" title="Active Scene & Voice Model">
                <Cpu size={10} /> {capabilities?.activeSceneModel || 'local-edge-scene-v9'}
              </span>
              <span className={`${ttsMeta.className} mono ai-voice-pill`}>
                {ttsMeta.label}
              </span>
            </div>
          </div>

          <div className="row" style={{ gap: '6px', flexShrink: 0 }}>
            <button
              type="button"
              className={`btn btn--sm ${isMuted ? 'btn--danger-outline' : 'btn--secondary'}`}
              onClick={() => voiceEngine?.setMuted(!isMuted)}
              aria-pressed={isMuted}
              aria-label={isMuted ? 'Unmute AI proctor voice' : 'Mute AI proctor voice'}
              title={isMuted ? 'Unmute spoken responses' : 'Mute spoken responses'}
            >
              {isMuted ? <VolumeX size={15} /> : <Volume2 size={15} />}
              <span>{isMuted ? 'Muted' : 'Audio On'}</span>
            </button>
            <button
              type="button"
              className="btn btn--ghost btn--sm"
              onClick={() => onClose?.()}
              aria-label="Close AI Voice Proctor drawer"
            >
              <X size={18} />
            </button>
          </div>
        </div>

        {/* Live Spoken Caption Bar (Accessibility & Quiet Room Mirror) */}
        {voiceState?.currentCaption && (
          <div className="ai-voice-caption-bar" role="status" aria-live="polite">
            <Volume2 size={14} color="var(--accent-navy)" style={{ flexShrink: 0, marginTop: '2px' }} />
            <span className="text-xs">
              <strong>Speaking:</strong> {voiceState.currentCaption}
            </span>
          </div>
        )}

        {/* Drawer Scrollable Body */}
        <div className="drawer-body stack-md">
          {/* Friendly Welcome Intro Card */}
          <div className="ai-voice-intro-card">
            <div className="row" style={{ gap: '8px', alignItems: 'flex-start' }}>
              <Sparkles size={16} color="var(--accent-gold)" style={{ flexShrink: 0, marginTop: '2px' }} />
              <div className="stack-sm" style={{ gap: '4px' }}>
                <p className="text-sm" style={{ color: 'var(--ink-primary)', lineHeight: 1.5, margin: 0 }}>
                  Hi! I&apos;m your VeritasProctor Live Assistant. If you have any technical or exam-rule questions for the system or your instructor, tap Speak or type below — I&apos;ll respond right away.
                </p>
                <span className="text-xs text-muted">
                  Exam-rules, timing, framing &amp; instructor help only · Academic answers and hints are strictly protected.
                </span>
              </div>
            </div>
          </div>

          {/* Latest Dual-Camera Live Scene Scan Mini-Status Bar */}
          <div className="ai-scene-mini-bar" role="region" aria-label="Latest Live Scene Scan Status">
            <div className="row-between" style={{ gap: '8px' }}>
              <div className="row-wrap" style={{ gap: '6px' }}>
                <Camera size={14} color="var(--accent-navy)" />
                <strong className="text-xs" style={{ color: 'var(--ink-primary)' }}>
                  Live Scene Monitor
                </strong>
                <span
                  className={`badge mono ai-voice-pill ${
                    lastSceneScan
                      ? sceneHasGuidance
                        ? 'badge--elevated'
                        : 'badge--clear'
                      : 'badge--navy'
                  }`}
                >
                  {lastSceneScan
                    ? sceneHasGuidance
                      ? 'Guidance Issued'
                      : 'Environment Clear'
                    : 'Environment Clear'}
                </span>
                <span className="v3-pill mono" style={{ fontSize: '0.64rem' }}>
                  {sceneDualCam ? 'Dual-Cam' : 'Primary Cam'}
                </span>
              </div>

              <button
                type="button"
                className="btn btn--secondary btn--xs"
                data-testid="ai-scene-scan-btn"
                onClick={handleManualSceneScan}
                disabled={scanningScene || !onRunSceneCheck}
              >
                <RefreshCw size={12} className={scanningScene ? 'spin-icon' : ''} />
                <span>{scanningScene ? 'Scanning...' : 'Scan Scene'}</span>
              </button>
            </div>

            <div className="row-between text-xs text-muted" style={{ gap: '8px', marginTop: '5px' }}>
              <span style={{ lineHeight: 1.4 }}>
                {lastSceneScan?.sceneSummary ||
                  'Workspace framing & compliance sweep ready. Tap Scan Scene anytime for an instant framing check.'}
              </span>
              {sceneTimestamp && (
                <span className="mono" style={{ whiteSpace: 'nowrap', flexShrink: 0 }}>
                  {new Date(sceneTimestamp).toLocaleTimeString([], {
                    hour: '2-digit',
                    minute: '2-digit',
                    second: '2-digit',
                  })}
                </span>
              )}
            </div>
          </div>

          {/* Interactive Voice Controls (Push-to-Talk + Optional Realtime Voice) */}
          <div className="ai-voice-controls-bar">
            <button
              type="button"
              className={`btn btn--sm ${isListening ? 'btn--danger' : 'btn--primary'}`}
              data-testid="ai-voice-mic-btn"
              onClick={handleToggleMic}
              disabled={sending}
              style={{ flex: 1 }}
            >
              {isListening ? <MicOff size={15} /> : <Mic size={15} />}
              <span>{isListening ? 'Stop Listening' : 'Speak (Push-to-Talk)'}</span>
            </button>

            {showRealtimeBtn && (
              <button
                type="button"
                className={`btn btn--sm ${
                  realtimeStatus === 'connected' ? 'btn--danger-outline' : 'btn--gold'
                }`}
                data-testid="ai-voice-realtime-btn"
                onClick={handleToggleRealtime}
                disabled={realtimeBusy}
              >
                <Radio size={14} />
                <span>
                  {realtimeBusy
                    ? 'Connecting...'
                    : realtimeStatus === 'connected'
                    ? 'Disconnect Live Voice'
                    : 'Live Realtime Voice'}
                </span>
              </button>
            )}
          </div>

          {/* Interim Speech Transcript / Graceful Mic or Realtime Status Notices */}
          {interimTranscript && (
            <div className="callout callout--navy text-xs" role="status">
              <Mic size={14} style={{ flexShrink: 0 }} />
              <span>
                Listening: <em>&ldquo;{interimTranscript}&rdquo;</em>
              </span>
            </div>
          )}

          {micNote && (
            <div className="callout text-xs" role="status">
              <AlertTriangle size={14} color="var(--accent-gold)" style={{ flexShrink: 0 }} />
              <span>{micNote}</span>
            </div>
          )}

          {realtimeNote && (
            <div className="callout callout--navy text-xs" role="status">
              <Radio size={14} style={{ flexShrink: 0 }} />
              <span>{realtimeNote}</span>
            </div>
          )}

          {turnError && (
            <div className="callout callout--danger text-xs" role="alert">
              <AlertTriangle size={14} style={{ flexShrink: 0 }} />
              <span>{turnError}</span>
            </div>
          )}

          {/* 4 Quick-Ask Chips */}
          <div className="stack-sm" style={{ gap: '6px' }}>
            <span className="form-label" style={{ fontSize: '0.68rem' }}>
              Quick-Ask Prompts
            </span>
            <div className="ai-quick-chips">
              {QUICK_ASK_CHIPS.map((chip) => (
                <button
                  key={chip}
                  type="button"
                  className="ai-quick-chip"
                  disabled={sending}
                  onClick={() => handleQuickChip(chip)}
                >
                  {chip}
                </button>
              ))}
            </div>
          </div>

          {/* Conversation Transcript List */}
          <div
            className="ai-voice-transcript-list"
            data-testid="ai-voice-messages"
            role="log"
            aria-live="polite"
            aria-label="AI Voice Proctor conversation transcript"
          >
            {messages.length === 0 ? (
              <div className="text-xs text-muted" style={{ textAlign: 'center', padding: '14px 8px' }}>
                No questions asked yet. Tap a Quick-Ask prompt, click Speak, or type a question below.
              </div>
            ) : (
              messages.map((msg) => {
                const isAssistant = msg.role === 'assistant';
                return (
                  <div
                    key={msg.id}
                    className={`chat-bubble ${
                      isAssistant ? 'ai-voice-bubble--assistant' : 'ai-voice-bubble--student'
                    }`}
                  >
                    <div className="chat-sender">
                      <span>{isAssistant ? 'VeritasProctor AI' : 'You'}</span>
                      <span className="mono">
                        {msg.createdAt
                          ? new Date(msg.createdAt).toLocaleTimeString([], {
                              hour: '2-digit',
                              minute: '2-digit',
                            })
                          : ''}
                        {isAssistant && msg.latencyMs != null ? ` · ${msg.latencyMs}ms` : ''}
                      </span>
                    </div>

                    <div style={{ lineHeight: 1.5 }}>{msg.text}</div>

                    {isAssistant && (msg.academicHintBlocked || msg.escalateToInstructor) && (
                      <div className="row-wrap" style={{ gap: '6px', marginTop: '8px' }}>
                        {msg.academicHintBlocked && (
                          <span className="badge badge--elevated mono ai-voice-pill">
                            <ShieldAlert size={11} /> Academic Integrity Guard · No Exam Hints
                          </span>
                        )}
                        {msg.escalateToInstructor && (
                          <span className="badge badge--gold mono ai-voice-pill">
                            <BellRing size={11} /> Escalated to Instructor
                          </span>
                        )}
                      </div>
                    )}
                  </div>
                );
              })
            )}

            {sending && (
              <div className="chat-bubble ai-voice-bubble--assistant text-xs text-muted">
                Thinking and preparing voice response...
              </div>
            )}

            <div ref={messagesEndRef} />
          </div>
        </div>

        {/* Accessible Text Input Footer */}
        <form className="chat-footer" onSubmit={handleFormSubmit}>
          <input
            ref={inputRef}
            type="text"
            className="input"
            data-testid="ai-voice-input"
            placeholder="Ask about exam rules, timing, camera framing, or instructor help..."
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            disabled={sending}
            aria-label="Ask VeritasProctor Live Assistant"
          />
          <button
            type="submit"
            className="btn btn--primary"
            data-testid="ai-voice-send"
            disabled={sending || !draft.trim()}
            aria-label="Send question to AI Proctor"
          >
            <Send size={15} />
          </button>
        </form>
      </div>
    </div>
  );
}
