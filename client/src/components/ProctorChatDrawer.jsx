import React, { useState, useRef, useEffect } from 'react';
import {
  MessageSquare,
  Send,
  X,
  AlertTriangle,
  ShieldAlert,
  PauseCircle,
  Video,
  PhoneCall,
  PhoneOff,
} from 'lucide-react';

export default function ProctorChatDrawer({
  open,
  onClose,
  messages = [],
  onSendMessage,
  senderRole = 'student',
  title = 'Live Proctor Communication',
  subtitle = 'Southern College Academic Integrity Desk',
  intervention = null, // { action: 'pause'|'terminate'|'warn', message }
  onDismissWarning,
  onReturnPortal,
  webrtcCall = null, // { callId, proctorName, status: 'incoming'|'connecting'|'connected'|'ended'|'error', remoteStream, localStream, statusMessage, hardwareNotice }
  onAcceptWebrtcCall,
  onHangupWebrtcCall,
}) {
  const [draft, setDraft] = useState('');
  const endRef = useRef(null);
  const remoteVideoRef = useRef(null);
  const localVideoRef = useRef(null);

  useEffect(() => {
    if (open && endRef.current) {
      endRef.current.scrollIntoView({ behavior: 'smooth' });
    }
  }, [open, messages.length]);

  useEffect(() => {
    if (remoteVideoRef.current && webrtcCall?.remoteStream) {
      remoteVideoRef.current.srcObject = webrtcCall.remoteStream;
    }
  }, [webrtcCall?.remoteStream, webrtcCall?.status]);

  useEffect(() => {
    if (localVideoRef.current && webrtcCall?.localStream) {
      localVideoRef.current.srcObject = webrtcCall.localStream;
    }
  }, [webrtcCall?.localStream, webrtcCall?.status]);

  const handleSubmit = (e) => {
    e.preventDefault();
    const trimmed = draft.trim();
    if (!trimmed) return;
    onSendMessage?.(trimmed);
    setDraft('');
  };

  const hasActiveCall =
    senderRole === 'student' &&
    webrtcCall &&
    ['incoming', 'connecting', 'connected'].includes(webrtcCall.status);

  return (
    <>
      {/* Live WebRTC Proctor Video/Audio Pop-In Banner (Student Callee) */}
      {hasActiveCall && (
        <section
          className="webrtc-banner surface-panel surface-panel--compact stack-sm"
          role="region"
          aria-label="Live Proctor Video Pop-In"
        >
          <div className="row-between">
            <div className="row" style={{ gap: '10px' }}>
              <span className="webrtc-live-dot" aria-hidden="true" />
              <div>
                <div className="row-wrap" style={{ gap: '8px' }}>
                  <strong style={{ color: 'var(--ink-primary)' }}>
                    {webrtcCall.status === 'incoming'
                      ? `Incoming Live Proctor Video Pop-In — ${webrtcCall.proctorName || 'Southern College Proctor'}`
                      : `Live Proctor Video Pop-In Active — ${webrtcCall.proctorName || 'Southern College Proctor'}`}
                  </strong>
                  <span
                    className={`badge mono ${
                      webrtcCall.status === 'connected' ? 'badge--clear' : 'badge--gold'
                    }`}
                  >
                    WEBRTC · {webrtcCall.status.toUpperCase()}
                  </span>
                </div>
                <p className="text-xs text-muted" style={{ marginTop: '2px' }}>
                  {webrtcCall.statusMessage ||
                    (webrtcCall.status === 'incoming'
                      ? 'A live Southern College proctor is requesting a brief peer-to-peer audio/video workspace check.'
                      : 'Peer-to-peer encrypted WebRTC stream connected directly to your assigned proctor.')}
                </p>
              </div>
            </div>

            <div className="row-wrap" style={{ gap: '8px' }}>
              {webrtcCall.status === 'incoming' && (
                <button
                  type="button"
                  className="btn btn--primary btn--sm"
                  onClick={() => onAcceptWebrtcCall?.()}
                >
                  <PhoneCall size={14} /> Answer Live Pop-In
                </button>
              )}
              <button
                type="button"
                className="btn btn--danger btn--sm"
                onClick={() => onHangupWebrtcCall?.()}
              >
                <PhoneOff size={14} /> Hang Up
              </button>
            </div>
          </div>

          {webrtcCall.hardwareNotice && (
            <div className="callout callout--warn text-xs" style={{ padding: '7px 10px' }}>
              <AlertTriangle size={14} style={{ flexShrink: 0, marginTop: '1px' }} />
              <span>{webrtcCall.hardwareNotice}</span>
            </div>
          )}

          {(webrtcCall.status === 'connecting' || webrtcCall.status === 'connected') && (
            <div className="webrtc-video-grid">
              <div className="camera-viewport" style={{ maxHeight: '220px' }}>
                <video
                  ref={remoteVideoRef}
                  autoPlay
                  playsInline
                  style={{ display: webrtcCall.remoteStream ? 'block' : 'none' }}
                />
                {!webrtcCall.remoteStream && (
                  <div className="camera-placeholder">
                    <Video size={22} />
                    <strong>
                      {webrtcCall.status === 'connecting'
                        ? 'Negotiating WebRTC Peer Stream...'
                        : 'Proctor Audio / Receive-Only Connected'}
                    </strong>
                    <span>Waiting for proctor video track (audio active if permitted).</span>
                  </div>
                )}
                <span className="camera-hud-tag">
                  PROCTOR LIVE · {webrtcCall.proctorName || 'Desk'}
                </span>
              </div>

              <div className="camera-viewport" style={{ maxHeight: '220px' }}>
                <video
                  ref={localVideoRef}
                  autoPlay
                  playsInline
                  muted
                  style={{ display: webrtcCall.localStream ? 'block' : 'none' }}
                />
                {!webrtcCall.localStream && (
                  <div className="camera-placeholder">
                    <Video size={20} />
                    <strong>Candidate Camera Track Standby</strong>
                    <span>Hardware camera unavailable — receive-only mode active.</span>
                  </div>
                )}
                <span className="camera-hud-tag">YOUR LIVE FEED</span>
              </div>
            </div>
          )}
        </section>
      )}

      {/* Brief Notice when a WebRTC Call Ended or Errored */}
      {senderRole === 'student' && webrtcCall && (webrtcCall.status === 'ended' || webrtcCall.status === 'error') && webrtcCall.statusMessage && (
        <div className="callout callout--navy text-xs" role="status" style={{ marginBottom: '12px' }}>
          <Video size={15} style={{ flexShrink: 0 }} />
          <span>{webrtcCall.statusMessage}</span>
        </div>
      )}

      {/* Non-blocking Proctor Warning Banner */}
      {intervention?.action === 'warn' && (
        <div
          className="callout callout--warn"
          role="alert"
          style={{ marginBottom: '16px', justifyContent: 'space-between', alignItems: 'center' }}
        >
          <div className="row" style={{ alignItems: 'flex-start' }}>
            <AlertTriangle size={18} style={{ flexShrink: 0, marginTop: '2px' }} />
            <div>
              <strong>Live Proctor Notice:</strong>{' '}
              {intervention.message || 'Please ensure your face remains visible and your workspace is clear.'}
            </div>
          </div>
          {onDismissWarning && (
            <button type="button" className="btn btn--secondary btn--sm" onClick={onDismissWarning}>
              Acknowledge
            </button>
          )}
        </div>
      )}

      {/* Full-Screen Blocking Modal for Proctor Pause / Terminate */}
      {(intervention?.action === 'pause' || intervention?.action === 'terminate') && (
        <div className="modal-overlay" role="alertdialog" aria-modal="true" aria-labelledby="intervention-title">
          <div className="modal-card stack-md">
            <div className="row" style={{ color: 'var(--status-high)' }}>
              {intervention.action === 'terminate' ? <ShieldAlert size={26} /> : <PauseCircle size={26} />}
              <h2 id="intervention-title">
                {intervention.action === 'terminate'
                  ? 'Examination Terminated by Live Proctor'
                  : 'Examination Paused by Live Proctor'}
              </h2>
            </div>

            <p style={{ lineHeight: 1.6 }}>
              {intervention.message ||
                (intervention.action === 'terminate'
                  ? 'Your examination session has been terminated due to an unresolved integrity policy violation. Your work up to this point has been preserved for academic review.'
                  : 'A Southern College live proctor has temporarily paused your examination timer to verify your testing environment. Please remain seated and respond via Live Proctor Chat.')}
            </p>

            <div className="callout callout--navy">
              <div className="text-sm">
                <strong>Due Process Notice:</strong> All session logs and flagged segments are reviewed by a human academic integrity officer before any formal determination is made.
              </div>
            </div>

            <div className="row-between">
              {intervention.action === 'pause' ? (
                <button type="button" className="btn btn--primary" onClick={() => onClose?.('open-chat')}>
                  <MessageSquare size={15} /> Open Live Proctor Chat
                </button>
              ) : (
                <button type="button" className="btn btn--primary" onClick={onReturnPortal}>
                  Return to Assessment Portal
                </button>
              )}
              <span className="badge badge--high mono">
                STATUS: {intervention.action.toUpperCase()}
              </span>
            </div>
          </div>
        </div>
      )}

      {/* Slide-Over Live Chat Drawer */}
      {open && (
        <div className="drawer-backdrop" role="dialog" aria-modal="true" aria-label={title}>
          <div className="drawer-panel">
            <div className="drawer-header">
              <div>
                <h3 style={{ fontSize: '1.05rem' }}>{title}</h3>
                <p className="text-xs text-muted">{subtitle}</p>
              </div>
              <button
                type="button"
                className="btn btn--ghost btn--sm"
                onClick={() => onClose?.()}
                aria-label="Close proctor chat"
              >
                <X size={18} />
              </button>
            </div>

            {hasActiveCall && (
              <div
                className="row-between"
                style={{
                  padding: '10px 16px',
                  background: 'var(--accent-navy-wash)',
                  borderBottom: '1px solid var(--border-navy-tint)',
                }}
              >
                <span className="text-xs mono" style={{ color: 'var(--ink-primary)', fontWeight: 600 }}>
                  WebRTC Video Pop-In: {webrtcCall.status.toUpperCase()}
                </span>
                <div className="row" style={{ gap: '6px' }}>
                  {webrtcCall.status === 'incoming' && (
                    <button
                      type="button"
                      className="btn btn--primary btn--sm"
                      onClick={() => onAcceptWebrtcCall?.()}
                    >
                      <PhoneCall size={12} /> Answer
                    </button>
                  )}
                  <button
                    type="button"
                    className="btn btn--danger btn--sm"
                    onClick={() => onHangupWebrtcCall?.()}
                  >
                    <PhoneOff size={12} /> Hang Up
                  </button>
                </div>
              </div>
            )}

            <div className="drawer-body">
              {messages.length === 0 ? (
                <div className="callout" style={{ flexDirection: 'column', gap: '6px' }}>
                  <strong>Encrypted Live Pop-In Channel Ready</strong>
                  <span className="text-xs text-muted">
                    Messages sent here connect directly between the candidate exam room and the assigned Southern College proctor.
                  </span>
                </div>
              ) : (
                <div className="chat-messages">
                  {messages.map((msg, i) => {
                    const role = msg.senderRole || msg.sender_role || 'system';
                    const name = msg.senderName || msg.sender_name || (role === 'proctor' ? 'Live Proctor' : role === 'student' ? 'Candidate' : 'System');
                    const ts = msg.createdAt || msg.created_at || msg.timestamp;
                    const bubbleClass =
                      role === 'system'
                        ? 'chat-bubble chat-bubble--system'
                        : role === 'proctor'
                        ? 'chat-bubble chat-bubble--proctor'
                        : 'chat-bubble chat-bubble--student';
                    return (
                      <div key={msg.id || `${i}-${ts}`} className={bubbleClass}>
                        <div className="chat-sender">
                          <span>{name}</span>
                          {ts && (
                            <span className="mono">
                              {new Date(ts).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
                            </span>
                          )}
                        </div>
                        <div>{msg.message}</div>
                      </div>
                    );
                  })}
                  <div ref={endRef} />
                </div>
              )}
            </div>

            <form className="chat-footer" onSubmit={handleSubmit}>
              <input
                type="text"
                className="input"
                placeholder={
                  senderRole === 'proctor'
                    ? 'Send live pop-in guidance to candidate...'
                    : 'Reply to Southern College proctor...'
                }
                value={draft}
                onChange={(e) => setDraft(e.target.value)}
                aria-label="Chat message"
              />
              <button type="submit" className="btn btn--primary" disabled={!draft.trim()} aria-label="Send message">
                <Send size={15} />
              </button>
            </form>
          </div>
        </div>
      )}
    </>
  );
}
