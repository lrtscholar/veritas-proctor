import React, { useState, useEffect } from 'react';
import {
  Clock,
  FileQuestion,
  ShieldCheck,
  Smartphone,
  Sliders,
  ArrowRight,
  Calculator,
  CheckCircle2,
  UserCheck,
  AlertCircle,
  Package,
  Download,
  GraduationCap,
} from 'lucide-react';
import {
  INSTITUTION,
  STRICTNESS_PROFILES,
  ACCOMMODATION_PRESETS,
} from '@shared/constants.js';
import { api, setAuthToken } from '../engines/apiClient.js';

function getAccommodationLabel(user) {
  const acc = user?.accommodations || user?.accommodations_json;
  if (!acc) return null;
  const presetId = typeof acc === 'string' ? acc : acc.preset || acc.id;
  if (!presetId || presetId === 'none') return null;
  return ACCOMMODATION_PRESETS[presetId]?.label || acc.label || presetId;
}

export default function HomePortal({ currentUser, onSelectUser, navigate }) {
  const [demoUsers, setDemoUsers] = useState([]);
  const [exams, setExams] = useState([]);
  const [loading, setLoading] = useState(true);
  const [launchingExamId, setLaunchingExamId] = useState(null);
  const [error, setError] = useState('');
  const [switchingUserId, setSwitchingUserId] = useState(null);

  useEffect(() => {
    let active = true;
    async function loadPortalData() {
      setLoading(true);
      setError('');
      try {
        const [usersRes, examsRes] = await Promise.all([
          api.get('/api/auth/demo-users'),
          api.get('/api/exams?role=student'),
        ]);
        if (!active) return;
        const usersList = Array.isArray(usersRes) ? usersRes : usersRes?.users || [];
        const examsList = Array.isArray(examsRes) ? examsRes : examsRes?.exams || [];
        setDemoUsers(usersList);
        setExams(examsList);
        if (!currentUser && usersList.length > 0) {
          const defaultStudent = usersList.find((u) => u.role === 'student') || usersList[0];
          onSelectUser?.(defaultStudent);
        }
      } catch (err) {
        if (!active) return;
        setError(err?.message || 'Unable to connect to the VeritasProctor institutional server.');
      } finally {
        if (active) setLoading(false);
      }
    }
    loadPortalData();
    return () => {
      active = false;
    };
  }, []);

  const handlePersonaSelect = async (persona) => {
    setSwitchingUserId(persona.id);
    setError('');
    try {
      const res = await api.post('/api/auth/login', {
        email: persona.email,
        name: persona.name,
        role: persona.role,
        studentIdCode: persona.studentIdCode || persona.student_id_code,
      });
      if (res?.token) setAuthToken(res.token, { persist: true });
      onSelectUser?.(res?.user || persona);
    } catch {
      onSelectUser?.(persona);
    } finally {
      setSwitchingUserId(null);
    }
  };

  const handleBeginExam = async (exam) => {
    setLaunchingExamId(exam.id);
    setError('');
    try {
      let activeCandidate = currentUser;
      if (!activeCandidate || activeCandidate.role !== 'student') {
        const studentFallback = demoUsers.find((u) => u.role === 'student') || currentUser;
        if (studentFallback) {
          activeCandidate = studentFallback;
          onSelectUser?.(studentFallback);
        }
      }

      const payload = {
        examId: exam.id,
        userId: activeCandidate?.id,
        accommodations: activeCandidate?.accommodations || activeCandidate?.accommodations_json || undefined,
      };
      const res = await api.post('/api/sessions', payload);
      const session = res?.session || res;
      if (!session?.id) {
        throw new Error('Server did not return a valid session ID.');
      }
      navigate(`/exam/${session.id}`);
    } catch (err) {
      setError(err?.message || 'Unable to create examination session.');
    } finally {
      setLaunchingExamId(null);
    }
  };

  return (
    <div className="stack-lg">
      {/* Institutional Editorial Masthead */}
      <section className="page-header">
        <div>
          <div className="page-eyebrow">
            {INSTITUTION.name} · {INSTITUTION.school}
          </div>
          <h1>MBA Proctored Assessment Portal</h1>
          <p className="page-subtitle">
            Privacy-preserving Edge-ONNX integrity verification, dual-camera peripheral monitoring, and human-centered academic review for Southern College graduate business examinations.
          </p>
        </div>
        <div className="row-wrap">
          <button
            type="button"
            className="btn btn--secondary"
            onClick={() => navigate('/companion')}
          >
            <Smartphone size={15} /> Pair Smartphone Camera
          </button>
          <button
            type="button"
            className="btn btn--secondary"
            onClick={() => navigate('/gradebook')}
          >
            <GraduationCap size={15} /> MBA Gradebook
          </button>
          <button
            type="button"
            className="btn btn--primary"
            onClick={() => navigate('/proctor')}
          >
            <ShieldCheck size={15} /> Proctor Command Center
          </button>
        </div>
      </section>

      {/* Architectural Highlights Strip */}
      <section className="pillars-strip" aria-label="VeritasProctor 3-Tier Integrity Architecture">
        <div className="pillar-item">
          <div className="pillar-num">Tier 01 · Local WASM &amp; ONNX</div>
          <h3>Edge-First Candidate Privacy</h3>
          <p>
            478-point face geometry, gaze, hand, object, and audio lip-sync verification execute locally inside the browser. No continuous raw video streams leave the device.
          </p>
        </div>
        <div className="pillar-item">
          <div className="pillar-num">Tier 02 · Dual-Use Mobile Guard</div>
          <h3>Peripheral Desk &amp; Gyroscope Lock</h3>
          <p>
            Pairing the student&rsquo;s smartphone via QR turns it into a 45°–90° side camera while Wake Lock and gyroscope orientation telemetry neutralize it as a lookup device.
          </p>
        </div>
        <div className="pillar-item">
          <div className="pillar-num">Tier 03 · Due-Process Copilot</div>
          <h3>Contextual LLM Adjudication</h3>
          <p>
            Corroborates cross-modal signals, automatically triages accommodation-consistent false positives, and compiles accreditation-ready audit dossiers for faculty review.
          </p>
        </div>
      </section>

      {error && (
        <div className="callout callout--danger" role="alert">
          <AlertCircle size={18} style={{ flexShrink: 0 }} />
          <span>{error}</span>
        </div>
      )}

      {/* Institutional Persona Switcher */}
      <section aria-labelledby="persona-heading">
        <div className="section-heading-row">
          <div>
            <h2 id="persona-heading">Institutional Identity &amp; Role Switcher</h2>
            <p>Select a Southern College MBA candidate, live proctor, or academic administrator to experience role-specific workflows and accommodations.</p>
          </div>
          {currentUser && (
            <span className="badge badge--navy">
              <UserCheck size={13} /> Active: {currentUser.name}
            </span>
          )}
        </div>

        <div className="persona-grid">
          {loading && demoUsers.length === 0 ? (
            <div className="surface-panel--compact text-sm text-muted">Loading Southern College directory...</div>
          ) : (
            demoUsers.map((u) => {
              const active = currentUser?.id === u.id || currentUser?.email === u.email;
              const accLabel = getAccommodationLabel(u);
              const roleBadge =
                u.role === 'proctor'
                  ? 'role-tag role-tag--proctor'
                  : u.role === 'admin'
                  ? 'role-tag role-tag--admin'
                  : 'role-tag';
              return (
                <button
                  key={u.id}
                  type="button"
                  className={`persona-card ${active ? 'persona-card--active' : ''}`}
                  onClick={() => handlePersonaSelect(u)}
                  disabled={switchingUserId === u.id}
                >
                  <div className="persona-card-top">
                    <span className="persona-name">{u.name}</span>
                    <span className={roleBadge}>{u.role}</span>
                  </div>
                  <div className="persona-meta mono">
                    {u.studentIdCode || u.student_id_code || u.email}
                  </div>
                  <div className="persona-meta">
                    {u.program || 'Southern College School of Business'}
                  </div>
                  {accLabel && (
                    <div style={{ marginTop: '4px' }}>
                      <span className="badge badge--gold" style={{ fontSize: '0.67rem' }}>
                        {accLabel.length > 32 ? `${accLabel.slice(0, 32)}…` : accLabel}
                      </span>
                    </div>
                  )}
                  {active && (
                    <div className="row text-xs" style={{ color: 'var(--accent-navy)', fontWeight: 600, marginTop: '4px' }}>
                      <CheckCircle2 size={13} /> Active Persona
                    </div>
                  )}
                </button>
              );
            })
          )}
        </div>
      </section>

      {/* Available MBA Examinations */}
      <section aria-labelledby="exams-heading">
        <div className="section-heading-row">
          <div>
            <h2 id="exams-heading">Available MBA Examinations</h2>
            <p>Each assessment embeds invisible zero-width forensic watermarks per session and configures Edge-ONNX thresholds automatically.</p>
          </div>
          {currentUser?.role !== 'student' && (
            <span className="text-xs text-muted">
              Note: Launching an exam while signed in as {currentUser?.role} automatically starts a candidate test session.
            </span>
          )}
        </div>

        <div className="exam-list">
          {loading && exams.length === 0 ? (
            <div className="surface-panel text-sm text-muted">Loading MBA examinations catalog...</div>
          ) : (
            exams.map((exam) => {
              const profileKey = exam.strictnessProfile || exam.strictness_profile || 'standard_mba';
              const profile = STRICTNESS_PROFILES[profileKey] || STRICTNESS_PROFILES.standard_mba;
              const qCount = exam.questionCount ?? exam.question_count ?? exam.questions?.length ?? 0;
              const duration = exam.durationMinutes ?? exam.duration_minutes ?? 60;
              const reqComp = exam.requireCompanion ?? exam.require_companion ?? profile.requireCompanion;
              const allowCalc = exam.allowCalculator ?? exam.allow_calculator ?? true;
              const strictBadge =
                profileKey === 'high_stakes'
                  ? 'badge badge--high'
                  : profileKey === 'standard_mba'
                  ? 'badge badge--navy'
                  : 'badge badge--clear';

              return (
                <article key={exam.id} className="exam-card">
                  <div>
                    <div className="row-between" style={{ marginBottom: '6px' }}>
                      <span className="exam-card-code">{exam.code || exam.course}</span>
                      <span className={strictBadge}>{profile.label}</span>
                    </div>
                    <h3 className="exam-card-title">{exam.title}</h3>
                    <div className="exam-card-instructor">
                      {exam.course} · Instructor: {exam.instructor || 'Southern College MBA Faculty'}
                    </div>
                  </div>

                  <div className="exam-meta-grid">
                    <span className="exam-meta-item">
                      <Clock size={14} color="var(--ink-muted)" />
                      <span className="mono">{duration} min</span>
                    </span>
                    <span className="exam-meta-item">
                      <FileQuestion size={14} color="var(--ink-muted)" />
                      <span className="mono">{qCount} MBA Cases</span>
                    </span>
                    <span className="exam-meta-item">
                      <Smartphone size={14} color="var(--ink-muted)" />
                      <span>{reqComp ? 'Dual-Cam Required' : 'Peripheral Optional'}</span>
                    </span>
                    {allowCalc && (
                      <span className="exam-meta-item">
                        <Calculator size={14} color="var(--ink-muted)" />
                        <span>Financial Calc</span>
                      </span>
                    )}
                  </div>

                  <div className="row-between">
                    <span className="text-xs text-muted">
                      SEB &amp; LTI 1.3 Ready
                    </span>
                    <button
                      type="button"
                      className="btn btn--primary"
                      disabled={launchingExamId === exam.id}
                      onClick={() => handleBeginExam(exam)}
                    >
                      <span>{launchingExamId === exam.id ? 'Preparing Session...' : 'Begin Proctored Exam'}</span>
                      <ArrowRight size={15} />
                    </button>
                  </div>
                </article>
              );
            })
          )}
        </div>
      </section>

      {/* Direct Institutional Pathways */}
      <section aria-labelledby="pathways-heading">
        <div className="section-heading-row">
          <h2 id="pathways-heading">Institutional Operations &amp; Companion Access</h2>
        </div>

        <div className="pathway-grid">
          <div className="pathway-card">
            <div className="stack-sm">
              <div className="row" style={{ gap: '8px', color: 'var(--ink-primary)' }}>
                <Smartphone size={18} />
                <h3>Smartphone Peripheral Camera</h3>
              </div>
              <p className="text-sm text-muted">
                Open on a mobile device or secondary browser tab and enter your 6-character pairing code to activate side-angle desk monitoring &amp; gyroscope lock.
              </p>
            </div>
            <button type="button" className="btn btn--secondary" onClick={() => navigate('/companion')}>
              Open Mobile Companion <ArrowRight size={14} />
            </button>
          </div>

          <div className="pathway-card">
            <div className="stack-sm">
              <div className="row" style={{ gap: '8px', color: 'var(--ink-primary)' }}>
                <ShieldCheck size={18} />
                <h3>Proctor Command &amp; Forensics</h3>
              </div>
              <p className="text-sm text-muted">
                Monitor live dual-camera fleets, initiate Live Pop-In chat or exam pauses, review Tier 3 LLM adjudication dossiers, and inspect ExamSoft-parity psychometrics.
              </p>
            </div>
            <button type="button" className="btn btn--secondary" onClick={() => navigate('/proctor')}>
              Open Proctor Command <ArrowRight size={14} />
            </button>
          </div>

          <div className="pathway-card">
            <div className="stack-sm">
              <div className="row" style={{ gap: '8px', color: 'var(--ink-primary)' }}>
                <GraduationCap size={18} />
                <h3>MBA Institutional Gradebook</h3>
              </div>
              <p className="text-sm text-muted">
                Inspect cohort MBA GPA, apply exam curves or per-question regrades, resolve academic integrity holds, and export Canvas/Blackboard CSV or LTI AGS 2.0 passback batches.
              </p>
            </div>
            <button type="button" className="btn btn--secondary" onClick={() => navigate('/gradebook')}>
              Open MBA Gradebook <ArrowRight size={14} />
            </button>
          </div>

          <div className="pathway-card">
            <div className="stack-sm">
              <div className="row" style={{ gap: '8px', color: 'var(--ink-primary)' }}>
                <Sliders size={18} />
                <h3>Admin, SEB, LTI 1.3 &amp; Forensics</h3>
              </div>
              <p className="text-sm text-muted">
                Configure MBA examinations and strictness policies, export Safe Exam Browser (.seb) profiles, test LTI 1.3 launches, and decode leaked exam watermarks.
              </p>
            </div>
            <button type="button" className="btn btn--secondary" onClick={() => navigate('/admin')}>
              Open Admin Console <ArrowRight size={14} />
            </button>
          </div>
        </div>

        {/* v4.0 Institutional Downloadable Lockdown Add-Ons Callout Strip */}
        <div className="home-addons-callout" role="region" aria-label="Downloadable Browser Guard and Desktop Kiosk Packages">
          <div className="stack-sm" style={{ maxWidth: '680px' }}>
            <div className="row-wrap" style={{ gap: '8px' }}>
              <Package size={17} color="var(--accent-navy)" />
              <strong style={{ color: 'var(--ink-primary)' }}>
                Optional High-Stakes Lockdown Packages: Browser Guard MV3 &amp; Sentinel Desktop Kiosk
              </strong>
              <span className="badge badge--gold mono">v4.0 · FREE SELF-HOSTED</span>
            </div>
            <p className="text-xs text-muted" style={{ lineHeight: 1.55 }}>
              Upgrade high-stakes MBA comprehensive exams with cryptographic tab/extension auditing (Chrome, Edge, Brave MV3) and OS-level <code>setContentProtection</code> + 53 stealth overlay/Cluely process signatures (Windows, macOS, Linux).
            </p>
          </div>
          <div className="row-wrap" style={{ gap: '8px' }}>
            <a
              href="/api/downloads/extension.zip"
              download="veritas-proctor-browser-guard-mv3.zip"
              className="btn btn--secondary btn--sm"
            >
              <Download size={13} /> Browser Guard (.zip)
            </a>
            <a
              href="/api/downloads/desktop-agent.zip"
              download="veritas-proctor-sentinel-desktop.zip"
              className="btn btn--secondary btn--sm"
            >
              <Download size={13} /> Desktop Kiosk (.zip)
            </a>
            <button
              type="button"
              className="btn btn--primary btn--sm"
              onClick={() => navigate('/admin?tab=addons')}
            >
              Add-On &amp; Attestation Hub <ArrowRight size={13} />
            </button>
          </div>
        </div>
      </section>
    </div>
  );
}
