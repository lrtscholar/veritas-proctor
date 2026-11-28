import React from 'react';
import {
  BookOpen,
  Smartphone,
  ShieldCheck,
  GraduationCap,
  Sliders,
} from 'lucide-react';
import { INSTITUTION } from '@shared/constants.js';

function SouthernCrestSvg() {
  return (
    <svg
      className="brand-crest"
      viewBox="0 0 36 40"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      aria-hidden="true"
    >
      <path
        d="M18 2L3.5 7.4V19.2C3.5 28.9 9.7 36.1 18 38.8C26.3 36.1 32.5 28.9 32.5 19.2V7.4L18 2Z"
        fill="#0F2342"
        stroke="#A97C28"
        strokeWidth="1.8"
      />
      <path
        d="M18 5.2L6.6 9.5V19C6.6 26.7 11.4 32.5 18 35.1C24.6 32.5 29.4 26.7 29.4 19V9.5L18 5.2Z"
        stroke="#A97C28"
        strokeOpacity="0.45"
        strokeWidth="0.9"
      />
      <path
        d="M11.6 13.5L18 27.5L24.4 13.5H21.2L18 20.9L14.8 13.5H11.6Z"
        fill="#F7F5F0"
      />
      <rect x="13.5" y="10.2" width="9" height="1.4" rx="0.7" fill="#A97C28" />
    </svg>
  );
}

const NAV_ITEMS = [
  { path: '/', label: 'Student Portal', icon: BookOpen, match: (p) => p === '/' || p.startsWith('/exam') },
  { path: '/companion', label: 'Mobile Companion', icon: Smartphone, match: (p) => p.startsWith('/companion') },
  { path: '/proctor', label: 'Proctor Command', icon: ShieldCheck, match: (p) => p.startsWith('/proctor') },
  { path: '/gradebook', label: 'Gradebook', icon: GraduationCap, match: (p) => p.startsWith('/gradebook') },
  { path: '/admin', label: 'Admin & LTI/SEB', icon: Sliders, match: (p) => p.startsWith('/admin') },
];

export default function TopNav({ currentPath, navigate, currentUser, health }) {
  const isHealthy = health?.status === 'ok';
  const onnxReady = health?.onnxReady !== false;

  const roleClass =
    currentUser?.role === 'proctor'
      ? 'role-tag role-tag--proctor'
      : currentUser?.role === 'admin'
      ? 'role-tag role-tag--admin'
      : 'role-tag';

  return (
    <header className="topnav" role="banner">
      <div className="topnav-inner">
        <button
          type="button"
          className="brand-lockup"
          onClick={() => navigate('/')}
          aria-label="VeritasProctor Southern College Home"
        >
          <SouthernCrestSvg />
          <span className="brand-titles">
            <span className="brand-wordmark">{INSTITUTION.platformName}</span>
            <span className="brand-institution">
              {INSTITUTION.name} · School of Business
            </span>
          </span>
        </button>

        <nav className="topnav-links" aria-label="Primary Institutional Navigation">
          {NAV_ITEMS.map(({ path, label, icon: Icon, match }) => {
            const active = match(currentPath);
            return (
              <a
                key={path}
                href={path}
                className={`topnav-link ${active ? 'topnav-link--active' : ''}`}
                aria-current={active ? 'page' : undefined}
                onClick={(e) => {
                  e.preventDefault();
                  navigate(path);
                }}
              >
                <Icon size={15} strokeWidth={1.9} aria-hidden="true" />
                <span>{label}</span>
              </a>
            );
          })}
        </nav>

        <div className="topnav-meta">
          <div
            className="system-status-pill"
            title={
              isHealthy
                ? `Backend online · ONNX: ${onnxReady ? 'Ready' : 'Fallback'} · LLM: ${health?.llmMode || 'Expert Engine'}`
                : 'Connecting to VeritasProctor API server...'
            }
          >
            <span
              className={`status-dot ${
                !health ? 'status-dot--warn' : isHealthy ? '' : 'status-dot--error'
              }`}
              aria-hidden="true"
            />
            <span>
              {isHealthy
                ? `API · ${onnxReady ? 'ONNX Ready' : 'JS Parity'}`
                : 'Connecting...'}
            </span>
          </div>

          {currentUser && (
            <div className="user-role-chip" aria-label="Active institutional persona">
              <strong>{currentUser.name}</strong>
              <span className={roleClass}>{currentUser.role || 'student'}</span>
            </div>
          )}
        </div>
      </div>
    </header>
  );
}
