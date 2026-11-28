import React, { useState, useEffect, useCallback } from 'react';
import TopNav from './components/TopNav.jsx';
import HomePortal from './pages/HomePortal.jsx';
import ExamSessionPage from './pages/ExamSessionPage.jsx';
import CompanionPage from './pages/CompanionPage.jsx';
import ProctorDashboard from './pages/ProctorDashboard.jsx';
import GradebookPage from './pages/GradebookPage.jsx';
import AdminConsole from './pages/AdminConsole.jsx';
import { api } from './engines/apiClient.js';

const USER_STORAGE_KEY = 'veritas_current_user';

function getNormalizedPath() {
  if (typeof window === 'undefined') return '/';
  const path = window.location.pathname || '/';
  return path.length > 1 && path.endsWith('/') ? path.slice(0, -1) : path;
}

export default function App() {
  const [currentPath, setCurrentPath] = useState(getNormalizedPath);
  const [health, setHealth] = useState(null);
  const [currentUser, setCurrentUser] = useState(() => {
    try {
      const saved = localStorage.getItem(USER_STORAGE_KEY);
      return saved ? JSON.parse(saved) : null;
    } catch {
      return null;
    }
  });

  const navigate = useCallback((to) => {
    if (!to) return;
    const normalized = to.startsWith('/') ? to : `/${to}`;
    const [rawPath] = normalized.split(/[?#]/);
    const cleanPath = rawPath.length > 1 && rawPath.endsWith('/') ? rawPath.slice(0, -1) : rawPath || '/';
    const currentFull = `${window.location.pathname}${window.location.search}${window.location.hash}`;
    if (currentFull !== normalized) {
      window.history.pushState({}, '', normalized);
    }
    setCurrentPath(cleanPath);
    window.scrollTo({ top: 0, behavior: 'instant' });
  }, []);

  useEffect(() => {
    const onPop = () => setCurrentPath(getNormalizedPath());
    window.addEventListener('popstate', onPop);
    return () => window.removeEventListener('popstate', onPop);
  }, []);

  // Poll /api/health for TopNav status badge
  useEffect(() => {
    let mounted = true;
    const poll = async () => {
      try {
        const res = await api.get('/api/health');
        if (mounted) setHealth(res);
      } catch {
        if (mounted) setHealth({ status: 'offline' });
      }
    };
    poll();
    const id = setInterval(poll, 15000);
    return () => {
      mounted = false;
      clearInterval(id);
    };
  }, []);

  const handleSelectUser = useCallback((user) => {
    setCurrentUser(user);
    try {
      if (user) {
        localStorage.setItem(USER_STORAGE_KEY, JSON.stringify(user));
      } else {
        localStorage.removeItem(USER_STORAGE_KEY);
      }
    } catch {
      // ignore
    }
  }, []);

  // Route matching: /, /exam/:sessionId, /companion, /companion/:code, /proctor, /gradebook, /admin
  const examMatch = currentPath.match(/^\/exam\/([^/]+)$/);
  const companionCodeMatch = currentPath.match(/^\/companion\/([^/]+)$/);
  const isCompanion = currentPath === '/companion' || Boolean(companionCodeMatch);
  const isProctor = currentPath === '/proctor';
  const isGradebook = currentPath === '/gradebook';
  const isAdmin = currentPath === '/admin';

  // Update document title per view for SEO & clarity
  useEffect(() => {
    if (examMatch) {
      document.title = 'Proctored Examination — VeritasProctor | Southern College MBA';
    } else if (isCompanion) {
      document.title = 'Mobile Companion Camera — VeritasProctor | Southern College';
    } else if (isProctor) {
      document.title = 'Proctor Command Center — VeritasProctor | Southern College';
    } else if (isGradebook) {
      document.title = 'MBA Institutional Gradebook — VeritasProctor | Southern College';
    } else if (isAdmin) {
      document.title = 'Institutional Admin & LTI/SEB — VeritasProctor | Southern College';
    } else {
      document.title = 'VeritasProctor — Southern College School of Business MBA';
    }
  }, [currentPath, Boolean(examMatch), isCompanion, isProctor, isGradebook, isAdmin]);

  let mainClass = 'app-main';
  if (isCompanion) mainClass = 'app-main app-main--companion';
  else if (examMatch) mainClass = 'app-main app-main--exam';
  else if (isProctor || isGradebook) mainClass = 'app-main app-main--wide';

  let pageView = null;
  if (examMatch) {
    pageView = (
      <ExamSessionPage
        sessionId={decodeURIComponent(examMatch[1])}
        currentUser={currentUser}
        navigate={navigate}
      />
    );
  } else if (isCompanion) {
    pageView = (
      <CompanionPage
        initialCode={companionCodeMatch ? decodeURIComponent(companionCodeMatch[1]) : ''}
      />
    );
  } else if (isProctor) {
    pageView = <ProctorDashboard currentUser={currentUser} navigate={navigate} />;
  } else if (isGradebook) {
    pageView = <GradebookPage currentUser={currentUser} navigate={navigate} />;
  } else if (isAdmin) {
    pageView = <AdminConsole navigate={navigate} />;
  } else {
    pageView = (
      <HomePortal
        currentUser={currentUser}
        onSelectUser={handleSelectUser}
        navigate={navigate}
      />
    );
  }

  return (
    <div className="app-shell">
      <TopNav
        currentPath={currentPath}
        navigate={navigate}
        currentUser={currentUser}
        health={health}
      />
      <main className={mainClass} role="main">
        {pageView}
      </main>
    </div>
  );
}
