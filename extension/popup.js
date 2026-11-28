/**
 * VeritasProctor Browser Guard — Popup Status & Live Audit Controller
 */

function escapeHtml(text) {
  return String(text ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function formatDuration(ms) {
  const sec = Math.max(0, Math.round((ms || 0) / 1000));
  if (sec < 60) return `${sec}s`;
  const m = Math.floor(sec / 60);
  const s = sec % 60;
  return `${m}m ${s}s`;
}

function renderAudit(response) {
  const audit = response?.audit;
  if (!audit) {
    document.getElementById('statusTitle').textContent = 'Unable to read audit';
    document.getElementById('statusDetail').textContent =
      response?.error || 'Reload extension and retry';
    return;
  }

  const issueCount =
    audit.bannedTabsOpen.length +
    audit.bannedExtensions.length +
    (audit.splitScreenDetected ? 1 : 0) +
    (audit.displayCount > 1 ? 1 : 0);

  // Status banner
  const banner = document.getElementById('statusBanner');
  const titleEl = document.getElementById('statusTitle');
  const detailEl = document.getElementById('statusDetail');

  banner.className = 'status-banner';
  if (issueCount > 0) {
    banner.classList.add('status-alert');
    titleEl.textContent = audit.examLockActive
      ? `Exam Guard Active — ${issueCount} Policy Alert${issueCount > 1 ? 's' : ''}`
      : `Standby — ${issueCount} Environment Issue${issueCount > 1 ? 's' : ''} Found`;
    detailEl.textContent = 'Close prohibited tabs, extensions, or secondary screens before exam';
  } else if (audit.examLockActive) {
    banner.classList.add('status-active');
    titleEl.textContent = 'Exam Guard Active — Environment Verified';
    detailEl.textContent = audit.activeSessionId
      ? `Session ${audit.activeSessionId} · Real-time attestation running`
      : 'Real-time attestation active for exam tab';
  } else {
    banner.classList.add('status-standby');
    titleEl.textContent = 'Standby — Ready for Proctored Exam';
    detailEl.textContent = 'Monitoring suspended until a Southern College exam starts';
  }

  // Metric cards
  const valTabs = document.getElementById('valTabs');
  const subTabs = document.getElementById('subTabs');
  const cardTabs = document.getElementById('cardTabs');
  valTabs.textContent = String(audit.openTabCount);
  subTabs.textContent =
    audit.openTabCount > 1 ? 'Close extra tabs for exam' : 'Single exam tab clean';
  cardTabs.className =
    audit.bannedTabsOpen.length > 0
      ? 'metric-card metric-danger'
      : audit.openTabCount > 3 && audit.examLockActive
      ? 'metric-card metric-warn'
      : 'metric-card';

  const valWindows = document.getElementById('valWindows');
  const subWindows = document.getElementById('subWindows');
  const cardWindows = document.getElementById('cardWindows');
  valWindows.textContent = String(audit.openWindowCount);
  subWindows.textContent = audit.splitScreenDetected
    ? 'Split-screen / multi-window!'
    : 'Single browser window';
  cardWindows.className = audit.splitScreenDetected
    ? 'metric-card metric-danger'
    : 'metric-card';

  const valDisplays = document.getElementById('valDisplays');
  const subDisplays = document.getElementById('subDisplays');
  const cardDisplays = document.getElementById('cardDisplays');
  valDisplays.textContent = String(audit.displayCount);
  subDisplays.textContent =
    audit.displayCount > 1 ? 'External monitor detected!' : 'Single display verified';
  cardDisplays.className =
    audit.displayCount > 1 ? 'metric-card metric-danger' : 'metric-card';

  const valFocus = document.getElementById('valFocus');
  const subFocus = document.getElementById('subFocus');
  const cardFocus = document.getElementById('cardFocus');
  const pct = Math.round((audit.focusRatio ?? 1) * 100);
  valFocus.textContent = `${pct}%`;
  subFocus.textContent = audit.examLockActive
    ? `${audit.windowFocusLostCount} losses · ${formatDuration(audit.unfocusedMs)} away`
    : `${audit.windowFocusLostCount} focus losses`;
  cardFocus.className =
    audit.windowFocusLostCount > 0 ? 'metric-card metric-warn' : 'metric-card';

  // Prohibited tabs list
  const badgeBannedTabs = document.getElementById('badgeBannedTabs');
  const bannedTabsList = document.getElementById('bannedTabsList');
  badgeBannedTabs.textContent = `${audit.bannedTabsOpen.length} flagged`;
  badgeBannedTabs.className =
    audit.bannedTabsOpen.length > 0
      ? 'count-badge badge-danger'
      : 'count-badge badge-clear';

  if (audit.bannedTabsOpen.length === 0) {
    bannedTabsList.innerHTML =
      '<div class="audit-clear">No prohibited AI or homework-solver tabs detected.</div>';
  } else {
    bannedTabsList.innerHTML = audit.bannedTabsOpen
      .map(
        (t) => `
        <div class="audit-item">
          <span class="audit-item-title">${escapeHtml(t.title || t.domain)}</span>
          <span class="audit-item-meta">Domain: ${escapeHtml(t.domain)} (policy: ${escapeHtml(t.matchedDomain)})</span>
        </div>`
      )
      .join('');
  }

  // Prohibited extensions list
  const badgeBannedExts = document.getElementById('badgeBannedExts');
  const bannedExtsList = document.getElementById('bannedExtsList');
  badgeBannedExts.textContent = `${audit.bannedExtensions.length} flagged`;
  badgeBannedExts.className =
    audit.bannedExtensions.length > 0
      ? 'count-badge badge-danger'
      : 'count-badge badge-clear';

  if (audit.bannedExtensions.length === 0) {
    bannedExtsList.innerHTML =
      '<div class="audit-clear">All enabled browser extensions passed institutional audit.</div>';
  } else {
    bannedExtsList.innerHTML = audit.bannedExtensions
      .map(
        (ext) => `
        <div class="audit-item">
          <span class="audit-item-title">${escapeHtml(ext.name)} (v${escapeHtml(ext.version)})</span>
          <span class="audit-item-meta">Matched signature: "${escapeHtml(ext.matchedSignature)}" · Disable before exam</span>
        </div>`
      )
      .join('');
  }

  // SHA-256 attestation digest
  document.getElementById('attestationDigest').textContent =
    audit.attestationDigest || 'Unavailable';
}

function loadStatus() {
  if (typeof chrome === 'undefined' || !chrome.runtime?.sendMessage) {
    return;
  }
  chrome.runtime.sendMessage({ type: 'GET_STATUS' }, (response) => {
    if (chrome.runtime.lastError) {
      document.getElementById('statusTitle').textContent = 'Service worker waking…';
      document.getElementById('statusDetail').textContent = chrome.runtime.lastError.message;
      return;
    }
    renderAudit(response);
  });
}

document.addEventListener('DOMContentLoaded', () => {
  loadStatus();
  const refreshBtn = document.getElementById('btnRefresh');
  if (refreshBtn) {
    refreshBtn.addEventListener('click', loadStatus);
  }
});
