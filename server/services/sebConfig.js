import { sha256Hex } from './crypto.js';
import { INSTITUTION } from '../../shared/constants.js';

function escapeXml(value) {
  return String(value ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&apos;');
}

/**
 * Computes a deterministic SHA-256 BrowserExamKey for Safe Exam Browser validation.
 */
export function computeSebBrowserExamKey(exam) {
  const seed = [
    'VeritasProctor-SEB-BEK-v1',
    INSTITUTION.name,
    exam.id || '',
    exam.code || '',
    exam.strictnessProfile || exam.strictness_profile || 'standard_mba',
    exam.requireScreenShare || exam.require_screen_share ? '1' : '0',
    exam.requireCompanion || exam.require_companion ? '1' : '0',
  ].join('|');

  return sha256Hex(seed);
}

/**
 * Generates a standards-compliant Safe Exam Browser XML/plist (.seb) configuration
 * enforcing kiosk lockdown, VM/display-mirroring rejection, prohibited process rules,
 * URL allowlisting, and VeritasProctor's deterministic BrowserExamKey.
 */
export function generateSebConfigXml(exam, startUrl) {
  const browserExamKey =
    exam.sebBrowserKey || exam.seb_browser_key || computeSebBrowserExamKey(exam);
  const quitPasswordHash = sha256Hex(`southern-college-proctor-quit:${exam.code || exam.id}`);
  const examKeySalt = Buffer.from(sha256Hex(`salt:${exam.id}`), 'hex')
    .subarray(0, 16)
    .toString('base64');

  let hostPattern = '*';
  let resolvedStartUrl = startUrl || `http://localhost:3001/?exam=${encodeURIComponent(exam.id)}`;
  try {
    const parsed = new URL(resolvedStartUrl);
    hostPattern = `${parsed.protocol}//${parsed.host}/*`;
  } catch {
    hostPattern = 'http://localhost:*/*';
  }

  const allowScreenSharing = Boolean(exam.requireScreenShare ?? exam.require_screen_share);
  const isHighStakes =
    (exam.strictnessProfile || exam.strictness_profile) === 'high_stakes';

  const prohibitedApps = [
    { executable: 'OBS', identifier: 'com.obsproject.obs-studio', title: 'OBS Studio' },
    { executable: 'TeamViewer', identifier: 'com.teamviewer.TeamViewer', title: 'TeamViewer' },
    { executable: 'AnyDesk', identifier: 'com.philandro.anydesk', title: 'AnyDesk' },
    { executable: 'Discord', identifier: 'com.hnc.Discord', title: 'Discord' },
    { executable: 'Zoom', identifier: 'us.zoom.xos', title: 'Zoom Workplace' },
    { executable: 'ChatGPT', identifier: 'com.openai.chat', title: 'ChatGPT Desktop' },
    { executable: 'Slack', identifier: 'com.tinyspeck.slackmacgap', title: 'Slack' },
  ];

  const prohibitedProcessesXml = prohibitedApps
    .map(
      (app) => `      <dict>
        <key>active</key>
        <true/>
        <key>currentUser</key>
        <true/>
        <key>strongKill</key>
        <true/>
        <key>os</key>
        <integer>1</integer>
        <key>executable</key>
        <string>${escapeXml(app.executable)}</string>
        <key>identifier</key>
        <string>${escapeXml(app.identifier)}</string>
        <key>windowHandlingProcess</key>
        <string>${escapeXml(app.title)}</string>
      </dict>`
    )
    .join('\n');

  return `<?xml version="1.0" encoding="utf-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
  <dict>
    <key>originatorVersion</key>
    <string>VeritasProctor SEB Configurator ${escapeXml(INSTITUTION.version)} (${escapeXml(INSTITUTION.name)})</string>
    <key>startURL</key>
    <string>${escapeXml(resolvedStartUrl)}</string>
    <key>examCode</key>
    <string>${escapeXml(exam.code || exam.id)}</string>
    <key>examTitle</key>
    <string>${escapeXml(exam.title || 'Southern College MBA Assessment')}</string>
    <key>BrowserExamKey</key>
    <string>${escapeXml(browserExamKey)}</string>
    <key>sendBrowserExamKey</key>
    <true/>
    <key>examKeySalt</key>
    <data>${escapeXml(examKeySalt)}</data>
    <key>examSessionClearCookiesOnStart</key>
    <true/>
    <key>examSessionClearCookiesOnEnd</key>
    <true/>
    <key>browserViewMode</key>
    <integer>1</integer>
    <key>mainBrowserWindowWidth</key>
    <string>100%</string>
    <key>mainBrowserWindowHeight</key>
    <string>100%</string>
    <key>enableBrowserWindowToolbar</key>
    <false/>
    <key>showTaskBar</key>
    <false/>
    <key>showReloadButton</key>
    <false/>
    <key>browserWindowAllowReload</key>
    <false/>
    <key>allowQuit</key>
    <false/>
    <key>hashedQuitPassword</key>
    <string>${escapeXml(quitPasswordHash)}</string>
    <key>allowSwitchToApplications</key>
    <false/>
    <key>allowVirtualMachine</key>
    <false/>
    <key>allowDisplayMirroring</key>
    <false/>
    <key>allowedDisplaysMaxNumber</key>
    <integer>1</integer>
    <key>enablePrintScreen</key>
    <false/>
    <key>allowCapture</key>
    <false/>
    <key>allowScreenSharing</key>
    <${allowScreenSharing ? 'true' : 'false'}/>
    <key>allowVideoCapture</key>
    <true/>
    <key>allowAudioCapture</key>
    <true/>
    <key>enableRightMouse</key>
    <false/>
    <key>allowSpellCheck</key>
    <false/>
    <key>allowDictionaryLookup</key>
    <false/>
    <key>enableZoomPage</key>
    <true/>
    <key>newBrowserWindowByLinkPolicy</key>
    <integer>0</integer>
    <key>removeBrowserProfile</key>
    <true/>
    <key>URLFilterEnable</key>
    <true/>
    <key>URLFilterEnableContentFilter</key>
    <${isHighStakes ? 'true' : 'false'}/>
    <key>URLFilterRules</key>
    <array>
      <dict>
        <key>action</key>
        <integer>1</integer>
        <key>active</key>
        <true/>
        <key>expression</key>
        <string>${escapeXml(hostPattern)}</string>
        <key>regex</key>
        <false/>
      </dict>
      <dict>
        <key>action</key>
        <integer>0</integer>
        <key>active</key>
        <true/>
        <key>expression</key>
        <string>*</string>
        <key>regex</key>
        <false/>
      </dict>
    </array>
    <key>prohibitedProcesses</key>
    <array>
${prohibitedProcessesXml}
    </array>
  </dict>
</plist>
`;
}
