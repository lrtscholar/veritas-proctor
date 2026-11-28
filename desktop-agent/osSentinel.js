/**
 * VeritasProctor Sentinel Desktop — Native OS Process, Port, Focus, Hardware & Attestation Engine
 * ================================================================================================
 * Version: 6.0.0
 * Pure Node.js 22 ES module (zero third-party dependencies) directly runnable
 * and unit-testable on Linux, macOS, and Windows.
 *
 * Capabilities:
 * - 53 real high-stakes prohibited process signatures across 6 threat categories
 *   (AI overlays, remote access, virtual cameras/capture, VM hypervisors,
 *   messaging/collusion, automation/debugging).
 * - Deterministic pure process classifier (`classifyProcessList`) for both
 *   POSIX `ps -eo comm,args` and Windows `tasklist /FO CSV /NH` formats.
 * - Live cross-platform process scanner (`scanRunningProcesses`) with safe
 *   execFile timeouts (zero shell interpolation).
 * - Local AI Server & Remote-Desktop Port Scanner (`SUSPICIOUS_PORTS`,
 *   `classifyListeningPorts`, `scanLocalNetworkPorts`) detecting Ollama, LM Studio,
 *   vLLM, LocalAI, Open WebUI, llama.cpp, VNC, RDP, AnyDesk, and MITM/SOCKS proxies.
 * - Active Foreground Window & Overlay Focus-Steal Auditor
 *   (`classifyForegroundWindow`, `getActiveForegroundWindow`).
 * - USB / Display / Hardware Hot-Plug Delta Detector (`detectHardwareDelta`)
 *   catching external displays, USB video capture cards (Elgato/Cam Link/AVerMedia/
 *   DisplayLink), external storage, and HID key-injectors mid-exam.
 * - Pre-Flight Environment Kill-Gate (`runPreFlightSecurityAudit`).
 * - Hypervisor & VM environment detector (`detectVmEnvironment`).
 * - Verifiable HMAC-SHA256 desktop attestation envelope generator & verifier
 *   (`createDesktopAttestation`, `verifyDesktopAttestation`) with backward-compatible
 *   v6 OS risk & telemetry fields.
 */

import { execFile } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import { pathToFileURL } from 'node:url';
import { promisify } from 'node:util';

const execFileAsync = promisify(execFile);

export const AGENT_VERSION = '6.0.0';

const DEFAULT_ATTESTATION_SECRET =
  process.env.VERITAS_DESKTOP_ATTESTATION_SECRET ||
  process.env.VERITAS_JWT_SECRET ||
  'veritas-proctor-southern-college-mba-hmac-key-v1';

const SEVERITY_RANK = {
  none: 0,
  low: 1,
  medium: 2,
  high: 3,
  critical: 4,
};

const SEVERITY_WEIGHT = {
  low: 10,
  medium: 20,
  high: 35,
  critical: 55,
};

/**
 * Curated institutional database of 53 high-stakes exam-integrity process
 * threat signatures grouped across 6 operational risk categories.
 */
export const PROHIBITED_PROCESS_SIGNATURES = {
  ai_overlay: [
    { id: 'cluely', token: 'cluely', label: 'Cluely Invisible AI Overlay', severity: 'critical' },
    { id: 'interview-coder', token: 'interview-coder', pattern: 'interview[-\\s_]?coder', label: 'Interview Coder Stealth Overlay', severity: 'critical' },
    { id: 'interviewcoder', token: 'interviewcoder', label: 'Interview Coder Stealth Overlay', severity: 'critical' },
    { id: 'parakeet', token: 'parakeet', label: 'ParakeetAI Live Assistant', severity: 'critical' },
    { id: 'chatgpt', token: 'chatgpt', label: 'ChatGPT Desktop Client', severity: 'critical' },
    { id: 'claude', token: 'claude', label: 'Claude Desktop Client', severity: 'critical' },
    { id: 'perplexity', token: 'perplexity', label: 'Perplexity AI Desktop', severity: 'critical' },
    { id: 'copilot', token: 'copilot', label: 'AI Copilot Assistant', severity: 'critical' },
    { id: 'cursor', token: 'cursor', label: 'Cursor AI Code Assistant', severity: 'high' },
    { id: 'finalround', token: 'finalround', label: 'Final Round AI Copilot', severity: 'critical' },
  ],
  remote_access: [
    { id: 'teamviewer', token: 'teamviewer', label: 'TeamViewer Remote Control', severity: 'critical' },
    { id: 'anydesk', token: 'anydesk', label: 'AnyDesk Remote Desktop', severity: 'critical' },
    { id: 'rustdesk', token: 'rustdesk', label: 'RustDesk Remote Control', severity: 'critical' },
    { id: 'parsec', token: 'parsec', label: 'Parsec Low-Latency Remote', severity: 'critical' },
    { id: 'vnc', token: 'vnc', label: 'VNC Remote Screen Sharing', severity: 'critical' },
    { id: 'x11vnc', token: 'x11vnc', label: 'X11VNC Remote Server', severity: 'critical' },
    { id: 'realvnc', token: 'realvnc', label: 'RealVNC Remote Control', severity: 'critical' },
    { id: 'splashtop', token: 'splashtop', label: 'Splashtop Remote Streamer', severity: 'critical' },
    { id: 'chrome-remote-desktop', token: 'chrome-remote-desktop', label: 'Chrome Remote Desktop Host', severity: 'critical' },
    { id: 'logmein', token: 'logmein', label: 'LogMeIn Remote Access', severity: 'critical' },
  ],
  virtual_cam_capture: [
    { id: 'obs', token: 'obs', label: 'OBS Studio / Virtual Camera', severity: 'high' },
    { id: 'obs64', token: 'obs64', label: 'OBS Studio 64-bit', severity: 'high' },
    { id: 'manycam', token: 'manycam', label: 'ManyCam Virtual Camera', severity: 'high' },
    { id: 'droidcam', token: 'droidcam', label: 'DroidCam Virtual Camera', severity: 'high' },
    { id: 'snapcamera', token: 'snapcamera', label: 'Snap Camera Virtual Lens', severity: 'high' },
    { id: 'camtwist', token: 'camtwist', label: 'CamTwist Virtual Camera', severity: 'high' },
    { id: 'loom', token: 'loom', label: 'Loom Screen Recorder', severity: 'high' },
    { id: 'bandicam', token: 'bandicam', label: 'Bandicam Screen Capture', severity: 'high' },
    { id: 'xsplit', token: 'xsplit', label: 'XSplit Broadcaster / VCam', severity: 'high' },
    { id: 'camtasia', token: 'camtasia', label: 'Camtasia Screen Recorder', severity: 'high' },
    { id: 'snagit', token: 'snagit', label: 'Snagit Screen Capture', severity: 'high' },
  ],
  vm_hypervisor: [
    { id: 'vmware', token: 'vmware', label: 'VMware Hypervisor / Workstation', severity: 'high' },
    { id: 'vmtoolsd', token: 'vmtoolsd', label: 'VMware Guest Tools Daemon', severity: 'high' },
    { id: 'virtualbox', token: 'virtualbox', pattern: 'virtualbox(?:vm)?', label: 'Oracle VirtualBox VM', severity: 'high' },
    { id: 'vboxservice', token: 'vboxservice', pattern: 'vbox(?:service|headless|svc|manage)', label: 'VirtualBox Guest Service', severity: 'high' },
    { id: 'qemu', token: 'qemu', label: 'QEMU Virtual Machine', severity: 'high' },
    { id: 'parallels', token: 'parallels', label: 'Parallels Desktop VM', severity: 'high' },
    { id: 'prl_cc', token: 'prl_cc', label: 'Parallels Control Center', severity: 'high' },
  ],
  messaging_collusion: [
    { id: 'discord', token: 'discord', label: 'Discord Voice & Chat', severity: 'medium' },
    { id: 'slack', token: 'slack', label: 'Slack Workspace Messaging', severity: 'medium' },
    { id: 'telegram', token: 'telegram', label: 'Telegram Desktop Messenger', severity: 'medium' },
    { id: 'whatsapp', token: 'whatsapp', label: 'WhatsApp Desktop', severity: 'medium' },
    { id: 'zoom', token: 'zoom', label: 'Zoom Video Conferencing', severity: 'high' },
    { id: 'teams', token: 'teams', label: 'Microsoft Teams', severity: 'medium' },
    { id: 'skype', token: 'skype', label: 'Skype Communications', severity: 'medium' },
    { id: 'signal', token: 'signal', label: 'Signal Encrypted Messenger', severity: 'medium' },
  ],
  automation_debug: [
    { id: 'autohotkey', token: 'autohotkey', label: 'AutoHotkey Macro Automation', severity: 'high' },
    { id: 'wireshark', token: 'wireshark', label: 'Wireshark Packet Sniffer', severity: 'high' },
    { id: 'fiddler', token: 'fiddler', label: 'Fiddler HTTP Debugging Proxy', severity: 'high' },
    { id: 'cheatengine', token: 'cheatengine', pattern: 'cheat[-\\s_]?engine', label: 'Cheat Engine Memory Debugger', severity: 'critical' },
    { id: 'charles', token: 'charles', label: 'Charles Web Debugging Proxy', severity: 'high' },
    { id: 'mitmproxy', token: 'mitmproxy', label: 'mitmproxy Traffic Interceptor', severity: 'high' },
    { id: 'burpsuite', token: 'burpsuite', label: 'Burp Suite Security Proxy', severity: 'high' },
  ],
};

/**
 * Curated map of high-risk local TCP listening ports indicative of local LLM
 * inference servers, remote-desktop hosts, or local MITM/SOCKS proxies.
 */
export const SUSPICIOUS_PORTS = Object.freeze({
  // Local LLM / AI inference servers
  11434: Object.freeze({
    port: 11434,
    id: 'ollama',
    label: 'Ollama Local LLM Server',
    category: 'local_llm',
    severity: 'critical',
  }),
  1234: Object.freeze({
    port: 1234,
    id: 'lm-studio',
    label: 'LM Studio Local LLM API',
    category: 'local_llm',
    severity: 'critical',
  }),
  8000: Object.freeze({
    port: 8000,
    id: 'vllm-fastapi',
    label: 'vLLM / FastAPI Local LLM Server',
    category: 'local_llm',
    severity: 'high',
  }),
  5000: Object.freeze({
    port: 5000,
    id: 'localai-textgen',
    label: 'LocalAI / TextGen WebUI Server',
    category: 'local_llm',
    severity: 'high',
  }),
  3000: Object.freeze({
    port: 3000,
    id: 'open-webui',
    label: 'Open WebUI Local AI Portal',
    category: 'local_llm',
    severity: 'high',
  }),
  8080: Object.freeze({
    port: 8080,
    id: 'llamacpp-server',
    label: 'llama.cpp HTTP Inference Server',
    category: 'local_llm',
    severity: 'high',
  }),
  // Remote desktop listeners
  5900: Object.freeze({
    port: 5900,
    id: 'vnc-5900',
    label: 'VNC Remote Desktop Server (:0)',
    category: 'remote_desktop',
    severity: 'critical',
  }),
  5901: Object.freeze({
    port: 5901,
    id: 'vnc-5901',
    label: 'VNC Remote Desktop Server (:1)',
    category: 'remote_desktop',
    severity: 'critical',
  }),
  3389: Object.freeze({
    port: 3389,
    id: 'rdp',
    label: 'Microsoft RDP Remote Desktop',
    category: 'remote_desktop',
    severity: 'critical',
  }),
  7070: Object.freeze({
    port: 7070,
    id: 'anydesk',
    label: 'AnyDesk Remote Control Listener',
    category: 'remote_desktop',
    severity: 'critical',
  }),
  // Local MITM / SOCKS proxies
  1080: Object.freeze({
    port: 1080,
    id: 'socks-proxy',
    label: 'Local SOCKS5 Proxy Tunnel',
    category: 'proxy_mitm',
    severity: 'high',
  }),
  8888: Object.freeze({
    port: 8888,
    id: 'mitm-proxy-8888',
    label: 'Local HTTP Debugging / MITM Proxy (Fiddler/Charles)',
    category: 'proxy_mitm',
    severity: 'high',
  }),
  8081: Object.freeze({
    port: 8081,
    id: 'mitm-proxy-8081',
    label: 'Local Intercepting / MITM Proxy',
    category: 'proxy_mitm',
    severity: 'high',
  }),
});

/**
 * Curated foreground window title patterns used by the Focus-Steal Auditor.
 */
export const SUSPICIOUS_WINDOW_PATTERNS = Object.freeze({
  // Always flagged even if a malicious overlay embeds the exam host name
  alwaysProhibited: Object.freeze([
    { id: 'cluely', label: 'Cluely', category: 'ai_overlay', severity: 'critical', rx: /\bcluely\b/i },
    { id: 'interview-coder', label: 'Interview Coder', category: 'ai_overlay', severity: 'critical', rx: /\binterview[-_\s]?coder\b/i },
    { id: 'chatgpt', label: 'ChatGPT', category: 'ai_overlay', severity: 'critical', rx: /\bchat\s?gpt\b/i },
    { id: 'claude', label: 'Claude', category: 'ai_overlay', severity: 'critical', rx: /\bclaude\b/i },
    { id: 'perplexity', label: 'Perplexity', category: 'ai_overlay', severity: 'critical', rx: /\bperplexity\b/i },
    { id: 'parakeet', label: 'ParakeetAI', category: 'ai_overlay', severity: 'critical', rx: /\bparakeet(?:\s?ai)?\b/i },
    { id: 'copilot', label: 'AI Copilot', category: 'ai_overlay', severity: 'critical', rx: /\bcopilot\b/i },
    { id: 'finalround', label: 'Final Round AI', category: 'ai_overlay', severity: 'critical', rx: /\bfinal\s?round\b/i },
    { id: 'ollama', label: 'Ollama', category: 'ai_overlay', severity: 'critical', rx: /\bollama\b/i },
    { id: 'lm-studio', label: 'LM Studio', category: 'ai_overlay', severity: 'critical', rx: /\blm\s?studio\b/i },
    { id: 'open-webui', label: 'Open WebUI', category: 'ai_overlay', severity: 'critical', rx: /\bopen\s?webui\b/i },
    { id: 'teamviewer', label: 'TeamViewer', category: 'remote_access', severity: 'critical', rx: /\bteamviewer\b/i },
    { id: 'anydesk', label: 'AnyDesk', category: 'remote_access', severity: 'critical', rx: /\banydesk\b/i },
    { id: 'rustdesk', label: 'RustDesk', category: 'remote_access', severity: 'critical', rx: /\brustdesk\b/i },
    { id: 'vnc', label: 'VNC Viewer', category: 'remote_access', severity: 'critical', rx: /\b(?:real|tiger|ultra|x11)?vnc\b/i },
    { id: 'remote-desktop', label: 'Remote Desktop', category: 'remote_access', severity: 'critical', rx: /\bremote desktop\b/i },
    { id: 'discord', label: 'Discord', category: 'messaging_collusion', severity: 'high', rx: /\bdiscord\b/i },
    { id: 'slack', label: 'Slack', category: 'messaging_collusion', severity: 'high', rx: /\bslack\b/i },
    { id: 'telegram', label: 'Telegram', category: 'messaging_collusion', severity: 'high', rx: /\btelegram\b/i },
    { id: 'whatsapp', label: 'WhatsApp', category: 'messaging_collusion', severity: 'high', rx: /\bwhatsapp\b/i },
    { id: 'zoom', label: 'Zoom', category: 'messaging_collusion', severity: 'high', rx: /\bzoom(?:\s+workplace|\s+meeting)?\b/i },
    { id: 'teams', label: 'Microsoft Teams', category: 'messaging_collusion', severity: 'high', rx: /\bmicrosoft teams\b/i },
  ]),
  // Flagged when the active foreground window is external (not matching the exam window)
  externalApps: Object.freeze([
    { id: 'terminal', label: 'Terminal', category: 'external_shell', severity: 'high', rx: /\b(?:terminal|iterm2?|konsole|alacritty|kitty|wezterm|powershell|command prompt|cmd\.exe|windows terminal|bash|zsh)\b/i },
    { id: 'chrome', label: 'Chrome', category: 'external_browser', severity: 'high', rx: /\b(?:google\s+chrome|chrome|chromium)\b/i },
    { id: 'safari', label: 'Safari', category: 'external_browser', severity: 'high', rx: /\bsafari\b/i },
    { id: 'firefox', label: 'Firefox', category: 'external_browser', severity: 'high', rx: /\bfirefox\b/i },
    { id: 'edge', label: 'Microsoft Edge', category: 'external_browser', severity: 'high', rx: /\bmicrosoft\s+edge\b/i },
    { id: 'brave', label: 'Brave Browser', category: 'external_browser', severity: 'high', rx: /\bbrave\b/i },
    { id: 'arc', label: 'Arc Browser', category: 'external_browser', severity: 'high', rx: /\barc\b/i },
    { id: 'notes', label: 'Notes', category: 'external_notes', severity: 'high', rx: /\b(?:notes|apple notes|obsidian|notion|onenote|notepad\+?\+?|textedit|evernote)\b/i },
    { id: 'ide', label: 'Code Editor / IDE', category: 'external_ide', severity: 'high', rx: /\b(?:visual studio code|vs\s?code|cursor|pycharm|intellij|xcode)\b/i },
  ]),
});

/**
 * Hardware threat classification rules for mid-exam USB / Display / HID hot-plug detection.
 */
export const SUSPICIOUS_HARDWARE_PATTERNS = Object.freeze([
  {
    id: 'usb_video_capture',
    category: 'usb_capture',
    severity: 'critical',
    label: 'USB Video / HDMI Capture Card',
    rx: /\b(?:elgato|cam\s?link|avermedia|hdmi\s*capture|usb\s*video\s*capture|capture\s*card|displaylink|magewell|blackmagic|atem|ripsaw|shadowcast|mirabox|evga\s*xr1)\b/i,
  },
  {
    id: 'hid_key_injector',
    category: 'hid_injector',
    severity: 'critical',
    label: 'Suspicious HID Keystroke Injector / BadUSB',
    rx: /\b(?:rubber\s*ducky|hak5|flipper\s*zero|teensy|digispark|bash\s*bunny|o\.mg|hid\s*key[- ]?injector|key[- ]?injector|badusb|arduino\s*leonardo|pro\s*micro)\b/i,
  },
  {
    id: 'external_display',
    category: 'external_display',
    severity: 'critical',
    label: 'External Display / Secondary Monitor',
    rx: /\b(?:hdmi|displayport|external\s*display|external\s*monitor|secondary\s*display|projector|airplay\s*display|sidecar|ultrawide|monitor|dell\s+u|lg\s+ultra|benq|asus\s+proart)\b/i,
  },
  {
    id: 'external_storage',
    category: 'external_storage',
    severity: 'high',
    label: 'External USB Storage Device',
    rx: /\b(?:mass\s*storage|usb\s*(?:flash|thumb)?\s*drive|external\s*(?:ssd|hdd|drive)|sandisk|kingston\s*datatraveler|sd\s*card|card\s*reader|flash\s*disk)\b/i,
  },
]);

function escapeRegExp(str) {
  return str.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

/**
 * Precompiled boundary-aware regex list ensuring crisp detection of
 * executables (e.g. `obs64.exe`, `/Applications/Cluely.app/Contents/MacOS/Cluely`,
 * `TeamViewer_Service.exe`) without false-positiving on unrelated system daemons
 * (e.g. `jobs`, `kobject`, `streams`).
 */
const COMPILED_SIGNATURES = Object.entries(PROHIBITED_PROCESS_SIGNATURES)
  .flatMap(([category, entries]) =>
    entries.map((entry) => ({
      ...entry,
      category,
      regex: new RegExp(
        `(?:^|[\\s/\\\\"'.:_-])${entry.pattern || escapeRegExp(entry.token)}(?:\\.exe|\\.app|\\.bin|\\.sh)?(?:$|[\\s/\\\\"'.:_-])`,
        'i'
      ),
    }))
  )
  .sort((a, b) => b.token.length - a.token.length);

function parseProcessName(rawLine) {
  const trimmed = rawLine.trim();
  if (!trimmed) return '';
  // Windows CSV format: "obs64.exe","4120","Console","1","180,412 K"
  if (trimmed.startsWith('"')) {
    const endQuote = trimmed.indexOf('"', 1);
    if (endQuote > 1) {
      return trimmed.slice(1, endQuote);
    }
  }
  const firstToken = trimmed.split(/\s+/)[0] || trimmed;
  const parts = firstToken.split(/[\\/]/);
  return parts[parts.length - 1] || firstToken;
}

function isSelfSentinelProcess(rawLine) {
  const lower = rawLine.toLowerCase();
  return (
    lower.includes('ossentinel.js') ||
    lower.includes('localdecisionengine.js') ||
    lower.includes('veritas-proctor-sentinel') ||
    lower.includes('veritasproctor-sentinel')
  );
}

/**
 * Pure deterministic process list classifier.
 * Accepts an array of process command lines (or a newline-delimited string)
 * and identifies all matching prohibited OS threat signatures without invoking
 * any OS syscalls (ideal for unit tests & deterministic audits).
 */
export function classifyProcessList(processLines) {
  const lines = Array.isArray(processLines)
    ? processLines
    : typeof processLines === 'string'
    ? processLines.split(/\r?\n/)
    : [];

  const byCategory = {
    ai_overlay: [],
    remote_access: [],
    virtual_cam_capture: [],
    vm_hypervisor: [],
    messaging_collusion: [],
    automation_debug: [],
  };

  const matchedById = new Map();
  let totalScanned = 0;

  for (const entry of lines) {
    if (typeof entry !== 'string') continue;
    const line = entry.trim();
    if (!line) continue;

    // Skip standard ps header lines
    if (/^(?:COMM|COMMAND)\s+(?:ARGS|COMMAND)$/i.test(line)) {
      continue;
    }

    totalScanned += 1;

    if (isSelfSentinelProcess(line)) {
      continue;
    }

    const processName = parseProcessName(line);

    // Prefer exact match against the executable processName before full args
    const matchedSig =
      COMPILED_SIGNATURES.find((sig) => sig.regex.test(processName)) ||
      COMPILED_SIGNATURES.find((sig) => sig.regex.test(line));

    if (matchedSig) {
      const existing = matchedById.get(matchedSig.id);
      if (existing) {
        existing.instanceCount += 1;
      } else {
        const finding = {
          id: matchedSig.id,
          signature: matchedSig.token,
          label: matchedSig.label,
          category: matchedSig.category,
          severity: matchedSig.severity,
          processName,
          instanceCount: 1,
          rawSample: line.slice(0, 140),
        };
        matchedById.set(matchedSig.id, finding);
        byCategory[matchedSig.category].push(finding);
      }
    }
  }

  const findings = Array.from(matchedById.values()).sort(
    (a, b) => SEVERITY_RANK[b.severity] - SEVERITY_RANK[a.severity] || a.id.localeCompare(b.id)
  );

  let highestSeverity = 'none';
  let riskScore = 0;
  for (const f of findings) {
    if (SEVERITY_RANK[f.severity] > SEVERITY_RANK[highestSeverity]) {
      highestSeverity = f.severity;
    }
    riskScore += SEVERITY_WEIGHT[f.severity] || 15;
  }
  riskScore = Math.min(100, riskScore);

  return {
    totalScanned,
    threatCount: findings.length,
    highestSeverity,
    riskScore,
    byCategory,
    findings,
  };
}

/**
 * Executes a native OS process enumeration safely without shell interpolation:
 * - Windows: `tasklist /FO CSV /NH`
 * - Linux / macOS: `ps -eo comm,args`
 */
export async function scanRunningProcesses({ timeoutMs = 4000 } = {}) {
  const startedAt = Date.now();
  const platform = process.platform;

  try {
    let stdout = '';
    if (platform === 'win32') {
      const res = await execFileAsync('tasklist', ['/FO', 'CSV', '/NH'], {
        timeout: timeoutMs,
        windowsHide: true,
        maxBuffer: 8 * 1024 * 1024,
      });
      stdout = res.stdout || '';
    } else {
      const res = await execFileAsync('ps', ['-eo', 'comm,args'], {
        timeout: timeoutMs,
        maxBuffer: 8 * 1024 * 1024,
      });
      stdout = res.stdout || '';
    }

    const lines = stdout.split(/\r?\n/).filter((l) => l.trim().length > 0);
    const classification = classifyProcessList(lines);

    return {
      ok: true,
      platform,
      scannedAt: new Date().toISOString(),
      durationMs: Date.now() - startedAt,
      ...classification,
    };
  } catch (err) {
    return {
      ok: false,
      error: err?.message || 'Process enumeration failed',
      platform,
      scannedAt: new Date().toISOString(),
      durationMs: Date.now() - startedAt,
      totalScanned: 0,
      threatCount: 0,
      highestSeverity: 'none',
      riskScore: 0,
      byCategory: {
        ai_overlay: [],
        remote_access: [],
        virtual_cam_capture: [],
        vm_hypervisor: [],
        messaging_collusion: [],
        automation_debug: [],
      },
      findings: [],
    };
  }
}

// ============================================================================
// 1a. Local AI Server & Remote-Desktop Port Scanner
// ============================================================================

const NON_LISTENING_STATE_RE =
  /\b(?:ESTABLISHED|TIME_WAIT|CLOSE_WAIT|SYN_SENT|SYN_RECV|FIN_WAIT\d*|LAST_ACK|CLOSING|CLOSED)\b/i;

const PORT_HEADER_LINE_RE = /^(?:State|Proto|COMMAND|Active\s+)/i;

const ADDR_PORT_RE = /^(?:\[[^\]]+\]|:::+|\*|[0-9a-fA-F.:%_-]+):(\d{1,5})$/;

function extractPortFromEndpoint(token) {
  if (!token || typeof token !== 'string') return null;
  const cleaned = token.trim().replace(/^TCP\s+/i, '');
  const m = cleaned.match(ADDR_PORT_RE);
  if (!m) return null;
  const port = Number(m[1]);
  if (!Number.isInteger(port) || port < 1 || port > 65535) return null;
  return { port, address: cleaned };
}

function parseListeningPortLine(rawLine) {
  const line = rawLine.trim();
  if (!line || PORT_HEADER_LINE_RE.test(line)) return null;
  if (NON_LISTENING_STATE_RE.test(line)) return null;
  if (/^udp\d?\b/i.test(line)) return null;

  const tokens = line.split(/\s+/);
  if (tokens.length === 0) return null;

  let endpoint = null;
  let processName = null;
  let pid = null;

  // Format 1: macOS/Linux `lsof -nP -iTCP -sTCP:LISTEN`
  // e.g. `ollama  1420 jane  4u IPv4 0x9ab12c 0t0 TCP 127.0.0.1:11434 (LISTEN)`
  const tcpIdx = tokens.findIndex((t) => t === 'TCP' || t === 'TCP4' || t === 'TCP6');
  if (tcpIdx >= 3 && /\(LISTEN\)/i.test(line)) {
    endpoint = extractPortFromEndpoint(tokens[tcpIdx + 1]);
    if (endpoint) {
      processName = tokens[0].replace(/\\x20/g, ' ');
      const parsedPid = Number(tokens[1]);
      pid = Number.isInteger(parsedPid) && parsedPid > 0 ? parsedPid : null;
      return { ...endpoint, processName, pid, rawSample: line.slice(0, 140) };
    }
  }

  // Format 2: Linux `ss -tlnp`
  // e.g. `LISTEN 0 4096 127.0.0.1:11434 0.0.0.0:* users:(("ollama",pid=2144,fd=3))`
  if (/^LISTEN$/i.test(tokens[0])) {
    endpoint =
      extractPortFromEndpoint(tokens[3]) ||
      tokens.slice(1).map(extractPortFromEndpoint).find(Boolean) ||
      null;
    if (endpoint) {
      const usersMatch = line.match(/users:\(\("([^"]+)",pid=(\d+)/);
      if (usersMatch) {
        processName = usersMatch[1];
        pid = Number(usersMatch[2]) || null;
      }
      return { ...endpoint, processName, pid, rawSample: line.slice(0, 140) };
    }
  }

  // Format 3: Windows `netstat -ano`
  // e.g. `TCP 127.0.0.1:11434 0.0.0.0:0 LISTENING 4420`
  if (/^TCP$/i.test(tokens[0]) && tokens.some((t) => /^LISTENING$/i.test(t))) {
    endpoint = extractPortFromEndpoint(tokens[1]);
    if (endpoint) {
      const lastNum = Number(tokens[tokens.length - 1]);
      pid = Number.isInteger(lastNum) && lastNum > 0 ? lastNum : null;
      return { ...endpoint, processName, pid, rawSample: line.slice(0, 140) };
    }
  }

  // Format 4: Linux `netstat -tlnp` / BSD/macOS `netstat -anv -p tcp`
  // e.g. `tcp 0 0 127.0.0.1:11434 0.0.0.0:* LISTEN 2144/ollama`
  if (/^tcp(?:4|6|46)?$/i.test(tokens[0])) {
    const hasListen = tokens.some((t) => /^LISTEN(?:ING)?$/i.test(t));
    if (!hasListen) return null;
    endpoint =
      extractPortFromEndpoint(tokens[3]) ||
      tokens.slice(1).map(extractPortFromEndpoint).find(Boolean) ||
      null;
    if (endpoint) {
      const pidProcToken = tokens.find((t) => /^\d+\/\S+$/.test(t));
      if (pidProcToken) {
        const slash = pidProcToken.indexOf('/');
        pid = Number(pidProcToken.slice(0, slash)) || null;
        processName = pidProcToken.slice(slash + 1);
      } else {
        const lastNum = Number(tokens[tokens.length - 1]);
        if (Number.isInteger(lastNum) && lastNum > 0) pid = lastNum;
      }
      return { ...endpoint, processName, pid, rawSample: line.slice(0, 140) };
    }
  }

  // Format 5: Generic / synthetic single-line `addr:port [LISTEN] [proc]`
  for (const token of tokens) {
    const parsed = extractPortFromEndpoint(token);
    if (parsed) {
      endpoint = parsed;
      break;
    }
  }
  if (!endpoint) return null;

  const usersMatch = line.match(/users:\(\("([^"]+)",pid=(\d+)/);
  if (usersMatch) {
    processName = usersMatch[1];
    pid = Number(usersMatch[2]) || null;
  } else {
    const pidProcToken = tokens.find((t) => /^\d+\/\S+$/.test(t));
    if (pidProcToken) {
      const slash = pidProcToken.indexOf('/');
      pid = Number(pidProcToken.slice(0, slash)) || null;
      processName = pidProcToken.slice(slash + 1);
    }
  }

  return { ...endpoint, processName, pid, rawSample: line.slice(0, 140) };
}

/**
 * Pure deterministic classifier for local listening TCP ports.
 * Parses Linux `ss -tlnp` / `netstat -tlnp`, macOS `lsof -nP -iTCP -sTCP:LISTEN`,
 * and Windows `netstat -ano` output with zero OS syscalls.
 */
export function classifyListeningPorts(rawLines, { excludePorts = [] } = {}) {
  const lines = Array.isArray(rawLines)
    ? rawLines
    : typeof rawLines === 'string'
    ? rawLines.split(/\r?\n/)
    : [];

  const excluded = new Set(
    (Array.isArray(excludePorts) ? excludePorts : [])
      .map((p) => Number(p))
      .filter((p) => Number.isInteger(p) && p > 0)
  );

  const byCategory = {
    local_llm: [],
    remote_desktop: [],
    proxy_mitm: [],
  };

  const listeningSet = new Set();
  const matchedByPort = new Map();

  for (const entry of lines) {
    if (typeof entry !== 'string') continue;
    const parsed = parseListeningPortLine(entry);
    if (!parsed) continue;

    listeningSet.add(parsed.port);
    if (excluded.has(parsed.port)) continue;

    const sig = SUSPICIOUS_PORTS[parsed.port];
    if (!sig) continue;

    const existing = matchedByPort.get(parsed.port);
    if (existing) {
      existing.listenerCount += 1;
      if (!existing.processName && parsed.processName) existing.processName = parsed.processName;
      if (!existing.pid && parsed.pid) existing.pid = parsed.pid;
    } else {
      const finding = {
        port: sig.port,
        id: sig.id,
        label: sig.label,
        category: sig.category,
        severity: sig.severity,
        address: parsed.address,
        processName: parsed.processName,
        pid: parsed.pid,
        listenerCount: 1,
        rawSample: parsed.rawSample,
      };
      matchedByPort.set(parsed.port, finding);
      byCategory[sig.category].push(finding);
    }
  }

  const findings = Array.from(matchedByPort.values()).sort(
    (a, b) => SEVERITY_RANK[b.severity] - SEVERITY_RANK[a.severity] || a.port - b.port
  );

  let highestSeverity = 'none';
  let riskScore = 0;
  for (const f of findings) {
    if (SEVERITY_RANK[f.severity] > SEVERITY_RANK[highestSeverity]) {
      highestSeverity = f.severity;
    }
    riskScore += SEVERITY_WEIGHT[f.severity] || 20;
  }
  riskScore = Math.min(100, riskScore);

  const listeningPorts = Array.from(listeningSet).sort((a, b) => a - b);

  return {
    totalListening: listeningPorts.length,
    listeningPorts,
    suspiciousCount: findings.length,
    highestSeverity,
    riskScore,
    byCategory,
    findings,
  };
}

/**
 * Live cross-platform listening TCP port scanner (zero shell interpolation):
 * - Linux: `ss -tlnp` (fallback `netstat -tlnp`, `ss -tln`)
 * - macOS: `lsof -nP -iTCP -sTCP:LISTEN` (fallback `netstat -anv -p tcp`)
 * - Windows: `netstat -ano`
 */
export async function scanLocalNetworkPorts({ timeoutMs = 4000, excludePorts = [] } = {}) {
  const startedAt = Date.now();
  const platform = process.platform;

  const commands =
    platform === 'win32'
      ? [{ bin: 'netstat', args: ['-ano'] }]
      : platform === 'darwin'
      ? [
          { bin: 'lsof', args: ['-nP', '-iTCP', '-sTCP:LISTEN'] },
          { bin: 'netstat', args: ['-anv', '-p', 'tcp'] },
        ]
      : [
          { bin: 'ss', args: ['-tlnp'] },
          { bin: 'netstat', args: ['-tlnp'] },
          { bin: 'ss', args: ['-tln'] },
        ];

  let lastError = null;
  for (const cmd of commands) {
    try {
      const res = await execFileAsync(cmd.bin, cmd.args, {
        timeout: timeoutMs,
        windowsHide: true,
        maxBuffer: 8 * 1024 * 1024,
      });
      const stdout = res.stdout || '';
      const classification = classifyListeningPorts(stdout, { excludePorts });
      return {
        ok: true,
        platform,
        command: `${cmd.bin} ${cmd.args.join(' ')}`,
        scannedAt: new Date().toISOString(),
        durationMs: Date.now() - startedAt,
        ...classification,
      };
    } catch (err) {
      lastError = err;
    }
  }

  return {
    ok: false,
    error: lastError?.message || 'Listening port scan failed',
    platform,
    command: null,
    scannedAt: new Date().toISOString(),
    durationMs: Date.now() - startedAt,
    totalListening: 0,
    listeningPorts: [],
    suspiciousCount: 0,
    highestSeverity: 'none',
    riskScore: 0,
    byCategory: {
      local_llm: [],
      remote_desktop: [],
      proxy_mitm: [],
    },
    findings: [],
  };
}

// ============================================================================
// 1b. Active Foreground Window & Overlay Focus-Steal Auditor
// ============================================================================

function buildExpectedMatchers(expectedHostOrTitle) {
  const rawList = Array.isArray(expectedHostOrTitle)
    ? expectedHostOrTitle
    : expectedHostOrTitle
    ? [expectedHostOrTitle]
    : ['VeritasProctor'];

  const tokens = [];
  for (const item of rawList) {
    if (item instanceof RegExp) {
      tokens.push(item);
      continue;
    }
    if (typeof item !== 'string') continue;
    const trimmed = item.trim();
    if (!trimmed) continue;
    tokens.push(trimmed.toLowerCase());
    if (/^https?:\/\//i.test(trimmed)) {
      try {
        const u = new URL(trimmed);
        if (u.hostname) tokens.push(u.hostname.toLowerCase());
      } catch {
        // Ignore invalid URL
      }
    }
  }

  // Always recognize official VeritasProctor / Southern College kiosk window titles
  tokens.push('veritasproctor', 'veritas proctor', 'southern college exam');
  return tokens;
}

/**
 * Pure deterministic classifier auditing whether the OS active foreground
 * window belongs to the expected exam browser or has been stolen by an
 * external application or AI overlay.
 */
export function classifyForegroundWindow(windowTitle, expectedHostOrTitle = 'VeritasProctor') {
  const title = typeof windowTitle === 'string' ? windowTitle.trim() : '';
  if (!title) {
    return {
      isExternal: false,
      suspicious: false,
      expectedMatch: false,
      severity: 'none',
      category: 'unknown',
      matchedApp: null,
      matchedId: null,
      windowTitle: '',
      reason: 'no_window_title',
    };
  }

  // 1. Always catch known prohibited AI overlays, remote desktop, and collusion apps
  for (const rule of SUSPICIOUS_WINDOW_PATTERNS.alwaysProhibited) {
    if (rule.rx.test(title)) {
      return {
        isExternal: true,
        suspicious: true,
        expectedMatch: false,
        severity: rule.severity,
        category: rule.category,
        matchedApp: rule.label,
        matchedId: rule.id,
        windowTitle: title,
        reason: `prohibited_overlay_or_app:${rule.id}`,
      };
    }
  }

  // 2. Check if the window matches the expected exam title / host
  const lower = title.toLowerCase();
  const matchers = buildExpectedMatchers(expectedHostOrTitle);
  const expectedMatch = matchers.some((m) =>
    m instanceof RegExp ? m.test(title) : lower.includes(m)
  );

  if (expectedMatch) {
    return {
      isExternal: false,
      suspicious: false,
      expectedMatch: true,
      severity: 'none',
      category: 'exam_window',
      matchedApp: null,
      matchedId: null,
      windowTitle: title,
      reason: 'expected_exam_window',
    };
  }

  // 3. Check known external browsers, terminals, notes, and IDEs
  for (const rule of SUSPICIOUS_WINDOW_PATTERNS.externalApps) {
    if (rule.rx.test(title)) {
      return {
        isExternal: true,
        suspicious: true,
        expectedMatch: false,
        severity: rule.severity,
        category: rule.category,
        matchedApp: rule.label,
        matchedId: rule.id,
        windowTitle: title,
        reason: `external_app_focus_steal:${rule.id}`,
      };
    }
  }

  // 4. Any other unrecognized external window stealing focus mid-exam
  return {
    isExternal: true,
    suspicious: true,
    expectedMatch: false,
    severity: 'medium',
    category: 'external_window',
    matchedApp: title.slice(0, 60),
    matchedId: 'external_window',
    windowTitle: title,
    reason: 'unexpected_foreground_window',
  };
}

/**
 * Queries the active OS foreground window title safely with graceful fallback:
 * - Linux: `xdotool getactivewindow getwindowname` (requires X11 `DISPLAY`)
 * - macOS: `osascript` frontmost application & window title
 * - Windows: PowerShell Win32 `GetForegroundWindow` + `GetWindowText`
 * Returns `{ supported: false }` gracefully whenever the native utility or
 * GUI display server is unavailable.
 */
export async function getActiveForegroundWindow({
  expectedHostOrTitle = 'VeritasProctor',
  timeoutMs = 2000,
} = {}) {
  const platform = process.platform;
  const scannedAt = new Date().toISOString();

  try {
    let windowTitle = '';

    if (platform === 'linux') {
      if (!process.env.DISPLAY) {
        return {
          supported: false,
          ok: false,
          platform,
          windowTitle: null,
          scannedAt,
          reason: 'headless_no_display',
          classification: null,
        };
      }
      const res = await execFileAsync('xdotool', ['getactivewindow', 'getwindowname'], {
        timeout: timeoutMs,
      });
      windowTitle = String(res.stdout || '').trim();
    } else if (platform === 'darwin') {
      const script = [
        'tell application "System Events"',
        '  set frontApp to first application process whose frontmost is true',
        '  set appName to name of frontApp',
        '  try',
        '    set winTitle to name of first window of frontApp',
        '    if winTitle is not "" then return appName & " — " & winTitle',
        '  end try',
        '  return appName',
        'end tell',
      ].join('\n');
      const res = await execFileAsync('osascript', ['-e', script], {
        timeout: timeoutMs,
      });
      windowTitle = String(res.stdout || '').trim();
    } else if (platform === 'win32') {
      const psScript = [
        '$code = \'[DllImport("user32.dll")] public static extern IntPtr GetForegroundWindow();',
        '[DllImport("user32.dll", CharSet=CharSet.Unicode)] public static extern int GetWindowText(IntPtr hWnd, System.Text.StringBuilder text, int count);\';',
        '$t = Add-Type -MemberDefinition $code -Name Win32FG -Namespace Veritas -PassThru;',
        '$h = $t::GetForegroundWindow();',
        '$sb = New-Object System.Text.StringBuilder 512;',
        '[void]$t::GetWindowText($h, $sb, 512);',
        '$sb.ToString()',
      ].join(' ');
      const res = await execFileAsync(
        'powershell.exe',
        ['-NoProfile', '-NonInteractive', '-Command', psScript],
        {
          timeout: timeoutMs,
          windowsHide: true,
        }
      );
      windowTitle = String(res.stdout || '').trim();
    } else {
      return {
        supported: false,
        ok: false,
        platform,
        windowTitle: null,
        scannedAt,
        reason: 'unsupported_platform',
        classification: null,
      };
    }

    const classification = classifyForegroundWindow(windowTitle, expectedHostOrTitle);
    return {
      supported: true,
      ok: true,
      platform,
      windowTitle,
      scannedAt,
      classification,
    };
  } catch (err) {
    return {
      supported: false,
      ok: false,
      platform,
      windowTitle: null,
      scannedAt,
      reason: err?.code === 'ENOENT' ? 'tool_unavailable' : err?.message || 'foreground_query_failed',
      classification: null,
    };
  }
}

// ============================================================================
// 1c. USB / Display / Hardware Hot-Plug Delta Detector
// ============================================================================

function normalizeHardwareEntry(item, index = 0) {
  if (typeof item === 'string') {
    const name = item.trim();
    if (!name) return null;
    return {
      key: `str:${name.toLowerCase()}`,
      id: null,
      name,
      type: 'hardware',
      vendor: null,
      product: null,
      internal: false,
      raw: item,
    };
  }

  if (item && typeof item === 'object') {
    const name = String(
      item.label || item.name || item.product || item.description || item.model || item.id || ''
    ).trim();
    const type = String(item.type || item.kind || item.category || 'hardware')
      .trim()
      .toLowerCase();
    const vendor = item.vendor ? String(item.vendor).trim() : null;
    const product = item.product ? String(item.product).trim() : null;
    const id = item.id !== undefined && item.id !== null ? String(item.id).trim() : null;
    const displayName = name || [vendor, product].filter(Boolean).join(' ') || `device-${index}`;
    const key = id
      ? `${type}:id:${id.toLowerCase()}`
      : `${type}:${displayName.toLowerCase()}:${(vendor || '').toLowerCase()}`;

    return {
      key,
      id,
      name: displayName,
      type,
      vendor,
      product,
      internal: Boolean(item.internal),
      raw: item,
    };
  }

  return null;
}

function classifyHardwareDevice(device) {
  const combined = [device.name, device.vendor, device.product, device.type]
    .filter(Boolean)
    .join(' ');

  for (const rule of SUSPICIOUS_HARDWARE_PATTERNS) {
    if (rule.rx.test(combined)) {
      return {
        category: rule.category,
        severity: rule.severity,
        suspicious: true,
        matchedRule: rule.id,
        ruleLabel: rule.label,
      };
    }
  }

  if (device.type === 'display' && !device.internal) {
    return {
      category: 'external_display',
      severity: 'critical',
      suspicious: true,
      matchedRule: 'external_display_type',
      ruleLabel: 'External Display Added Mid-Exam',
    };
  }

  if (device.type === 'hid' || device.type === 'keyboard') {
    return {
      category: 'hid_device',
      severity: 'high',
      suspicious: true,
      matchedRule: 'hid_hotplug',
      ruleLabel: 'External HID Input Device Hot-Plugged',
    };
  }

  if (device.type === 'storage' || device.type === 'disk') {
    return {
      category: 'external_storage',
      severity: 'high',
      suspicious: true,
      matchedRule: 'storage_hotplug',
      ruleLabel: 'External Storage Hot-Plugged',
    };
  }

  if (device.type === 'usb_capture' || device.type === 'video_capture') {
    return {
      category: 'usb_capture',
      severity: 'critical',
      suspicious: true,
      matchedRule: 'capture_hotplug',
      ruleLabel: 'USB Video Capture Card Hot-Plugged',
    };
  }

  return {
    category: 'hardware_added',
    severity: 'medium',
    suspicious: true,
    matchedRule: 'generic_hotplug',
    ruleLabel: 'New Hardware Peripheral Hot-Plugged',
  };
}

/**
 * Pure deterministic hardware delta detector catching newly added displays,
 * USB video capture cards (Elgato, Cam Link, AVerMedia, HDMI Capture,
 * DisplayLink), external storage, or HID key-injectors mid-exam.
 */
export function detectHardwareDelta(prevList = [], currList = []) {
  const prevArr = Array.isArray(prevList) ? prevList : [];
  const currArr = Array.isArray(currList) ? currList : [];

  const prevMap = new Map();
  prevArr.forEach((item, idx) => {
    const norm = normalizeHardwareEntry(item, idx);
    if (norm) prevMap.set(norm.key, norm);
  });

  const currMap = new Map();
  currArr.forEach((item, idx) => {
    const norm = normalizeHardwareEntry(item, idx);
    if (norm) currMap.set(norm.key, norm);
  });

  const added = [];
  const removed = [];
  let unchangedCount = 0;

  for (const [key, device] of currMap.entries()) {
    if (!prevMap.has(key)) {
      const cls = classifyHardwareDevice(device);
      added.push({
        key: device.key,
        id: device.id,
        name: device.name,
        type: device.type,
        vendor: device.vendor,
        product: device.product,
        internal: device.internal,
        ...cls,
      });
    } else {
      unchangedCount += 1;
    }
  }

  for (const [key, device] of prevMap.entries()) {
    if (!currMap.has(key)) {
      removed.push({
        key: device.key,
        id: device.id,
        name: device.name,
        type: device.type,
        vendor: device.vendor,
        product: device.product,
        internal: device.internal,
      });
    }
  }

  added.sort((a, b) => SEVERITY_RANK[b.severity] - SEVERITY_RANK[a.severity] || a.name.localeCompare(b.name));

  const suspiciousAdded = added.filter((d) => d.suspicious);
  let highestSeverity = 'none';
  let riskScore = 0;

  for (const d of suspiciousAdded) {
    if (SEVERITY_RANK[d.severity] > SEVERITY_RANK[highestSeverity]) {
      highestSeverity = d.severity;
    }
    riskScore += SEVERITY_WEIGHT[d.severity] || 20;
  }
  riskScore = Math.min(100, riskScore);

  const alerts = suspiciousAdded.map(
    (d) => `[${d.severity.toUpperCase()}] ${d.ruleLabel}: ${d.name}`
  );

  return {
    hasDelta: added.length > 0 || removed.length > 0,
    hasSuspiciousDelta: suspiciousAdded.length > 0,
    unchangedCount,
    addedCount: added.length,
    removedCount: removed.length,
    suspiciousAddedCount: suspiciousAdded.length,
    highestSeverity,
    riskScore,
    added,
    removed,
    suspiciousAdded,
    alerts,
  };
}

// ============================================================================
// Hypervisor & VM Environment Detector
// ============================================================================

const VM_DMI_PATTERNS = [
  { rx: /vmware/i, name: 'VMware' },
  { rx: /virtualbox|vbox/i, name: 'Oracle VirtualBox' },
  { rx: /qemu|kvm|bochs/i, name: 'QEMU / KVM' },
  { rx: /parallels/i, name: 'Parallels Desktop' },
  { rx: /microsoft corporation|hyper-v|virtual machine/i, name: 'Microsoft Hyper-V' },
  { rx: /xen/i, name: 'Xen Hypervisor' },
  { rx: /google compute engine/i, name: 'Google Compute Engine VM' },
  { rx: /amazon ec2|nitro/i, name: 'AWS EC2 VM' },
  { rx: /cloud[- ]hypervisor/i, name: 'Cloud Hypervisor' },
  { rx: /firecracker/i, name: 'AWS Firecracker MicroVM' },
];

const VM_MAC_PREFIXES = [
  { prefix: '00:05:69', name: 'VMware' },
  { prefix: '00:0c:29', name: 'VMware' },
  { prefix: '00:50:56', name: 'VMware' },
  { prefix: '08:00:27', name: 'Oracle VirtualBox' },
  { prefix: '52:54:00', name: 'QEMU / KVM' },
  { prefix: '00:1c:42', name: 'Parallels Desktop' },
  { prefix: '00:15:5d', name: 'Microsoft Hyper-V' },
];

function safeReadTrim(filePath) {
  try {
    return fs.readFileSync(filePath, 'utf8').trim();
  } catch {
    return null;
  }
}

/**
 * Inspects Linux DMI hardware descriptors (`/sys/class/dmi/id/product_name`,
 * `sys_vendor`, `bios_vendor`), CPU hypervisor flags, and NIC OUI prefixes to
 * detect virtual machine / sandboxed exam environments cleanly without crashing.
 */
export function detectVmEnvironment() {
  const signals = [];
  let hypervisor = null;
  let productName = null;
  let sysVendor = null;

  if (process.platform === 'linux') {
    productName = safeReadTrim('/sys/class/dmi/id/product_name');
    sysVendor = safeReadTrim('/sys/class/dmi/id/sys_vendor');
    const biosVendor = safeReadTrim('/sys/class/dmi/id/bios_vendor');

    const dmiCombined = [productName, sysVendor, biosVendor].filter(Boolean).join(' | ');
    for (const pattern of VM_DMI_PATTERNS) {
      if (pattern.rx.test(dmiCombined)) {
        hypervisor = hypervisor || pattern.name;
        signals.push(`dmi:${pattern.name} (${dmiCombined.slice(0, 80)})`);
        break;
      }
    }

    const cpuInfo = safeReadTrim('/proc/cpuinfo');
    if (cpuInfo && /\bhypervisor\b/i.test(cpuInfo)) {
      signals.push('cpuinfo:hypervisor_flag');
    }
  }

  // Cross-platform CPU model & virtual NIC OUI hints
  try {
    const cpus = os.cpus() || [];
    const cpuModel = cpus[0]?.model || '';
    for (const pattern of VM_DMI_PATTERNS) {
      if (pattern.rx.test(cpuModel)) {
        hypervisor = hypervisor || pattern.name;
        signals.push(`cpu_model:${pattern.name}`);
        break;
      }
    }
  } catch {
    // Non-fatal
  }

  try {
    const ifaces = os.networkInterfaces() || {};
    for (const entries of Object.values(ifaces)) {
      if (!Array.isArray(entries)) continue;
      for (const iface of entries) {
        const mac = String(iface.mac || '').toLowerCase();
        if (!mac || mac === '00:00:00:00:00:00') continue;
        for (const oui of VM_MAC_PREFIXES) {
          if (mac.startsWith(oui.prefix)) {
            hypervisor = hypervisor || oui.name;
            signals.push(`nic_oui:${oui.name}`);
            break;
          }
        }
      }
    }
  } catch {
    // Non-fatal
  }

  const uniqueSignals = Array.from(new Set(signals));
  const isVirtualMachine = uniqueSignals.length > 0;
  const confidence = isVirtualMachine
    ? Math.min(1, Number((0.45 + uniqueSignals.length * 0.25).toFixed(2)))
    : 0;

  return {
    isVirtualMachine,
    confidence,
    hypervisor: isVirtualMachine ? hypervisor || 'Generic Hypervisor' : null,
    signals: uniqueSignals,
    platform: process.platform,
    productName,
    sysVendor,
  };
}

// ============================================================================
// 1d. Pre-Flight Environment Kill-Gate
// ============================================================================

/**
 * Runs a comprehensive Pre-Flight Security Audit (process scan + listening
 * port scan + VM hypervisor check + display topology check) so VeritasProctor
 * Sentinel Secure Browser blocks exam launch until prohibited apps or local
 * LLM servers are closed.
 */
export async function runPreFlightSecurityAudit({
  expectedHostOrTitle = 'VeritasProctor',
  displayCount = 1,
  excludePorts = [],
  allowVm = false,
  processScan = null,
  portScan = null,
  vmCheck = null,
  foregroundCheck = null,
} = {}) {
  const scannedAt = new Date().toISOString();

  const [resolvedProcesses, resolvedPorts, resolvedForeground] = await Promise.all([
    processScan ? Promise.resolve(processScan) : scanRunningProcesses(),
    portScan ? Promise.resolve(portScan) : scanLocalNetworkPorts({ excludePorts }),
    foregroundCheck
      ? Promise.resolve(foregroundCheck)
      : getActiveForegroundWindow({ expectedHostOrTitle }),
  ]);

  const resolvedVm = vmCheck || detectVmEnvironment();
  const blockers = [];
  const warnings = [];

  // 1. Prohibited running processes
  if (resolvedProcesses && resolvedProcesses.ok === false) {
    warnings.push({
      code: 'PROCESS_SCAN_UNAVAILABLE',
      severity: 'medium',
      category: 'telemetry',
      title: 'OS process enumeration unavailable',
      detail: resolvedProcesses.error || 'Could not enumerate OS processes',
      remediation: 'Verify OS permissions for VeritasProctor Sentinel.',
    });
  } else {
    for (const f of resolvedProcesses?.findings || []) {
      const item = {
        code: `PROHIBITED_PROCESS:${f.id.toUpperCase()}`,
        severity: f.severity,
        category: f.category,
        title: f.label,
        detail: `Active process "${f.processName}" (${f.instanceCount} instance${f.instanceCount > 1 ? 's' : ''})`,
        remediation: `Close ${f.label} completely before starting your exam.`,
      };
      if (SEVERITY_RANK[f.severity] >= SEVERITY_RANK.high) {
        blockers.push(item);
      } else {
        warnings.push(item);
      }
    }
  }

  // 2. Suspicious listening TCP ports (local LLMs, VNC/RDP, MITM proxies)
  if (resolvedPorts && resolvedPorts.ok === false) {
    warnings.push({
      code: 'PORT_SCAN_UNAVAILABLE',
      severity: 'medium',
      category: 'telemetry',
      title: 'Local TCP port scanner unavailable',
      detail: resolvedPorts.error || 'Could not enumerate listening TCP ports',
      remediation: 'Ensure native OS network utilities (ss/lsof/netstat) are accessible.',
    });
  } else {
    for (const p of resolvedPorts?.findings || []) {
      const procSuffix = p.processName ? ` (${p.processName})` : '';
      const item = {
        code: `SUSPICIOUS_PORT:${p.port}`,
        severity: p.severity,
        category: p.category,
        title: `${p.label} on port :${p.port}`,
        detail: `Listening on ${p.address}${procSuffix}`,
        remediation: `Stop the background service listening on TCP port ${p.port} before launching the exam.`,
      };
      if (SEVERITY_RANK[p.severity] >= SEVERITY_RANK.high) {
        blockers.push(item);
      } else {
        warnings.push(item);
      }
    }
  }

  // 3. Virtual machine / hypervisor detection
  if (resolvedVm?.isVirtualMachine) {
    const vmItem = {
      code: 'VM_HYPERVISOR_DETECTED',
      severity: 'high',
      category: 'vm_hypervisor',
      title: `Virtual Machine Detected (${resolvedVm.hypervisor || 'Hypervisor'})`,
      detail: `Signals: ${(resolvedVm.signals || []).join(', ') || 'hypervisor'}`,
      remediation: 'Run VeritasProctor Sentinel directly on bare-metal hardware, not inside a VM.',
    };
    if (allowVm) {
      warnings.push(vmItem);
    } else {
      blockers.push(vmItem);
    }
  }

  // 4. Multi-monitor topology check
  const normalizedDisplays = Number.isFinite(displayCount) ? Math.max(1, displayCount) : 1;
  if (normalizedDisplays > 1) {
    blockers.push({
      code: 'MULTI_MONITOR_CONNECTED',
      severity: 'high',
      category: 'external_display',
      title: `Multiple Displays Detected (${normalizedDisplays} active monitors)`,
      detail: 'External monitors and secondary displays are prohibited during proctored exams.',
      remediation: 'Disconnect all external monitors/HDMI displays so only 1 screen is active.',
    });
  }

  // 5. Foreground window audit (if supported)
  if (resolvedForeground?.supported && resolvedForeground?.classification?.suspicious) {
    const fg = resolvedForeground.classification;
    const fgItem = {
      code: `FOREGROUND_WINDOW:${(fg.matchedId || 'external').toUpperCase()}`,
      severity: fg.severity,
      category: fg.category,
      title: `External Foreground Window: ${fg.matchedApp || fg.windowTitle}`,
      detail: `Active window "${fg.windowTitle}" (${fg.reason})`,
      remediation: 'Close external windows and return focus to VeritasProctor Sentinel.',
    };
    if (fg.severity === 'critical') {
      blockers.push(fgItem);
    } else {
      warnings.push(fgItem);
    }
  }

  const passed = blockers.length === 0;
  const blockerNames = blockers.slice(0, 3).map((b) => b.title).join(', ');
  const summary = passed
    ? warnings.length === 0
      ? 'Pre-flight security gate PASSED — workstation cleared with 0 blockers and 0 warnings.'
      : `Pre-flight security gate PASSED with ${warnings.length} advisory warning(s).`
    : `Pre-flight security gate BLOCKED — ${blockers.length} blocker(s) must be resolved before exam launch (${blockerNames}${blockers.length > 3 ? ', ...' : ''}).`;

  return {
    passed,
    blockers,
    warnings,
    summary,
    scannedAt,
    displayCount: normalizedDisplays,
    processScan: resolvedProcesses,
    portScan: resolvedPorts,
    vmCheck: resolvedVm,
    foregroundCheck: resolvedForeground,
  };
}

// ============================================================================
// Cryptographic Desktop Attestation (HMAC-SHA256)
// ============================================================================

function buildCanonicalAttestationBody(envelope) {
  // Deterministic key order for reliable HMAC verification.
  // Core 17 fields come first so callers omitting optional v6 fields remain
  // 100% byte-for-byte compatible with v4 server verifiers.
  const body = {
    agentName: envelope.agentName,
    agentVersion: envelope.agentVersion,
    institution: envelope.institution,
    sessionId: envelope.sessionId ?? null,
    examUrl: envelope.examUrl ?? null,
    platform: envelope.platform,
    arch: envelope.arch,
    osRelease: envelope.osRelease,
    hostnameHash: envelope.hostnameHash,
    suspiciousProcesses: Array.isArray(envelope.suspiciousProcesses)
      ? envelope.suspiciousProcesses
      : [],
    displayCount: envelope.displayCount,
    kioskActive: Boolean(envelope.kioskActive),
    contentProtectionActive: Boolean(envelope.contentProtectionActive),
    vmDetected: Boolean(envelope.vmDetected),
    vmHypervisor: envelope.vmHypervisor ?? null,
    issuedAt: envelope.issuedAt,
    nonce: envelope.nonce,
  };

  // Optional v6 telemetry & local AI decision fields — committed under HMAC-SHA256 whenever present
  if (envelope.osRiskScore !== undefined) {
    body.osRiskScore = envelope.osRiskScore;
  }
  if (envelope.osRiskTier !== undefined) {
    body.osRiskTier = envelope.osRiskTier;
  }
  if (envelope.suspiciousPorts !== undefined) {
    body.suspiciousPorts = envelope.suspiciousPorts;
  }
  if (envelope.hardwareDeltaCount !== undefined) {
    body.hardwareDeltaCount = envelope.hardwareDeltaCount;
  }
  if (envelope.foregroundHijackCount !== undefined) {
    body.foregroundHijackCount = envelope.foregroundHijackCount;
  }
  if (envelope.localDecisionSummary !== undefined) {
    body.localDecisionSummary = envelope.localDecisionSummary;
  }

  return JSON.stringify(body);
}

/**
 * Generates a cryptographically signed HMAC-SHA256 desktop attestation envelope
 * proving kiosk lockdown, OS content protection, display count, live OS
 * process scan results, and optional v6 OS risk / port / hardware / local AI
 * decision telemetry to the VeritasProctor exam page and backend.
 */
export function createDesktopAttestation({
  sessionId = null,
  examUrl = null,
  processFindings = [],
  displayCount = 1,
  kioskActive = false,
  contentProtectionActive = false,
  vmInfo = null,
  // Optional v6 telemetry fields (backward-compatible when omitted)
  osRiskScore,
  osRiskTier,
  suspiciousPorts,
  hardwareDeltaCount,
  foregroundHijackCount,
  localDecisionSummary,
  secret = DEFAULT_ATTESTATION_SECRET,
} = {}) {
  const rawFindings = Array.isArray(processFindings)
    ? processFindings
    : Array.isArray(processFindings?.findings)
    ? processFindings.findings
    : [];

  const suspiciousProcesses = rawFindings.map((f) => ({
    id: f.id || f.signature || 'unknown',
    label: f.label || f.processName || 'Suspicious Process',
    category: f.category || 'unknown',
    severity: f.severity || 'high',
    processName: f.processName || f.id || 'unknown',
    instanceCount: f.instanceCount || 1,
  }));

  const resolvedVm = vmInfo || detectVmEnvironment();
  const hostnameHash = crypto
    .createHash('sha256')
    .update(`${os.hostname()}|${process.platform}|${process.arch}`, 'utf8')
    .digest('hex')
    .slice(0, 32);

  const envelope = {
    agentName: 'VeritasProctor Sentinel Desktop',
    agentVersion: AGENT_VERSION,
    institution: 'Southern College',
    sessionId: sessionId || null,
    examUrl: examUrl || null,
    platform: process.platform,
    arch: process.arch,
    osRelease: os.release(),
    hostnameHash,
    suspiciousProcesses,
    suspiciousProcessCount: suspiciousProcesses.length,
    displayCount: Number.isFinite(displayCount) ? displayCount : 1,
    kioskActive: Boolean(kioskActive),
    contentProtectionActive: Boolean(contentProtectionActive),
    vmDetected: Boolean(resolvedVm?.isVirtualMachine),
    vmHypervisor: resolvedVm?.hypervisor || null,
    issuedAt: new Date().toISOString(),
    nonce: crypto.randomBytes(12).toString('hex'),
  };

  if (osRiskScore !== undefined) {
    envelope.osRiskScore = Math.max(0, Math.min(100, Math.round(Number(osRiskScore) || 0)));
  }
  if (osRiskTier !== undefined) {
    envelope.osRiskTier = String(osRiskTier);
  }
  if (suspiciousPorts !== undefined) {
    const rawPorts = Array.isArray(suspiciousPorts)
      ? suspiciousPorts
      : Array.isArray(suspiciousPorts?.findings)
      ? suspiciousPorts.findings
      : [];
    envelope.suspiciousPorts = rawPorts.map((p) => ({
      port: Number(p.port) || 0,
      id: p.id || `port-${p.port}`,
      label: p.label || `Port ${p.port}`,
      category: p.category || 'unknown',
      severity: p.severity || 'high',
      processName: p.processName || null,
    }));
  }
  if (hardwareDeltaCount !== undefined) {
    envelope.hardwareDeltaCount = Math.max(0, Math.round(Number(hardwareDeltaCount) || 0));
  }
  if (foregroundHijackCount !== undefined) {
    envelope.foregroundHijackCount = Math.max(0, Math.round(Number(foregroundHijackCount) || 0));
  }
  if (localDecisionSummary !== undefined) {
    envelope.localDecisionSummary =
      localDecisionSummary && typeof localDecisionSummary === 'object'
        ? {
            dominantClass: localDecisionSummary.dominantClass || 'clean',
            osRiskScore: Math.max(0, Math.min(100, Math.round(Number(localDecisionSummary.osRiskScore) || 0))),
            osTrustScore: Math.max(0, Math.min(100, Math.round(Number(localDecisionSummary.osTrustScore) || 100))),
            osRiskTier: localDecisionSummary.osRiskTier || 'LOW',
            recommendedAction: localDecisionSummary.recommendedAction || 'ALLOW',
            triggerCount: Array.isArray(localDecisionSummary.deterministicTriggers)
              ? localDecisionSummary.deterministicTriggers.length
              : Number(localDecisionSummary.triggerCount) || 0,
            engine: localDecisionSummary.engine || 'embedded_float32_mlp+deterministic_rules',
          }
        : localDecisionSummary;
  }

  const canonical = buildCanonicalAttestationBody(envelope);
  const signature = crypto
    .createHmac('sha256', secret)
    .update(canonical, 'utf8')
    .digest('hex');

  return {
    ...envelope,
    algorithm: 'HMAC-SHA256',
    signature,
  };
}

/**
 * Verifies an HMAC-SHA256 desktop attestation envelope in constant time.
 */
export function verifyDesktopAttestation(
  attestation,
  secret = DEFAULT_ATTESTATION_SECRET
) {
  if (!attestation || typeof attestation !== 'object' || typeof attestation.signature !== 'string') {
    return false;
  }
  const canonical = buildCanonicalAttestationBody(attestation);
  const expected = crypto
    .createHmac('sha256', secret)
    .update(canonical, 'utf8')
    .digest('hex');

  const a = Buffer.from(attestation.signature, 'utf8');
  const b = Buffer.from(expected, 'utf8');
  if (a.length !== b.length) return false;
  return crypto.timingSafeEqual(a, b);
}

// Standalone CLI mode (`node desktop-agent/osSentinel.js [--preflight]`)
const isDirectRun =
  process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href;

if (isDirectRun) {
  const preflightFlag = process.argv.includes('--preflight');
  const [scan, portScan, foreground] = await Promise.all([
    scanRunningProcesses(),
    scanLocalNetworkPorts(),
    getActiveForegroundWindow(),
  ]);
  const vmInfo = detectVmEnvironment();
  const preFlight = preflightFlag
    ? await runPreFlightSecurityAudit({
        processScan: scan,
        portScan,
        vmCheck: vmInfo,
        foregroundCheck: foreground,
      })
    : null;

  const attestation = createDesktopAttestation({
    sessionId: 'cli-diagnostic',
    examUrl: 'http://localhost:5173',
    processFindings: scan.findings,
    displayCount: 1,
    kioskActive: false,
    contentProtectionActive: false,
    vmInfo,
    osRiskScore: Math.min(100, scan.riskScore + portScan.riskScore),
    osRiskTier:
      scan.riskScore + portScan.riskScore >= 80
        ? 'CRITICAL'
        : scan.riskScore + portScan.riskScore >= 55
        ? 'HIGH'
        : scan.riskScore + portScan.riskScore >= 25
        ? 'ELEVATED'
        : 'LOW',
    suspiciousPorts: portScan.findings,
    hardwareDeltaCount: 0,
    foregroundHijackCount: foreground?.classification?.suspicious ? 1 : 0,
  });

  console.log(
    JSON.stringify(
      {
        agent: 'VeritasProctor Sentinel Desktop OS Engine',
        version: AGENT_VERSION,
        signatureCount: COMPILED_SIGNATURES.length,
        monitoredPortCount: Object.keys(SUSPICIOUS_PORTS).length,
        processScan: {
          ok: scan.ok,
          platform: scan.platform,
          totalScanned: scan.totalScanned,
          threatCount: scan.threatCount,
          highestSeverity: scan.highestSeverity,
          riskScore: scan.riskScore,
          durationMs: scan.durationMs,
          findings: scan.findings,
        },
        portScan: {
          ok: portScan.ok,
          command: portScan.command,
          totalListening: portScan.totalListening,
          suspiciousCount: portScan.suspiciousCount,
          highestSeverity: portScan.highestSeverity,
          riskScore: portScan.riskScore,
          durationMs: portScan.durationMs,
          findings: portScan.findings,
        },
        foregroundWindow: foreground,
        vmEnvironment: vmInfo,
        ...(preFlight
          ? {
              preFlightAudit: {
                passed: preFlight.passed,
                blockerCount: preFlight.blockers.length,
                warningCount: preFlight.warnings.length,
                summary: preFlight.summary,
                blockers: preFlight.blockers,
                warnings: preFlight.warnings,
              },
            }
          : {}),
        attestation,
        signatureValid: verifyDesktopAttestation(attestation),
      },
      null,
      2
    )
  );
}
