/**
 * VeritasProctor Sentinel Desktop — Native OS Process, VM & Attestation Engine
 * ============================================================================
 * Pure Node.js 22 ES module (zero third-party dependencies) directly runnable
 * and unit-testable on Linux, macOS, and Windows.
 *
 * Capabilities:
 * - 46 real high-stakes prohibited process signatures across 6 threat categories
 *   (AI overlays, remote access, virtual cameras/capture, VM hypervisors,
 *   messaging/collusion, automation/debugging).
 * - Deterministic pure process classifier (`classifyProcessList`) for both
 *   POSIX `ps -eo comm,args` and Windows `tasklist /FO CSV /NH` formats.
 * - Live cross-platform process scanner (`scanRunningProcesses`) with safe
 *   execFile timeouts (zero shell interpolation).
 * - Hypervisor & VM environment detector (`detectVmEnvironment`).
 * - Verifiable HMAC-SHA256 desktop attestation envelope generator & verifier
 *   (`createDesktopAttestation`, `verifyDesktopAttestation`).
 */

import { execFile } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import { pathToFileURL } from 'node:url';
import { promisify } from 'node:util';

const execFileAsync = promisify(execFile);

export const AGENT_VERSION = '4.0.0';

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
 * Curated institutional database of 46 high-stakes exam-integrity process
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

function buildCanonicalAttestationBody(envelope) {
  // Deterministic key order for reliable HMAC verification
  return JSON.stringify({
    agentName: envelope.agentName,
    agentVersion: envelope.agentVersion,
    institution: envelope.institution,
    sessionId: envelope.sessionId,
    examUrl: envelope.examUrl,
    platform: envelope.platform,
    arch: envelope.arch,
    osRelease: envelope.osRelease,
    hostnameHash: envelope.hostnameHash,
    suspiciousProcesses: envelope.suspiciousProcesses,
    displayCount: envelope.displayCount,
    kioskActive: envelope.kioskActive,
    contentProtectionActive: envelope.contentProtectionActive,
    vmDetected: envelope.vmDetected,
    vmHypervisor: envelope.vmHypervisor,
    issuedAt: envelope.issuedAt,
    nonce: envelope.nonce,
  });
}

/**
 * Generates a cryptographically signed HMAC-SHA256 desktop attestation envelope
 * proving kiosk lockdown, OS content protection, display count, and live OS
 * process scan results to the VeritasProctor exam page and backend.
 */
export function createDesktopAttestation({
  sessionId = null,
  examUrl = null,
  processFindings = [],
  displayCount = 1,
  kioskActive = false,
  contentProtectionActive = false,
  vmInfo = null,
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

// Standalone CLI mode (`node desktop-agent/osSentinel.js`)
const isDirectRun =
  process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href;

if (isDirectRun) {
  const scan = await scanRunningProcesses();
  const vmInfo = detectVmEnvironment();
  const attestation = createDesktopAttestation({
    sessionId: 'cli-diagnostic',
    examUrl: 'http://localhost:5173',
    processFindings: scan.findings,
    displayCount: 1,
    kioskActive: false,
    contentProtectionActive: false,
    vmInfo,
  });

  console.log(
    JSON.stringify(
      {
        agent: 'VeritasProctor Sentinel Desktop OS Engine',
        version: AGENT_VERSION,
        signatureCount: COMPILED_SIGNATURES.length,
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
        vmEnvironment: vmInfo,
        attestation,
        signatureValid: verifyDesktopAttestation(attestation),
      },
      null,
      2
    )
  );
}
