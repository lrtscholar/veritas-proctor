import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  getDb,
  upsertUser,
  getExamById,
  createExam,
  getSessionById,
  listSessions,
  createSession,
  updateSession,
  listSessionEvents,
  createEvent,
  addChatMessage,
  createMediaClip,
  getMediaClipById,
} from './db.js';
import { ACCOMMODATION_PRESETS } from '../shared/constants.js';
import { runLocalExpertAdjudicator } from './services/llmAdjudicator.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const SEED_RECORDINGS_DIR = path.resolve(__dirname, 'data', 'recordings');

function buildAnnotatedEvidenceSvg({
  cameraLabel,
  severityColor,
  alertLabel,
  subLabel,
  scene,
}) {
  let sceneMarkup = '';
  if (scene === 'companion_phone') {
    sceneMarkup = `
      <rect x="64" y="156" width="290" height="150" rx="8" fill="#1e293b" stroke="#475569" stroke-width="2"/>
      <rect x="78" y="170" width="262" height="104" rx="4" fill="#0f172a" stroke="#334155"/>
      <text x="94" y="218" fill="#94a3b8" font-family="monospace" font-size="13">MBA 640 — Q3 CAPM BETA</text>
      <text x="94" y="242" fill="#64748b" font-family="monospace" font-size="11">EXAM LOCK ACTIVE</text>
      <rect x="392" y="182" width="118" height="136" rx="14" fill="#172554" stroke="#60a5fa" stroke-width="2"/>
      <rect x="402" y="196" width="98" height="106" rx="6" fill="#1d4ed8" fill-opacity="0.45"/>
      <rect x="378" y="168" width="146" height="162" rx="6" fill="none" stroke="${severityColor}" stroke-width="3" stroke-dasharray="8 4"/>
      <rect x="378" y="142" width="184" height="24" rx="4" fill="${severityColor}"/>
      <text x="386" y="158" fill="#ffffff" font-family="monospace" font-size="12" font-weight="bold">CELL PHONE 94% [BBOX 6.4%]</text>
    `;
  } else if (scene === 'primary_gaze_reach') {
    sceneMarkup = `
      <ellipse cx="290" cy="148" rx="56" ry="70" fill="#1e293b" stroke="#38bdf8" stroke-width="2"/>
      <path d="M196 318 C206 238 238 214 290 214 C342 214 374 238 384 318" fill="#1e293b" stroke="#22c55e" stroke-width="2.5"/>
      <circle cx="222" cy="242" r="5" fill="#22c55e"/>
      <circle cx="358" cy="242" r="5" fill="#22c55e"/>
      <line x1="222" y1="242" x2="358" y2="242" stroke="#22c55e" stroke-width="2" stroke-dasharray="4 3"/>
      <line x1="358" y1="242" x2="458" y2="288" stroke="${severityColor}" stroke-width="3"/>
      <circle cx="458" cy="288" r="7" fill="${severityColor}"/>
      <line x1="304" y1="142" x2="466" y2="246" stroke="${severityColor}" stroke-width="3" stroke-dasharray="6 4"/>
      <polygon points="466,246 452,245 459,233" fill="${severityColor}"/>
      <rect x="220" y="68" width="144" height="162" rx="6" fill="none" stroke="${severityColor}" stroke-width="2.5"/>
      <rect x="220" y="44" width="234" height="24" rx="4" fill="${severityColor}"/>
      <text x="228" y="60" fill="#ffffff" font-family="monospace" font-size="12" font-weight="bold">GAZE -31° PITCH / +18° YAW</text>
      <rect x="412" y="256" width="186" height="58" rx="6" fill="none" stroke="#f59e0b" stroke-width="2.5" stroke-dasharray="6 4"/>
      <text x="420" y="274" fill="#fbbf24" font-family="monospace" font-size="11" font-weight="bold">HAND OFF-DESK REACH</text>
    `;
  } else if (scene === 'audio_lipsync') {
    sceneMarkup = `
      <ellipse cx="320" cy="136" rx="52" ry="64" fill="#1e293b" stroke="#38bdf8" stroke-width="2"/>
      <rect x="292" y="162" width="56" height="22" rx="4" fill="none" stroke="#22c55e" stroke-width="2.5"/>
      <text x="358" y="177" fill="#4ade80" font-family="monospace" font-size="11">LIPS STATIONARY Δ0.008</text>
      <rect x="52" y="232" width="536" height="92" rx="8" fill="#0f172a" stroke="${severityColor}" stroke-width="2"/>
      <text x="68" y="254" fill="#fca5a5" font-family="monospace" font-size="12" font-weight="bold">SILERO VAD v5 — EXTERNAL VOICE CADENCE (74% SPEECH / 6.2s)</text>
      <path d="M68 296 L92 276 L112 312 L134 268 L156 308 L178 272 L202 314 L224 264 L248 310 L272 270 L298 314 L322 266 L346 308 L370 272 L396 312 L420 268 L444 306 L468 274 L492 310 L516 278 L540 296 L568 296" fill="none" stroke="${severityColor}" stroke-width="3"/>
    `;
  } else {
    sceneMarkup = `
      <g transform="rotate(14 320 190)">
        <rect x="96" y="128" width="448" height="164" rx="8" fill="#1e293b" stroke="#64748b" stroke-width="2"/>
        <line x1="96" y1="210" x2="544" y2="210" stroke="#f59e0b" stroke-width="2" stroke-dasharray="10 6"/>
      </g>
      <rect x="166" y="148" width="308" height="72" rx="8" fill="#0f172a" fill-opacity="0.88" stroke="${severityColor}" stroke-width="2.5"/>
      <text x="186" y="178" fill="#fbbf24" font-family="monospace" font-size="15" font-weight="bold">GYROSCOPE TILT +29.2°</text>
      <text x="186" y="202" fill="#cbd5e1" font-family="monospace" font-size="12">PERIPHERAL DESK COVERAGE SHIFTED</text>
    `;
  }

  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="640" height="360" viewBox="0 0 640 360">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#020617"/>
      <stop offset="100%" stop-color="#0f172a"/>
    </linearGradient>
  </defs>
  <rect width="640" height="360" fill="url(#bg)"/>
  <g opacity="0.14" stroke="#38bdf8" stroke-width="1">
    <line x1="0" y1="90" x2="640" y2="90"/>
    <line x1="0" y1="180" x2="640" y2="180"/>
    <line x1="0" y1="270" x2="640" y2="270"/>
    <line x1="160" y1="0" x2="160" y2="360"/>
    <line x1="320" y1="0" x2="320" y2="360"/>
    <line x1="480" y1="0" x2="480" y2="360"/>
  </g>
  ${sceneMarkup}
  <rect x="0" y="0" width="640" height="34" fill="#020617" fill-opacity="0.9"/>
  <circle cx="18" cy="17" r="5" fill="${severityColor}"/>
  <text x="32" y="21" fill="#f8fafc" font-family="monospace" font-size="12" font-weight="bold">${cameraLabel}</text>
  <text x="624" y="21" text-anchor="end" fill="#94a3b8" font-family="monospace" font-size="11">VERITASPROCTOR EDGE AI</text>
  <rect x="0" y="328" width="640" height="32" fill="#020617" fill-opacity="0.92"/>
  <text x="14" y="348" fill="${severityColor}" font-family="monospace" font-size="12" font-weight="bold">${alertLabel}</text>
  <text x="626" y="348" text-anchor="end" fill="#cbd5e1" font-family="monospace" font-size="11">${subLabel}</text>
</svg>`;

  return `data:image/svg+xml;base64,${Buffer.from(svg, 'utf8').toString('base64')}`;
}

function buildElenaEvidenceSnapshots() {
  return {
    'evt-elena-2': buildAnnotatedEvidenceSvg({
      cameraLabel: 'COMPANION CAM • 55° SIDE DESK GUARD',
      severityColor: '#ef4444',
      alertLabel: 'CRITICAL: UNAUTHORIZED SMARTPHONE DETECTED',
      subLabel: 'MBA 640 • ELENA VANCE • Q3',
      scene: 'companion_phone',
    }),
    'evt-elena-3': buildAnnotatedEvidenceSvg({
      cameraLabel: 'PRIMARY WEBCAM • POSE + GAZE ENGINE',
      severityColor: '#f97316',
      alertLabel: 'HIGH: OFF-DESK ARM REACH &amp; DOWNWARD GAZE',
      subLabel: 'MBA 640 • ELENA VANCE • 8.6s',
      scene: 'primary_gaze_reach',
    }),
    'evt-elena-5': buildAnnotatedEvidenceSvg({
      cameraLabel: 'PRIMARY WEBCAM + SILERO VAD AUDIO GUARD',
      severityColor: '#ef4444',
      alertLabel: 'CRITICAL: AUDIO LIP-SYNC MISMATCH (EXTERNAL VOICE)',
      subLabel: 'MBA 640 • ELENA VANCE • Q6',
      scene: 'audio_lipsync',
    }),
    'evt-elena-6': buildAnnotatedEvidenceSvg({
      cameraLabel: 'COMPANION CAM • GYROSCOPE PERIMETER SENSOR',
      severityColor: '#f59e0b',
      alertLabel: 'HIGH: COMPANION CAMERA LATERAL TILT (+29.2°)',
      subLabel: 'MBA 640 • ELENA VANCE',
      scene: 'companion_tilt',
    }),
  };
}

/**
 * Generates a deterministic, valid minimal EBML/WebM container binary buffer (4096 bytes)
 * carrying proper WebM EBML header, Segment, Info, VP8 TrackEntry, Cluster, and EBML Void
 * padding so HTTP 206 byte-range streaming & SHA-256 verification work out of the box.
 */
function buildMinimalWebmClipBuffer() {
  const ebmlHeaderBody = Buffer.from([
    0x42, 0x86, 0x81, 0x01, // EBMLVersion = 1
    0x42, 0xf7, 0x81, 0x01, // EBMLReadVersion = 1
    0x42, 0xf2, 0x81, 0x04, // EBMLMaxIDLength = 4
    0x42, 0xf3, 0x81, 0x08, // EBMLMaxSizeLength = 8
    0x42, 0x82, 0x84, 0x77, 0x65, 0x62, 0x6d, // DocType = "webm"
    0x42, 0x87, 0x81, 0x02, // DocTypeVersion = 2
    0x42, 0x85, 0x81, 0x02, // DocTypeReadVersion = 2
  ]);
  const ebmlHeader = Buffer.concat([
    Buffer.from([0x1a, 0x45, 0xdf, 0xa3, 0x80 | ebmlHeaderBody.length]),
    ebmlHeaderBody,
  ]);

  const infoBody = Buffer.from([
    0x2a, 0xd7, 0xb1, 0x83, 0x0f, 0x42, 0x40, // TimecodeScale = 1,000,000 ns
    0x44, 0x89, 0x84, 0x46, 0x3b, 0x80, 0x00, // Duration = 12000.0 ms (float32)
  ]);
  const infoElem = Buffer.concat([
    Buffer.from([0x15, 0x49, 0xa9, 0x66, 0x80 | infoBody.length]),
    infoBody,
  ]);

  const videoSettings = Buffer.from([
    0xb0, 0x82, 0x02, 0x80, // PixelWidth = 640
    0xba, 0x82, 0x01, 0x68, // PixelHeight = 360
  ]);
  const trackEntryBody = Buffer.concat([
    Buffer.from([
      0xd7, 0x81, 0x01, // TrackNumber = 1
      0x73, 0xc5, 0x81, 0x01, // TrackUID = 1
      0x83, 0x81, 0x01, // TrackType = 1 (video)
      0x86, 0x85, 0x56, 0x5f, 0x56, 0x50, 0x38, // CodecID = "V_VP8"
      0xe0, 0x80 | videoSettings.length,
    ]),
    videoSettings,
  ]);
  const trackEntry = Buffer.concat([
    Buffer.from([0xae, 0x80 | trackEntryBody.length]),
    trackEntryBody,
  ]);
  const tracksElem = Buffer.concat([
    Buffer.from([0x16, 0x54, 0xae, 0x6b, 0x80 | trackEntry.length]),
    trackEntry,
  ]);

  // Minimal Cluster with Timecode 0 + SimpleBlock carrying a synthetic VP8 keyframe stub
  const vp8Payload = Buffer.from([
    0x81, 0x00, 0x00, 0x80, // SimpleBlock header (track=1, timecode=0, keyframe)
    0x10, 0x00, 0x00, 0x9d, 0x01, 0x2a, 0x80, 0x02, 0x68, 0x01, // VP8 keyframe sync code 9d 01 2a
    0x00, 0x00, 0x00, 0x00,
  ]);
  const clusterBody = Buffer.concat([
    Buffer.from([0xe7, 0x81, 0x00]), // Timecode = 0
    Buffer.from([0xa3, 0x80 | vp8Payload.length]),
    vp8Payload,
  ]);
  const clusterElem = Buffer.concat([
    Buffer.from([0x1f, 0x43, 0xb6, 0x75, 0x80 | clusterBody.length]),
    clusterBody,
  ]);

  const targetTotalSize = 4096;
  const segmentHeaderSize = 12; // 4-byte ID (18 53 80 67) + 8-byte unknown/explicit size
  const prefixContent = Buffer.concat([infoElem, tracksElem, clusterElem]);
  const voidHeaderSize = 3; // 0xEC + 2-byte VINT size
  const voidPayloadSize =
    targetTotalSize - ebmlHeader.length - segmentHeaderSize - prefixContent.length - voidHeaderSize;

  const voidSizeVint = Buffer.from([
    0x40 | ((voidPayloadSize >> 8) & 0x3f),
    voidPayloadSize & 0xff,
  ]);
  const voidElem = Buffer.concat([
    Buffer.from([0xec]),
    voidSizeVint,
    Buffer.alloc(voidPayloadSize, 0x00),
  ]);

  const segmentContent = Buffer.concat([prefixContent, voidElem]);
  const segmentSizeBuf = Buffer.alloc(8);
  segmentSizeBuf[0] = 0x01; // 8-byte EBML VINT marker
  segmentSizeBuf.writeUInt32BE(segmentContent.length, 4);

  return Buffer.concat([
    ebmlHeader,
    Buffer.from([0x18, 0x53, 0x80, 0x67]),
    segmentSizeBuf,
    segmentContent,
  ]);
}

const DEMO_USERS = [
  {
    id: 'usr-elena-vance',
    email: 'elena.vance@southerncollege.edu',
    name: 'Elena Vance',
    role: 'student',
    studentIdCode: 'MBA-2026-4412',
    program: 'Southern College MBA — Finance Concentration',
    accommodations: {
      preset: 'none',
      ...ACCOMMODATION_PRESETS.none,
    },
  },
  {
    id: 'usr-marcus-chen',
    email: 'marcus.chen@southerncollege.edu',
    name: 'Marcus Chen',
    role: 'student',
    studentIdCode: 'MBA-2026-4489',
    program: 'Southern College MBA — Corporate Strategy',
    accommodations: {
      preset: 'neurodivergent_gaze',
      ...ACCOMMODATION_PRESETS.neurodivergent_gaze,
      notes: 'Office of Accessibility verified ADHD gaze/posture movement accommodation (1.5x time, 2.4x gaze buffer).',
    },
  },
  {
    id: 'usr-priya-patel',
    email: 'priya.patel@southerncollege.edu',
    name: 'Priya Patel',
    role: 'student',
    studentIdCode: 'MBA-2026-4501',
    program: 'Southern College MBA — Quantitative Finance',
    accommodations: {
      preset: 'quantitative_financial_calc',
      ...ACCOMMODATION_PRESETS.quantitative_financial_calc,
      notes: 'Approved non-programmable HP 12C financial calculator permitted on desk surface.',
    },
  },
  {
    id: 'usr-dr-reynolds',
    email: 'dr.reynolds@southerncollege.edu',
    name: 'Dr. Arthur Reynolds',
    role: 'proctor',
    studentIdCode: null,
    program: 'Office of Academic Integrity — Lead Proctor',
    accommodations: { preset: 'none' },
  },
  {
    id: 'usr-dean-halloway',
    email: 'dean.halloway@southerncollege.edu',
    name: 'Dean Claire Halloway',
    role: 'admin',
    studentIdCode: null,
    program: 'Southern College School of Business Administration',
    accommodations: { preset: 'none' },
  },
];

const DEMO_EXAMS = [
  {
    id: 'mba-640-midterm',
    code: 'MBA-640',
    title: 'MBA 640 — Corporate Finance & Valuation',
    course: 'MBA 640: Corporate Finance & Valuation',
    instructor: 'Prof. Evelyn Hargrove, CFA',
    durationMinutes: 60,
    strictnessProfile: 'standard_mba',
    requireCompanion: true,
    requireScreenShare: false,
    allowCalculator: true,
    allowScratchpad: true,
    questions: [
      {
        id: 'mba640-q1',
        topic: 'WACC & Capital Structure',
        difficulty: 'medium',
        stem: 'Meridian Industrials maintains a target capital structure of 40% debt and 60% common equity. Its pre-tax cost of debt is 7.0%, its marginal corporate tax rate is 25%, and its CAPM-implied cost of equity is 12.0%. What is Meridian Industrials’ weighted average cost of capital (WACC)?',
        options: ['8.85%', '9.30%', '10.00%', '10.45%'],
        correctIndex: 1,
        explanation:
          'After-tax cost of debt = 7.0% × (1 - 0.25) = 5.25%. WACC = (0.40 × 5.25%) + (0.60 × 12.0%) = 2.10% + 7.20% = 9.30%.',
      },
      {
        id: 'mba640-q2',
        topic: 'NPV vs. IRR Crossover',
        difficulty: 'medium',
        stem: 'A manufacturing division evaluates two mutually exclusive factory upgrades with a crossover discount rate of 11.4%. Project Alpha delivers a higher IRR (19.2%) with front-loaded cash flows, while Project Beta delivers a higher NPV at the firm’s 8.5% WACC. Which decision strictly maximizes shareholder value?',
        options: [
          'Choose Project Alpha because higher IRR guarantees faster capital recovery regardless of firm WACC.',
          'Choose Project Beta because NPV directly measures incremental firm value assuming intermediate cash flows reinvest at the 8.5% WACC.',
          'Average the two projects’ IRRs against the 11.4% crossover rate and reject both unless WACC exceeds 11.4%.',
          'Choose Project Alpha whenever payback period is shorter than four years, as IRR reinvestment assumptions dominate.',
        ],
        correctIndex: 1,
        explanation:
          'For mutually exclusive projects, NPV is superior because it measures absolute dollar wealth created assuming reinvestment at the cost of capital (8.5%) rather than at the project’s own IRR.',
      },
      {
        id: 'mba640-q3',
        topic: 'CAPM Beta Unlevering',
        difficulty: 'hard',
        stem: 'You are valuing an all-equity private healthcare logistics division using a publicly traded pure-play comparable. The comparable firm exhibits a levered equity beta of 1.48, a market-value debt-to-equity (D/E) ratio of 0.60, and a 25% corporate tax rate. Using the Hamada equation (assuming debt beta = 0), what is the unlevered asset beta?',
        options: ['0.93', '1.02', '1.14', '1.26'],
        correctIndex: 1,
        explanation:
          'β_U = β_L / [1 + (1 - T)(D/E)] = 1.48 / [1 + (0.75 × 0.60)] = 1.48 / 1.45 = 1.0207 ≈ 1.02.',
      },
      {
        id: 'mba640-q4',
        topic: 'Modigliani-Miller Tax Shield',
        difficulty: 'medium',
        stem: 'Under Modigliani-Miller Proposition I with corporate taxes (and zero financial distress costs), an unlevered firm valued at $420 million issues $120 million in perpetual 6% coupon debt and uses the proceeds to repurchase shares. With a 25% corporate tax rate, what is the new levered firm value?',
        options: ['$420 million', '$438 million', '$450 million', '$540 million'],
        correctIndex: 2,
        explanation:
          'With perpetual debt and corporate taxes, V_L = V_U + (T_c × D) = $420M + (0.25 × $120M) = $420M + $30M = $450 million.',
      },
      {
        id: 'mba640-q5',
        topic: 'Free Cash Flow to the Firm',
        difficulty: 'medium',
        stem: 'Southern Logistics Corp. reports annual EBIT of $50 million, a 20% effective tax rate, depreciation & amortization of $12 million, capital expenditures of $18 million, and an increase in net working capital of $4 million. Compute Free Cash Flow to the Firm (FCFF).',
        options: ['$26 million', '$30 million', '$34 million', '$38 million'],
        correctIndex: 1,
        explanation:
          'FCFF = EBIT(1 - T) + D&A - CapEx - ΔNWC = $50M(0.80) + $12M - $18M - $4M = $40M + $12M - $22M = $30 million.',
      },
      {
        id: 'mba640-q6',
        topic: 'Options Put-Call Parity',
        difficulty: 'hard',
        stem: 'A non-dividend-paying equity trades at S₀ = $100.00. A 1-year European call option with strike price K = $100.00 trades at $11.50, and the present value of the strike discounted at the 5% risk-free rate is PV(K) = $95.24. By put-call parity, what is the no-arbitrage price of the matching 1-year European put option?',
        options: ['$4.76', '$6.74', '$11.50', '$16.26'],
        correctIndex: 1,
        explanation:
          'Put-call parity states C + PV(K) = P + S₀, so P = C + PV(K) - S₀ = $11.50 + $95.24 - $100.00 = $6.74.',
      },
      {
        id: 'mba640-q7',
        topic: 'Capital Rationing',
        difficulty: 'medium',
        stem: 'A CFO faces a hard $10 million capital budget constraint across six independent, indivisible projects that all have positive NPVs. What is the analytically sound approach to capital rationing?',
        options: [
          'Rank projects solely by internal rate of return and fund down the list until funds are exhausted.',
          'Select the highest single-project NPV even if $4 million of the budget remains idle.',
          'Use Profitability Index (PI = PV of cash inflows / initial outlay) as a ranking guide and verify the feasible bundle combination that maximizes aggregate total NPV.',
          'Increase the corporate hurdle rate arbitrarily until only one project shows positive NPV.',
        ],
        correctIndex: 2,
        explanation:
          'Under hard capital rationing with indivisible projects, Profitability Index measures value per invested dollar, and verifying feasible combinations maximizes total combined NPV without wasting slack capital.',
      },
      {
        id: 'mba640-q8',
        topic: 'Dividend Signaling',
        difficulty: 'easy',
        stem: 'Empirical event studies consistently find sharp negative stock price reactions when mature public firms announce unexpected dividend cuts, even when management cites attractive internal reinvestment opportunities. Which corporate finance mechanism best explains this reaction?',
        options: [
          'Under information asymmetry, managers are reluctant to cut dividends unless long-term earnings power has deteriorated, making a cut a credible negative signal of permanent cash flow decline.',
          'Dividend cuts violate Modigliani-Miller irrelevance because retained earnings cannot legally fund capital expenditures.',
          'Institutional investors automatically pay higher capital gains taxes whenever dividends are reduced.',
          'Cutting dividends increases debt beta and immediately triggers bond indenture acceleration covenants.',
        ],
        correctIndex: 0,
        explanation:
          'Dividend signaling (Lintner / Bhattacharya) holds that because managers smooth dividends and avoid cuts unless necessary, unexpected reductions credibly convey negative private information about sustainable future earnings.',
      },
    ],
  },
  {
    id: 'mba-615-strategy',
    code: 'MBA-615',
    title: 'MBA 615 — Strategic Management & Competitive Advantage',
    course: 'MBA 615: Strategic Management & Competitive Advantage',
    instructor: 'Dr. Marcus Sterling, PhD',
    durationMinutes: 75,
    strictnessProfile: 'high_stakes',
    requireCompanion: true,
    requireScreenShare: true,
    allowCalculator: false,
    allowScratchpad: true,
    questions: [
      {
        id: 'mba615-q1',
        topic: 'Porter’s Five Forces',
        difficulty: 'easy',
        stem: 'An air-cargo corridor is characterized by high fixed aircraft lease costs, perishable seat/freight capacity, near-zero customer switching costs, and growing intermodal rail substitutes. According to Porter’s Five Forces, what structural outcome should strategists expect?',
        options: [
          'Sustained supra-normal industry profitability driven by scale barriers.',
          'Intense price rivalry and high buyer bargaining power that systematically compress industry ROIC toward the cost of capital.',
          'Weak supplier power because aircraft OEMs must discount heavily during periods of excess capacity.',
          'Natural oligopolistic price discipline because fixed costs discourage capacity expansion.',
        ],
        correctIndex: 1,
        explanation:
          'High fixed costs + perishable capacity + low switching costs create acute temptation to discount to fill capacity, intensifying rivalry and empowering buyers to capture value.',
      },
      {
        id: 'mba615-q2',
        topic: 'VRIO Framework',
        difficulty: 'medium',
        stem: 'A biotech venture owns a patented, rare, and biologically complex oncology compound that clinical trials confirm is superior to standard care, yet the firm lacks global regulatory, reimbursement, and hospital sales capabilities to commercialize it effectively. Under Barney’s VRIO framework, this resource currently confers:',
        options: [
          'Competitive parity only.',
          'Temporary competitive advantage due to rapid imitation.',
          'Unused (unrealized) competitive advantage because it is Valuable, Rare, and Inimitable, yet not Organized to capture value.',
          'Sustained competitive advantage automatically guaranteed by patent protection.',
        ],
        correctIndex: 2,
        explanation:
          'VRIO requires Organizational readiness (processes, complementary assets, incentives) to capture economic value; without O, even V-R-I resources yield unused competitive advantage.',
      },
      {
        id: 'mba615-q3',
        topic: 'Blue Ocean Value Innovation',
        difficulty: 'medium',
        stem: 'How does Blue Ocean Strategy’s "Value Innovation" diverge fundamentally from Porter’s generic competitive positioning logic?',
        options: [
          'It recommends competing exclusively on lowest price by outsourcing all R&D.',
          'It breaks the traditional value-cost trade-off by simultaneously eliminating/reducing over-served industry factors while raising/creating new buyer value elements.',
          'It relies on acquiring all direct rivals to establish monopoly pricing inside existing industry boundaries.',
          'It focuses solely on breakthrough laboratory R&D rather than business-model reconfiguration.',
        ],
        correctIndex: 1,
        explanation:
          'Value Innovation uses the Four Actions Framework (Eliminate, Reduce, Raise, Create) to simultaneously pursue differentiation and low cost, reconstructing market boundaries.',
      },
      {
        id: 'mba615-q4',
        topic: 'Vertical Integration & Hold-Up',
        difficulty: 'hard',
        stem: 'An electric-aviation manufacturer requires custom ultra-high-density battery cells built with specialized tooling usable only in its airframes. Under Transaction Cost Economics (Williamson), when is backward vertical integration strategically justified over long-term market contracting?',
        options: [
          'Whenever the supplier earns any positive accounting margin.',
          'When high asset specificity, technological uncertainty, and incomplete contracts expose the firm to costly opportunistic hold-up that exceeds internal hierarchical governance costs.',
          'Only when the upstream battery industry exhibits low switching costs and standardized commodity inputs.',
          'Whenever equity markets reward larger consolidated revenue totals.',
        ],
        correctIndex: 1,
        explanation:
          'High asset specificity creates quasi-rents vulnerable to post-contractual hold-up; hierarchical integration is optimal when market contracting and hold-up hazards exceed internal bureaucracy costs.',
      },
      {
        id: 'mba615-q5',
        topic: 'Two-Sided Platform Strategy',
        difficulty: 'medium',
        stem: 'A startup launches a two-sided B2B freight brokerage platform connecting independent regional truckers with enterprise shippers. To overcome the chicken-and-egg cold-start problem and build defensible cross-side network effects, optimal platform pricing should:',
        options: [
          'Charge identical transaction commissions to both sides from day one to ensure unit-economic fairness.',
          'Subsidize the more price-sensitive or liquidity-critical side whose presence generates strong positive cross-side externalities for the paying side, while raising switching costs against multi-homing.',
          'Restrict platform access to a single geographic ZIP code permanently to avoid congestion.',
          'Eliminate all quality curation so low-reliability participants maximize raw user counts.',
        ],
        correctIndex: 1,
        explanation:
          'Asymmetric pricing subsidizes the elasticity-sensitive / marquee side to ignite cross-side network externalities, monetizing the less price-sensitive side while curbing multi-homing.',
      },
      {
        id: 'mba615-q6',
        topic: 'BCG Matrix & Portfolio Allocation',
        difficulty: 'easy',
        stem: 'Within a diversified industrial conglomerate, Division A holds a 3.2x relative market share in a mature 2% growth market, while Division B holds a 0.4x share in a 34% annual growth AI-automation segment. Under BCG portfolio principles, how should corporate headquarters allocate capital?',
        options: [
          'Reinvest 100% of Division A’s free cash flow back into Division A to defend growth.',
          'Divest Division A immediately because mature markets never generate economic profit.',
          'Harvest excess free cash flow from Cash Cow Division A (maintaining efficient share) to selectively fund high-potential Question Mark Division B toward Star status, or divest B if unviable.',
          'Allocate capital strictly proportionally to each division’s historical revenue share.',
        ],
        correctIndex: 2,
        explanation:
          'Cash Cows generate surplus cash beyond modest maintenance capex, enabling headquarters to fund selective high-growth Question Marks that can realistically achieve market leadership.',
      },
      {
        id: 'mba615-q7',
        topic: 'M&A Synergy Traps',
        difficulty: 'hard',
        stem: 'In a contested auction, Apex Consumer Brands pays a 45% control premium for a rival, justifying the valuation primarily through projected $60 million annual cross-selling revenue synergies. Why do empirical corporate strategy studies show acquirers frequently destroy shareholder value in such deals?',
        options: [
          'Tax authorities disallow depreciation of acquired physical assets.',
          'Competitive bidding transfers expected synergy value upfront to target shareholders via the premium, while revenue synergies are far harder to realize than cost synergies due to customer defection and post-merger integration friction.',
          'Acquiring firms are legally barred from consolidating overlapping distribution warehouses.',
          'Target firms automatically lose all trademark rights upon change of control.',
        ],
        correctIndex: 1,
        explanation:
          'In competitive M&A auctions, the winner’s curse transfers anticipated synergies to target shareholders upfront; revenue synergies carry high execution risk and integration attrition.',
      },
      {
        id: 'mba615-q8',
        topic: 'Disruptive Innovation',
        difficulty: 'medium',
        stem: 'According to Clayton Christensen’s Disruptive Innovation theory, why do well-managed incumbent market leaders routinely fail to preempt low-end disruptive entrants even when they monitor the new technology closely?',
        options: [
          'Incumbent engineers lack the technical ability to understand simpler low-end products.',
          'Asymmetric profit-margin motivation leads incumbents to focus resources on demanding, high-margin mainstream customers rather than defending low-margin segments, allowing entrants to improve rapidly upmarket.',
          'Antitrust law prohibits incumbents from launching lower-priced tiers.',
          'Disruptive entrants always start with vastly superior product performance across every attribute.',
        ],
        correctIndex: 1,
        explanation:
          'Rational resource-allocation processes prioritize higher-margin mainstream customers, creating asymmetric motivation where incumbents cede low-end footholds until entrants improve enough to capture the core market.',
      },
    ],
  },
  {
    id: 'mba-670-econ',
    code: 'MBA-670',
    title: 'MBA 670 — Managerial Economics & Game Theory',
    course: 'MBA 670: Managerial Economics & Game Theory',
    instructor: 'Prof. Nadia Okafor, PhD',
    durationMinutes: 50,
    strictnessProfile: 'adaptive',
    requireCompanion: false,
    requireScreenShare: false,
    allowCalculator: true,
    allowScratchpad: true,
    questions: [
      {
        id: 'mba670-q1',
        topic: 'Cournot vs. Bertrand Duopoly',
        difficulty: 'medium',
        stem: 'Two symmetric duopolists sell an identical cloud storage commodity with constant marginal cost MC = $20 and no capacity limits. Comparing a one-shot Bertrand price-setting game to a one-shot Cournot quantity-setting game, which statement is accurate?',
        options: [
          'Both games produce the identical monopoly price because there are only two firms.',
          'Bertrand competition yields P = $20 and zero economic profit (the Bertrand paradox), whereas Cournot competition yields a price above $20 and positive economic profits.',
          'Cournot competition yields P = $20 while Bertrand allows tacit collusion at $40.',
          'Neither game possesses a pure-strategy Nash equilibrium.',
        ],
        correctIndex: 1,
        explanation:
          'With homogeneous goods and unconstrained capacity, price undercutting in Bertrand drives P = MC = $20, while Cournot quantity commitments yield an intermediate price above MC.',
      },
      {
        id: 'mba670-q2',
        topic: 'Price Elasticity & Lerner Index',
        difficulty: 'medium',
        stem: 'A B2B analytics software vendor estimates its own-price elasticity of demand at ε_d = -2.5 and faces a constant marginal serving cost of $36 per seat. Applying the optimal Lerner markup rule, what is the profit-maximizing monthly price per seat?',
        options: ['$48.00', '$54.00', '$60.00', '$72.00'],
        correctIndex: 2,
        explanation:
          'By the Lerner Index, (P - MC)/P = -1/ε_d = 1/2.5 = 0.40 → 1 - (36/P) = 0.40 → 36/P = 0.60 → P = $60.00.',
      },
      {
        id: 'mba670-q3',
        topic: 'Mixed-Strategy Nash Equilibrium',
        difficulty: 'hard',
        stem: 'Two competing retail chains play a simultaneous promotional pricing game with no pure-strategy Nash equilibrium. In the unique mixed-strategy Nash equilibrium, what mathematically determines Chain A’s optimal randomization probability?',
        options: [
          'Chain A maximizes the variance of its own quarterly profits.',
          'Chain A chooses mixing probabilities that make Chain B strictly indifferent across Chain B’s pure strategies so neither rival has a profitable unilateral deviation.',
          'Chain A always mixes 50%/50% regardless of the payoff matrix.',
          'Chain A randomizes purely based on its own past promotional frequency.',
        ],
        correctIndex: 1,
        explanation:
          'In a mixed-strategy Nash equilibrium, each player’s randomization probabilities equate the expected payoffs of the opponent’s pure strategies (the indifference principle).',
      },
      {
        id: 'mba670-q4',
        topic: 'Adverse Selection & Signaling',
        difficulty: 'medium',
        stem: 'In a used commercial-fleet market plagued by asymmetric quality information (adverse selection), what fundamental economic condition makes an extended mechanical warranty a credible Spence separating signal?',
        options: [
          'The warranty must be equally expensive for reliable and unreliable fleet sellers.',
          'Single-crossing condition: providing the warranty must be strictly less costly for high-quality sellers than for low-quality sellers, preventing low-quality sellers from profitably mimicking the signal.',
          'Buyers must be completely risk-neutral with zero search costs.',
          'Government regulators must mandate identical warranties across every dealership.',
        ],
        correctIndex: 1,
        explanation:
          'A separating equilibrium requires differential signaling costs (single-crossing): high-quality vehicles experience fewer failures, making warranties cheaper for high-quality sellers than for lemon sellers.',
      },
      {
        id: 'mba670-q5',
        topic: 'Principal-Agent Moral Hazard',
        difficulty: 'medium',
        stem: 'A corporate board designs an incentive package for a risk-averse CEO whose effort cannot be directly observed, while quarterly earnings are heavily influenced by random macroeconomic shocks. What core trade-off governs the optimal compensation contract?',
        options: [
          'Eliminating all base salary guarantees first-best effort at zero cost to shareholders.',
          'Higher pay-for-performance sensitivity strengthens effort alignment (reducing moral hazard) but forces the firm to pay a larger risk premium to compensate the CEO for uncontrollable earnings volatility.',
          'Fixed salary always dominates equity incentives whenever macroeconomic volatility is non-zero.',
          'Moral hazard disappears completely once the CEO signs an employment NDA.',
        ],
        correctIndex: 1,
        explanation:
          'The classic principal-agent trade-off balances incentive intensity (mitigating moral hazard) against risk-sharing efficiency (risk premium paid to a risk-averse agent exposed to noisy outcomes).',
      },
      {
        id: 'mba670-q6',
        topic: 'Marginal Revenue Product of Labor',
        difficulty: 'easy',
        stem: 'Hiring an additional senior pricing analyst enables a consultancy to complete 5 incremental client engagements per quarter, each generating $8,000 in marginal revenue. Assuming other inputs remain fixed, hiring this analyst increases profit as long as quarterly fully loaded compensation is at most:',
        options: ['$24,000', '$32,000', '$40,000', '$48,000'],
        correctIndex: 2,
        explanation:
          'Profit-maximizing hiring requires Wage ≤ MRP_L = MP_L × MR = 5 × $8,000 = $40,000 per quarter.',
      },
      {
        id: 'mba670-q7',
        topic: 'Two-Part Tariffs',
        difficulty: 'hard',
        stem: 'A boutique executive fitness club serves homogeneous MBA alumni whose individual monthly inverse demand for visits is P = 100 - 2Q, with a constant marginal operating cost of $20 per visit. What optimal two-part tariff (usage fee p, monthly membership fee F) extracts 100% of consumer surplus?',
        options: [
          'Usage fee p = $60 and fixed fee F = $400',
          'Usage fee p = $20 and fixed fee F = $1,600',
          'Usage fee p = $20 and fixed fee F = $800',
          'Usage fee p = $40 and fixed fee F = $1,200',
        ],
        correctIndex: 1,
        explanation:
          'Set usage fee p = MC = $20, yielding Q = (100 - 20)/2 = 40 visits. Total consumer surplus = 0.5 × (100 - 20) × 40 = $1,600, captured via fixed fee F = $1,600.',
      },
      {
        id: 'mba670-q8',
        topic: 'Third-Degree Price Discrimination',
        difficulty: 'hard',
        stem: 'A regional carrier sells tickets to business travelers (elasticity ε_B = -1.5) and leisure travelers (elasticity ε_L = -4.0) at a constant marginal cost of $120 per seat, with resale prevented via ID verification. What are the profit-maximizing segment fares?',
        options: [
          '$240 business / $160 leisure',
          '$360 business / $160 leisure',
          '$300 business / $150 leisure',
          '$160 business / $360 leisure',
        ],
        correctIndex: 1,
        explanation:
          'P_B = MC / (1 + 1/ε_B) = 120 / (1 - 2/3) = $360; P_L = 120 / (1 - 1/4) = 120 / 0.75 = $160. Less elastic business travelers pay the higher markup.',
      },
    ],
  },
  {
    id: 'mba-690-capstone',
    code: 'MBA-690',
    title: 'MBA 690 — Executive Capstone: Integrated Valuation, DCF Modeling & Strategic Memo',
    course: 'MBA 690: Executive Capstone — Integrated Valuation, DCF Modeling & Strategic Memo',
    instructor: 'Dean Claire Halloway & Prof. Evelyn Hargrove, CFA',
    durationMinutes: 90,
    strictnessProfile: 'high_stakes',
    requireCompanion: true,
    requireScreenShare: true,
    allowCalculator: true,
    allowScratchpad: true,
    questions: [
      {
        id: 'mba690-q1',
        type: 'mcq',
        topic: 'WACC & Levered Beta Valuation',
        difficulty: 'hard',
        maxPoints: 20,
        stem: 'Meridian Logistics evaluates an expansion into automated cold-chain hubs with an unlevered asset beta of 1.00, a target market-value debt-to-equity (D/E) ratio of 0.50 (1/3 debt, 2/3 equity), a 20% corporate tax rate, a 4.0% risk-free rate, a 5.5% equity risk premium, and a 6.0% pre-tax cost of debt. Using the Hamada equation (debt beta = 0), what is the project’s weighted average cost of capital (WACC)?',
        options: ['8.65%', '9.40%', '10.15%', '11.20%'],
        correctIndex: 1,
        explanation:
          'β_L = 1.00 × [1 + (1 - 0.20)(0.50)] = 1.40 → r_e = 4.0% + 1.40(5.5%) = 11.70%. After-tax r_d = 6.0% × 0.80 = 4.80%. WACC = (1/3 × 4.80%) + (2/3 × 11.70%) = 1.60% + 7.80% = 9.40%.',
      },
      {
        id: 'mba690-q2',
        type: 'mcq',
        topic: 'M&A Accretion/Dilution & Synergy Risk',
        difficulty: 'hard',
        maxPoints: 20,
        stem: 'An acquiring logistics platform trading at a 20x forward P/E executes a 100% stock-for-stock acquisition of a regional cold-chain operator at a 15x offer P/E (including a 35% control premium), prior to factoring in projected cross-selling synergies. Which executive valuation assessment is most accurate?',
        options: [
          'The transaction is immediately dilutive to Year-1 EPS because any control premium reduces combined net income.',
          'The transaction is immediately accretive to Year-1 EPS because the acquirer’s P/E (20x) exceeds the offer P/E (15x), yet true shareholder value creation still requires the present value of realizable synergies to exceed the control premium paid.',
          'Year-1 EPS accretion guarantees positive NPV for acquiring shareholders regardless of integration risk or revenue synergy attrition.',
          'All stock-for-stock acquisitions are mathematically EPS-neutral regardless of relative P/E multiples.',
        ],
        correctIndex: 1,
        explanation:
          'In an all-stock deal without synergies, EPS is accretive whenever Acquirer P/E > Offer P/E (earnings yield of target exceeds acquirer cost of equity stock). However, EPS accretion is an accounting artifact; economic NPV requires PV(realizable synergies) > control premium.',
      },
      {
        id: 'mba690-q3',
        type: 'spreadsheet',
        topic: '3-Year Free Cash Flow & DCF Valuation Mini-Model',
        difficulty: 'hard',
        maxPoints: 20,
        stem: 'Complete the 3-Year Unlevered Free Cash Flow & DCF Valuation Grid for Meridian Logistics ($M). Enter Excel-style formulas (such as =B1*0.25, =B2-B3, and =SUM(B4:D4)) or calculated values for EBITDA at a 25% margin, annual Unlevered Free Cash Flow, and Cumulative 3-Year Undiscounted FCF.',
        spreadsheetSpec: {
          title: 'Meridian Logistics — 3-Year DCF Valuation Grid ($M)',
          columns: ['Metric', 'Year 1', 'Year 2', 'Year 3'],
          rows: [
            { id: 'rev', label: 'Projected Revenue ($M)', cells: [100, 115, 130], editable: false, format: 'currency' },
            { id: 'ebitda', label: 'EBITDA (25% Margin)', cells: ['', '', ''], editable: true, format: 'currency', hint: 'Try =B1*0.25' },
            { id: 'capex', label: 'Less: CapEx & NWC ($M)', cells: [8, 9, 10], editable: false, format: 'currency' },
            { id: 'fcf', label: 'Unlevered Free Cash Flow ($M)', cells: ['', '', ''], editable: true, format: 'currency', hint: 'Try =B2-B3' },
            { id: 'total_fcf', label: 'Cumulative 3-Yr Undiscounted FCF', cells: ['', null, null], editable: true, format: 'currency', hint: 'Try =SUM(B4:D4)' },
          ],
          expectedTargets: {
            'ebitda:0': { value: 25, tolerance: 0.5 },
            'ebitda:1': { value: 28.75, tolerance: 0.5 },
            'ebitda:2': { value: 32.5, tolerance: 0.5 },
            'fcf:0': { value: 17, tolerance: 0.5 },
            'fcf:1': { value: 19.75, tolerance: 0.5 },
            'fcf:2': { value: 22.5, tolerance: 0.5 },
            'total_fcf:0': { value: 59.25, tolerance: 1.0 },
          },
        },
        explanation:
          'EBITDA (25% of Revenue) = $25.00M (Y1), $28.75M (Y2), $32.50M (Y3). Unlevered FCF (EBITDA - CapEx & NWC) = $17.00M (Y1), $19.75M (Y2), $22.50M (Y3). Cumulative 3-Year Undiscounted FCF = $59.25M.',
      },
      {
        id: 'mba690-q4',
        type: 'essay',
        topic: 'Executive Board Memo: Capital Allocation & Competitive Moat Defense',
        difficulty: 'hard',
        maxPoints: 20,
        minWords: 60,
        maxWords: 350,
        stem: 'Draft a concise Executive Board Memorandum (60–350 words) advising Meridian Logistics’ Board of Directors on how to allocate its $59.25M cumulative 3-year Unlevered Free Cash Flow across automated cold-chain hubs, balance-sheet resilience, and shareholder capital returns, while defending its VRIO competitive moat against low-cost digital freight entrants.',
        rubricCriteria: [
          { id: 'financial_rigor', label: 'Quantitative Financial Justification', maxPoints: 8 },
          { id: 'strategic_moat', label: 'Competitive Advantage & Risk Mitigation', maxPoints: 7 },
          { id: 'exec_clarity', label: 'Executive Structure & Clarity', maxPoints: 5 },
        ],
        explanation:
          'Strong memos anchor allocation decisions to WACC hurdle spreads (NPV/IRR discipline), balance leverage and liquidity reserves, distinguish flexible buybacks vs. rigid dividends, and ground moat defense in VRIO switching costs and operational specificity.',
      },
      {
        id: 'mba690-q5',
        type: 'mcq',
        topic: 'Corporate Governance & ESG Fiduciary Duty',
        difficulty: 'medium',
        maxPoints: 20,
        stem: 'When a public logistics company’s board discovers recurring cold-chain refrigeration compliance breaches that could trigger regulatory shutdowns and long-term enterprise value loss, what does the board’s fiduciary duty of oversight (Caremark standard) require?',
        options: [
          'Defer all compliance oversight exclusively to external ESG rating agencies to shield directors from liability.',
          'Prioritize single-quarter operating margin expansion over mission-critical safety compliance because shareholders only value near-term EPS.',
          'Implement and actively monitor board-level reporting controls for mission-critical operational, legal, and environmental risks to protect long-term enterprise value.',
          'Delegate risk monitoring solely to the CEO with no audit committee reporting channel.',
        ],
        correctIndex: 2,
        explanation:
          'Under Delaware Caremark oversight doctrine, directors breach their duty of loyalty if they fail to establish or actively monitor board-level reporting systems for mission-critical compliance and operational risks affecting sustainable enterprise value.',
      },
    ],
  },
];

function buildDemoBehavioralTelemetry(nowMs) {
  const iso = new Date(nowMs).toISOString();
  return {
    'priya-640-demo': {
      schemaVersion: '4.0.0',
      capturedAt: iso,
      eyeFocus: {
        // 6x4 spatial gaze grid summing to 2,776,320ms (96.4% on-screen center focus)
        heatmapMs: [
          35000, 95000, 145000, 150000, 92000, 33000,
          58000, 215000, 395000, 405000, 220000, 57000,
          42000, 140000, 225000, 230000, 142000, 41000,
          6000, 9500, 12500, 13320, 9000, 6000,
        ],
        offScreenMs: { left: 8200, right: 9480, top: 14000, bottom: 72000 },
        saccadesPerMinute: 15.2,
      },
      windowActivity: {
        // 2,854,080 / 2,880,000 = 99.1% active duty cycle
        mainWindowActiveMs: 2854080,
        mainWindowBlurredMs: 25920,
        tabHiddenMs: 0,
        blurCount: 1,
        tabHiddenCount: 0,
        longestBlurMs: 2400,
      },
      cursor: {
        cursorInsideMs: 2868000,
        cursorOutsideMs: 12000,
        cursorExitCount: 0,
        exitsByEdge: { left: 0, right: 0, top: 0, bottom: 0 },
        teleportJumpCount: 0,
        idleCursorMs: 410000,
        suspiciousPostLeaveSelections: 0,
      },
      questionTimeline: [
        { questionId: 'mba640-q1', totalDwellMs: 245000, firstReadToAnswerMs: 215000, answerChangesCount: 0, gazeOffScreenMs: 14000, cursorOutMs: 0, windowBlurMs: 0, postLeaveAnswerFlips: 0 },
        { questionId: 'mba640-q2', totalDwellMs: 190000, firstReadToAnswerMs: 172000, answerChangesCount: 0, gazeOffScreenMs: 8000, cursorOutMs: 0, windowBlurMs: 0, postLeaveAnswerFlips: 0 },
        { questionId: 'mba640-q3', totalDwellMs: 380000, firstReadToAnswerMs: 325000, answerChangesCount: 1, gazeOffScreenMs: 24000, cursorOutMs: 0, windowBlurMs: 0, postLeaveAnswerFlips: 0 },
        { questionId: 'mba640-q4', totalDwellMs: 210000, firstReadToAnswerMs: 192000, answerChangesCount: 0, gazeOffScreenMs: 11000, cursorOutMs: 0, windowBlurMs: 0, postLeaveAnswerFlips: 0 },
        { questionId: 'mba640-q5', totalDwellMs: 260000, firstReadToAnswerMs: 238000, answerChangesCount: 0, gazeOffScreenMs: 16000, cursorOutMs: 0, windowBlurMs: 0, postLeaveAnswerFlips: 0 },
        { questionId: 'mba640-q6', totalDwellMs: 415000, firstReadToAnswerMs: 380000, answerChangesCount: 1, gazeOffScreenMs: 18000, cursorOutMs: 0, windowBlurMs: 2400, postLeaveAnswerFlips: 0 },
        { questionId: 'mba640-q7', totalDwellMs: 225000, firstReadToAnswerMs: 204000, answerChangesCount: 0, gazeOffScreenMs: 7680, cursorOutMs: 0, windowBlurMs: 0, postLeaveAnswerFlips: 0 },
        { questionId: 'mba640-q8', totalDwellMs: 175000, firstReadToAnswerMs: 158000, answerChangesCount: 0, gazeOffScreenMs: 5000, cursorOutMs: 0, windowBlurMs: 0, postLeaveAnswerFlips: 0 },
      ],
      environment: {
        extensionConnected: true,
        extensionVersion: '4.0.0',
        desktopAgentConnected: false,
        attestationVerified: true,
        openTabCount: 1,
        openWindowCount: 1,
        displayCount: 1,
        bannedExtensions: [],
        suspiciousProcesses: [],
        lastAttestedAt: iso,
      },
    },
    'marcus-640-demo': {
      schemaVersion: '4.0.0',
      capturedAt: iso,
      eyeFocus: {
        // Natural cognitive upward glances accommodated under neurodivergent_gaze (87.5% on-screen)
        heatmapMs: [
          65000, 145000, 215000, 220000, 148000, 62000,
          85000, 250000, 410000, 425000, 255000, 80000,
          55000, 148000, 232000, 228000, 142000, 55000,
          12000, 16000, 17000, 17000, 14000, 12000,
        ],
        offScreenMs: { left: 82000, right: 64000, top: 288000, bottom: 38000 },
        saccadesPerMinute: 19.4,
      },
      windowActivity: {
        // 3,711,960 / 3,780,000 = 98.2% active duty cycle
        mainWindowActiveMs: 3711960,
        mainWindowBlurredMs: 68040,
        tabHiddenMs: 0,
        blurCount: 1,
        tabHiddenCount: 0,
        longestBlurMs: 3800,
      },
      cursor: {
        cursorInsideMs: 3742000,
        cursorOutsideMs: 38000,
        cursorExitCount: 1,
        exitsByEdge: { left: 0, right: 0, top: 1, bottom: 0 },
        teleportJumpCount: 0,
        idleCursorMs: 640000,
        suspiciousPostLeaveSelections: 0,
      },
      questionTimeline: [
        { questionId: 'mba640-q1', totalDwellMs: 310000, firstReadToAnswerMs: 278000, answerChangesCount: 0, gazeOffScreenMs: 54000, cursorOutMs: 0, windowBlurMs: 0, postLeaveAnswerFlips: 0 },
        { questionId: 'mba640-q2', totalDwellMs: 285000, firstReadToAnswerMs: 254000, answerChangesCount: 1, gazeOffScreenMs: 48000, cursorOutMs: 0, windowBlurMs: 0, postLeaveAnswerFlips: 0 },
        { questionId: 'mba640-q3', totalDwellMs: 490000, firstReadToAnswerMs: 428000, answerChangesCount: 1, gazeOffScreenMs: 82000, cursorOutMs: 12000, windowBlurMs: 3800, postLeaveAnswerFlips: 0 },
        { questionId: 'mba640-q4', totalDwellMs: 305000, firstReadToAnswerMs: 280000, answerChangesCount: 0, gazeOffScreenMs: 52000, cursorOutMs: 0, windowBlurMs: 0, postLeaveAnswerFlips: 0 },
        { questionId: 'mba640-q5', totalDwellMs: 360000, firstReadToAnswerMs: 332000, answerChangesCount: 0, gazeOffScreenMs: 61000, cursorOutMs: 0, windowBlurMs: 0, postLeaveAnswerFlips: 0 },
        { questionId: 'mba640-q6', totalDwellMs: 520000, firstReadToAnswerMs: 470000, answerChangesCount: 1, gazeOffScreenMs: 79000, cursorOutMs: 0, windowBlurMs: 0, postLeaveAnswerFlips: 0 },
        { questionId: 'mba640-q7', totalDwellMs: 340000, firstReadToAnswerMs: 308000, answerChangesCount: 0, gazeOffScreenMs: 56000, cursorOutMs: 0, windowBlurMs: 0, postLeaveAnswerFlips: 0 },
        { questionId: 'mba640-q8', totalDwellMs: 260000, firstReadToAnswerMs: 240000, answerChangesCount: 0, gazeOffScreenMs: 40000, cursorOutMs: 0, windowBlurMs: 0, postLeaveAnswerFlips: 0 },
      ],
      environment: {
        extensionConnected: true,
        extensionVersion: '4.0.0',
        desktopAgentConnected: false,
        attestationVerified: true,
        openTabCount: 1,
        openWindowCount: 1,
        displayCount: 1,
        bannedExtensions: [],
        suspiciousProcesses: [],
        lastAttestedAt: iso,
      },
    },
    'elena-640-demo': {
      schemaVersion: '4.0.0',
      capturedAt: iso,
      eyeFocus: {
        // Lower-right spatial gaze hotspot (cells 17, 22, 23) + strong off-screen right/bottom bias (68.5% on-screen)
        heatmapMs: [
          18000, 38000, 62000, 64000, 44000, 24000,
          26000, 72000, 128000, 134000, 96000, 62000,
          22000, 58000, 98000, 106000, 118000, 146000,
          12000, 22000, 32000, 44000, 142000, 240400,
        ],
        offScreenMs: { left: 48600, right: 492000, top: 36000, bottom: 255000 },
        saccadesPerMinute: 28.6,
      },
      windowActivity: {
        // 2,016,960 / 2,640,000 = 76.4% active duty cycle
        mainWindowActiveMs: 2016960,
        mainWindowBlurredMs: 378040,
        tabHiddenMs: 245000,
        blurCount: 11,
        tabHiddenCount: 4,
        longestBlurMs: 34200,
      },
      cursor: {
        cursorInsideMs: 2112000,
        cursorOutsideMs: 528000,
        cursorExitCount: 12,
        exitsByEdge: { left: 0, right: 11, top: 1, bottom: 0 },
        teleportJumpCount: 2,
        idleCursorMs: 390000,
        suspiciousPostLeaveSelections: 2,
      },
      questionTimeline: [
        {
          questionId: 'mba640-q1',
          totalDwellMs: 165000,
          firstReadToAnswerMs: 42000,
          answerChangesCount: 2,
          gazeOffScreenMs: 52000,
          cursorOutMs: 36000,
          windowBlurMs: 44000,
          postLeaveAnswerFlips: 1,
          postLeaveAnswerFlip: true,
          selectedAfterLeaveMs: 3200,
        },
        { questionId: 'mba640-q2', totalDwellMs: 142000, firstReadToAnswerMs: 118000, answerChangesCount: 0, gazeOffScreenMs: 28000, cursorOutMs: 15000, windowBlurMs: 12000, postLeaveAnswerFlips: 0 },
        { questionId: 'mba640-q3', totalDwellMs: 3100, firstReadToAnswerMs: 3100, answerChangesCount: 0, gazeOffScreenMs: 2200, cursorOutMs: 1800, windowBlurMs: 0, postLeaveAnswerFlips: 0 },
        { questionId: 'mba640-q4', totalDwellMs: 185000, firstReadToAnswerMs: 160000, answerChangesCount: 1, gazeOffScreenMs: 65000, cursorOutMs: 48000, windowBlurMs: 56000, postLeaveAnswerFlips: 0 },
        { questionId: 'mba640-q5', totalDwellMs: 210000, firstReadToAnswerMs: 180000, answerChangesCount: 0, gazeOffScreenMs: 84000, cursorOutMs: 62000, windowBlurMs: 68000, postLeaveAnswerFlips: 0 },
        {
          questionId: 'mba640-q6',
          totalDwellMs: 2950,
          firstReadToAnswerMs: 2950, // 58 words / (2.95/60) = 1,180 WPM impossible burst!
          answerChangesCount: 1,
          gazeOffScreenMs: 41000,
          cursorOutMs: 29000,
          windowBlurMs: 34200,
          postLeaveAnswerFlips: 1,
          postLeaveAnswerFlip: true,
          selectedAfterLeaveMs: 2400,
        },
        { questionId: 'mba640-q7', totalDwellMs: 195000, firstReadToAnswerMs: 165000, answerChangesCount: 1, gazeOffScreenMs: 118000, cursorOutMs: 95000, windowBlurMs: 112000, postLeaveAnswerFlips: 0 },
        { questionId: 'mba640-q8', totalDwellMs: 140000, firstReadToAnswerMs: 122000, answerChangesCount: 0, gazeOffScreenMs: 36000, cursorOutMs: 24000, windowBlurMs: 28000, postLeaveAnswerFlips: 0 },
      ],
      environment: {
        extensionConnected: false,
        desktopAgentConnected: false,
        attestationVerified: false,
        openTabCount: 3,
        openWindowCount: 2,
        displayCount: 2,
        bannedExtensions: [],
        suspiciousProcesses: [],
      },
    },
    'live-615-demo': {
      schemaVersion: '4.0.0',
      capturedAt: iso,
      eyeFocus: {
        // High-stakes MBA 615 live in-progress session (89.8% on-screen, accommodated upward glances)
        heatmapMs: [
          15000, 34000, 50000, 52000, 35000, 14000,
          19000, 58000, 96000, 98000, 58000, 18000,
          12000, 34000, 52000, 50000, 33000, 12000,
          2000, 3000, 3500, 3500, 2500, 1500,
        ],
        offScreenMs: { left: 16000, right: 18000, top: 44000, bottom: 8000 },
        saccadesPerMinute: 17.8,
      },
      windowActivity: {
        // 818,160 / 840,000 = 97.4% active duty cycle
        mainWindowActiveMs: 818160,
        mainWindowBlurredMs: 21840,
        tabHiddenMs: 0,
        blurCount: 1,
        tabHiddenCount: 0,
        longestBlurMs: 2800,
      },
      cursor: {
        cursorInsideMs: 830000,
        cursorOutsideMs: 10000,
        cursorExitCount: 1,
        exitsByEdge: { left: 0, right: 0, top: 1, bottom: 0 },
        teleportJumpCount: 0,
        idleCursorMs: 125000,
        suspiciousPostLeaveSelections: 0,
      },
      questionTimeline: [
        { questionId: 'mba615-q1', totalDwellMs: 195000, firstReadToAnswerMs: 175000, answerChangesCount: 0, gazeOffScreenMs: 22000, cursorOutMs: 0, windowBlurMs: 0, postLeaveAnswerFlips: 0 },
        { questionId: 'mba615-q2', totalDwellMs: 240000, firstReadToAnswerMs: 218000, answerChangesCount: 1, gazeOffScreenMs: 28000, cursorOutMs: 10000, windowBlurMs: 2800, postLeaveAnswerFlips: 0 },
      ],
      environment: {
        extensionConnected: true,
        extensionVersion: '4.0.0',
        desktopAgentConnected: true,
        desktopAgentVersion: '4.0.0',
        attestationVerified: true,
        contentProtectionEnabled: true,
        clipboardLocked: true,
        openTabCount: 1,
        openWindowCount: 1,
        displayCount: 1,
        bannedExtensions: [],
        suspiciousProcesses: [],
        lastAttestedAt: iso,
      },
    },
    'priya-690-demo': {
      schemaVersion: '4.0.0',
      capturedAt: iso,
      eyeFocus: {
        // 6x4 spatial gaze grid focused tightly on DCF grid & memo editor (95.8% on-screen)
        heatmapMs: [
          38000, 102000, 165000, 168000, 98000, 36000,
          64000, 238000, 440000, 452000, 244000, 62000,
          48000, 162000, 268000, 272000, 158000, 46000,
          9000, 14000, 18000, 18000, 13000, 9000,
        ],
        offScreenMs: { left: 11000, right: 13500, top: 19500, bottom: 94000 },
        saccadesPerMinute: 16.4,
      },
      windowActivity: {
        mainWindowActiveMs: 3258000,
        mainWindowBlurredMs: 18000,
        tabHiddenMs: 0,
        blurCount: 1,
        tabHiddenCount: 0,
        longestBlurMs: 1900,
      },
      cursor: {
        cursorInsideMs: 3264000,
        cursorOutsideMs: 12000,
        cursorExitCount: 0,
        exitsByEdge: { left: 0, right: 0, top: 0, bottom: 0 },
        teleportJumpCount: 0,
        idleCursorMs: 390000,
        suspiciousPostLeaveSelections: 0,
      },
      questionTimeline: [
        { questionId: 'mba690-q1', totalDwellMs: 265000, firstReadToAnswerMs: 240000, answerChangesCount: 0, gazeOffScreenMs: 18000, cursorOutMs: 0, windowBlurMs: 0, postLeaveAnswerFlips: 0 },
        { questionId: 'mba690-q2', totalDwellMs: 225000, firstReadToAnswerMs: 205000, answerChangesCount: 1, gazeOffScreenMs: 14000, cursorOutMs: 0, windowBlurMs: 0, postLeaveAnswerFlips: 0 },
        { questionId: 'mba690-q3', totalDwellMs: 840000, firstReadToAnswerMs: 790000, answerChangesCount: 2, gazeOffScreenMs: 42000, cursorOutMs: 0, windowBlurMs: 1900, postLeaveAnswerFlips: 0 },
        { questionId: 'mba690-q4', totalDwellMs: 1120000, firstReadToAnswerMs: 1080000, answerChangesCount: 0, gazeOffScreenMs: 48000, cursorOutMs: 0, windowBlurMs: 0, postLeaveAnswerFlips: 0 },
        { questionId: 'mba690-q5', totalDwellMs: 190000, firstReadToAnswerMs: 175000, answerChangesCount: 0, gazeOffScreenMs: 16000, cursorOutMs: 0, windowBlurMs: 0, postLeaveAnswerFlips: 0 },
      ],
      environment: {
        extensionConnected: true,
        extensionVersion: '4.0.0',
        desktopAgentConnected: true,
        desktopAgentVersion: '4.0.0',
        attestationVerified: true,
        contentProtectionEnabled: true,
        clipboardLocked: true,
        openTabCount: 1,
        openWindowCount: 1,
        displayCount: 1,
        bannedExtensions: [],
        suspiciousProcesses: [],
        lastAttestedAt: iso,
      },
    },
  };
}

export function seedDatabase() {
  getDb();

  // 1. Seed users (idempotent upsert)
  const usersByEmail = {};
  for (const u of DEMO_USERS) {
    const saved = upsertUser(u);
    usersByEmail[saved.email] = saved;
  }

  // 2. Seed exams (idempotent)
  const examsById = {};
  for (const exam of DEMO_EXAMS) {
    const existing = getExamById(exam.id);
    examsById[exam.id] = existing || createExam(exam);
  }

  const now = Date.now();
  const min = 60 * 1000;
  const demoBehavioralTelemetry = buildDemoBehavioralTelemetry(now);

  // 3. Seed Demo Session 1: Clean low-risk session by Priya Patel (MBA 640, submitted, approved HP 12C calculator)
  if (!getSessionById('priya-640-demo')) {
    const start1 = new Date(now - 190 * min).toISOString();
    const end1 = new Date(now - 142 * min).toISOString();
    const priyaUser = usersByEmail['priya.patel@southerncollege.edu'];
    const exam640 = examsById['mba-640-midterm'];

    const priyaSession = createSession({
      id: 'priya-640-demo',
      examId: exam640.id,
      userId: priyaUser.id,
      pairingCode: 'PRY640',
      status: 'submitted',
      onboarding: {
        step: 6,
        idVerified: true,
        roomScanVerified: true,
        companionVerified: true,
        honorPledgeAccepted: true,
        accommodations: priyaUser.accommodations,
      },
      deviceDiagnostics: {
        browser: 'Chrome 131',
        os: 'macOS 15',
        virtualCameraDetected: false,
        multiMonitorDetected: false,
        vmDetected: false,
        webcamReady: true,
        micReady: true,
        onnxBackend: 'wasm-simd',
      },
      companionConnected: false,
      companionStatus: {
        connected: false,
        angle: '45-degree side desk view',
        avgTiltDelta: 1.1,
        disconnectsDuringExam: 0,
      },
      trustScore: 96,
      riskLevel: 'LOW',
      riskBreakdown: {
        benign: 0.96,
        gaze_notes_risk: 0.02,
        secondary_device_risk: 0.01,
        external_assistance_audio: 0.005,
        browser_environment_violation: 0.005,
      },
      answers: {
        'mba640-q1': 1,
        'mba640-q2': 1,
        'mba640-q3': 1,
        'mba640-q4': 2,
        'mba640-q5': 1,
        'mba640-q6': 0, // missed Q6
        'mba640-q7': 2,
        'mba640-q8': 0,
      },
      questionTimings: {
        'mba640-q1': 245000,
        'mba640-q2': 190000,
        'mba640-q3': 380000,
        'mba640-q4': 210000,
        'mba640-q5': 260000,
        'mba640-q6': 415000,
        'mba640-q7': 225000,
        'mba640-q8': 175000,
      },
      scorePercent: 87.5,
      humanDisposition: 'cleared',
      reviewerNotes:
        'Clean MBA 640 examination. Brief downward glances aligned with approved HP 12C financial calculator usage verified on peripheral desk feed.',
      behavioralTelemetry: demoBehavioralTelemetry['priya-640-demo'],
      startedAt: start1,
      submittedAt: end1,
      createdAt: new Date(now - 196 * min).toISOString(),
    });

    const priyaEvents = [
      createEvent({
        id: 'evt-priya-1',
        sessionId: priyaSession.id,
        timestamp: start1,
        source: 'browser',
        eventType: 'session_started',
        severity: 'info',
        confidence: 1.0,
        description: 'Fullscreen exam room locked; primary webcam & mobile peripheral camera online.',
      }),
      createEvent({
        id: 'evt-priya-2',
        sessionId: priyaSession.id,
        timestamp: new Date(now - 170 * min).toISOString(),
        source: 'primary_cam',
        eventType: 'gaze_away',
        severity: 'low',
        confidence: 0.62,
        description: 'Brief 3.4s downward gaze toward approved HP 12C financial calculator on desk.',
        metadata: { pitchDeg: -22, yawDeg: 4, durationSec: 3.4 },
        disposition: 'dismissed_fp',
      }),
      createEvent({
        id: 'evt-priya-3',
        sessionId: priyaSession.id,
        timestamp: new Date(now - 154 * min).toISOString(),
        source: 'onnx_decision',
        eventType: 'onnx_window_clear',
        severity: 'info',
        confidence: 0.97,
        description: 'Tier 2 ONNX temporal classifier confirmed benign posture and desk perimeter.',
        metadata: { benignProb: 0.97 },
      }),
    ];

    const priyaAdj = runLocalExpertAdjudicator({
      session: priyaSession,
      exam: exam640,
      user: priyaUser,
      events: priyaEvents,
    });
    getDb()
      .prepare('UPDATE sessions SET llm_adjudication_json = ? WHERE id = ?')
      .run(JSON.stringify(priyaAdj), priyaSession.id);
  }

  // 4. Seed Demo Session 2: Accommodated session with dismissed false positives by Marcus Chen (MBA 640, submitted)
  if (!getSessionById('marcus-640-demo')) {
    const start2 = new Date(now - 135 * min).toISOString();
    const end2 = new Date(now - 72 * min).toISOString();
    const marcusUser = usersByEmail['marcus.chen@southerncollege.edu'];
    const exam640 = examsById['mba-640-midterm'];

    const marcusSession = createSession({
      id: 'marcus-640-demo',
      examId: exam640.id,
      userId: marcusUser.id,
      pairingCode: 'MRC640',
      status: 'submitted',
      onboarding: {
        step: 6,
        idVerified: true,
        roomScanVerified: true,
        companionVerified: true,
        honorPledgeAccepted: true,
        accommodations: marcusUser.accommodations,
      },
      deviceDiagnostics: {
        browser: 'Chrome 131',
        os: 'Windows 11',
        virtualCameraDetected: false,
        multiMonitorDetected: false,
        vmDetected: false,
        webcamReady: true,
        micReady: true,
        onnxBackend: 'wasm-simd',
      },
      companionConnected: false,
      companionStatus: {
        connected: false,
        angle: '60-degree side room view',
        avgTiltDelta: 1.4,
        disconnectsDuringExam: 0,
      },
      trustScore: 86,
      riskLevel: 'LOW',
      riskBreakdown: {
        benign: 0.86,
        gaze_notes_risk: 0.11,
        secondary_device_risk: 0.01,
        external_assistance_audio: 0.01,
        browser_environment_violation: 0.01,
      },
      answers: {
        'mba640-q1': 1,
        'mba640-q2': 1,
        'mba640-q3': 2, // missed Q3
        'mba640-q4': 2,
        'mba640-q5': 1,
        'mba640-q6': 1,
        'mba640-q7': 0, // missed Q7
        'mba640-q8': 0,
      },
      questionTimings: {
        'mba640-q1': 310000,
        'mba640-q2': 285000,
        'mba640-q3': 490000,
        'mba640-q4': 305000,
        'mba640-q5': 360000,
        'mba640-q6': 520000,
        'mba640-q7': 340000,
        'mba640-q8': 260000,
      },
      scorePercent: 75.0,
      humanDisposition: 'cleared',
      reviewerNotes:
        'Neurodivergent gaze accommodation applied. Three isolated gaze/posture triggers verified clean against peripheral camera (empty desk, zero external devices or speech) and dismissed as false positives.',
      behavioralTelemetry: demoBehavioralTelemetry['marcus-640-demo'],
      startedAt: start2,
      submittedAt: end2,
      createdAt: new Date(now - 142 * min).toISOString(),
    });

    const marcusEvents = [
      createEvent({
        id: 'evt-marcus-1',
        sessionId: marcusSession.id,
        timestamp: start2,
        source: 'browser',
        eventType: 'session_started',
        severity: 'info',
        confidence: 1.0,
        description: 'Exam started with Neurodivergent/ADHD 2.4x gaze buffer and 1.5x extended time.',
      }),
      createEvent({
        id: 'evt-marcus-2',
        sessionId: marcusSession.id,
        timestamp: new Date(now - 122 * min).toISOString(),
        source: 'primary_cam',
        eventType: 'gaze_away',
        severity: 'low',
        confidence: 0.71,
        description: 'Upward/left cognitive-processing gaze aversion (4.8s) while deriving Hamada beta formula.',
        metadata: { yawDeg: -26, pitchDeg: 14, durationSec: 4.8 },
        disposition: 'dismissed_fp',
      }),
      createEvent({
        id: 'evt-marcus-3',
        sessionId: marcusSession.id,
        timestamp: new Date(now - 104 * min).toISOString(),
        source: 'primary_cam',
        eventType: 'head_pose_extreme',
        severity: 'medium',
        confidence: 0.68,
        description: 'Brief posture stretch and head turn (yaw 34°) — companion desk camera confirmed clear workspace.',
        metadata: { yawDeg: 34, pitchDeg: 6, companionDeskClear: true },
        disposition: 'dismissed_fp',
      }),
      createEvent({
        id: 'evt-marcus-4',
        sessionId: marcusSession.id,
        timestamp: new Date(now - 88 * min).toISOString(),
        source: 'primary_cam',
        eventType: 'gaze_away',
        severity: 'low',
        confidence: 0.66,
        description: 'Momentary off-center gaze during put-call parity mental verification; zero audio or object flags.',
        metadata: { yawDeg: 24, pitchDeg: 11, durationSec: 4.1 },
        disposition: 'dismissed_fp',
      }),
    ];

    const marcusAdj = runLocalExpertAdjudicator({
      session: marcusSession,
      exam: exam640,
      user: marcusUser,
      events: marcusEvents,
    });
    getDb()
      .prepare('UPDATE sessions SET llm_adjudication_json = ? WHERE id = ?')
      .run(JSON.stringify(marcusAdj), marcusSession.id);
  }

  // 5. Seed Demo Session 3: High-risk flagged audit session by Elena Vance (MBA 640, submitted, corroborated multimodal incidents + LLM dossier)
  if (!getSessionById('elena-640-demo')) {
    const start3 = new Date(now - 68 * min).toISOString();
    const end3 = new Date(now - 24 * min).toISOString();
    const elenaUser = usersByEmail['elena.vance@southerncollege.edu'];
    const exam640 = examsById['mba-640-midterm'];

    const elenaSession = createSession({
      id: 'elena-640-demo',
      examId: exam640.id,
      userId: elenaUser.id,
      pairingCode: 'ELN640',
      status: 'submitted',
      onboarding: {
        step: 6,
        idVerified: true,
        roomScanVerified: true,
        companionVerified: true,
        honorPledgeAccepted: true,
        accommodations: elenaUser.accommodations,
      },
      deviceDiagnostics: {
        browser: 'Chrome 131',
        os: 'macOS 15',
        virtualCameraDetected: false,
        multiMonitorDetected: false,
        vmDetected: false,
        webcamReady: true,
        micReady: true,
        onnxBackend: 'wasm-simd',
      },
      companionConnected: false,
      companionStatus: {
        connected: false,
        angle: '55-degree side desk view',
        avgTiltDelta: 14.8,
        disconnectsDuringExam: 0,
        lastAlert: 'Second smartphone detected beside laptop keyboard',
      },
      trustScore: 26,
      riskLevel: 'CRITICAL',
      riskBreakdown: {
        benign: 0.14,
        gaze_notes_risk: 0.16,
        secondary_device_risk: 0.34,
        external_assistance_audio: 0.22,
        browser_environment_violation: 0.14,
      },
      answers: {
        'mba640-q1': 1,
        'mba640-q2': 0, // missed
        'mba640-q3': 1, // burst answered right after phone cluster
        'mba640-q4': 1, // missed
        'mba640-q5': 1,
        'mba640-q6': 1, // burst answered right after lip-sync audio cluster
        'mba640-q7': 1, // missed
        'mba640-q8': 0,
      },
      questionTimings: {
        'mba640-q1': 165000,
        'mba640-q2': 142000,
        'mba640-q3': 3100, // rapid burst answer anomaly!
        'mba640-q4': 185000,
        'mba640-q5': 210000,
        'mba640-q6': 2900, // rapid burst answer anomaly!
        'mba640-q7': 195000,
        'mba640-q8': 140000,
      },
      scorePercent: 62.5,
      humanDisposition: 'flagged_review',
      reviewerNotes:
        'Escalated for Southern College MBA Academic Integrity review: corroborated peripheral second-phone detection, stationary-lip external voice anomaly, and browser tab-switch/clipboard attempt.',
      behavioralTelemetry: demoBehavioralTelemetry['elena-640-demo'],
      startedAt: start3,
      submittedAt: end3,
      createdAt: new Date(now - 74 * min).toISOString(),
    });

    const cluster1Base = now - 52 * min;
    const cluster2Base = now - 41 * min;
    const cluster3Base = now - 31 * min;

    const elenaSnapshots = buildElenaEvidenceSnapshots();

    const elenaEvents = [
      createEvent({
        id: 'evt-elena-1',
        sessionId: elenaSession.id,
        timestamp: start3,
        source: 'browser',
        eventType: 'session_started',
        severity: 'info',
        confidence: 1.0,
        description: 'MBA 640 examination initiated with primary webcam and companion peripheral guard.',
      }),
      // Cluster 1: Corroborated peripheral phone + downward gaze + hand off-desk (within 11s)
      createEvent({
        id: 'evt-elena-2',
        sessionId: elenaSession.id,
        timestamp: new Date(cluster1Base).toISOString(),
        source: 'companion_cam',
        eventType: 'phone_detected',
        severity: 'critical',
        confidence: 0.94,
        description: 'Peripheral desk camera detected an unauthorized second smartphone illuminated beside laptop trackpad.',
        metadata: { objectClass: 'cell phone', bboxAreaPct: 6.4, questionId: 'mba640-q3' },
        snapshotData: elenaSnapshots['evt-elena-2'],
        disposition: 'confirmed',
      }),
      createEvent({
        id: 'evt-elena-3',
        sessionId: elenaSession.id,
        timestamp: new Date(cluster1Base + 4000).toISOString(),
        source: 'primary_cam',
        eventType: 'gaze_away',
        severity: 'high',
        confidence: 0.89,
        description: 'Sustained downward gaze (-31° pitch) and right hand reaching off keyboard toward secondary device.',
        metadata: { pitchDeg: -31, yawDeg: 18, handOffDesk: true, durationSec: 8.6 },
        snapshotData: elenaSnapshots['evt-elena-3'],
        disposition: 'confirmed',
      }),
      createEvent({
        id: 'evt-elena-4',
        sessionId: elenaSession.id,
        timestamp: new Date(cluster1Base + 11000).toISOString(),
        source: 'onnx_decision',
        eventType: 'secondary_device_risk',
        severity: 'critical',
        confidence: 0.91,
        description: 'Tier 2 ONNX Decision MLP classified secondary_device_risk (p=0.89) during Q3 Hamada beta derivation.',
        metadata: { topClass: 'secondary_device_risk', prob: 0.89, trustScore: 46 },
        disposition: 'confirmed',
      }),
      // Cluster 2: Audio lip-sync mismatch + peripheral camera slight nudge (within 9s)
      createEvent({
        id: 'evt-elena-5',
        sessionId: elenaSession.id,
        timestamp: new Date(cluster2Base).toISOString(),
        source: 'audio',
        eventType: 'audio_lipsync_mismatch',
        severity: 'critical',
        confidence: 0.88,
        description: 'Speech VAD active (6.2s voice cadence) while candidate jaw/lip landmarks remained stationary — external speaker or off-camera voice.',
        metadata: { speechRatio: 0.74, lipApertureDelta: 0.008, questionId: 'mba640-q6' },
        snapshotData: elenaSnapshots['evt-elena-5'],
        disposition: 'confirmed',
      }),
      createEvent({
        id: 'evt-elena-6',
        sessionId: elenaSession.id,
        timestamp: new Date(cluster2Base + 7000).toISOString(),
        source: 'companion_cam',
        eventType: 'companion_tilted',
        severity: 'high',
        confidence: 0.84,
        description: 'Companion smartphone gyroscope registered 29° lateral tilt shifting desk coverage angle.',
        metadata: { tiltDelta: 29.2, lightLevel: 0.61 },
        snapshotData: elenaSnapshots['evt-elena-6'],
        disposition: 'unreviewed',
      }),
      // Cluster 3: Browser tab switch + clipboard copy attempt (within 6s)
      createEvent({
        id: 'evt-elena-7',
        sessionId: elenaSession.id,
        timestamp: new Date(cluster3Base).toISOString(),
        source: 'browser',
        eventType: 'tab_switch',
        severity: 'high',
        confidence: 1.0,
        description: 'Exam window lost visibility/focus (tab switch or alt-tab away from locked assessment for 9.4 seconds).',
        metadata: { awayDurationMs: 9400, questionId: 'mba640-q7' },
        disposition: 'confirmed',
      }),
      createEvent({
        id: 'evt-elena-8',
        sessionId: elenaSession.id,
        timestamp: new Date(cluster3Base + 5000).toISOString(),
        source: 'browser',
        eventType: 'clipboard_attempt',
        severity: 'high',
        confidence: 1.0,
        description: 'Blocked unauthorized Ctrl/Cmd+C copy attempt on watermarked question stem mba640-q7.',
        metadata: { blockedAction: 'copy', questionId: 'mba640-q7' },
        disposition: 'confirmed',
      }),
    ];

    addChatMessage({
      id: 'msg-elena-1',
      sessionId: elenaSession.id,
      senderRole: 'proctor',
      senderName: 'Dr. Arthur Reynolds',
      message:
        'Ms. Vance, this is Dr. Reynolds from Southern College Academic Integrity. Our peripheral monitor flagged a second mobile device near your desk. Please keep all personal devices out of reach and return your companion phone to the 45° desk angle.',
      createdAt: new Date(cluster2Base + 15000).toISOString(),
    });
    addChatMessage({
      id: 'msg-elena-2',
      sessionId: elenaSession.id,
      senderRole: 'student',
      senderName: 'Elena Vance',
      message:
        'Sorry Dr. Reynolds, my work phone vibrated on the corner of my desk. I have moved it across the room and adjusted the companion phone angle.',
      createdAt: new Date(cluster2Base + 32000).toISOString(),
    });

    const elenaAdj = runLocalExpertAdjudicator({
      session: elenaSession,
      exam: exam640,
      user: elenaUser,
      events: elenaEvents,
    });
    getDb()
      .prepare('UPDATE sessions SET llm_adjudication_json = ? WHERE id = ?')
      .run(JSON.stringify(elenaAdj), elenaSession.id);
  }

  // 6. Seed Live In-Progress Demo Session on MBA 615 so the Proctor Live Fleet immediately shows an active candidate
  if (!getSessionById('live-615-demo')) {
    const liveStart = new Date(now - 14 * min).toISOString();
    const marcusUser = usersByEmail['marcus.chen@southerncollege.edu'];
    const exam615 = examsById['mba-615-strategy'];

    const liveSession = createSession({
      id: 'live-615-demo',
      examId: exam615.id,
      userId: marcusUser.id,
      pairingCode: 'STR615',
      status: 'in_progress',
      onboarding: {
        step: 6,
        idVerified: true,
        roomScanVerified: true,
        companionVerified: true,
        honorPledgeAccepted: true,
        accommodations: marcusUser.accommodations,
      },
      deviceDiagnostics: {
        browser: 'Chrome 131',
        os: 'Windows 11',
        virtualCameraDetected: false,
        multiMonitorDetected: false,
        vmDetected: false,
        webcamReady: true,
        micReady: true,
        screenShareActive: true,
        onnxBackend: 'wasm-simd',
      },
      companionConnected: true,
      companionStatus: {
        connected: true,
        angle: '50-degree side desk view',
        tiltDelta: 0.8,
        lightLevel: 0.78,
        motionScore: 0.06,
        status: 'locked_monitoring',
        lastHeartbeat: new Date(now - 15000).toISOString(),
      },
      trustScore: 78,
      riskLevel: 'ELEVATED',
      riskBreakdown: {
        benign: 0.78,
        gaze_notes_risk: 0.14,
        secondary_device_risk: 0.03,
        external_assistance_audio: 0.03,
        browser_environment_violation: 0.02,
      },
      answers: {
        'mba615-q1': 1,
        'mba615-q2': 2,
      },
      questionTimings: {
        'mba615-q1': 195000,
        'mba615-q2': 240000,
      },
      behavioralTelemetry: demoBehavioralTelemetry['live-615-demo'],
      startedAt: liveStart,
      createdAt: new Date(now - 18 * min).toISOString(),
    });

    createEvent({
      id: 'evt-live-1',
      sessionId: liveSession.id,
      timestamp: liveStart,
      source: 'browser',
      eventType: 'session_started',
      severity: 'info',
      confidence: 1.0,
      description: 'High-stakes MBA 615 session active with dual-camera monitoring and screen share.',
    });
    createEvent({
      id: 'evt-live-2',
      sessionId: liveSession.id,
      timestamp: new Date(now - 6 * min).toISOString(),
      source: 'primary_cam',
      eventType: 'gaze_away',
      severity: 'medium',
      confidence: 0.74,
      description: 'Prolonged side gaze (5.2s) during VRIO case evaluation — pending accommodation-aware review.',
      metadata: { yawDeg: 29, durationSec: 5.2 },
    });
  }

  // 7. Seed Demo Session 5: MBA 690 Executive Capstone submitted multi-format session by Priya Patel
  // Includes completed MCQ + DCF Formula Spreadsheet + Executive Essay + Authorship Forensics (awaiting rubric grade)
  if (!getSessionById('priya-690-demo')) {
    const start690 = new Date(now - 98 * min).toISOString();
    const end690 = new Date(now - 43 * min).toISOString();
    const priyaUser = usersByEmail['priya.patel@southerncollege.edu'];
    const exam690 = examsById['mba-690-capstone'];

    const essayMemoText =
      'MEMORANDUM — TO: Meridian Logistics Board of Directors. Based on our 3-year DCF valuation showing $59.25M in cumulative unlevered free cash flow ($17.00M Year 1, $19.75M Year 2, and $22.50M Year 3 at a 25% EBITDA margin), management recommends a disciplined three-part capital allocation framework. First, allocate $34.0M toward automated cold-chain cross-docking hubs targeting a 16.5% unlevered IRR—over 700 bps above our 9.40% WACC—generating substantial positive NPV. Second, retain $15.0M as a balance-sheet liquidity reserve to sustain investment-grade leverage below 2.5x Net Debt/EBITDA and preserve dry powder for distressed regional lane acquisitions. Third, deploy the remaining $10.25M via opportunistic share repurchases rather than an inflexible special dividend. Strategically, proprietary route-density telemetry, specialized cold-chain facilities, and multi-year enterprise SLAs satisfy Barney’s VRIO criteria, raising customer switching costs and insulating core EBITDA margins against low-cost digital freight brokers.';

    const priya690Session = createSession({
      id: 'priya-690-demo',
      examId: exam690.id,
      userId: priyaUser.id,
      pairingCode: 'PRY690',
      status: 'submitted',
      onboarding: {
        step: 6,
        idVerified: true,
        roomScanVerified: true,
        companionVerified: true,
        honorPledgeAccepted: true,
        accommodations: priyaUser.accommodations,
      },
      deviceDiagnostics: {
        browser: 'Chrome 131',
        os: 'macOS 15',
        virtualCameraDetected: false,
        multiMonitorDetected: false,
        vmDetected: false,
        webcamReady: true,
        micReady: true,
        screenShareActive: true,
        onnxBackend: 'wasm-simd',
      },
      companionConnected: false,
      companionStatus: {
        connected: false,
        angle: '45-degree side desk view',
        avgTiltDelta: 0.9,
        disconnectsDuringExam: 0,
      },
      trustScore: 97,
      riskLevel: 'LOW',
      riskBreakdown: {
        benign: 0.97,
        gaze_notes_risk: 0.015,
        secondary_device_risk: 0.005,
        external_assistance_audio: 0.005,
        browser_environment_violation: 0.005,
      },
      answers: {
        'mba690-q1': 1,
        'mba690-q2': 1,
        'mba690-q3': {
          type: 'spreadsheet',
          cells: {
            'ebitda:0': '=B1*0.25',
            'ebitda:1': '=C1*0.25',
            'ebitda:2': '=D1*0.25',
            'fcf:0': '=B2-B3',
            'fcf:1': '=C2-C3',
            'fcf:2': '=D2-D3',
            'total_fcf:0': '=SUM(B4:D4)',
          },
          computedValues: {
            'ebitda:0': 25,
            'ebitda:1': 28.75,
            'ebitda:2': 32.5,
            'fcf:0': 17,
            'fcf:1': 19.75,
            'fcf:2': 22.5,
            'total_fcf:0': 59.25,
          },
          updatedAt: end690,
        },
        'mba690-q4': {
          type: 'essay',
          text: essayMemoText,
          wordCount: essayMemoText.trim().split(/\s+/).filter(Boolean).length,
          forensics: {
            totalKeystrokes: 1084,
            backspaceCount: 79,
            pastedBlockedCount: 0,
            largeInsertionCount: 0,
            avgInterKeyMs: 162,
            stdInterKeyMs: 56,
            burstWpmPeak: 73,
            typingDurationSec: 176,
            revisionRatio: 0.073,
            authorshipVerdict: 'AUTHENTIC_HUMAN_CADENCE',
          },
          updatedAt: end690,
        },
        'mba690-q5': 2,
      },
      questionTimings: {
        'mba690-q1': 265000,
        'mba690-q2': 225000,
        'mba690-q3': 840000,
        'mba690-q4': 1120000,
        'mba690-q5': 190000,
      },
      scorePercent: 100.0,
      humanDisposition: 'pending',
      reviewerNotes:
        'MBA 690 Capstone submitted with 100% auto-graded accuracy on MCQs & 3-Year DCF Spreadsheet. Executive Board Memo (mba690-q4) verified with authentic human keystroke cadence and queued for faculty rubric grading.',
      behavioralTelemetry: demoBehavioralTelemetry['priya-690-demo'],
      startedAt: start690,
      submittedAt: end690,
      createdAt: new Date(now - 104 * min).toISOString(),
    });

    const priya690Events = [
      createEvent({
        id: 'evt-priya690-1',
        sessionId: priya690Session.id,
        timestamp: start690,
        source: 'browser',
        eventType: 'session_started',
        severity: 'info',
        confidence: 1.0,
        description: 'High-stakes MBA 690 Executive Capstone initiated with dual-camera guard, Desktop Sentinel & screen lock.',
      }),
      createEvent({
        id: 'evt-priya690-2',
        sessionId: priya690Session.id,
        timestamp: new Date(now - 69 * min).toISOString(),
        source: 'primary_cam',
        eventType: 'gaze_away',
        severity: 'low',
        confidence: 0.59,
        description: 'Brief 2.8s downward reference to approved HP 12C calculator while verifying DCF Year 3 FCF.',
        metadata: { pitchDeg: -21, yawDeg: 3, durationSec: 2.8, questionId: 'mba690-q3' },
        disposition: 'dismissed_fp',
      }),
      createEvent({
        id: 'evt-priya690-3',
        sessionId: priya690Session.id,
        timestamp: new Date(now - 50 * min).toISOString(),
        source: 'onnx_decision',
        eventType: 'onnx_window_clear',
        severity: 'info',
        confidence: 0.98,
        description: 'Tier 2 ONNX temporal classifier verified clean authorship cadence and perimeter during Executive Board Memo.',
        metadata: { benignProb: 0.98, questionId: 'mba690-q4' },
      }),
    ];

    const priya690Adj = runLocalExpertAdjudicator({
      session: priya690Session,
      exam: exam690,
      user: priyaUser,
      events: priya690Events,
    });
    getDb()
      .prepare('UPDATE sessions SET llm_adjudication_json = ? WHERE id = ?')
      .run(JSON.stringify(priya690Adj), priya690Session.id);
  }

  // 8. Idempotent v4.0/v5.0 backfill: populate behavioral_telemetry_json on pre-existing demo sessions if null
  const backfilledIds = [];
  for (const [demoSessionId, telemetrySnapshot] of Object.entries(demoBehavioralTelemetry)) {
    const existing = getSessionById(demoSessionId);
    if (existing && !existing.behavioralTelemetry) {
      updateSession(demoSessionId, { behavioralTelemetry: telemetrySnapshot });
      backfilledIds.push(demoSessionId);
    }
  }

  // Recompute v4.0 cohort-aware adjudication for backfilled or freshly seeded submitted MBA 640 sessions
  const mba640Cohort = listSessions({ examId: 'mba-640-midterm' });
  const mba640Exam = examsById['mba-640-midterm'];
  const submittedDemoMap = [
    { id: 'priya-640-demo', user: usersByEmail['priya.patel@southerncollege.edu'], exam: mba640Exam, cohort: mba640Cohort },
    { id: 'marcus-640-demo', user: usersByEmail['marcus.chen@southerncollege.edu'], exam: mba640Exam, cohort: mba640Cohort },
    { id: 'elena-640-demo', user: usersByEmail['elena.vance@southerncollege.edu'], exam: mba640Exam, cohort: mba640Cohort },
    { id: 'priya-690-demo', user: usersByEmail['priya.patel@southerncollege.edu'], exam: examsById['mba-690-capstone'], cohort: listSessions({ examId: 'mba-690-capstone' }) },
  ];
  for (const { id, user, exam, cohort } of submittedDemoMap) {
    const sess = getSessionById(id);
    if (!sess) continue;
    const needsRefresh =
      backfilledIds.includes(id) ||
      !sess.llmAdjudication ||
      !sess.llmAdjudication.behavioralSummary;
    if (needsRefresh) {
      const adj = runLocalExpertAdjudicator({
        session: sess,
        exam,
        user,
        events: listSessionEvents(id),
        cohortSessions: cohort,
      });
      getDb()
        .prepare('UPDATE sessions SET llm_adjudication_json = ? WHERE id = ?')
        .run(JSON.stringify(adj), id);
    }
  }

  // 9. Idempotent v6.0 backfill: annotated evidence snapshots + recorded incident WebM clip for elena-640-demo
  if (getSessionById('elena-640-demo')) {
    const elenaSnapshots = buildElenaEvidenceSnapshots();
    const updateSnapStmt = getDb().prepare(
      "UPDATE events SET snapshot_data = ? WHERE id = ? AND (snapshot_data IS NULL OR snapshot_data = '')"
    );
    for (const [evtId, snapDataUrl] of Object.entries(elenaSnapshots)) {
      updateSnapStmt.run(snapDataUrl, evtId);
    }

    const elenaClipDir = path.resolve(SEED_RECORDINGS_DIR, 'elena-640-demo');
    const elenaClipPath = path.resolve(elenaClipDir, 'elena-640-incident-clip.webm');
    let clipBuffer;
    if (!fs.existsSync(elenaClipPath)) {
      fs.mkdirSync(elenaClipDir, { recursive: true });
      clipBuffer = buildMinimalWebmClipBuffer();
      fs.writeFileSync(elenaClipPath, clipBuffer);
    } else {
      clipBuffer = fs.readFileSync(elenaClipPath);
    }

    if (!getMediaClipById('elena-640-incident-clip')) {
      const clipSha256 = crypto.createHash('sha256').update(clipBuffer).digest('hex');
      createMediaClip({
        id: 'elena-640-incident-clip',
        sessionId: 'elena-640-demo',
        clipType: 'incident_clip',
        source: 'companion_cam',
        mimeType: 'video/webm',
        filePath: 'server/data/recordings/elena-640-demo/elena-640-incident-clip.webm',
        sizeBytes: clipBuffer.length,
        durationSec: 12.0,
        startOffsetSec: 960,
        eventId: 'evt-elena-2',
        reason:
          'Auto-recorded incident clip: unauthorized second smartphone illuminated beside laptop trackpad during Q3',
        sha256Hash: clipSha256,
        createdAt: new Date(now - 52 * min).toISOString(),
      });
    }
  }

  return {
    usersCount: DEMO_USERS.length,
    examsCount: DEMO_EXAMS.length,
  };
}
