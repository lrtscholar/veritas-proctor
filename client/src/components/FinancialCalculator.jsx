import React, { useState, useEffect } from 'react';
import { Calculator, FileText, TrendingUp, X, Delete, Trash2 } from 'lucide-react';

function safeEvaluate(expr) {
  const cleaned = expr.replace(/[^0-9+\-*/().%\s^]/g, '').replace(/\^/g, '**');
  if (!cleaned.trim()) return '0';
  // eslint-disable-next-line no-new-func
  const fn = new Function(`"use strict"; return (${cleaned});`);
  const val = fn();
  if (typeof val !== 'number' || !Number.isFinite(val)) {
    throw new Error('Math Error');
  }
  return Number(val.toPrecision(10)).toString();
}

export default function FinancialCalculator({ open, onClose, sessionId, allowCalculator = true, allowScratchpad = true }) {
  const defaultTab = allowCalculator ? 'calc' : 'scratchpad';
  const [tab, setTab] = useState(defaultTab);
  const [display, setDisplay] = useState('0');
  const [expression, setExpression] = useState('');
  const [memory, setMemory] = useState(0);
  const [history, setHistory] = useState([]);

  // Finance Quick-Helpers state
  const [npvRate, setNpvRate] = useState('10');
  const [npvInitial, setNpvInitial] = useState('100000');
  const [npvFlows, setNpvFlows] = useState('35000, 42000, 48000, 52000');

  const [pmtPrincipal, setPmtPrincipal] = useState('250000');
  const [pmtRate, setPmtRate] = useState('6.5');
  const [pmtPeriods, setPmtPeriods] = useState('60');

  const [cagrStart, setCagrStart] = useState('120');
  const [cagrEnd, setCagrEnd] = useState('195');
  const [cagrYears, setCagrYears] = useState('5');

  const storageKey = `veritas_scratchpad_${sessionId || 'general'}`;
  const [notes, setNotes] = useState(() => {
    try {
      return localStorage.getItem(storageKey) || '';
    } catch {
      return '';
    }
  });

  useEffect(() => {
    try {
      localStorage.setItem(storageKey, notes);
    } catch {
      // ignore storage quota
    }
  }, [notes, storageKey]);

  if (!open) return null;

  const appendChar = (ch) => {
    setDisplay((prev) => {
      if (prev === 'Error') return ch;
      if (prev === '0' && !['.', '+', '-', '*', '/', '^'].includes(ch)) return ch;
      return prev + ch;
    });
  };

  const handleEquals = () => {
    try {
      const result = safeEvaluate(display);
      setExpression(`${display} =`);
      setHistory((prev) => [`${display} = ${result}`, ...prev].slice(0, 6));
      setDisplay(result);
    } catch {
      setDisplay('Error');
    }
  };

  const applyUnary = (fn, label) => {
    try {
      const current = parseFloat(safeEvaluate(display));
      const res = fn(current);
      if (!Number.isFinite(res)) throw new Error('Math Error');
      const formatted = Number(res.toPrecision(10)).toString();
      setExpression(`${label}(${current})`);
      setDisplay(formatted);
    } catch {
      setDisplay('Error');
    }
  };

  // Financial Formulas
  const computeNpv = () => {
    const r = parseFloat(npvRate) / 100;
    const init = parseFloat(npvInitial) || 0;
    const flows = npvFlows
      .split(',')
      .map((s) => parseFloat(s.trim()))
      .filter((n) => !Number.isNaN(n));
    if (Number.isNaN(r)) return null;
    const pv = flows.reduce((acc, cf, idx) => acc + cf / Math.pow(1 + r, idx + 1), 0);
    return pv - init;
  };

  const computePmt = () => {
    const P = parseFloat(pmtPrincipal);
    const annual = parseFloat(pmtRate) / 100;
    const n = parseFloat(pmtPeriods);
    if ([P, annual, n].some((x) => Number.isNaN(x)) || n <= 0) return null;
    const r = annual / 12;
    if (r === 0) return P / n;
    return (P * r * Math.pow(1 + r, n)) / (Math.pow(1 + r, n) - 1);
  };

  const computeCagr = () => {
    const s = parseFloat(cagrStart);
    const e = parseFloat(cagrEnd);
    const y = parseFloat(cagrYears);
    if ([s, e, y].some((x) => Number.isNaN(x)) || s <= 0 || e <= 0 || y <= 0) return null;
    return (Math.pow(e / s, 1 / y) - 1) * 100;
  };

  const npvResult = computeNpv();
  const pmtResult = computePmt();
  const cagrResult = computeCagr();

  return (
    <div className="drawer-backdrop" role="dialog" aria-modal="true" aria-label="Permitted MBA Calculator and Exam Scratchpad">
      <div className="drawer-panel">
        <div className="drawer-header">
          <div>
            <h3 style={{ fontSize: '1.05rem' }}>MBA Assessment Tools</h3>
            <p className="text-xs text-muted">Institutional Permitted Calculator &amp; Scratchpad</p>
          </div>
          <button type="button" className="btn btn--ghost btn--sm" onClick={onClose} aria-label="Close tools drawer">
            <X size={18} />
          </button>
        </div>

        <div style={{ padding: '0 20px', borderBottom: '1px solid var(--border-hairline)', display: 'flex', gap: '4px' }}>
          {allowCalculator && (
            <>
              <button
                type="button"
                className={`tab-btn ${tab === 'calc' ? 'tab-btn--active' : ''}`}
                onClick={() => setTab('calc')}
              >
                <Calculator size={14} /> Keypad
              </button>
              <button
                type="button"
                className={`tab-btn ${tab === 'finance' ? 'tab-btn--active' : ''}`}
                onClick={() => setTab('finance')}
              >
                <TrendingUp size={14} /> Finance (NPV/PMT)
              </button>
            </>
          )}
          {allowScratchpad && (
            <button
              type="button"
              className={`tab-btn ${tab === 'scratchpad' ? 'tab-btn--active' : ''}`}
              onClick={() => setTab('scratchpad')}
            >
              <FileText size={14} /> Scratchpad
            </button>
          )}
        </div>

        <div className="drawer-body">
          {tab === 'calc' && allowCalculator && (
            <div className="stack-md">
              <div className="calc-screen" aria-live="polite">
                <div className="calc-expr">{expression || (memory !== 0 ? `M = ${memory}` : 'READY')}</div>
                <div className="calc-val">{display}</div>
              </div>

              <div className="row-between">
                <span className="text-xs mono text-muted">MEM: {memory}</span>
                <div className="row" style={{ gap: '6px' }}>
                  <button
                    type="button"
                    className="btn btn--secondary btn--sm"
                    onClick={() => {
                      const val = parseFloat(display);
                      if (!Number.isNaN(val)) setMemory((m) => Number((m + val).toPrecision(10)));
                    }}
                  >
                    M+
                  </button>
                  <button
                    type="button"
                    className="btn btn--secondary btn--sm"
                    onClick={() => setDisplay(String(memory))}
                  >
                    MR
                  </button>
                  <button type="button" className="btn btn--secondary btn--sm" onClick={() => setMemory(0)}>
                    MC
                  </button>
                </div>
              </div>

              <div className="calc-keypad">
                <button type="button" className="calc-key calc-key--op" onClick={() => { setDisplay('0'); setExpression(''); }}>
                  AC
                </button>
                <button
                  type="button"
                  className="calc-key calc-key--op"
                  onClick={() => setDisplay((d) => (d.length > 1 ? d.slice(0, -1) : '0'))}
                  aria-label="Backspace"
                >
                  <Delete size={15} />
                </button>
                <button type="button" className="calc-key calc-key--op" onClick={() => appendChar('(')}>
                  (
                </button>
                <button type="button" className="calc-key calc-key--op" onClick={() => appendChar(')')}>
                  )
                </button>

                <button type="button" className="calc-key calc-key--op" onClick={() => applyUnary(Math.sqrt, '√')}>
                  √x
                </button>
                <button type="button" className="calc-key calc-key--op" onClick={() => applyUnary(Math.log, 'ln')}>
                  ln
                </button>
                <button type="button" className="calc-key calc-key--op" onClick={() => appendChar('^')}>
                  x^y
                </button>
                <button type="button" className="calc-key calc-key--op" onClick={() => appendChar('/')}>
                  ÷
                </button>

                {['7', '8', '9'].map((n) => (
                  <button key={n} type="button" className="calc-key" onClick={() => appendChar(n)}>{n}</button>
                ))}
                <button type="button" className="calc-key calc-key--op" onClick={() => appendChar('*')}>
                  ×
                </button>

                {['4', '5', '6'].map((n) => (
                  <button key={n} type="button" className="calc-key" onClick={() => appendChar(n)}>{n}</button>
                ))}
                <button type="button" className="calc-key calc-key--op" onClick={() => appendChar('-')}>
                  −
                </button>

                {['1', '2', '3'].map((n) => (
                  <button key={n} type="button" className="calc-key" onClick={() => appendChar(n)}>{n}</button>
                ))}
                <button type="button" className="calc-key calc-key--op" onClick={() => appendChar('+')}>
                  +
                </button>

                <button type="button" className="calc-key" onClick={() => applyUnary((x) => -x, 'neg')}>
                  +/−
                </button>
                <button type="button" className="calc-key" onClick={() => appendChar('0')}>0</button>
                <button type="button" className="calc-key" onClick={() => appendChar('.')}>.</button>
                <button type="button" className="calc-key calc-key--eq" onClick={handleEquals}>
                  =
                </button>
              </div>

              {history.length > 0 && (
                <div className="stack-sm" style={{ marginTop: '8px' }}>
                  <span className="form-label">Calculation Tape</span>
                  <div className="surface-panel--linen" style={{ padding: '10px 12px' }}>
                    {history.map((item, idx) => (
                      <div key={idx} className="mono text-xs" style={{ padding: '2px 0' }}>
                        {item}
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}

          {tab === 'finance' && allowCalculator && (
            <div className="stack-md">
              <div className="surface-panel--linen stack-sm">
                <h4>Net Present Value (NPV)</h4>
                <div className="grid-2" style={{ gap: '10px' }}>
                  <div className="form-group">
                    <label className="form-label" htmlFor="npv-rate">Discount Rate (%)</label>
                    <input id="npv-rate" className="input mono" value={npvRate} onChange={(e) => setNpvRate(e.target.value)} />
                  </div>
                  <div className="form-group">
                    <label className="form-label" htmlFor="npv-init">Initial Outlay ($)</label>
                    <input id="npv-init" className="input mono" value={npvInitial} onChange={(e) => setNpvInitial(e.target.value)} />
                  </div>
                </div>
                <div className="form-group">
                  <label className="form-label" htmlFor="npv-flows">Cash Flows (comma-separated, Yr 1..N)</label>
                  <input id="npv-flows" className="input mono" value={npvFlows} onChange={(e) => setNpvFlows(e.target.value)} />
                </div>
                <div className="row-between" style={{ paddingTop: '4px' }}>
                  <span className="text-xs text-muted">Computed NPV:</span>
                  <strong className="mono" style={{ color: npvResult >= 0 ? 'var(--status-clear)' : 'var(--status-high)' }}>
                    {npvResult !== null ? `$${npvResult.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}` : '—'}
                  </strong>
                </div>
              </div>

              <div className="surface-panel--linen stack-sm">
                <h4>Monthly Loan / Bond Payment (PMT)</h4>
                <div className="grid-3" style={{ gap: '8px' }}>
                  <div className="form-group">
                    <label className="form-label" htmlFor="pmt-p">Principal ($)</label>
                    <input id="pmt-p" className="input mono" value={pmtPrincipal} onChange={(e) => setPmtPrincipal(e.target.value)} />
                  </div>
                  <div className="form-group">
                    <label className="form-label" htmlFor="pmt-r">APR (%)</label>
                    <input id="pmt-r" className="input mono" value={pmtRate} onChange={(e) => setPmtRate(e.target.value)} />
                  </div>
                  <div className="form-group">
                    <label className="form-label" htmlFor="pmt-n">Months</label>
                    <input id="pmt-n" className="input mono" value={pmtPeriods} onChange={(e) => setPmtPeriods(e.target.value)} />
                  </div>
                </div>
                <div className="row-between" style={{ paddingTop: '4px' }}>
                  <span className="text-xs text-muted">Monthly Payment:</span>
                  <strong className="mono">
                    {pmtResult !== null ? `$${pmtResult.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}/mo` : '—'}
                  </strong>
                </div>
              </div>

              <div className="surface-panel--linen stack-sm">
                <h4>Compound Annual Growth Rate (CAGR)</h4>
                <div className="grid-3" style={{ gap: '8px' }}>
                  <div className="form-group">
                    <label className="form-label" htmlFor="cagr-s">Start</label>
                    <input id="cagr-s" className="input mono" value={cagrStart} onChange={(e) => setCagrStart(e.target.value)} />
                  </div>
                  <div className="form-group">
                    <label className="form-label" htmlFor="cagr-e">Ending</label>
                    <input id="cagr-e" className="input mono" value={cagrEnd} onChange={(e) => setCagrEnd(e.target.value)} />
                  </div>
                  <div className="form-group">
                    <label className="form-label" htmlFor="cagr-y">Years</label>
                    <input id="cagr-y" className="input mono" value={cagrYears} onChange={(e) => setCagrYears(e.target.value)} />
                  </div>
                </div>
                <div className="row-between" style={{ paddingTop: '4px' }}>
                  <span className="text-xs text-muted">CAGR:</span>
                  <strong className="mono">
                    {cagrResult !== null ? `${cagrResult.toFixed(2)}%` : '—'}
                  </strong>
                </div>
              </div>
            </div>
          )}

          {tab === 'scratchpad' && allowScratchpad && (
            <div className="stack-md" style={{ height: '100%' }}>
              <p className="text-xs text-muted">
                Use this institutional scratchpad for quantitative workings, WACC derivations, or case outlines. Notes stay strictly inside your exam browser.
              </p>
              <textarea
                className="textarea mono"
                style={{ minHeight: '340px', fontSize: '0.84rem' }}
                placeholder="Type calculations, formulas, or case analysis notes..."
                value={notes}
                onChange={(e) => setNotes(e.target.value)}
                aria-label="Exam scratchpad notes"
              />
              <div className="row-between">
                <span className="text-xs mono text-muted">{notes.length} characters saved locally</span>
                <button type="button" className="btn btn--secondary btn--sm" onClick={() => setNotes('')}>
                  <Trash2 size={13} /> Clear Notes
                </button>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
