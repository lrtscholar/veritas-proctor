import React, { useState, useEffect, useMemo, useRef, useCallback } from 'react';
import {
  Table2,
  FunctionSquare,
  HelpCircle,
  AlertTriangle,
  CheckCircle2,
  RotateCcw,
} from 'lucide-react';

/* ============================================================================
 * Pure-JS Safe Excel Formula Engine (Zero eval / Zero new Function)
 * Supports:
 *   - Cell references: B1, C2, D4, $B$1 (Col A = Metric label, Col B = colIdx 0,
 *     Col C = colIdx 1, Col D = colIdx 2; Row 1 = rows[0], Row 2 = rows[1], ...)
 *   - Functions: SUM, AVERAGE (AVG), MIN, MAX, NPV(rate, cf...), ROUND, ABS, SQRT, COUNT
 *   - Operators: +, -, *, /, ^, unary +/-, postfix %, parentheses
 *   - Ranges: B4:D4, B1:B5, B1:D3
 *   - Cycle detection (#CYCLE!) & Excel-style errors (#REF!, #DIV/0!, #NAME?, #VALUE!, #NUM!, #ERROR!)
 * ============================================================================ */

class FormulaError extends Error {
  constructor(code, detail = '') {
    super(detail || code);
    this.name = 'FormulaError';
    this.code = code;
  }
}

export function dataColToExcelLetter(colIdx) {
  // Column A (1) is Metric label; data colIdx 0 -> B (2), 1 -> C (3), ...
  let n = Number(colIdx) + 2;
  if (!Number.isFinite(n) || n < 1) return '?';
  let out = '';
  while (n > 0) {
    const rem = (n - 1) % 26;
    out = String.fromCharCode(65 + rem) + out;
    n = Math.floor((n - 1) / 26);
  }
  return out;
}

export function excelLetterToDataCol(letters) {
  const upper = String(letters || '').toUpperCase();
  if (!upper || !/^[A-Z]+$/.test(upper)) return -1;
  let colNum = 0;
  for (let i = 0; i < upper.length; i += 1) {
    colNum = colNum * 26 + (upper.charCodeAt(i) - 64);
  }
  // A=1 (Metric label -> -1), B=2 -> 0, C=3 -> 1, D=4 -> 2
  return colNum - 2;
}

export function isCellEditable(row, colIdx) {
  if (!row) return false;
  if (Array.isArray(row.editable)) {
    return Boolean(row.editable[colIdx]);
  }
  const rawCell = Array.isArray(row.cells) ? row.cells[colIdx] : row.cells?.[colIdx];
  if (rawCell === null) {
    return false;
  }
  if (typeof row.editable === 'boolean') {
    return row.editable;
  }
  if (rawCell && typeof rawCell === 'object' && 'editable' in rawCell) {
    return Boolean(rawCell.editable);
  }
  return false;
}

export function getSpecDefaultRawValue(row, colIdx) {
  if (!row) return '';
  const rawCell = Array.isArray(row.cells) ? row.cells[colIdx] : row.cells?.[colIdx];
  const val =
    rawCell && typeof rawCell === 'object' && 'value' in rawCell ? rawCell.value : rawCell;
  if (val === null || val === undefined) return '';
  return String(val);
}

function parseNumericLiteral(raw) {
  const trimmed = String(raw ?? '').trim();
  if (trimmed === '') return { kind: 'empty', value: null };

  // Support accounting parentheses e.g. ($12.50) -> -12.50
  let s = trimmed;
  let negative = false;
  if (s.startsWith('(') && s.endsWith(')')) {
    negative = true;
    s = s.slice(1, -1).trim();
  }

  let isPercent = false;
  if (s.endsWith('%')) {
    isPercent = true;
    s = s.slice(0, -1).trim();
  }

  // Strip optional leading currency symbol & thousands commas
  s = s.replace(/^\$/, '').replace(/,/g, '').trim();
  if (s === '') return { kind: 'text', value: trimmed };

  if (!/^[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?$/.test(s)) {
    return { kind: 'text', value: trimmed };
  }

  let num = Number(s);
  if (!Number.isFinite(num)) {
    return { kind: 'text', value: trimmed };
  }
  if (negative) num = -num;
  if (isPercent) num /= 100;
  return { kind: 'number', value: num };
}

function tokenizeFormula(src) {
  const tokens = [];
  let i = 0;
  const len = src.length;

  while (i < len) {
    const ch = src[i];
    if (/\s/.test(ch)) {
      i += 1;
      continue;
    }

    // Number literal
    if (/[0-9]/.test(ch) || (ch === '.' && i + 1 < len && /[0-9]/.test(src[i + 1]))) {
      let start = i;
      while (i < len && /[0-9.]/.test(src[i])) i += 1;
      if (i < len && (src[i] === 'e' || src[i] === 'E')) {
        const expStart = i;
        i += 1;
        if (i < len && (src[i] === '+' || src[i] === '-')) i += 1;
        let hasDigits = false;
        while (i < len && /[0-9]/.test(src[i])) {
          hasDigits = true;
          i += 1;
        }
        if (!hasDigits) {
          i = expStart;
        }
      }
      const numStr = src.slice(start, i);
      const parsed = Number(numStr);
      if (!Number.isFinite(parsed)) {
        throw new FormulaError('#ERROR!', `Invalid number "${numStr}"`);
      }
      tokens.push({ type: 'NUMBER', value: parsed });
      continue;
    }

    // Identifier: function name or cell reference (supports $B$1)
    if (/[A-Za-z_$]/.test(ch)) {
      const start = i;
      while (i < len && /[A-Za-z0-9_$]/.test(src[i])) i += 1;
      const ident = src.slice(start, i);
      tokens.push({ type: 'IDENT', value: ident });
      continue;
    }

    if ('+-*/^(),:%'.includes(ch)) {
      tokens.push({ type: ch, value: ch });
      i += 1;
      continue;
    }

    throw new FormulaError('#ERROR!', `Unexpected character "${ch}"`);
  }

  tokens.push({ type: 'EOF', value: null });
  return tokens;
}

const CELL_REF_REGEX = /^\$?([A-Za-z]+)\$?(\d+)$/;

function parseCellRefToken(ident) {
  const match = CELL_REF_REGEX.exec(String(ident || ''));
  if (!match) return null;
  const colIdx = excelLetterToDataCol(match[1]);
  const rowNum = Number(match[2]);
  if (!Number.isInteger(rowNum) || rowNum < 1 || colIdx < 0) {
    return { invalid: true, colIdx, rowIdx: rowNum - 1 };
  }
  return { invalid: false, colIdx, rowIdx: rowNum - 1 };
}

function evaluateFormulaAST(formulaBody, resolveCellAt) {
  const tokens = tokenizeFormula(formulaBody);
  let pos = 0;

  const peek = (offset = 0) => tokens[pos + offset] || { type: 'EOF', value: null };
  const consume = (expectedType) => {
    const tok = peek();
    if (expectedType && tok.type !== expectedType) {
      throw new FormulaError('#ERROR!', `Expected "${expectedType}"`);
    }
    pos += 1;
    return tok;
  };

  function resolveSingleCell(ident) {
    const ref = parseCellRefToken(ident);
    if (!ref || ref.invalid) {
      throw new FormulaError('#REF!', `Invalid cell reference "${ident}"`);
    }
    const cellRes = resolveCellAt(ref.rowIdx, ref.colIdx);
    if (cellRes.error) {
      throw new FormulaError(cellRes.error);
    }
    if (cellRes.kind === 'empty') {
      return 0;
    }
    if (cellRes.kind !== 'number' || !Number.isFinite(cellRes.value)) {
      throw new FormulaError('#VALUE!', `Non-numeric value at ${ident}`);
    }
    return cellRes.value;
  }

  function resolveRangeEntries(startIdent, endIdent) {
    const startRef = parseCellRefToken(startIdent);
    const endRef = parseCellRefToken(endIdent);
    if (!startRef || startRef.invalid || !endRef || endRef.invalid) {
      throw new FormulaError('#REF!', `Invalid range "${startIdent}:${endIdent}"`);
    }
    const rMin = Math.min(startRef.rowIdx, endRef.rowIdx);
    const rMax = Math.max(startRef.rowIdx, endRef.rowIdx);
    const cMin = Math.min(startRef.colIdx, endRef.colIdx);
    const cMax = Math.max(startRef.colIdx, endRef.colIdx);
    const entries = [];
    for (let r = rMin; r <= rMax; r += 1) {
      for (let c = cMin; c <= cMax; c += 1) {
        const res = resolveCellAt(r, c);
        if (res.error) {
          throw new FormulaError(res.error);
        }
        entries.push(res);
      }
    }
    return entries;
  }

  function parseExpression() {
    return parseAddSub();
  }

  function parseAddSub() {
    let left = parseMulDiv();
    while (peek().type === '+' || peek().type === '-') {
      const op = consume().type;
      const right = parseMulDiv();
      left = op === '+' ? left + right : left - right;
    }
    return left;
  }

  function parseMulDiv() {
    let left = parsePower();
    while (peek().type === '*' || peek().type === '/') {
      const op = consume().type;
      const right = parsePower();
      if (op === '/') {
        if (right === 0) throw new FormulaError('#DIV/0!', 'Division by zero');
        left /= right;
      } else {
        left *= right;
      }
    }
    return left;
  }

  function parsePower() {
    let base = parseUnary();
    if (peek().type === '^') {
      consume('^');
      const exp = parsePower();
      const res = Math.pow(base, exp);
      if (!Number.isFinite(res)) throw new FormulaError('#NUM!');
      return res;
    }
    return base;
  }

  function parseUnary() {
    if (peek().type === '+') {
      consume('+');
      return parseUnary();
    }
    if (peek().type === '-') {
      consume('-');
      return -parseUnary();
    }
    return parsePostfix();
  }

  function parsePostfix() {
    let val = parsePrimary();
    while (peek().type === '%') {
      consume('%');
      val /= 100;
    }
    return val;
  }

  function parseFunctionArgs() {
    const args = [];
    if (peek().type === ')') return args;

    while (true) {
      // Check if this argument is a cell range: IDENT ':' IDENT
      if (
        peek(0).type === 'IDENT' &&
        peek(1).type === ':' &&
        peek(2).type === 'IDENT'
      ) {
        const startTok = consume('IDENT');
        consume(':');
        const endTok = consume('IDENT');
        args.push({
          isRange: true,
          entries: resolveRangeEntries(startTok.value, endTok.value),
        });
      } else {
        const val = parseExpression();
        args.push({
          isRange: false,
          value: val,
        });
      }

      if (peek().type === ',') {
        consume(',');
      } else {
        break;
      }
    }
    return args;
  }

  function evaluateFunction(rawName, args) {
    const fn = String(rawName || '').toUpperCase();

    const flattenNumericOnly = (argList) => {
      const nums = [];
      for (const a of argList) {
        if (a.isRange) {
          for (const e of a.entries) {
            if (e.kind === 'number' && Number.isFinite(e.value)) {
              nums.push(e.value);
            } else if (e.kind === 'text') {
              // Excel aggregate functions ignore text inside ranges
            }
          }
        } else if (Number.isFinite(a.value)) {
          nums.push(a.value);
        }
      }
      return nums;
    };

    const flattenPositionalCashFlows = (argList) => {
      const flows = [];
      for (const a of argList) {
        if (a.isRange) {
          for (const e of a.entries) {
            if (e.kind === 'number' && Number.isFinite(e.value)) {
              flows.push(e.value);
            } else if (e.kind === 'empty') {
              flows.push(0);
            } else {
              throw new FormulaError('#VALUE!');
            }
          }
        } else {
          flows.push(a.value);
        }
      }
      return flows;
    };

    if (fn === 'SUM') {
      const nums = flattenNumericOnly(args);
      return nums.reduce((acc, v) => acc + v, 0);
    }

    if (fn === 'AVERAGE' || fn === 'AVG') {
      const nums = flattenNumericOnly(args);
      if (nums.length === 0) throw new FormulaError('#DIV/0!', 'No numeric values for AVERAGE');
      return nums.reduce((acc, v) => acc + v, 0) / nums.length;
    }

    if (fn === 'MIN') {
      const nums = flattenNumericOnly(args);
      if (nums.length === 0) return 0;
      return Math.min(...nums);
    }

    if (fn === 'MAX') {
      const nums = flattenNumericOnly(args);
      if (nums.length === 0) return 0;
      return Math.max(...nums);
    }

    if (fn === 'COUNT') {
      return flattenNumericOnly(args).length;
    }

    if (fn === 'NPV') {
      if (args.length < 2) {
        throw new FormulaError('#ERROR!', 'NPV requires rate and at least one cash flow');
      }
      if (args[0].isRange) {
        throw new FormulaError('#VALUE!', 'NPV rate must be a single numeric value');
      }
      const rate = args[0].value;
      if (!Number.isFinite(rate) || rate <= -1) {
        throw new FormulaError('#NUM!', 'Invalid discount rate for NPV');
      }
      const flows = flattenPositionalCashFlows(args.slice(1));
      let total = 0;
      for (let t = 0; t < flows.length; t += 1) {
        total += flows[t] / Math.pow(1 + rate, t + 1);
      }
      return total;
    }

    if (fn === 'ROUND') {
      if (args.length < 1 || args.length > 2 || args[0].isRange) {
        throw new FormulaError('#ERROR!', 'ROUND(value, [digits])');
      }
      const digits = args[1] && !args[1].isRange ? Math.round(args[1].value) : 0;
      const factor = Math.pow(10, digits);
      return Math.round((args[0].value + Number.EPSILON) * factor) / factor;
    }

    if (fn === 'ABS') {
      if (args.length !== 1 || args[0].isRange) throw new FormulaError('#ERROR!', 'ABS(value)');
      return Math.abs(args[0].value);
    }

    if (fn === 'SQRT') {
      if (args.length !== 1 || args[0].isRange) throw new FormulaError('#ERROR!', 'SQRT(value)');
      if (args[0].value < 0) throw new FormulaError('#NUM!');
      return Math.sqrt(args[0].value);
    }

    throw new FormulaError('#NAME?', `Unsupported function "${fn}"`);
  }

  function parsePrimary() {
    const tok = peek();
    if (tok.type === 'NUMBER') {
      consume('NUMBER');
      return tok.value;
    }
    if (tok.type === '(') {
      consume('(');
      const val = parseExpression();
      consume(')');
      return val;
    }
    if (tok.type === 'IDENT') {
      const identTok = consume('IDENT');
      if (peek().type === '(') {
        consume('(');
        const args = parseFunctionArgs();
        consume(')');
        return evaluateFunction(identTok.value, args);
      }
      return resolveSingleCell(identTok.value);
    }
    throw new FormulaError('#ERROR!', `Unexpected token "${tok.value ?? tok.type}"`);
  }

  const result = parseExpression();
  if (peek().type !== 'EOF') {
    throw new FormulaError('#ERROR!', `Unexpected trailing token "${peek().value}"`);
  }
  if (!Number.isFinite(result)) {
    throw new FormulaError('#NUM!');
  }
  return result;
}

/**
 * Evaluates an entire MBA financial modeling spreadsheet with cycle protection.
 * Returns { cellResults: Map<'rowId:colIdx', { kind, value, error, raw, isFormula }>, computedValues: { [key]: number } }
 */
export function evaluateSpreadsheet(spec, userOverrides = {}) {
  const rows = Array.isArray(spec?.rows) ? spec.rows : [];
  const dataCols = Math.max(0, (Array.isArray(spec?.columns) ? spec.columns.length : 1) - 1);

  const rawByKey = new Map();
  for (let r = 0; r < rows.length; r += 1) {
    const row = rows[r];
    for (let c = 0; c < dataCols; c += 1) {
      const key = `${row.id}:${c}`;
      const hasOverride =
        userOverrides &&
        Object.prototype.hasOwnProperty.call(userOverrides, key) &&
        userOverrides[key] !== undefined &&
        userOverrides[key] !== null;
      const raw = hasOverride ? String(userOverrides[key]) : getSpecDefaultRawValue(row, c);
      rawByKey.set(key, raw);
    }
  }

  const memo = new Map();
  const visiting = new Set();

  function evaluateCell(rowIdx, colIdx) {
    if (rowIdx < 0 || rowIdx >= rows.length || colIdx < 0 || colIdx >= dataCols) {
      return { kind: 'error', value: null, error: '#REF!', raw: '', isFormula: false };
    }
    const row = rows[rowIdx];
    const key = `${row.id}:${colIdx}`;

    if (memo.has(key)) {
      return memo.get(key);
    }
    if (visiting.has(key)) {
      return {
        kind: 'error',
        value: null,
        error: '#CYCLE!',
        raw: rawByKey.get(key) || '',
        isFormula: true,
      };
    }

    const raw = rawByKey.get(key) ?? '';
    const trimmed = String(raw).trim();

    if (trimmed === '') {
      const res = { kind: 'empty', value: null, error: null, raw, isFormula: false };
      memo.set(key, res);
      return res;
    }

    if (trimmed.startsWith('=')) {
      visiting.add(key);
      let res;
      try {
        const body = trimmed.slice(1).trim();
        if (!body) {
          throw new FormulaError('#ERROR!', 'Empty formula');
        }
        const numericVal = evaluateFormulaAST(body, evaluateCell);
        res = {
          kind: 'number',
          value: numericVal,
          error: null,
          raw,
          isFormula: true,
        };
      } catch (err) {
        const code = err instanceof FormulaError ? err.code : '#ERROR!';
        res = {
          kind: 'error',
          value: null,
          error: code,
          raw,
          isFormula: true,
        };
      } finally {
        visiting.delete(key);
      }
      memo.set(key, res);
      return res;
    }

    const literal = parseNumericLiteral(trimmed);
    const res = {
      kind: literal.kind,
      value: literal.value,
      error: null,
      raw,
      isFormula: false,
    };
    memo.set(key, res);
    return res;
  }

  const computedValues = {};
  for (let r = 0; r < rows.length; r += 1) {
    const row = rows[r];
    for (let c = 0; c < dataCols; c += 1) {
      const key = `${row.id}:${c}`;
      const res = evaluateCell(r, c);
      if (res.kind === 'number' && Number.isFinite(res.value)) {
        computedValues[key] = Number(res.value.toFixed(6));
      }
    }
  }

  return { cellResults: memo, computedValues, rawByKey };
}

export function formatSpreadsheetValue(val, format, spec = {}, row = {}) {
  if (val === null || val === undefined || !Number.isFinite(Number(val))) return '';
  const num = Number(val);
  const fmt = String(format || row?.format || 'number').toLowerCase();
  const isNegative = num < 0;
  const absNum = Math.abs(num);

  const specIndicatesMillions =
    /\$m|millions|in millions/i.test(String(spec?.unit || '')) ||
    /\$m|millions/i.test(String(spec?.title || '')) ||
    /\$m|millions/i.test(String(row?.label || ''));

  if (fmt === 'currency_m' || fmt === '$m' || fmt === 'millions' || (fmt === 'currency' && specIndicatesMillions)) {
    const formatted = `$${absNum.toLocaleString('en-US', {
      minimumFractionDigits: 2,
      maximumFractionDigits: 2,
    })}M`;
    return isNegative ? `-${formatted}` : formatted;
  }

  if (fmt === 'currency' || fmt === 'usd' || fmt === '$') {
    const formatted = `$${absNum.toLocaleString('en-US', {
      minimumFractionDigits: 2,
      maximumFractionDigits: 2,
    })}`;
    return isNegative ? `-${formatted}` : formatted;
  }

  if (fmt === 'percent' || fmt === 'pct' || fmt === '%') {
    return `${(num * 100).toFixed(1)}%`;
  }

  if (fmt === 'integer' || fmt === 'int') {
    return Math.round(num).toLocaleString('en-US');
  }

  if (fmt === 'multiple' || fmt === 'x') {
    return `${num.toFixed(2)}x`;
  }

  return num.toLocaleString('en-US', {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  });
}

function findFirstEditableCell(rows, dataCols) {
  for (let r = 0; r < rows.length; r += 1) {
    for (let c = 0; c < dataCols; c += 1) {
      if (isCellEditable(rows[r], c)) {
        return { rowIdx: r, colIdx: c, key: `${rows[r].id}:${c}` };
      }
    }
  }
  if (rows.length > 0 && dataCols > 0) {
    return { rowIdx: 0, colIdx: 0, key: `${rows[0].id}:0` };
  }
  return null;
}

export default function SpreadsheetQuestion({
  question,
  value,
  onChange,
  disabled = false,
}) {
  const spec = question?.spreadsheetSpec || {};
  const columns = Array.isArray(spec.columns) && spec.columns.length > 1
    ? spec.columns
    : ['Metric', 'Year 1', 'Year 2', 'Year 3'];
  const dataCols = columns.length - 1;
  const rows = Array.isArray(spec.rows) ? spec.rows : [];

  const extractSavedCells = useCallback((val) => {
    if (!val || typeof val !== 'object') return {};
    const raw = val.spreadsheetCells || val.cells || {};
    if (!raw || typeof raw !== 'object') return {};
    const cleaned = {};
    for (const [k, v] of Object.entries(raw)) {
      if (v !== undefined && v !== null) {
        cleaned[k] = String(v);
      }
    }
    return cleaned;
  }, []);

  const [userCells, setUserCells] = useState(() => extractSavedCells(value));
  const [activeCell, setActiveCell] = useState(() => findFirstEditableCell(rows, dataCols));
  const [editingKey, setEditingKey] = useState(null);
  const [showLegend, setShowLegend] = useState(false);

  const cellInputRefs = useRef({});
  const lastQuestionIdRef = useRef(question?.id);
  const userCellsRef = useRef(userCells);
  userCellsRef.current = userCells;

  // Reset local cells cleanly when switching questions
  useEffect(() => {
    if (lastQuestionIdRef.current !== question?.id) {
      lastQuestionIdRef.current = question?.id;
      const restored = extractSavedCells(value);
      setUserCells(restored);
      setActiveCell(findFirstEditableCell(rows, dataCols));
      setEditingKey(null);
    }
  }, [question?.id, value, rows, dataCols, extractSavedCells]);

  // Also hydrate if saved answers arrive asynchronously on initial mount
  useEffect(() => {
    const incoming = extractSavedCells(value);
    if (
      Object.keys(userCellsRef.current).length === 0 &&
      Object.keys(incoming).length > 0
    ) {
      setUserCells(incoming);
    }
  }, [value, extractSavedCells]);

  const evaluation = useMemo(
    () => evaluateSpreadsheet(spec, userCells),
    [spec, userCells]
  );

  // Count editable cells & filled editable cells for progress badge
  const { totalEditable, filledEditable, errorCount } = useMemo(() => {
    let total = 0;
    let filled = 0;
    let errs = 0;
    for (let r = 0; r < rows.length; r += 1) {
      for (let c = 0; c < dataCols; c += 1) {
        const key = `${rows[r].id}:${c}`;
        const cellRes = evaluation.cellResults.get(key);
        if (cellRes?.error) errs += 1;
        if (isCellEditable(rows[r], c)) {
          total += 1;
          const raw = evaluation.rawByKey.get(key) ?? '';
          if (String(raw).trim() !== '') filled += 1;
        }
      }
    }
    return { totalEditable: total, filledEditable: filled, errorCount: errs };
  }, [rows, dataCols, evaluation]);

  const buildEmissionPayload = useCallback(
    (nextUserCells) => {
      const evalPass = evaluateSpreadsheet(spec, nextUserCells);
      const spreadsheetCells = {};
      for (let r = 0; r < rows.length; r += 1) {
        const row = rows[r];
        for (let c = 0; c < dataCols; c += 1) {
          const key = `${row.id}:${c}`;
          if (isCellEditable(row, c) || Object.prototype.hasOwnProperty.call(nextUserCells, key)) {
            const rawVal = evalPass.rawByKey.get(key) ?? '';
            if (String(rawVal).trim() !== '' || Object.prototype.hasOwnProperty.call(nextUserCells, key)) {
              spreadsheetCells[key] = rawVal;
            }
          }
        }
      }
      return {
        spreadsheetCells,
        computedValues: evalPass.computedValues,
      };
    },
    [spec, rows, dataCols]
  );

  const handleCellRawChange = useCallback(
    (key, rawValue) => {
      if (disabled) return;
      const nextCells = { ...userCellsRef.current, [key]: rawValue };
      setUserCells(nextCells);
      if (typeof onChange === 'function') {
        onChange(buildEmissionPayload(nextCells));
      }
    },
    [disabled, onChange, buildEmissionPayload]
  );

  const handleFlushBlur = useCallback(() => {
    setEditingKey(null);
    if (disabled) return;
    if (typeof onChange === 'function') {
      onChange(buildEmissionPayload(userCellsRef.current));
    }
  }, [disabled, onChange, buildEmissionPayload]);

  const handleResetEditable = () => {
    if (disabled) return;
    setUserCells({});
    if (typeof onChange === 'function') {
      onChange(buildEmissionPayload({}));
    }
  };

  const selectAndFocusCell = (rowIdx, colIdx, focusInput = false) => {
    if (rowIdx < 0 || rowIdx >= rows.length || colIdx < 0 || colIdx >= dataCols) return;
    const key = `${rows[rowIdx].id}:${colIdx}`;
    setActiveCell({ rowIdx, colIdx, key });
    if (focusInput && isCellEditable(rows[rowIdx], colIdx) && !disabled) {
      setEditingKey(key);
      setTimeout(() => {
        const el = cellInputRefs.current[key];
        if (el) el.focus();
      }, 0);
    }
  };

  const handleCellKeyDown = (e, rowIdx, colIdx) => {
    if (e.key === 'Enter') {
      e.preventDefault();
      handleFlushBlur();
      // Move down to next row (wrapping to next editable row if possible)
      for (let nextR = rowIdx + 1; nextR < rows.length; nextR += 1) {
        if (isCellEditable(rows[nextR], colIdx)) {
          selectAndFocusCell(nextR, colIdx, true);
          return;
        }
      }
      if (rowIdx + 1 < rows.length) {
        selectAndFocusCell(rowIdx + 1, colIdx, false);
      }
    } else if (e.key === 'Tab') {
      e.preventDefault();
      handleFlushBlur();
      const dir = e.shiftKey ? -1 : 1;
      let r = rowIdx;
      let c = colIdx + dir;
      while (r >= 0 && r < rows.length) {
        while (c >= 0 && c < dataCols) {
          if (isCellEditable(rows[r], c)) {
            selectAndFocusCell(r, c, true);
            return;
          }
          c += dir;
        }
        r += dir;
        c = dir > 0 ? 0 : dataCols - 1;
      }
    } else if (e.key === 'Escape') {
      e.preventDefault();
      setEditingKey(null);
      e.currentTarget.blur();
    }
  };

  // Active cell metadata for the Formula Bar
  const activeRow = activeCell ? rows[activeCell.rowIdx] : null;
  const activeColIdx = activeCell ? activeCell.colIdx : 0;
  const activeKey = activeCell ? activeCell.key : '';
  const activeExcelRef = activeCell
    ? `${dataColToExcelLetter(activeColIdx)}${activeCell.rowIdx + 1}`
    : '—';
  const activeEditable = activeRow ? isCellEditable(activeRow, activeColIdx) : false;
  const activeRawValue = activeKey ? (evaluation.rawByKey.get(activeKey) ?? '') : '';
  const activeCellResult = activeKey ? evaluation.cellResults.get(activeKey) : null;

  const hasAnyRowHints = rows.some((r) => Boolean(r.hint));

  return (
    <div className="spreadsheet-box" role="region" aria-label={spec.title || 'MBA Financial Modeling Spreadsheet'}>
      {/* Spreadsheet Header Strip */}
      <div className="spreadsheet-header">
        <div className="row-wrap" style={{ gap: '8px' }}>
          <Table2 size={16} color="var(--accent-navy)" />
          <strong className="spreadsheet-title">
            {spec.title || 'MBA Financial Modeling Grid'}
          </strong>
          {spec.unit && (
            <span className="badge badge--navy mono">{spec.unit}</span>
          )}
        </div>

        <div className="row-wrap" style={{ gap: '8px' }}>
          <span className={`badge mono ${filledEditable === totalEditable && totalEditable > 0 ? 'badge--clear' : 'badge--gold'}`}>
            {filledEditable === totalEditable && totalEditable > 0 && <CheckCircle2 size={11} />}
            {filledEditable}/{totalEditable} cells filled
          </span>
          {errorCount > 0 && (
            <span className="badge badge--high mono">
              <AlertTriangle size={11} /> {errorCount} formula error{errorCount === 1 ? '' : 's'}
            </span>
          )}
          <button
            type="button"
            className="btn btn--ghost btn--sm"
            onClick={() => setShowLegend((v) => !v)}
            aria-expanded={showLegend}
          >
            <HelpCircle size={13} />
            <span>{showLegend ? 'Hide Formula Guide' : 'Formula Guide'}</span>
          </button>
          {!disabled && Object.keys(userCells).length > 0 && (
            <button
              type="button"
              className="btn btn--ghost btn--sm"
              onClick={handleResetEditable}
              title="Clear all entered values and formulas"
            >
              <RotateCcw size={13} /> Reset
            </button>
          )}
        </div>
      </div>

      {/* Top Formula Bar */}
      <div className="spreadsheet-formula-bar">
        <div className="spreadsheet-cell-ref mono" title="Active cell coordinate">
          {activeExcelRef}
        </div>
        <div className="spreadsheet-fx-label" aria-hidden="true">
          <FunctionSquare size={14} />
          <span className="mono">fx</span>
        </div>
        <input
          type="text"
          className={`spreadsheet-formula-input mono ${!activeEditable ? 'spreadsheet-formula-input--readonly' : ''}`}
          aria-label={`Formula bar for cell ${activeExcelRef}`}
          value={activeRawValue}
          readOnly={!activeEditable || disabled}
          placeholder={
            activeEditable
              ? 'Enter value or formula (e.g. =B1*0.25, =SUM(B4:D4), =NPV(0.10, B4:D4))'
              : 'Read-only given parameter'
          }
          onChange={(e) => {
            if (activeEditable && activeKey) {
              handleCellRawChange(activeKey, e.target.value);
            }
          }}
          onBlur={handleFlushBlur}
          onKeyDown={(e) => {
            if (activeCell) {
              handleCellKeyDown(e, activeCell.rowIdx, activeCell.colIdx);
            }
          }}
        />
        <div className="spreadsheet-formula-status">
          {!activeEditable ? (
            <span className="badge mono" style={{ fontSize: '0.66rem' }}>GIVEN</span>
          ) : activeCellResult?.error ? (
            <span className="badge badge--critical mono" style={{ fontSize: '0.66rem' }}>
              {activeCellResult.error}
            </span>
          ) : activeCellResult?.isFormula && activeCellResult?.kind === 'number' ? (
            <span className="badge badge--clear mono" style={{ fontSize: '0.66rem' }}>
              = {formatSpreadsheetValue(activeCellResult.value, activeRow?.format, spec, activeRow)}
            </span>
          ) : (
            <span className="badge badge--navy mono" style={{ fontSize: '0.66rem' }}>EDITABLE</span>
          )}
        </div>
      </div>

      {/* Collapsible Formula Syntax & Hint Legend */}
      {showLegend && (
        <div className="spreadsheet-legend" role="note">
          <div className="text-xs" style={{ color: 'var(--ink-primary)', fontWeight: 600, marginBottom: '4px' }}>
            Supported Excel-Compatible Formula Engine (Safe Pure-JS Evaluator)
          </div>
          <div className="row-wrap text-xs text-muted mono" style={{ gap: '8px 16px' }}>
            <span>Refs: <strong>B1, C2, D4</strong></span>
            <span>Ops: <strong>+ - * / ^ ( ) %</strong></span>
            <span><strong>=SUM(B4:D4)</strong></span>
            <span><strong>=AVERAGE(B1:D1)</strong></span>
            <span><strong>=MIN(B4:D4)</strong> / <strong>=MAX(B4:D4)</strong></span>
            <span><strong>=NPV(0.10, B4:D4)</strong></span>
          </div>
          {activeRow?.hint && (
            <div className="text-xs" style={{ marginTop: '6px', color: 'var(--accent-navy)' }}>
              <strong>Active Row Hint ({activeRow.label}):</strong> {activeRow.hint}
            </div>
          )}
        </div>
      )}

      {/* Interactive Financial Modeling Grid */}
      <div className="spreadsheet-table-wrap">
        <table className="spreadsheet-table" role="grid" aria-label={spec.title || 'Financial Model Grid'}>
          <thead>
            <tr className="spreadsheet-col-letters-row">
              <th className="spreadsheet-corner-th" scope="col" aria-label="Row" />
              <th className="spreadsheet-letter-th mono" scope="col">A</th>
              {columns.slice(1).map((_col, cIdx) => (
                <th key={`letter-${cIdx}`} className="spreadsheet-letter-th mono" scope="col">
                  {dataColToExcelLetter(cIdx)}
                </th>
              ))}
            </tr>
            <tr>
              <th className="spreadsheet-row-num-th mono" scope="col">#</th>
              <th className="spreadsheet-metric-th" scope="col">{columns[0] || 'Metric'}</th>
              {columns.slice(1).map((colLabel, cIdx) => (
                <th key={`col-${cIdx}`} className="spreadsheet-data-th" scope="col">
                  {colLabel}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((row, rIdx) => {
              const rowHasEditable = Array.from({ length: dataCols }).some((_, cIdx) =>
                isCellEditable(row, cIdx)
              );
              return (
                <tr
                  key={row.id || rIdx}
                  className={rowHasEditable ? 'spreadsheet-row--editable' : 'spreadsheet-row--given'}
                >
                  <th className="spreadsheet-row-num mono" scope="row">
                    {rIdx + 1}
                  </th>
                  <td className="spreadsheet-metric-cell">
                    <div className="spreadsheet-metric-label">{row.label}</div>
                    {row.hint && (
                      <div className="spreadsheet-metric-hint">{row.hint}</div>
                    )}
                  </td>
                  {columns.slice(1).map((_col, cIdx) => {
                    const key = `${row.id}:${cIdx}`;
                    const editable = isCellEditable(row, cIdx);
                    const res = evaluation.cellResults.get(key) || {
                      kind: 'empty',
                      value: null,
                      error: null,
                      raw: '',
                      isFormula: false,
                    };
                    const isActive = activeKey === key;
                    const isEditing = editingKey === key && editable && !disabled;

                    let displayText = '';
                    if (res.error) {
                      displayText = res.error;
                    } else if (res.kind === 'number') {
                      displayText = formatSpreadsheetValue(res.value, row.format, spec, row);
                    } else if (res.kind === 'text') {
                      displayText = String(res.value ?? '');
                    }

                    const excelRef = `${dataColToExcelLetter(cIdx)}${rIdx + 1}`;

                    return (
                      <td
                        key={key}
                        className={[
                          'spreadsheet-cell',
                          editable ? 'spreadsheet-cell--editable' : 'spreadsheet-cell--given',
                          isActive ? 'spreadsheet-cell--active' : '',
                          res.error ? 'spreadsheet-cell--error' : '',
                        ]
                          .filter(Boolean)
                          .join(' ')}
                        onClick={() => selectAndFocusCell(rIdx, cIdx, editable)}
                        title={
                          res.error
                            ? `${excelRef}: ${res.error} (${res.raw})`
                            : res.isFormula
                            ? `${excelRef}: ${res.raw} → ${displayText}`
                            : `${excelRef}${editable ? ' (Editable)' : ' (Given)'}`
                        }
                      >
                        {editable ? (
                          <div className="spreadsheet-cell-inner">
                            {isEditing ? (
                              <input
                                ref={(el) => {
                                  cellInputRefs.current[key] = el;
                                }}
                                type="text"
                                className="spreadsheet-cell-input mono"
                                aria-label={`${row.label}, ${columns[cIdx + 1]} (${excelRef})`}
                                value={res.raw}
                                disabled={disabled}
                                onChange={(e) => handleCellRawChange(key, e.target.value)}
                                onBlur={handleFlushBlur}
                                onKeyDown={(e) => handleCellKeyDown(e, rIdx, cIdx)}
                              />
                            ) : (
                              <button
                                type="button"
                                className="spreadsheet-cell-display mono"
                                disabled={disabled}
                                aria-label={`${row.label}, ${columns[cIdx + 1]} (${excelRef}): ${displayText || 'empty'}`}
                                onFocus={() => selectAndFocusCell(rIdx, cIdx, true)}
                                onClick={(e) => {
                                  e.stopPropagation();
                                  selectAndFocusCell(rIdx, cIdx, true);
                                }}
                              >
                                {res.isFormula && !res.error && (
                                  <span className="spreadsheet-fx-dot" title={`Formula: ${res.raw}`}>
                                    fx
                                  </span>
                                )}
                                <span
                                  className={
                                    res.error
                                      ? 'spreadsheet-val--error'
                                      : displayText
                                      ? 'spreadsheet-val'
                                      : 'spreadsheet-val--placeholder'
                                  }
                                >
                                  {displayText || '—'}
                                </span>
                              </button>
                            )}
                          </div>
                        ) : (
                          <div className="spreadsheet-cell-given-val mono">
                            {res.error ? (
                              <span className="spreadsheet-val--error">{res.error}</span>
                            ) : (
                              displayText || '—'
                            )}
                          </div>
                        )}
                      </td>
                    );
                  })}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      {/* Subtle Institutional Footer Hint */}
      <div className="spreadsheet-footer text-xs text-muted">
        <span>
          <span className="spreadsheet-swatch spreadsheet-swatch--given" /> Shaded linen = Given parameter
          {' · '}
          <span className="spreadsheet-swatch spreadsheet-swatch--editable" /> Porcelain = Candidate input (accepts numeric literals or Excel formulas)
        </span>
        {!hasAnyRowHints && (
          <span className="mono">Press Enter / Tab to advance</span>
        )}
      </div>
    </div>
  );
}
