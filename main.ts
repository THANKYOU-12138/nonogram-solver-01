// Nonogram solver — entry for nonogram-solver-01-run-20261202.
// Plain JavaScript in a .ts file (Node 22 strips types; none are used).
//
// Method, in stages per puzzle:
//   1. Exact line deduction by placement DP (for each line, the placements
//      of its blocks that agree with the known cells; a cell filled in
//      every placement is forced filled, one filled in none is forced
//      empty), propagated over rows and columns to a fixed point, then
//      depth-first search branching on the most constrained unknown cell.
//   2. When that stalls: belief propagation. A weighted version of the
//      same line DP (a placement's weight is the product of its cells'
//      priors) gives exact per-line posterior marginals; messages pass
//      between each cell's row and column factors. Five runs with seeded
//      jitter fall into different attractors, so only the cells every run
//      rates beyond 0.9999 — and all agree on — are trusted as givens;
//      exact DFS then finishes the residual.
//   3. Otherwise the propagated partial grid, unknowns written empty:
//      a valid-format answer, which is all a fallback can be when a
//      puzzle is worth either 1,000 points or nothing.
//
// Safety: one wall budget covers the whole set and a timeout scores
// nothing at all, so all work is metered by a deterministic ledger in
// line-DP units (never the clock): every line computation and every
// search node charges it, stages check it before starting, and searches
// unwind when it is spent. Two executions therefore write the same
// bytes. The cap is calibrated so that even a set that spends it all
// takes well under twenty seconds on the development machine (the
// practice set takes nine), keeping a wide margin under the
// 60-second wall on a several-times slower grader.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Work ledger. Units are roughly "one cell of one line DP over one block
// boundary"; the caps are calibrated from measured runs (see NOTES.md):
// a set that spends the whole cap takes 9–17 seconds locally across the
// practice and stress sets, against the 60-second wall.
// ---------------------------------------------------------------------------

const LEDGER_CAP = 360000000;
const LEDGER_PER_PUZZLE = 105000000;

class Ledger {
  constructor(cap) {
    this.used = 0;
    this.cap = cap;
  }
  charge(units) {
    this.used += units;
  }
  spent() {
    return this.used >= this.cap;
  }
}

// ---------------------------------------------------------------------------
// Puzzle reading / writing.
// ---------------------------------------------------------------------------

function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

function gridText(puzzle, grid) {
  const out = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) {
      row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    }
    out.push(row);
  }
  return out.join('\n') + '\n';
}

// ---------------------------------------------------------------------------
// Boolean line deduction by placement DP.
//
// For a line of n cells and blocks b[0..k-1], two tables are built over
// positions from the prefix counts of the known filled / known empty
// cells: G[j][p] — the first j blocks fit inside cells [0, p); A[j][p] —
// blocks j..k-1 fit inside cells [p, n). A placement of block j at start
// s is feasible when the gap before it can hold the earlier blocks, the
// block covers no known-empty cell, its separator cells are not known
// filled, and the rest fits after it. A cell is possibly filled when
// some feasible placement covers it, and possibly empty when the blocks
// can be split around it (some j with G[j][c] and A[j][c+1]).
// ---------------------------------------------------------------------------

function makeScratch(maxN, maxK) {
  const stride = maxN + 2;
  return {
    G: new Uint8Array((maxK + 1) * stride),
    A: new Uint8Array((maxK + 1) * stride),
    filledPref: new Int32Array(maxN + 1),
    emptyPref: new Int32Array(maxN + 1),
    possFill: new Uint8Array(maxN),
    possEmpty: new Uint8Array(maxN),
  };
}

/** Deduce one line in place. Returns { contra, changed[] }. */
function solveLine(cells, n, blocks, S) {
  const changed = [];
  const k = blocks.length;
  const { G, A, filledPref, emptyPref, possFill, possEmpty } = S;
  const stride = n + 2;

  filledPref[0] = 0;
  emptyPref[0] = 0;
  for (let i = 0; i < n; i++) {
    filledPref[i + 1] = filledPref[i] + (cells[i] === FILLED ? 1 : 0);
    emptyPref[i + 1] = emptyPref[i] + (cells[i] === EMPTY ? 1 : 0);
  }
  const noFilled = (a, b) => filledPref[b] - filledPref[a] === 0;
  const noEmpty = (a, b) => emptyPref[b] - emptyPref[a] === 0;
  const placeable = (j, s) => {
    const e = s + blocks[j];
    return (
      e <= n &&
      noEmpty(s, e) &&
      (s === 0 || cells[s - 1] !== FILLED) &&
      (e === n || cells[e] !== FILLED)
    );
  };

  for (let p = 0; p <= n; p++) G[p] = noFilled(0, p) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const row = j * stride;
    const prev = (j - 1) * stride;
    for (let p = 0; p <= n; p++) G[row + p] = 0;
    const len = blocks[j - 1];
    for (let s = 0; s + len <= n; s++) {
      if (!placeable(j - 1, s)) continue;
      const before = s === 0 ? j - 1 === 0 : G[prev + s - 1] === 1;
      if (!before) continue;
      const e = s + len;
      let f = e;
      while (f < n && cells[f] !== FILLED) f++;
      for (let p = e; p <= f; p++) G[row + p] = 1;
    }
  }
  for (let p = 0; p <= n; p++) A[k * stride + p] = noFilled(p, n) ? 1 : 0;
  A[k * stride + n + 1] = 1;
  for (let j = k - 1; j >= 0; j--) {
    const row = j * stride;
    const next = (j + 1) * stride;
    for (let p = 0; p <= n + 1; p++) A[row + p] = 0;
    const len = blocks[j];
    for (let s = 0; s + len <= n; s++) {
      if (!placeable(j, s)) continue;
      if (A[next + s + len + 1] !== 1) continue;
      let f = s;
      while (f > 0 && cells[f - 1] !== FILLED) f--;
      for (let p = f; p <= s; p++) A[row + p] = 1;
    }
  }

  if (G[k * stride + n] !== 1) return { contra: true, changed };

  possFill.fill(0);
  possEmpty.fill(0);
  for (let j = 0; j < k; j++) {
    const len = blocks[j];
    const prevRow = j * stride;
    const nextRow = (j + 1) * stride;
    for (let s = 0; s + len <= n; s++) {
      if (!placeable(j, s)) continue;
      const before = s === 0 ? j === 0 : G[prevRow + s - 1] === 1;
      if (!before) continue;
      if (A[nextRow + s + len + 1] !== 1) continue;
      for (let c = s; c < s + len; c++) possFill[c] = 1;
    }
  }
  for (let c = 0; c < n; c++) {
    if (cells[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (G[j * stride + c] === 1 && A[j * stride + c + 1] === 1) {
        possEmpty[c] = 1;
        break;
      }
    }
  }

  for (let c = 0; c < n; c++) {
    const pf = possFill[c] === 1;
    const pe = possEmpty[c] === 1;
    if (!pf && !pe) return { contra: true, changed };
    if (cells[c] === FILLED && !pf) return { contra: true, changed };
    if (cells[c] === EMPTY && !pe) return { contra: true, changed };
    if (cells[c] === UNKNOWN) {
      if (!pf) { cells[c] = EMPTY; changed.push(c); }
      else if (!pe) { cells[c] = FILLED; changed.push(c); }
    }
  }
  return { contra: false, changed };
}

// ---------------------------------------------------------------------------
// Propagation + DFS over one puzzle.
// ---------------------------------------------------------------------------

class Solver {
  constructor(puzzle, ledger) {
    this.p = puzzle;
    this.W = puzzle.width;
    this.H = puzzle.height;
    this.ledger = ledger;
    this.nodes = 0;
    this.nodeBudget = 0;
    this.exhausted = false;
    const maxN = Math.max(this.W, this.H);
    const maxK = Math.max(
      ...puzzle.rows.map((r) => r.length),
      ...puzzle.cols.map((c) => c.length),
      1,
    );
    this.S = makeScratch(maxN, maxK);
    this.colBuf = new Int8Array(maxN);
  }

  /** Propagate to a fixed point from the given dirty lines (all of them
   *  when the flags are omitted). 'solved' | 'stuck' | 'contra'. */
  propagate(grid, rowDirty = null, colDirty = null) {
    const { W, H, p } = this;
    rowDirty = rowDirty ?? new Uint8Array(H).fill(1);
    colDirty = colDirty ?? new Uint8Array(W).fill(1);
    for (;;) {
      let progressed = false;
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        progressed = true;
        const row = grid.subarray(y * W, y * W + W);
        this.ledger.charge(W * (p.rows[y].length + 1));
        const r = solveLine(row, W, p.rows[y], this.S);
        if (r.contra) return 'contra';
        for (const x of r.changed) colDirty[x] = 1;
      }
      for (let x = 0; x < W; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        progressed = true;
        const buf = this.colBuf;
        for (let y = 0; y < H; y++) buf[y] = grid[y * W + x];
        this.ledger.charge(H * (p.cols[x].length + 1));
        const r = solveLine(buf, H, p.cols[x], this.S);
        if (r.contra) return 'contra';
        for (const y of r.changed) {
          grid[y * W + x] = buf[y];
          rowDirty[y] = 1;
        }
      }
      if (!progressed) break;
    }
    return grid.includes(UNKNOWN) ? 'stuck' : 'solved';
  }

  /** The unknown cell whose row + column hold the fewest unknowns. */
  branchCell(grid) {
    const { W, H } = this;
    const rowUnk = new Int32Array(H);
    const colUnk = new Int32Array(W);
    for (let y = 0; y < H; y++)
      for (let x = 0; x < W; x++)
        if (grid[y * W + x] === UNKNOWN) { rowUnk[y]++; colUnk[x]++; }
    let best = -1;
    let bestScore = Infinity;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] !== UNKNOWN) continue;
        const s = rowUnk[y] + colUnk[x];
        if (s < bestScore) { bestScore = s; best = y * W + x; }
      }
    }
    return best;
  }

  /** DFS from a grid (propagated here first). Returns a solved grid or
   *  null; this.exhausted distinguishes budget/ledger exhaustion from a
   *  completed (unsatisfiable) search. */
  dfs(grid, nodeBudget) {
    this.nodeBudget = nodeBudget;
    this.nodes = 0;
    this.exhausted = false;
    const st = this.propagate(grid);
    if (st === 'solved') return grid;
    if (st === 'contra') return null;
    return this.dfsDeep(grid);
  }

  dfsDeep(grid) {
    for (;;) {
      if (this.nodes >= this.nodeBudget || this.ledger.spent()) {
        this.exhausted = true;
        return null;
      }
      const cell = this.branchCell(grid);
      if (cell < 0) return null;
      const cx = cell % this.W;
      const cy = (cell / this.W) | 0;
      let result = null;
      for (const v of [FILLED, EMPTY]) {
        if (this.nodes >= this.nodeBudget || this.ledger.spent()) {
          this.exhausted = true;
          return null;
        }
        this.nodes++;
        this.ledger.charge(Math.ceil((this.W * this.H) / 4));
        const child = Int8Array.from(grid);
        child[cell] = v;
        const rd = new Uint8Array(this.H);
        const cd = new Uint8Array(this.W);
        rd[cy] = 1;
        cd[cx] = 1;
        const st = this.propagate(child, rd, cd);
        if (st === 'solved') { result = child; break; }
        if (st === 'stuck') {
          const r = this.dfsDeep(child);
          if (r) { result = r; break; }
        }
        if (this.exhausted) return null;
      }
      return result;
    }
  }
}

// ---------------------------------------------------------------------------
// Weighted line DP (for belief propagation).
//
// Every cell carries a weight for being filled (wF) and empty (wE); a
// placement's weight is the product over all cells, and the DP sums
// placement weights. solveLineW returns the posterior probability that
// each cell is filled given the per-cell priors, or null when the total
// weight is 0 (the priors contradict the clue).
// ---------------------------------------------------------------------------

function makeWScratch(maxN, maxK) {
  const stride = maxN + 1;
  return {
    fwd: new Float64Array((maxK + 1) * stride),
    ways: new Float64Array((maxK + 1) * stride),
    wf: new Float64Array(maxN),
    we: new Float64Array(maxN),
    sufE: new Float64Array(maxN + 1),
    segP: new Float64Array(maxN + 1),
    lastZero: new Int32Array(maxN),
    post: new Float64Array(maxN),
    fillW: new Float64Array(maxN),
  };
}

function solveLineW(cells, n, blocks, wF, wE, S) {
  const k = blocks.length;
  const stride = n + 1;
  const { fwd, ways } = S;
  const WF = S.wf;
  const WE = S.we;
  for (let i = 0; i < n; i++) {
    if (cells[i] === FILLED) { WF[i] = 1; WE[i] = 0; }
    else if (cells[i] === EMPTY) { WF[i] = 0; WE[i] = 1; }
    else { WF[i] = wF[i]; WE[i] = wE[i]; }
  }
  const sufE = S.sufE;
  sufE[n] = 1;
  for (let i = n - 1; i >= 0; i--) sufE[i] = sufE[i + 1] * WE[i];
  // Segment products of WF for O(1) block weights: segP[i] is the
  // product of WF over the cells since the last zero weight, and
  // lastZero[i] the last index <= i holding a zero weight (or -1).
  S.segP[0] = 1;
  let lz = -1;
  for (let i = 0; i < n; i++) {
    if (WF[i] === 0) lz = i;
    S.lastZero[i] = lz;
    S.segP[i + 1] = WF[i] === 0 ? 1 : S.segP[i] * WF[i];
  }
  const blockW = (s, e) => {
    if (s === e) return 1;
    if (S.lastZero[e - 1] >= s) return 0;
    return S.segP[e] / S.segP[s];
  };

  fwd[0] = 1;
  for (let i = 1; i <= n; i++) fwd[i] = fwd[i - 1] * WE[i - 1];
  for (let j = 1; j <= k; j++) {
    const row = j * stride;
    const prev = (j - 1) * stride;
    const len = blocks[j - 1];
    for (let i = 0; i <= n; i++) {
      let v = 0;
      if (i > 0) v += WE[i - 1] * fwd[row + i - 1];
      const s = i - len;
      if (s >= 0) {
        const before = s === 0 ? (j - 1 === 0 ? 1 : 0) : WE[s - 1] * fwd[prev + s - 1];
        if (before !== 0) v += before * blockW(s, i);
      }
      fwd[row + i] = v;
    }
  }
  for (let i = 0; i <= n; i++) ways[k * stride + i] = sufE[i];
  for (let j = k - 1; j >= 0; j--) {
    const row = j * stride;
    const next = (j + 1) * stride;
    const len = blocks[j];
    for (let i = n; i >= 0; i--) {
      let v = 0;
      if (i < n) v += WE[i] * ways[row + i + 1];
      if (i + len <= n) {
        const bw = blockW(i, i + len);
        if (bw !== 0) {
          const e = i + len;
          v += bw * (e === n ? ways[next + n] : WE[e] * ways[next + e + 1]);
        }
      }
      ways[row + i] = v;
    }
  }

  const total = fwd[k * stride + n];
  if (total === 0) return null;

  const post = S.post;
  const fillW = S.fillW;
  fillW.fill(0);
  for (let j = 0; j < k; j++) {
    const len = blocks[j];
    const prev = j * stride;
    const next = (j + 1) * stride;
    for (let s = 0; s + len <= n; s++) {
      const before = s === 0 ? (j === 0 ? 1 : 0) : WE[s - 1] * fwd[prev + s - 1];
      if (before === 0) continue;
      const bw = blockW(s, s + len);
      if (bw === 0) continue;
      const e = s + len;
      const after = e === n ? ways[next + n] : WE[e] * ways[next + e + 1];
      if (after === 0) continue;
      const w = before * bw * after;
      for (let c = s; c < e; c++) fillW[c] += w;
    }
  }
  for (let c = 0; c < n; c++) {
    let emptyW = 0;
    if (WF[c] !== 1) {
      let sum = 0;
      for (let j = 0; j <= k; j++) sum += fwd[j * stride + c] * ways[j * stride + c + 1];
      emptyW = WE[c] * sum;
    }
    const denom = fillW[c] + emptyW;
    post[c] = denom === 0 ? 0.5 : fillW[c] / denom;
    if (cells[c] === FILLED) post[c] = 1;
    else if (cells[c] === EMPTY) post[c] = 0;
  }
  return { total, post };
}

// ---------------------------------------------------------------------------
// Belief propagation over one puzzle. Messages are kept in odds form:
// msgR is the row factor's message to the cell, msgC the column
// factor's; a line's prior for a cell is the crossing factor's message,
// and the factor's new message is its posterior odds divided by the
// prior odds (the extrinsic rule), damped in log-odds. A seeded jitter
// on the initial messages makes different runs fall into different
// attractors; the runs' disagreements mark the untrustworthy cells.
// ---------------------------------------------------------------------------

const clampP = (p) => Math.min(1 - 1e-9, Math.max(1e-9, p));
const toOdds = (p) => clampP(p) / (1 - clampP(p));
const toProb = (o) => o / (1 + o);

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function runBP(puzzle, fixed, ledger, { iterations, damping, seed, jitter }) {
  const { width: W, height: H, rows, cols } = puzzle;
  const maxN = Math.max(W, H);
  const maxK = Math.max(
    ...rows.map((r) => r.length),
    ...cols.map((c) => c.length),
    1,
  );
  const S = makeWScratch(maxN, maxK);
  let totalFilled = 0;
  for (const r of rows) for (const b of r) totalFilled += b;
  const p0 = totalFilled / (W * H);

  const msgR = new Float64Array(W * H).fill(toOdds(p0));
  const msgC = new Float64Array(W * H).fill(toOdds(p0));
  if (jitter > 0) {
    const rand = mulberry32(seed);
    for (let i = 0; i < W * H; i++) {
      msgR[i] *= Math.exp((rand() * 2 - 1) * jitter);
      msgC[i] *= Math.exp((rand() * 2 - 1) * jitter);
    }
  }
  const beliefs = new Float64Array(W * H).fill(p0);
  const lineCells = new Int8Array(maxN);
  const wF = new Float64Array(maxN);
  const wE = new Float64Array(maxN);

  for (let it = 0; it < iterations; it++) {
    if (ledger.spent()) break;
    let maxDelta = 0;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        lineCells[x] = fixed[y * W + x];
        const prior = toProb(msgC[y * W + x]);
        wF[x] = prior;
        wE[x] = 1 - prior;
      }
      ledger.charge(3 * W * (rows[y].length + 1));
      const r = solveLineW(lineCells, W, rows[y], wF, wE, S);
      if (!r) return { beliefs, contra: true };
      for (let x = 0; x < W; x++) {
        const idx = y * W + x;
        if (fixed[idx] !== UNKNOWN) continue;
        const postOdds = toOdds(r.post[x]);
        const newMsg = Math.exp(
          damping * Math.log(postOdds / msgC[idx]) +
            (1 - damping) * Math.log(msgR[idx]),
        );
        msgR[idx] = newMsg;
      }
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) {
        lineCells[y] = fixed[y * W + x];
        const prior = toProb(msgR[y * W + x]);
        wF[y] = prior;
        wE[y] = 1 - prior;
      }
      ledger.charge(3 * H * (cols[x].length + 1));
      const r = solveLineW(lineCells, H, cols[x], wF, wE, S);
      if (!r) return { beliefs, contra: true };
      for (let y = 0; y < H; y++) {
        const idx = y * W + x;
        if (fixed[idx] !== UNKNOWN) continue;
        const postOdds = toOdds(r.post[y]);
        const newMsg = Math.exp(
          damping * Math.log(postOdds / msgR[idx]) +
            (1 - damping) * Math.log(msgC[idx]),
        );
        msgC[idx] = newMsg;
      }
    }
    for (let i = 0; i < W * H; i++) {
      if (fixed[i] === FILLED) { beliefs[i] = 1; continue; }
      if (fixed[i] === EMPTY) { beliefs[i] = 0; continue; }
      const b = toProb(msgR[i] * msgC[i]);
      maxDelta = Math.max(maxDelta, Math.abs(b - beliefs[i]));
      beliefs[i] = b;
    }
    if (maxDelta < 1e-7) break;
  }
  return { beliefs, contra: false };
}

// ---------------------------------------------------------------------------
// The per-puzzle pipeline.
// ---------------------------------------------------------------------------

const BP_RUNS_A = [
  { seed: 1, jitter: 0, damping: 0.5 },
  { seed: 2, jitter: 1.5, damping: 0.5 },
  { seed: 3, jitter: 1.5, damping: 0.35 },
  { seed: 4, jitter: 2.5, damping: 0.5 },
  { seed: 5, jitter: 1.0, damping: 0.65 },
];
const BP_ITERATIONS = 65;
const AGREE_THRESHOLD = 0.9999;

/** Cells every beliefs run rates past the threshold, all agreeing. */
function agreedCells(root, beliefsList) {
  const out = new Map();
  for (let i = 0; i < root.length; i++) {
    if (root[i] !== UNKNOWN) continue;
    let val = -1;
    let ok = true;
    for (const b of beliefsList) {
      if (!(b[i] > AGREE_THRESHOLD || b[i] < 1 - AGREE_THRESHOLD)) { ok = false; break; }
      const v = b[i] > 0.5 ? FILLED : EMPTY;
      if (val === -1) val = v;
      else if (v !== val) { ok = false; break; }
    }
    if (ok) out.set(i, val);
  }
  return out;
}

function runEnsemble(puzzle, root, ledger, cfgs) {
  const list = [];
  for (const cfg of cfgs) {
    if (ledger.spent()) break;
    const { beliefs, contra } = runBP(puzzle, root, ledger, {
      iterations: BP_ITERATIONS,
      damping: cfg.damping,
      seed: cfg.seed,
      jitter: cfg.jitter,
    });
    if (!contra) list.push(beliefs);
  }
  return list;
}

/** Estimated ledger cost of one BP run on this puzzle. */
function bpRunCost(puzzle) {
  let per = 0;
  for (const r of puzzle.rows) per += puzzle.width * (r.length + 1);
  for (const c of puzzle.cols) per += puzzle.height * (c.length + 1);
  return BP_ITERATIONS * 3 * per;
}

/** Solve one puzzle; the returned grid is always complete (FILLED/EMPTY). */
function solvePuzzle(puzzle, ledger) {
  const local = new Ledger(Math.min(LEDGER_PER_PUZZLE, ledger.cap - ledger.used));
  const charge0 = ledger.used;
  const finish = (grid, solved) => {
    ledger.used = charge0 + local.used;
    return { grid, solved };
  };

  const solver = new Solver(puzzle, local);
  const root = new Int8Array(puzzle.width * puzzle.height);
  const st = solver.propagate(root);
  if (st === 'solved') return finish(root, true);

  let rootUnknowns = 0;
  for (const c of root) if (c === UNKNOWN) rootUnknowns++;
  const dfsBudget1 = rootUnknowns <= 800 ? 20000 : 200;
  if (st === 'stuck') {
    const found = solver.dfs(Int8Array.from(root), dfsBudget1);
    if (found) return finish(found, true);
    if (!solver.exhausted) {
      // Completed search, no solution: cannot happen for drawn puzzles.
      return finish(root.map((c) => (c === UNKNOWN ? EMPTY : c)), false);
    }
  }

  // BP ensemble + DFS on the agreed givens. The ensemble size adapts
  // to what the ledger can still afford (one run's cost estimated from
  // the puzzle's line sizes), keeping at most 60% of the remaining
  // per-puzzle allowance for the ensemble so DFS keeps its share.
  if (!local.spent()) {
    const runCost = bpRunCost(puzzle);
    const affordable = Math.max(
      0,
      Math.min(
        BP_RUNS_A.length,
        Math.floor((0.6 * (local.cap - local.used)) / Math.max(1, runCost)),
      ),
    );
    const listA = affordable > 0 ? runEnsemble(puzzle, root, local, BP_RUNS_A.slice(0, affordable)) : [];
    if (listA.length > 0) {
      const agreed = agreedCells(root, listA);
      if (agreed.size > 0) {
        const givensA = Int8Array.from(root);
        for (const [i, v] of agreed) givensA[i] = v;
        const s2 = new Solver(puzzle, local);
        const found = s2.dfs(Int8Array.from(givensA), 14000);
        if (found) return finish(found, true);
      }
    }
  }

  const partial = Int8Array.from(root);
  for (let i = 0; i < partial.length; i++) if (partial[i] === UNKNOWN) partial[i] = EMPTY;
  return finish(partial, false);
}

// ---------------------------------------------------------------------------
// Main: answer every instance of the set in one run.
// ---------------------------------------------------------------------------

function main() {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ledger = new Ledger(LEDGER_CAP);
  for (const id of readdirSync(I).sort()) {
    const puzzle = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
    const { grid } = solvePuzzle(puzzle, ledger);
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  main();
}

export { readPuzzle, solvePuzzle, Ledger, LEDGER_CAP };
