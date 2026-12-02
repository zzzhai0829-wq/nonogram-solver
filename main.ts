// Nonogram solver.
//
// Strategy:
//   * Exact line solving (DP forward/backward) to a fixed point, plus full
//     probing for small puzzles.
//   * Large puzzles (where line solving leaves almost everything unknown)
//     are solved by loopy belief propagation (log-odds, sum-product over
//     line placements) whose beliefs guide a chronological depth-first
//     search: branch on the most confident unknown cell, believed value
//     first. A conflict-directed backjumping search over the same beliefs
//     is tried as a fallback.
// Pure and deterministic: no clock, no randomness, no network, no
// environment reads. Work is bounded by counters only, so two runs produce
// byte-identical output. If every attempt fails, the puzzle is answered
// with the best-effort grid (valid format, scores 0 for that puzzle).
//
// Input:  /input/<id>/puzzle.txt (or $MAKEFUN_INPUT_DIR): "<width> <height>",
//         then one line of block lengths per row, then one per column;
//         an empty line's clue is "0".
// Output: /output/<id>/solution.txt (or $MAKEFUN_OUTPUT_DIR): one line per row,
//         '#' filled, '.' empty, each line exactly <width> cells.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Deterministic work budgets (safety nets only).
const MAX_NODES_SMALL = 20000; // DFS branch nodes per small-puzzle attempt
const MAX_NODES_BP60 = 20000; // DFS branch nodes for the BP60 attempt
const MAX_NODES_BP25 = 60000; // DFS branch nodes for the BP25 attempt
const MAX_WORK_BP60 = 150000; // line solves for a BP60 attempt
const MAX_WORK_BP25 = 200000; // line solves for a BP25 attempt
const MAX_WORK_JUMP = 150000; // line solves for the jumping attempt
const MAX_WORK_PROBE_DFS = 250000; // line solves for a probe + plain-DFS attempt
const MAX_WORK_SMALL = 100000; // line solves for a small puzzle's plain DFS
const CAP_SMALL = 100000; // total line solves allowed for one small puzzle
const CAP_MEDIUM = 350000; // total line solves allowed for one medium puzzle
const CAP_LARGE = 350000; // total line solves allowed for one large puzzle
const GLOBAL_WORK_BUDGET = 600000; // line solves for the whole set (timeout guard)
const RESERVE_PER_REMAINING = 20000; // line solves kept for each puzzle still to come
const MIN_WORK_TO_ATTEMPT = 6000; // below this, skip search and return the partial grid
const MAX_PROBE_PASSES_PER_NODE = 4;
const SMALL_PUZZLE_CELLS = 1200; // at most this many cells: probe + plain DFS only
const MEDIUM_PUZZLE_CELLS = 2600; // at most this many cells: medium path (BP + probe)
const BP_ITERS_60 = 60; // belief-propagation iterations, first attempt
const BP_ITERS_25 = 25; // belief-propagation iterations, second attempt
const BP_EPS = 0.005; // stop BP early when beliefs move less than this

type Puzzle = { width: number; height: number; rows: number[][]; cols: number[][] };

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n').filter((l) => l.length > 0);
  const [width, height] = lines[0]!.trim().split(/\s+/).map(Number);
  const clue = (s: string): number[] => {
    const t = s.trim();
    if (t === '0' || t === '') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]!));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]!));
  return { width, height, rows, cols };
}

/**
 * Solve one line exactly: `line` (cells) against `clue`. Writes every cell
 * all consistent placements agree on into `out` (UNKNOWN where placements
 * disagree) and returns true, or returns false when no placement fits.
 * Scratch arrays are passed in and reused, so no allocation happens here.
 */
function solveLine(
  line: Int8Array,
  clue: number[],
  out: Int8Array,
  fwd: Uint8Array,
  bwd: Uint8Array,
  emptyBefore: Int32Array,
  filledBefore: Int32Array,
  fillMark: Int32Array,
): boolean {
  const L = line.length;
  const k = clue.length;
  const W1 = L + 1;
  const W2 = L + 2;
  // The scratch arrays are reused across calls: every entry solveLine reads
  // must be written first. Two are read but never written by the DP below,
  // so they are zeroed here (a stale 1 would invent phantom placements and
  // silently drop deductions).
  for (let j = 1; j <= k; j++) fwd[j * W1] = 0;
  for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0;
  emptyBefore[0] = 0;
  filledBefore[0] = 0;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a: number, b: number): boolean => emptyBefore[b]! - emptyBefore[a]! === 0;
  const noFilled = (a: number, b: number): boolean => filledBefore[b]! - filledBefore[a]! === 0;

  // fwd[j * W1 + i]: blocks 0..j-1 fit in [0, i).
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
      if (!ok) {
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          if (j === 1) ok = fwd[s] === 1;
          else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
        }
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;

  // bwd[j * W2 + i]: blocks j..k-1 fit in [i, L).
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
      if (!ok) {
        const e = i + len;
        if (e <= L && noEmpty(i, e)) {
          if (j === k - 1) ok = bwd[k * W2 + e] === 1;
          else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
        }
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }

  // A cell can be empty when some split of the blocks leaves it out.
  const canEmpty = (c: number): boolean => {
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) return true;
    }
    return false;
  };
  // A cell can be filled when some block placement covers it.
  for (let i = 0; i <= L; i++) fillMark[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    const prev = j * W1;
    const next = (j + 1) * W2;
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right =
        j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c]!;
    const f = run > 0;
    if (line[c] === FILLED) {
      out[c] = FILLED;
      continue;
    }
    const e = canEmpty(c);
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

const NEG = -1e9;
function logAddExp(a: number, b: number): number {
  if (a === NEG) return b;
  if (b === NEG) return a;
  // One term dominates: exp of the difference underflows to nothing.
  if (a - b > 25) return a;
  if (b - a > 25) return b;
  const m = a > b ? a : b;
  return m + Math.log(Math.exp(a - m) + Math.exp(b - m));
}

/**
 * Whether the cells of one line (starting at `start`, stepping by `step`,
 * `len` cells) match `clue` exactly.
 */
function lineMatchesClue(grid: Int8Array, start: number, step: number, len: number, clue: number[]): boolean {
  let run = 0;
  let bi = 0;
  for (let i = 0; i < len; i++) {
    if (grid[start + i * step] === FILLED) {
      run++;
    } else if (run > 0) {
      if (bi >= clue.length || clue[bi] !== run) return false;
      bi++;
      run = 0;
    }
  }
  if (run > 0) {
    if (bi >= clue.length || clue[bi] !== run) return false;
    bi++;
  }
  return bi === clue.length;
}

type Status = 'solved' | 'stuck' | 'contradiction' | 'over-budget';

class Solver {
  p: Puzzle;
  work = 0; // line solves spent on this puzzle, all attempts together
  workBase = 0; // work at the start of the current attempt
  workCap = 1e9; // line solves allowed in the current attempt
  puzzleWorkCap = CAP_LARGE; // line solves allowed for this puzzle in total
  sharedWork: { left: number } | null = null; // set-wide remaining line solves
  nodes = 0; // DFS branch nodes spent in the current attempt
  overBudget = false;
  badLine: { kind: string; idx: number } | null = null;

  // Reused scratch, sized to the longest line.
  fwd: Uint8Array;
  bwd: Uint8Array;
  emptyBefore: Int32Array;
  filledBefore: Int32Array;
  fillMark: Int32Array;
  rowBuf: Int8Array;
  rowOut: Int8Array;
  colBuf: Int8Array;
  colOut: Int8Array;
  // Belief-propagation scratch.
  fwdB: Float64Array;
  bwdB: Float64Array;
  w0B: Float64Array;
  w1B: Float64Array;
  pref0B: Float64Array;
  pref1B: Float64Array;
  suf0B: Float64Array;
  m1B: Float64Array;
  colFixedB: Int8Array;
  lamR: Float64Array;
  lamC: Float64Array;
  msgR: Float64Array;
  msgC: Float64Array;
  prevBelief: Float64Array;

  constructor(p: Puzzle) {
    this.p = p;
    const L = Math.max(p.width, p.height);
    const kMax = Math.max(...p.rows.map((r) => r.length), ...p.cols.map((c) => c.length), 1);
    this.fwd = new Uint8Array((kMax + 1) * (L + 1));
    this.bwd = new Uint8Array((kMax + 1) * (L + 2));
    this.emptyBefore = new Int32Array(L + 1);
    this.filledBefore = new Int32Array(L + 1);
    this.fillMark = new Int32Array(L + 1);
    this.rowBuf = new Int8Array(p.width);
    this.rowOut = new Int8Array(p.width);
    this.colBuf = new Int8Array(p.height);
    this.colOut = new Int8Array(p.height);
    this.fwdB = new Float64Array((kMax + 1) * (L + 1));
    this.bwdB = new Float64Array((kMax + 1) * (L + 2));
    this.w0B = new Float64Array(L);
    this.w1B = new Float64Array(L);
    this.pref0B = new Float64Array(L + 1);
    this.pref1B = new Float64Array(L + 1);
    this.suf0B = new Float64Array(L + 1);
    this.m1B = new Float64Array(L);
    this.colFixedB = new Int8Array(p.height);
    this.lamR = new Float64Array(p.width * p.height);
    this.lamC = new Float64Array(p.width * p.height);
    this.msgR = new Float64Array(p.width * p.height);
    this.msgC = new Float64Array(p.width * p.height);
    this.prevBelief = new Float64Array(p.width * p.height);
  }

  /** Start a new attempt: the per-attempt cap is the smaller of the
   * attempt's own cap and what this puzzle still has left. Returns false
   * when the puzzle has no work left for another attempt. */
  resetBudget(workCap = 1e9): boolean {
    const left = this.puzzleWorkCap - this.work;
    if (left <= 0) return false;
    this.workBase = this.work;
    this.workCap = Math.min(workCap, left);
    this.nodes = 0;
    this.overBudget = false;
    this.badLine = null;
    return true;
  }

  /** True when the next line solve would exceed a budget. */
  private chargeWork(): boolean {
    if (++this.work - this.workBase > this.workCap) return true;
    if (this.work > this.puzzleWorkCap) return true;
    if (this.sharedWork && --this.sharedWork.left < 0) return true;
    return false;
  }

  /** Line solving to a fixed point. Only dirty lines are visited. */
  propagate(grid: Int8Array, rowDirty: Uint8Array, colDirty: Uint8Array): Status {
    const { width: W, height: H, rows, cols } = this.p;
    for (let more = true; more; ) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          this.rowBuf[x] = grid[y * W + x]!;
          if (this.rowBuf[x] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (this.chargeWork()) {
          this.overBudget = true;
          return 'over-budget';
        }
        if (!solveLine(this.rowBuf, rows[y]!, this.rowOut, this.fwd, this.bwd, this.emptyBefore, this.filledBefore, this.fillMark)) {
          this.badLine = { kind: 'row', idx: y };
          return 'contradiction';
        }
        for (let x = 0; x < W; x++) {
          if (this.rowOut[x] !== this.rowBuf[x]) {
            grid[y * W + x] = this.rowOut[x]!;
            colDirty[x] = 1;
            more = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          this.colBuf[y] = grid[y * W + x]!;
          if (this.colBuf[y] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (this.chargeWork()) {
          this.overBudget = true;
          return 'over-budget';
        }
        if (!solveLine(this.colBuf, cols[x]!, this.colOut, this.fwd, this.bwd, this.emptyBefore, this.filledBefore, this.fillMark)) {
          this.badLine = { kind: 'col', idx: x };
          return 'contradiction';
        }
        for (let y = 0; y < H; y++) {
          if (this.colOut[y] !== this.colBuf[y]) {
            grid[y * W + x] = this.colOut[y]!;
            rowDirty[y] = 1;
            more = true;
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    // No unknown cell left: the grid is only solved if every line still
    // matches its clue. A line whose last cell was filled by the crossing
    // line's solve is skipped above (unknown === 0), so it is never
    // re-checked there; verify it here instead of trusting fullness.
    for (let y = 0; y < H; y++) {
      if (!lineMatchesClue(grid, y * W, 1, W, rows[y]!)) return 'contradiction';
    }
    for (let x = 0; x < W; x++) {
      if (!lineMatchesClue(grid, x, W, H, cols[x]!)) return 'contradiction';
    }
    return 'solved';
  }

  /** One trial: set `cell` to `value`, propagate from its row/column only. */
  private trial(grid: Int8Array, cell: number, value: number): { grid: Int8Array; status: Status } {
    const g = grid.slice();
    g[cell] = value;
    const { width: W, height: H } = this.p;
    const dr = new Uint8Array(H);
    const dc = new Uint8Array(W);
    dr[((cell / W) | 0)] = 1;
    dc[cell % W] = 1;
    const status = this.propagate(g, dr, dc);
    return { grid: g, status };
  }

  /**
   * Full probing: every unknown cell is tried both ways. A value that
   * contradicts is ruled out; cells both trials agree on are set. Repeats
   * until a full pass moves nothing. Returns the settled status.
   */
  probe(grid: Int8Array): Status {
    const { width: W, height: H } = this.p;
    for (let pass = 0; pass < MAX_PROBE_PASSES_PER_NODE; pass++) {
      let moved = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        if (this.overBudget) return 'over-budget';
        const a = this.trial(grid, cell, FILLED);
        if (a.status === 'solved') {
          grid.set(a.grid);
          return 'solved';
        }
        if (a.status === 'over-budget') return 'over-budget';
        const b = this.trial(grid, cell, EMPTY);
        if (b.status === 'over-budget') return 'over-budget';
        if (b.status === 'solved' && a.status === 'contradiction') {
          grid.set(b.grid);
          return 'solved';
        }
        if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
        if (a.status === 'contradiction') {
          grid.set(b.grid);
          moved = true;
        } else if (b.status === 'contradiction') {
          grid.set(a.grid);
          moved = true;
        } else {
          let changed = false;
          for (let i = 0; i < grid.length; i++) {
            if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
              grid[i] = a.grid[i]!;
              changed = true;
            }
          }
          if (changed) {
            const dr = new Uint8Array(H).fill(1);
            const dc = new Uint8Array(W).fill(1);
            const s = this.propagate(grid, dr, dc);
            if (s !== 'stuck') return s;
            moved = true;
          }
        }
      }
      if (!moved) break;
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    // No unknown cell left: verify every line (a full grid built from
    // trials can still violate a line that was never re-checked).
    const { rows, cols } = this.p;
    for (let y = 0; y < H; y++) {
      if (!lineMatchesClue(grid, y * W, 1, W, rows[y]!)) return 'contradiction';
    }
    for (let x = 0; x < W; x++) {
      if (!lineMatchesClue(grid, x, W, H, cols[x]!)) return 'contradiction';
    }
    return 'solved';
  }

  /** Branch cell: the first unknown cell of the line with fewest unknowns. */
  private branchCell(grid: Int8Array): number {
    const { width: W, height: H } = this.p;
    let best = -1;
    let bestCount = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0;
      let first = -1;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y * W + x;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        best = first;
      }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      let first = -1;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y * W + x;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        best = first;
      }
    }
    return best;
  }

  /** DFS with propagation and probing at every node (used for small puzzles). */
  private solvePlain(grid: Int8Array): { grid: Int8Array; solved: boolean } {
    const { width: W, height: H } = this.p;
    type Frame = { grid: Int8Array; cell: number; next: number };
    const stack: Frame[] = [{ grid, cell: this.branchCell(grid), next: 0 }];
    while (stack.length > 0) {
      const frame = stack[stack.length - 1]!;
      if (frame.next >= 2 || this.nodes >= MAX_NODES_SMALL || this.overBudget) {
        stack.pop();
        continue;
      }
      const value = frame.next === 0 ? FILLED : EMPTY;
      frame.next++;
      this.nodes++;
      const child = frame.grid.slice();
      child[frame.cell] = value;
      const cdr = new Uint8Array(H);
      const cdc = new Uint8Array(W);
      cdr[((frame.cell / W) | 0)] = 1;
      cdc[frame.cell % W] = 1;
      let s = this.propagate(child, cdr, cdc);
      if (s === 'solved') return { grid: child, solved: true };
      if (s !== 'stuck') continue;
      // Probing at every node prunes the tree hard on small puzzles, where
      // it is cheap; the root probe above already showed it settles most
      // of these puzzles outright.
      s = this.probe(child);
      if (s === 'solved') return { grid: child, solved: true };
      if (s !== 'stuck') continue;
      stack.push({ grid: child, cell: this.branchCell(child), next: 0 });
    }
    return { grid, solved: false };
  }

  /**
   * One belief-propagation sweep over one line. `lam` holds the incoming
   * log-odds (variable -> this factor) per cell, `fixedLine` the fixed cells
   * (0 unknown, 1 filled, 2 empty); `outMsg` receives the factor -> variable
   * log-odds. The message to a cell excludes that cell's own incoming
   * weight, so beliefs cannot amplify themselves.
   */
  private bpLineSweep(lam: Float64Array, clue: number[], fixedLine: Int8Array, outMsg: Float64Array): void {
    const L = lam.length;
    const k = clue.length;
    const W1 = L + 1;
    const W2 = L + 2;
    const { fwdB: fwd, bwdB: bwd, w0B: w0, w1B: w1, pref0B: pref0, pref1B: pref1, suf0B: suf0, m1B: m1log } = this;
    for (let i = 0; i < L; i++) {
      const f = fixedLine[i]!;
      if (f === 1) {
        w1[i] = 0;
        w0[i] = NEG;
      } else if (f === 2) {
        w1[i] = NEG;
        w0[i] = 0;
      } else {
        w1[i] = lam[i]!;
        w0[i] = 0;
      }
    }
    for (let i = 0; i < L; i++) {
      pref0[i + 1] = w0[i] === NEG || pref0[i] === NEG ? NEG : pref0[i]! + w0[i]!;
      pref1[i + 1] = w1[i] === NEG || pref1[i] === NEG ? NEG : pref1[i]! + w1[i]!;
    }
    suf0[L] = 0;
    for (let i = L - 1; i >= 0; i--) suf0[i] = w0[i] === NEG || suf0[i + 1] === NEG ? NEG : suf0[i + 1]! + w0[i]!;
    const blockSum = (a: number, b: number): number =>
      pref1[b] === NEG || pref1[a] === NEG ? NEG : pref1[b]! - pref1[a]!;
    // fwd[j][i]: log weight of placing the first j blocks in [0, i).
    for (let i = 0; i <= L; i++) fwd[i] = pref0[i]!;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * W1;
      const prev = (j - 1) * W1;
      fwd[base] = NEG;
      for (let i = 1; i <= L; i++) {
        let v = NEG;
        if (w0[i - 1] !== NEG && fwd[base + i - 1] !== NEG) v = fwd[base + i - 1]! + w0[i - 1]!;
        const s = i - len;
        if (s >= 0) {
          const bs = blockSum(s, i);
          if (bs !== NEG) {
            let left: number;
            if (j === 1) left = pref0[s]!;
            else if (s >= 1 && w0[s - 1] !== NEG && fwd[prev + s - 1] !== NEG) left = fwd[prev + s - 1]! + w0[s - 1]!;
            else left = NEG;
            if (left !== NEG) v = logAddExp(v, left + bs);
          }
        }
        fwd[base + i] = v;
      }
    }
    // bwd[j][i]: log weight of placing blocks j.. in [i, L).
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = suf0[i]!;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      const base = j * W2;
      const next = (j + 1) * W2;
      bwd[base + L] = NEG;
      for (let i = L - 1; i >= 0; i--) {
        let v = NEG;
        if (w0[i] !== NEG && bwd[base + i + 1] !== NEG) v = bwd[base + i + 1]! + w0[i]!;
        const e = i + len;
        if (e <= L) {
          const bs = blockSum(i, e);
          if (bs !== NEG) {
            let right: number;
            if (j === k - 1) right = suf0[e]!;
            else if (e < L && w0[e] !== NEG && bwd[next + e + 1] !== NEG) right = bwd[next + e + 1]! + w0[e]!;
            else right = NEG;
            if (right !== NEG) v = logAddExp(v, right + bs);
          }
        }
        bwd[base + i] = v;
      }
    }
    // Messages. m1 accumulates, per cell, the log weight of placements
    // covering it, with the cell's own incoming weight subtracted.
    for (let c = 0; c < L; c++) m1log[c] = NEG;
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      for (let s = 0; s + len <= L; s++) {
        const bs = blockSum(s, s + len);
        if (bs === NEG) continue;
        let left: number;
        if (j === 0) left = pref0[s]!;
        else if (s >= 1 && w0[s - 1] !== NEG && fwd[j * W1 + s - 1] !== NEG) left = fwd[j * W1 + s - 1]! + w0[s - 1]!;
        else left = NEG;
        if (left === NEG) continue;
        const e = s + len;
        let right: number;
        if (j === k - 1) right = suf0[e]!;
        else if (e < L && w0[e] !== NEG && bwd[(j + 1) * W2 + e + 1] !== NEG) right = bwd[(j + 1) * W2 + e + 1]! + w0[e]!;
        else right = NEG;
        if (right === NEG) continue;
        const base = left + bs + right;
        for (let c = s; c < s + len; c++) {
          m1log[c] = logAddExp(m1log[c]!, base - w1[c]!);
        }
      }
    }
    for (let c = 0; c < L; c++) {
      let m0 = NEG;
      for (let j = 0; j <= k; j++) {
        const a = fwd[j * W1 + c]!;
        const b = bwd[j * W2 + c + 1]!;
        if (a !== NEG && b !== NEG) m0 = logAddExp(m0, a + b);
      }
      const m1 = m1log[c]!;
      let msg: number;
      if (m0 === NEG && m1 === NEG) msg = 0;
      else if (m0 === NEG) msg = 30;
      else if (m1 === NEG) msg = -30;
      else msg = Math.max(-30, Math.min(30, m1 - m0));
      outMsg[c] = msg;
    }
  }

  /**
   * Belief propagation on the current grid (fixed cells force the line DPs).
   * Runs up to `iters` sweeps, stopping early when beliefs move less than
   * BP_EPS (a value test, so it is deterministic). Returns log-odds beliefs.
   */
  runBP(iters: number, fixed: Int8Array): Float64Array {
    const { width: W, height: H, rows, cols } = this.p;
    const { lamR, lamC, msgR, msgC, prevBelief } = this;
    lamR.fill(0);
    lamC.fill(0);
    prevBelief.fill(0);
    const belief = new Float64Array(W * H);
    for (let it = 0; it < iters; it++) {
      for (let y = 0; y < H; y++) {
        this.bpLineSweep(
          lamR.subarray(y * W, (y + 1) * W),
          rows[y]!,
          fixed.subarray(y * W, (y + 1) * W),
          msgR.subarray(y * W, (y + 1) * W),
        );
      }
      for (let x = 0; x < W; x++) {
        for (let y = 0; y < H; y++) this.colFixedB[y] = fixed[y * W + x]!;
        this.bpLineSweep(
          lamC.subarray(x * H, (x + 1) * H),
          cols[x]!,
          this.colFixedB,
          msgC.subarray(x * H, (x + 1) * H),
        );
      }
      let maxDelta = 0;
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          const b = msgR[y * W + x]! + msgC[x * H + y]!;
          const d = Math.abs(b - prevBelief[y * W + x]!);
          if (d > maxDelta) maxDelta = d;
          belief[y * W + x] = b;
        }
      }
      prevBelief.set(belief);
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          lamR[y * W + x] = msgC[x * H + y]!;
          lamC[x * H + y] = msgR[y * W + x]!;
        }
      }
      if (maxDelta < BP_EPS) break;
    }
    return belief;
  }

  /**
   * BP-guided DFS from a propagated grid. Branches on unknown cells in
   * descending |belief| order, believed value first. With `jump`, a
   * contradiction jumps back to the deepest branch decision whose cell lies
   * in the violated line (a heuristic: it can prune away the solution, so
   * it is only a fallback attempt).
   */
  private solveBPGuided(grid: Int8Array, belief: Float64Array, maxNodes: number, jump: boolean): { grid: Int8Array; solved: boolean } {
    const { width: W, height: H } = this.p;
    const order: number[] = [];
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) order.push(i);
    order.sort((a, b) => Math.abs(belief[b]!) - Math.abs(belief[a]!));
    const valueOf = (cell: number): number => (belief[cell]! > 0 ? FILLED : EMPTY);
    type Frame = { grid: Int8Array; depth: number; tried: number; cell: number };
    const stack: Frame[] = [{ grid, depth: 0, tried: 0, cell: -1 }];
    while (stack.length > 0) {
      const frame = stack[stack.length - 1]!;
      if (frame.tried >= 2 || this.nodes >= maxNodes || this.overBudget) {
        stack.pop();
        continue;
      }
      let d = frame.depth;
      while (d < order.length && frame.grid[order[d]!] !== UNKNOWN) d++;
      if (d >= order.length) {
        stack.pop();
        continue;
      }
      const cell = order[d]!;
      const first = valueOf(cell);
      const value = frame.tried === 0 ? first : first === FILLED ? EMPTY : FILLED;
      frame.tried++;
      const child = frame.grid.slice();
      child[cell] = value;
      const cdr = new Uint8Array(H);
      const cdc = new Uint8Array(W);
      cdr[((cell / W) | 0)] = 1;
      cdc[cell % W] = 1;
      this.badLine = null;
      const s = this.propagate(child, cdr, cdc);
      this.nodes++;
      if (s === 'solved') return { grid: child, solved: true };
      if (s === 'contradiction' && jump && this.badLine) {
        const bad = this.badLine;
        const inLine = (c: number): boolean =>
          bad.kind === 'row' ? ((c / W) | 0) === bad.idx : c % W === bad.idx;
        let target = -1;
        for (let i = stack.length - 1; i >= 0; i--) {
          if (stack[i]!.cell >= 0 && inLine(stack[i]!.cell)) {
            target = i;
            break;
          }
        }
        if (target >= 0 && target < stack.length - 1) {
          stack.length = target + 1;
        }
        continue;
      }
      if (s !== 'stuck') continue;
      stack.push({ grid: child, depth: d + 1, tried: 0, cell });
    }
    return { grid, solved: false };
  }

  /** Solve one puzzle; tries the attempts in order until one succeeds. */
  solve(): { grid: Int8Array; solved: boolean } {
    const { width: W, height: H } = this.p;
    const grid = new Int8Array(W * H);
    const dr = new Uint8Array(H).fill(1);
    const dc = new Uint8Array(W).fill(1);
    let status = this.propagate(grid, dr, dc);
    if (status === 'solved') return { grid, solved: true };
    if (status !== 'stuck') return { grid, solved: false };
    const cells = W * H;
    // Small puzzle: exact probing plus plain search. The probe usually
    // leaves only a handful of cells, so the search is tiny.
    if (cells <= SMALL_PUZZLE_CELLS) {
      status = this.probe(grid);
      if (status === 'solved') return { grid, solved: true };
      if (status !== 'stuck') return { grid, solved: false };
      if (!this.resetBudget(MAX_WORK_SMALL)) return { grid, solved: false };
      return this.solvePlain(grid);
    }
    // Nothing left to spend on search: return the partial grid.
    if (this.puzzleWorkCap - this.work < MIN_WORK_TO_ATTEMPT) return { grid, solved: false };
    // Medium puzzle: belief-guided search first (cheap when it works),
    // then the exact probe + plain search (the only route for some
    // puzzles), then belief-guided search with fewer iterations and a
    // much larger node budget.
    if (cells <= MEDIUM_PUZZLE_CELLS) {
      const belief60 = this.runBP(BP_ITERS_60, grid);
      if (this.resetBudget(MAX_WORK_BP60)) {
        const r = this.solveBPGuided(grid, belief60, MAX_NODES_BP60, false);
        if (r.solved) return r;
      }
      // The probe runs between attempts, so it needs a fresh budget base;
      // otherwise the previous attempt's spent cap would stop it at once.
      this.resetBudget();
      status = this.probe(grid);
      if (status === 'solved') return { grid, solved: true };
      if (status === 'stuck' && this.resetBudget(MAX_WORK_PROBE_DFS)) {
        const r = this.solvePlain(grid);
        if (r.solved) return r;
      }
      const belief25 = this.runBP(BP_ITERS_25, grid);
      if (this.resetBudget(MAX_WORK_BP25)) {
        const r = this.solveBPGuided(grid, belief25, MAX_NODES_BP25, false);
        if (r.solved) return r;
      }
      return { grid, solved: false };
    }
    // Large puzzle: belief propagation, then guided search. Attempts in
    // order: BP with 60 iterations (its beliefs solve most large puzzles),
    // BP with 25 iterations and a much larger node budget (its beliefs are
    // better on the puzzles where 60 iterations drift), then the
    // conflict-jumping search over the 60-iteration beliefs.
    const belief60 = this.runBP(BP_ITERS_60, grid);
    if (this.resetBudget(MAX_WORK_BP60)) {
      const r = this.solveBPGuided(grid, belief60, MAX_NODES_BP60, false);
      if (r.solved) return r;
    }
    const belief25 = this.runBP(BP_ITERS_25, grid);
    if (this.resetBudget(MAX_WORK_BP25)) {
      const r = this.solveBPGuided(grid, belief25, MAX_NODES_BP25, false);
      if (r.solved) return r;
    }
    if (this.resetBudget(MAX_WORK_JUMP)) {
      const r = this.solveBPGuided(grid, belief60, MAX_NODES_BP60, true);
      if (r.solved) return r;
    }
    // Last resort: the BP maximum-a-posteriori grid (complete and valid
    // format; it may violate a few lines and score 0, like a partial grid).
    const map = new Int8Array(W * H);
    for (let i = 0; i < map.length; i++) map[i] = belief60[i]! > 0 ? FILLED : EMPTY;
    return { grid: map, solved: false };
  }
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
// One work budget for the whole set: it bounds the total wall time without
// reading the clock, so a pathological set cannot time the run out (a timed
// out run scores nothing at all). Each puzzle gets a cap by size class, and
// a reserve is kept for every puzzle still to come, so one hard puzzle
// cannot starve the easy ones after it.
const sharedWork = { left: GLOBAL_WORK_BUDGET };
const ids = readdirSync(I).sort();
ids.forEach((id, idx) => {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const cells = puzzle.width * puzzle.height;
  const classCap = cells <= SMALL_PUZZLE_CELLS ? CAP_SMALL
    : cells <= MEDIUM_PUZZLE_CELLS ? CAP_MEDIUM : CAP_LARGE;
  const reserve = RESERVE_PER_REMAINING * (ids.length - idx - 1);
  const solver = new Solver(puzzle);
  solver.sharedWork = sharedWork;
  solver.puzzleWorkCap = Math.min(classCap, Math.max(0, sharedWork.left - reserve));
  const { grid } = solver.solve();
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
});
