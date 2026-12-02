// Nonogram solver: exact line solving (forward/backward DP) to a fixed point,
// full probing at every search node, and deterministic depth-first search.
// Work is budgeted in line-solve calls, never by the wall clock, so two runs
// write identical bytes. Only Node built-ins are used; erasable TypeScript only.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;
// propagate() outcomes
const STUCK = 0;
const SOLVED = 1;
const CONTRADICTION = 2;

type Puzzle = { w: number; h: number; rows: number[][]; cols: number[][] };

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const parts = lines[0]!.trim().split(/\s+/);
  const w = Number(parts[0]);
  const h = Number(parts[1]);
  const clue = (l: string): number[] => {
    const t = l.trim();
    return t === '0' || t === '' ? [] : t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  for (let y = 0; y < h; y++) rows.push(clue(lines[1 + y] ?? '0'));
  const cols: number[][] = [];
  for (let x = 0; x < w; x++) cols.push(clue(lines[1 + h + x] ?? '0'));
  return { w, h, rows, cols };
}

function lineClue(cells: Int8Array): number[] {
  const out: number[] = [];
  let run = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === FILLED) run++;
    else if (run > 0) { out.push(run); run = 0; }
  }
  if (run > 0) out.push(run);
  return out;
}

function verifyPuzzle(p: Puzzle, grid: Int8Array): boolean {
  const row = new Int8Array(p.w);
  const col = new Int8Array(p.h);
  const same = (a: number[], b: number[]): boolean =>
    a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < p.h; y++) {
    for (let x = 0; x < p.w; x++) row[x] = grid[y * p.w + x];
    if (!same(lineClue(row), p.rows[y]!)) return false;
  }
  for (let x = 0; x < p.w; x++) {
    for (let y = 0; y < p.h; y++) col[y] = grid[y * p.w + x];
    if (!same(lineClue(col), p.cols[x]!)) return false;
  }
  return true;
}

class Solver {
  p: Puzzle;
  work = 0;
  budget: number;
  outOfBudget = false;
  solution: Int8Array | null = null;
  // scratch, reused by every line solve (no allocation in the hot loop)
  stride: number;
  fwd: Uint8Array;
  bwd: Uint8Array;
  emptyPref: Int32Array;
  filledPref: Int32Array;
  canEmpty: Uint8Array;
  fillMark: Int32Array;
  lineBuf: Int8Array;
  outBuf: Int8Array;
  colBuf: Int8Array;
  colOut: Int8Array;

  probing = true;
  constructor(p: Puzzle, budget: number, probing = true) {
    this.p = p;
    this.budget = budget;
    this.probing = probing;
    const maxL = Math.max(p.w, p.h);
    let maxK = 0;
    for (const c of p.rows) maxK = Math.max(maxK, c.length);
    for (const c of p.cols) maxK = Math.max(maxK, c.length);
    this.stride = maxL + 1;
    this.fwd = new Uint8Array((maxK + 1) * this.stride);
    this.bwd = new Uint8Array((maxK + 1) * this.stride);
    this.emptyPref = new Int32Array(maxL + 1);
    this.filledPref = new Int32Array(maxL + 1);
    this.canEmpty = new Uint8Array(maxL);
    this.fillMark = new Int32Array(maxL + 1);
    this.lineBuf = new Int8Array(maxL);
    this.outBuf = new Int8Array(maxL);
    this.colBuf = new Int8Array(maxL);
    this.colOut = new Int8Array(maxL);
  }

  // Solve one line exactly: write every cell all consistent placements agree
  // on into `out` (UNKNOWN where placements disagree). False = no placement fits.
  solveLine(line: Int8Array, clue: number[], out: Int8Array): boolean {
    const L = line.length;
    const k = clue.length;
    const S = this.stride;
    const fwd = this.fwd;
    const bwd = this.bwd;
    const emptyPref = this.emptyPref;
    const filledPref = this.filledPref;
    for (let i = 0; i < L; i++) {
      emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
      filledPref[i + 1] = filledPref[i] + (line[i] === FILLED ? 1 : 0);
    }
    // fwd[j*S+i]: blocks 0..j-1 fit in [0, i). Prefix differences are inlined
    // in the loops below via emptyPref/filledPref (no closure calls).
    for (let i = 0; i <= L; i++) fwd[i] = filledPref[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) fwd[j * S] = 0; // no blocks fit in zero cells
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * S;
      const prev = (j - 1) * S;
      for (let i = 1; i <= L; i++) {
        let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
        const s = i - len;
        if (!ok && s >= 0 && emptyPref[i]! - emptyPref[s]! === 0) {
          if (j === 1) ok = fwd[s] === 1;
          else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
        }
        fwd[base + i] = ok ? 1 : 0;
      }
    }
    if (fwd[k * S + L] !== 1) return false;
    // bwd[j*S+i]: blocks j..k-1 fit in [i, L).
    const kb = k * S;
    for (let i = 0; i <= L; i++) bwd[kb + i] = filledPref[L]! - filledPref[i]! === 0 ? 1 : 0;
    for (let j = 0; j < k; j++) bwd[j * S + L] = 0; // remaining blocks fit in zero cells
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      const base = j * S;
      const next = (j + 1) * S;
      for (let i = L - 1; i >= 0; i--) {
        let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
        const e = i + len;
        if (!ok && e <= L && emptyPref[e]! - emptyPref[i]! === 0) {
          if (j === k - 1) ok = bwd[kb + e] === 1;
          else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
        }
        bwd[base + i] = ok ? 1 : 0;
      }
    }
    // Cells that may be empty: some split point j with fwd before and bwd after.
    this.canEmpty.fill(0, 0, L);
    for (let c = 0; c < L; c++) {
      if (line[c] === FILLED) continue;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * S + c] === 1 && bwd[j * S + c + 1] === 1) { this.canEmpty[c] = 1; break; }
      }
    }
    // Cells forced filled: covered by some consistent placement of a block.
    this.fillMark.fill(0, 0, L + 1);
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      for (let s = 0; s + len <= L; s++) {
        if (emptyPref[s + len]! - emptyPref[s]! !== 0) continue;
        const left = j === 0
          ? fwd[s] === 1
          : s >= 1 && line[s - 1] !== FILLED && fwd[j * S + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right = j === k - 1
          ? bwd[kb + e] === 1
          : e < L && line[e] !== FILLED && bwd[(j + 1) * S + e + 1] === 1;
        if (!right) continue;
        this.fillMark[s]!++;
        this.fillMark[e]!--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += this.fillMark[c]!;
      const f = run > 0;
      const e = this.canEmpty[c] === 1;
      if (!f && !e) return false;
      out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
    return true;
  }

  // Line solving to a fixed point. Dirty flags say which lines may have moved.
  propagate(grid: Int8Array, rowDirty: Uint8Array, colDirty: Uint8Array): number {
    const { w: W, h: H } = this.p;
    for (let more = true; more;) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          const v = grid[y * W + x]!;
          this.lineBuf[x] = v;
          if (v === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.work > this.budget) { this.outOfBudget = true; return STUCK; }
        const line = this.lineBuf.subarray(0, W);
        const out = this.outBuf.subarray(0, W);
        if (!this.solveLine(line, this.p.rows[y]!, out)) return CONTRADICTION;
        for (let x = 0; x < W; x++) {
          if (out[x] !== line[x]) {
            grid[y * W + x] = out[x]!;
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
          const v = grid[y * W + x]!;
          this.colBuf[y] = v;
          if (v === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.work > this.budget) { this.outOfBudget = true; return STUCK; }
        const line = this.colBuf.subarray(0, H);
        const out = this.colOut.subarray(0, H);
        if (!this.solveLine(line, this.p.cols[x]!, out)) return CONTRADICTION;
        for (let y = 0; y < H; y++) {
          if (out[y] !== line[y]) {
            grid[y * W + x] = out[y]!;
            rowDirty[y] = 1;
            more = true;
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return STUCK;
    return verifyPuzzle(this.p, grid) ? SOLVED : CONTRADICTION;
  }

  allDirty(): [Uint8Array, Uint8Array] {
    return [new Uint8Array(this.p.h).fill(1), new Uint8Array(this.p.w).fill(1)];
  }

  singleDirty(cell: number): [Uint8Array, Uint8Array] {
    const dr = new Uint8Array(this.p.h);
    const dc = new Uint8Array(this.p.w);
    dr[((cell / this.p.w) | 0)] = 1;
    dc[cell % this.p.w] = 1;
    return [dr, dc];
  }

  // Probing: try each unknown cell both ways; a contradicting value is ruled
  // out, and cells both trials agree on are fixed. Repeats until no progress.
  probe(grid: Int8Array): number {
    const [dr0, dc0] = this.allDirty();
    let st = this.propagate(grid, dr0, dc0);
    if (st !== STUCK || this.outOfBudget) return st;
    const N = grid.length;
    for (let moved = true; moved;) {
      moved = false;
      for (let cell = 0; cell < N; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        if (this.outOfBudget) return STUCK;
        const g1 = grid.slice();
        g1[cell] = FILLED;
        const [a1, b1] = this.singleDirty(cell);
        const s1 = this.propagate(g1, a1, b1);
        if (s1 === SOLVED) { grid.set(g1); return SOLVED; }
        const g2 = grid.slice();
        g2[cell] = EMPTY;
        const [a2, b2] = this.singleDirty(cell);
        const s2 = this.propagate(g2, a2, b2);
        if (s2 === SOLVED) { grid.set(g2); return SOLVED; }
        if (this.outOfBudget) return STUCK;
        if (s1 === CONTRADICTION && s2 === CONTRADICTION) return CONTRADICTION;
        if (s1 === CONTRADICTION) { grid.set(g2); moved = true; continue; }
        if (s2 === CONTRADICTION) { grid.set(g1); moved = true; continue; }
        let changed = false;
        for (let i = 0; i < N; i++) {
          if (grid[i] === UNKNOWN && g1[i] !== UNKNOWN && g1[i] === g2[i]) {
            grid[i] = g1[i]!;
            changed = true;
          }
        }
        if (changed) {
          const [dr, dc] = this.allDirty();
          st = this.propagate(grid, dr, dc);
          if (st !== STUCK || this.outOfBudget) return st;
          moved = true;
        }
      }
    }
    return STUCK;
  }

  branchCell(grid: Int8Array): number {
    const { w: W, h: H } = this.p;
    let best = -1;
    let bestCount = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0;
      let first = -1;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
      }
      if (n > 0 && n < bestCount) { bestCount = n; best = first; }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      let first = -1;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
      }
      if (n > 0 && n < bestCount) { bestCount = n; best = first; }
    }
    return best;
  }

  dfs(grid: Int8Array, changedCell = -1): boolean {
    if (this.solution !== null || this.outOfBudget) return this.solution !== null;
    const st = this.probing
      ? this.probe(grid)
      : this.propagate(grid, ...(changedCell < 0 ? this.allDirty() : this.singleDirty(changedCell)));
    if (st === SOLVED) { this.solution = grid.slice(); return true; }
    if (st !== STUCK || this.outOfBudget) return false;
    const cell = this.branchCell(grid);
    if (cell < 0) return false;
    for (const v of [FILLED, EMPTY]) {
      const g = grid.slice();
      g[cell] = v;
      if (this.dfs(g, cell)) return true;
      if (this.outOfBudget || this.solution !== null) return this.solution !== null;
    }
    return false;
  }

  solve(): Int8Array {
    const grid = new Int8Array(this.p.w * this.p.h);
    this.dfs(grid);
    if (this.solution !== null) return this.solution;
    // Fallback: line solving only, unknowns left empty (valid format, 0 points).
    // A fresh solver: the search above may have spent this solver's budget.
    const fbSolver = new Solver(this.p, 100000);
    const fb = new Int8Array(this.p.w * this.p.h);
    const [dr, dc] = fbSolver.allDirty();
    fbSolver.propagate(fb, dr, dc);
    return fb;
  }
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const lines: string[] = [];
  for (let y = 0; y < p.h; y++) {
    let s = '';
    for (let x = 0; x < p.w; x++) s += grid[y * p.w + x] === FILLED ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  // Work budget scales with size; counted in line solves, never in wall time.
  // Medium puzzles vary a lot in difficulty (fresh draws needed up to ~660k
  // line solves, and some need far more), so they get the largest budget.
  // Large puzzles (60-70 a side) resist
  // probing, so they get a small line-solving-only budget: a lottery ticket,
  // never a time sink.
  const s = puzzle.w + puzzle.h;
  const big = s >= 110;
  const budget = big ? 30000 : s >= 60 ? 700000 : 60000;
  const solver = new Solver(puzzle, budget, !big);
  const grid = solver.solve();
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
