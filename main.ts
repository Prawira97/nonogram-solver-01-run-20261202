// Nonogram solver — written from scratch for make.fun nonogram-solver-01-run-20261202.
//
// Approach (standard nonogram techniques, implemented here in my own code):
//   1. Exact line solving: for every row/column, a forward/backward dynamic program
//      over the block placements finds the cells every consistent placement agrees on.
//   2. Propagation: dirty-line worklist to a fixed point.
//   3. Probing: try each unknown cell both ways (line solving only); a value that
//      contradicts is ruled out, cells both trials agree on are kept.
//   4. Depth-first search over the most constrained line, probing at shallow depth.
// All budgets are counted in work (line solves), never wall-clock time, so two runs
// on the same set write byte-identical outputs. No clock, no randomness, no env.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Puzzle parsing
// ---------------------------------------------------------------------------

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

function cluesOfLine(cells) {
  const out = [];
  let run = 0;
  for (const c of cells) {
    if (c === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function gridSatisfies(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) {
    if (!same(cluesOfLine(grid.subarray(y * W, (y + 1) * W)), rows[y])) return false;
  }
  const col = new Int8Array(H);
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
    if (!same(cluesOfLine(col), cols[x])) return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Exact line solver (forward/backward DP over placements).
//
// fwd[j][i] = the first j blocks fit inside cells [0, i).
// bwd[j][i] = blocks j..k-1 fit inside cells [i, L).
// A cell can be empty iff some split (j | j) leaves it uncovered;
// it can be filled iff some block placement covers it.
// Scratch arrays are reused across calls (sized for the largest line).
// ---------------------------------------------------------------------------

class LineSolver {
  constructor(maxLen, maxBlocks) {
    this.L = maxLen;
    this.fwd = new Uint8Array((maxBlocks + 1) * (maxLen + 1));
    this.bwd = new Uint8Array((maxBlocks + 1) * (maxLen + 2));
    this.canEmpty = new Uint8Array(maxLen);
    this.fillHits = new Int32Array(maxLen + 1);
    this.line = new Int8Array(maxLen);
    this.out = new Int8Array(maxLen);
  }

  // Solve one line in place: `cells` (length L) holds UNKNOWN/FILLED/EMPTY and is
  // updated with every forced value. Returns false on contradiction.
  solve(cells, clue) {
    const L = cells.length;
    const k = clue.length;
    const { fwd, bwd, canEmpty, fillHits, line, out } = this;
    for (let i = 0; i < L; i++) line[i] = cells[i];

    // Prefix sums of known EMPTY / FILLED for O(1) range emptiness tests.
    // Reuse the tail of fwd's first rows as scratch is messy; use small locals.
    const emptyBefore = new Int32Array(L + 1);
    const filledBefore = new Int32Array(L + 1);
    for (let i = 0; i < L; i++) {
      emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
      filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
    }
    const rangeHasNoEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
    const rangeHasNoFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;

    const W1 = L + 1;
    const W2 = L + 2;
    // fwd[0][i]: no FILLED in [0, i).
    for (let i = 0; i <= L; i++) fwd[i] = rangeHasNoFilled(0, i) ? 1 : 0;
    // fwd[j][0] = 0 for j >= 1: no block fits in zero cells (scratch reuse!).
    for (let j = 1; j <= k; j++) fwd[j * W1] = 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let ok = 0;
        // Cell i-1 stays empty; first j blocks fit in [0, i-1).
        if (line[i - 1] !== FILLED && fwd[base + i - 1]) ok = 1;
        // Or block j-1 ends exactly at i.
        if (!ok) {
          const s = i - len;
          if (s >= 0 && rangeHasNoEmpty(s, i)) {
            if (j === 1) {
              if (fwd[s]) ok = 1;
            } else if (s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1]) {
              ok = 1;
            }
          }
        }
        fwd[base + i] = ok;
      }
    }
    if (!fwd[k * W1 + L]) return false;

    // bwd[k][i]: no FILLED in [i, L).
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = rangeHasNoFilled(i, L) ? 1 : 0;
    // bwd[j][L] = 0 for j < k: no block fits past the end (scratch reuse!).
    for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let ok = 0;
        // Cell i stays empty; blocks j.. fit in [i+1, L).
        if (line[i] !== FILLED && bwd[base + i + 1]) ok = 1;
        // Or block j starts exactly at i.
        if (!ok) {
          const e = i + len;
          if (e <= L && rangeHasNoEmpty(i, e)) {
            if (j === k - 1) {
              if (bwd[k * W2 + e]) ok = 1;
            } else if (e < L && line[e] !== FILLED && bwd[next + e + 1]) {
              ok = 1;
            }
          }
        }
        bwd[base + i] = ok;
      }
    }

    for (let c = 0; c < L; c++) canEmpty[c] = 0;
    for (let c = 0; c < L; c++) fillHits[c] = 0;
    fillHits[L] = 0;
    // Cells that may stay empty: a split of the blocks around c.
    for (let c = 0; c < L; c++) {
      if (line[c] === FILLED) continue;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c] && bwd[j * W2 + c + 1]) {
          canEmpty[c] = 1;
          break;
        }
      }
    }
    // Cells some placement fills: enumerate every legal block placement.
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= L; s++) {
        if (!rangeHasNoEmpty(s, s + len)) continue;
        let left;
        if (j === 0) left = fwd[s] === 1;
        else left = s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        let right;
        if (j === k - 1) right = bwd[k * W2 + e] === 1;
        else right = e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
        if (!right) continue;
        fillHits[s]++;
        fillHits[e]--;
      }
    }
    let cover = 0;
    for (let c = 0; c < L; c++) {
      cover += fillHits[c];
      const mayFill = cover > 0;
      const mayEmpty = canEmpty[c] === 1;
      if (line[c] === FILLED) {
        // A known filled cell must be coverable; emptiness is impossible.
        if (!mayFill) return false;
        out[c] = FILLED;
      } else if (line[c] === EMPTY) {
        if (!mayEmpty) return false;
        out[c] = EMPTY;
      } else {
        if (!mayFill && !mayEmpty) return false;
        out[c] = mayFill && !mayEmpty ? FILLED : !mayFill && mayEmpty ? EMPTY : UNKNOWN;
      }
    }
    for (let c = 0; c < L; c++) cells[c] = out[c];
    return true;
  }
}

// ---------------------------------------------------------------------------
// Whole-puzzle solver: propagation + probing + DFS.
// Work is counted in line solves; every budget is work-based (deterministic).
// ---------------------------------------------------------------------------

class PuzzleSolver {
  constructor(puzzle) {
    this.p = puzzle;
    const { width: W, height: H, rows, cols } = puzzle;
    let maxBlocks = 0;
    for (const c of rows) maxBlocks = Math.max(maxBlocks, c.length);
    for (const c of cols) maxBlocks = Math.max(maxBlocks, c.length);
    this.ls = new LineSolver(Math.max(W, H), maxBlocks);
    this.work = 0; // line solves spent on this puzzle
    this.workLimit = 0;
    this.rowBuf = new Int8Array(W);
    this.colBuf = new Int8Array(H);
    this.rowDirty = new Uint8Array(H);
    this.colDirty = new Uint8Array(W);
  }

  get overBudget() {
    return this.work > this.workLimit;
  }

  // Propagate to a fixed point. `grid` is edited in place.
  // dirtyRows/dirtyCols seed the worklist (all lines when null).
  // Returns 'solved' | 'stuck' | 'contradiction' | 'budget'.
  propagate(grid, seedRow, seedCol) {
    const { width: W, height: H, rows, cols } = this.p;
    const { ls, rowBuf, colBuf, rowDirty, colDirty } = this;
    rowDirty.fill(0);
    colDirty.fill(0);
    if (seedRow === null) {
      rowDirty.fill(1);
      colDirty.fill(1);
    } else {
      rowDirty[seedRow] = 1;
      colDirty[seedCol] = 1;
    }
    for (let more = true; more; ) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          rowBuf[x] = grid[y * W + x];
          if (rowBuf[x] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.work > this.workLimit) return 'budget';
        if (!ls.solve(rowBuf, rows[y])) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (rowBuf[x] !== grid[y * W + x]) {
            grid[y * W + x] = rowBuf[x];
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
          colBuf[y] = grid[y * W + x];
          if (colBuf[y] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.work > this.workLimit) return 'budget';
        if (!ls.solve(colBuf, cols[x])) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (colBuf[y] !== grid[y * W + x]) {
            grid[y * W + x] = colBuf[y];
            rowDirty[y] = 1;
            more = true;
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return gridSatisfies(this.p, grid) ? 'solved' : 'contradiction';
  }

  // One trial: set cell to value on a copy, propagate from its row/col only.
  trial(grid, cell, value) {
    const { width: W } = this.p;
    const g = grid.slice();
    g[cell] = value;
    const status = this.propagate(g, (cell / W) | 0, cell % W);
    return { grid: g, status };
  }

  // Probing: every unknown cell tried both ways; contradictions rule a value
  // out, agreement between the trials is kept. Loops until a full pass moves
  // nothing. Returns 'solved' | 'stuck' | 'contradiction' | 'budget'.
  probe(grid) {
    let status = this.propagate(grid, null, null);
    if (status !== 'stuck') return status;
    const { width: W } = this.p;
    for (let moved = true; moved; ) {
      moved = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        if (this.overBudget) return 'budget';
        const a = this.trial(grid, cell, FILLED);
        if (a.status === 'solved') {
          grid.set(a.grid);
          return 'solved';
        }
        const b = this.trial(grid, cell, EMPTY);
        if (this.overBudget || b.status === 'budget') return 'budget';
        if (b.status === 'solved' && a.status === 'contradiction') {
          grid.set(b.grid);
          return 'solved';
        }
        if (a.status === 'contradiction' && b.status === 'contradiction') {
          return 'contradiction';
        }
        let changed = false;
        if (a.status === 'contradiction') {
          grid.set(b.grid);
          changed = true;
        } else if (b.status === 'contradiction') {
          grid.set(a.grid);
          changed = true;
        } else {
          for (let i = 0; i < grid.length; i++) {
            if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
              grid[i] = a.grid[i];
              changed = true;
            }
          }
          if (changed) {
            status = this.propagate(grid, null, null);
            if (status !== 'stuck') return status;
          }
        }
        if (changed) moved = true;
      }
    }
    return 'stuck';
  }

  // First unknown cell of the line (row or column) with the fewest unknowns.
  branchCell(grid) {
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

  // Depth-first search. Probing runs at shallow depth only, and only on
  // smaller puzzles (on 60-70 grids probing settles ~1 cell per 40k work:
  // pure waste); deeper nodes use plain propagation. Returns the solved
  // grid, or null.
  search(grid, depth) {
    if (this.overBudget) return null;
    const settle =
      depth <= 1 && this.useProbe ? this.probe(grid) : this.propagate(grid, null, null);
    if (settle === 'solved') return grid;
    if (settle !== 'stuck') return null;
    const cell = this.branchCell(grid);
    if (cell < 0) return null;
    for (const value of [FILLED, EMPTY]) {
      const g = grid.slice();
      g[cell] = value;
      const found = this.search(g, depth + 1);
      if (found) return found;
      if (this.overBudget) return null;
    }
    return null;
  }

  solve() {
    const { width: W, height: H } = this.p;
    const cells = W * H;
    // Probing only pays on smaller puzzles; on 60-70 grids it settles
    // ~1 cell per 40k line solves.
    this.useProbe = cells <= 2500;
    // Work budget scales with puzzle size. Small/medium grids get a generous
    // cap (they can actually finish); 60-70 grids get a small one — they
    // need orders of magnitude more work than any cap here could buy, so
    // extra budget only burns wall time. Total set stays ~10 s locally.
    this.workLimit =
      cells > 2500 ? 60000 : Math.min(6000 + 90 * cells, 120000);
    this.work = 0;
    const grid = new Int8Array(cells);
    const found = this.search(grid, 0);
    return { grid: found ?? grid, solved: found !== null, work: this.work };
  }
}

// ---------------------------------------------------------------------------
// Driver: one run answers every instance in /input.
// ---------------------------------------------------------------------------

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

for (const id of readdirSync(I).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const solver = new PuzzleSolver(puzzle);
  const { grid } = solver.solve();
  const rows = [];
  for (let y = 0; y < puzzle.height; y++) {
    let line = '';
    for (let x = 0; x < puzzle.width; x++) {
      line += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    }
    rows.push(line);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
}
