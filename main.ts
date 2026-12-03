// Nonogram solver for make.fun nonogram-solver-01.
// Exact line solving (forward/backward block-placement DP per line),
// propagation to a fixed point, full probing (every unknown cell tried both
// ways, contradictions and common deductions merged), and depth-first search
// with probing at every node. All budgets are counted in line solves, never
// in wall-clock time, so two runs produce identical output.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// Cell values: 0 = unknown, 1 = filled, 2 = empty.

// ---------------------------------------------------------------------------
// Line solving. solveLine(cells, n, clue, out): out receives every cell that
// has the same value in all completions of the line (other cells keep their
// input value). Returns false when the line has no completion.
// fwd[j][i]: the first j blocks fit in cells [0, i). bwd[j][i]: blocks
// j..k-1 fit in cells [i, n). A cell can be empty when some split j has
// fwd[j][c] and bwd[j][c+1]; it can be filled when some feasible block
// placement covers it.
// ---------------------------------------------------------------------------
const MAXN = 128;
const eB = new Int32Array(MAXN + 1);
const fB = new Int32Array(MAXN + 1);
const fwd = new Uint8Array((MAXN + 1) * (MAXN + 1));
const bwd = new Uint8Array((MAXN + 1) * (MAXN + 2));
const fillMark = new Int32Array(MAXN + 1);

function solveLine(cells, n, clue, out) {
  const k = clue.length;
  eB[0] = 0; fB[0] = 0;
  for (let i = 0; i < n; i++) {
    eB[i + 1] = eB[i] + (cells[i] === 2 ? 1 : 0);
    fB[i + 1] = fB[i] + (cells[i] === 1 ? 1 : 0);
  }
  const noEmpty = (a, b) => eB[b] - eB[a] === 0;
  const noFilled = (a, b) => fB[b] - fB[a] === 0;
  const W1 = n + 1, W2 = n + 2;
  for (let i = 0; i <= n; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) fwd[j * W1] = 0; // no block fits in 0 cells (scratch is shared: clear it)
  for (let j = 0; j < k; j++) bwd[j * W2 + n] = 0; // blocks remain at position n (same)
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= n; i++) {
      let ok = fwd[j * W1 + i - 1] === 1 && cells[i - 1] !== 1;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && cells[s - 1] !== 1 && fwd[(j - 1) * W1 + s - 1] === 1;
      }
      fwd[j * W1 + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + n] !== 1) return false;
  for (let i = 0; i <= n; i++) bwd[k * W2 + i] = noFilled(i, n) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = n - 1; i >= 0; i--) {
      let ok = cells[i] !== 1 && bwd[j * W2 + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= n && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < n && cells[e] !== 1 && bwd[(j + 1) * W2 + e + 1] === 1;
      }
      bwd[j * W2 + i] = ok ? 1 : 0;
    }
  }
  fillMark.fill(0, 0, n + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= n; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && cells[s - 1] !== 1 && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < n && cells[e] !== 1 && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++; fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < n; c++) {
    run += fillMark[c];
    const canF = run > 0;
    let canE = false;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { canE = true; break; }
    }
    if (!canF && !canE) return false;
    out[c] = canF && canE ? cells[c] : canF ? 1 : 2;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Solver: propagation, probing, search. Work is counted in line solves.
// ---------------------------------------------------------------------------
class Solver {
  constructor(W, H, rowClues, colClues) {
    this.W = W; this.H = H;
    this.rows = rowClues; this.cols = colClues;
    this.rowBuf = new Int8Array(W); this.rowOut = new Int8Array(W);
    this.colBuf = new Int8Array(H); this.colOut = new Int8Array(H);
    this.work = 0;
    this.workLimit = Infinity;
    this.out = false; // budget exhausted
  }

  // Propagate to a fixed point. dirtyRows/dirtyCols: Uint8Array or null.
  // Returns 'solved' | 'stuck' | 'contradiction'. Mutates grid.
  propagate(grid, dirtyRows, dirtyCols) {
    const { W, H } = this;
    const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
    const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
    for (let more = true; more;) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) { this.rowBuf[x] = grid[y * W + x]; if (this.rowBuf[x] === 0) unknown++; }
        if (unknown === 0) continue;
        if (++this.work > this.workLimit) { this.out = true; return 'stuck'; }
        if (!solveLine(this.rowBuf, W, this.rows[y], this.rowOut)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (this.rowOut[x] !== this.rowBuf[x]) { grid[y * W + x] = this.rowOut[x]; colDirty[x] = 1; more = true; }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) { this.colBuf[y] = grid[y * W + x]; if (this.colBuf[y] === 0) unknown++; }
        if (unknown === 0) continue;
        if (++this.work > this.workLimit) { this.out = true; return 'stuck'; }
        if (!solveLine(this.colBuf, H, this.cols[x], this.colOut)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (this.colOut[y] !== this.colBuf[y]) { grid[y * W + x] = this.colOut[y]; rowDirty[y] = 1; more = true; }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === 0) return 'stuck';
    return this.verify(grid) ? 'solved' : 'contradiction';
  }

  verify(grid) {
    const { W, H } = this;
    const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
    const runsOf = (cells) => { const r = []; let c = 0; for (const v of cells) { if (v === 1) c++; else if (c) { r.push(c); c = 0; } } if (c) r.push(c); return r; };
    for (let y = 0; y < H; y++) if (!same(runsOf(grid.subarray(y * W, (y + 1) * W)), this.rows[y])) return false;
    for (let x = 0; x < W; x++) { const col = []; for (let y = 0; y < H; y++) col.push(grid[y * W + x]); if (!same(runsOf(col), this.cols[x])) return false; }
    return true;
  }

  // One probing trial: grid copy with cell set, propagated from that cell's
  // row and column only.
  trial(grid, cell, value) {
    const { W, H } = this;
    const g = new Int8Array(grid);
    g[cell] = value;
    const dr = new Uint8Array(H); const dc = new Uint8Array(W);
    dr[(cell / W) | 0] = 1; dc[cell % W] = 1;
    const status = this.propagate(g, dr, dc);
    return { grid: g, status };
  }

  // Probing: propagate, then repeatedly try every unknown cell both ways;
  // a contradicting value is ruled out (the other trial's grid is adopted),
  // and cells both trials agree on are set. Mutates grid.
  probe(grid) {
    let status = this.propagate(grid, null, null);
    if (status !== 'stuck' || this.out) return status;
    for (let moved = true; moved;) {
      moved = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (grid[cell] !== 0) continue;
        const a = this.trial(grid, cell, 1);
        if (this.out) return 'stuck';
        if (a.status === 'solved') { grid.set(a.grid); return 'solved'; }
        const b = this.trial(grid, cell, 2);
        if (this.out) return 'stuck';
        if (b.status === 'solved' && a.status === 'contradiction') { grid.set(b.grid); return 'solved'; }
        if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
        let changed = false;
        if (a.status === 'contradiction') { grid.set(b.grid); changed = true; }
        else if (b.status === 'contradiction') { grid.set(a.grid); changed = true; }
        else {
          for (let i = 0; i < grid.length; i++) {
            if (grid[i] === 0 && a.grid[i] !== 0 && a.grid[i] === b.grid[i]) { grid[i] = a.grid[i]; changed = true; }
          }
          if (changed) {
            status = this.propagate(grid, null, null);
            if (status !== 'stuck' || this.out) return status;
          }
        }
        if (changed) moved = true;
      }
    }
    return 'stuck';
  }

  // The unknown cell to branch on: the first unknown cell of the line
  // (row or column) with the fewest unknown cells.
  branchCell(grid) {
    const { W, H } = this;
    let best = -1, bestCount = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0, first = -1;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === 0) { n++; if (first < 0) first = y * W + x; }
      if (n > 0 && n < bestCount) { bestCount = n; best = first; }
    }
    for (let x = 0; x < W; x++) {
      let n = 0, first = -1;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === 0) { n++; if (first < 0) first = y * W + x; }
      if (n > 0 && n < bestCount) { bestCount = n; best = first; }
    }
    return best;
  }

  // Depth-first search with probing at every node. workLimit is in line
  // solves. Returns a solved grid or null; this.rootBest keeps the most
  // determined grid seen (for the fallback answer).
  search(workLimit) {
    this.work = 0;
    this.workLimit = workLimit;
    this.out = false;
    this.rootBest = null;
    let bestUnknowns = Infinity;
    const visit = (grid) => {
      if (this.out) return null;
      const status = this.probe(grid);
      if (this.out) return null;
      if (status === 'solved') return grid;
      if (status === 'contradiction') return null;
      let unknowns = 0;
      for (let i = 0; i < grid.length; i++) if (grid[i] === 0) unknowns++;
      if (unknowns < bestUnknowns) { bestUnknowns = unknowns; this.rootBest = new Int8Array(grid); }
      const cell = this.branchCell(grid);
      for (const v of [1, 2]) {
        const g = new Int8Array(grid);
        g[cell] = v;
        const r = visit(g);
        if (r !== null) return r;
        if (this.out) return null;
      }
      return null;
    };
    return visit(new Int8Array(this.W * this.H));
  }
}

// ---------------------------------------------------------------------------
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [W, H] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return { W, H, rows: lines.slice(1, 1 + H).map(clue), cols: lines.slice(1 + H, 1 + H + W).map(clue) };
}

function gridText(W, H, grid) {
  const out = [];
  for (let y = 0; y < H; y++) {
    let row = '';
    const base = y * W;
    for (let x = 0; x < W; x++) row += grid[base + x] === 1 ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Work budgets in line solves (deterministic; never the clock), tiered by
// puzzle area. Small puzzles need almost nothing; the mid tier is where
// probing pays off; the large tier gets a bounded ticket so the whole set
// always finishes well inside the wall on a slower machine.
function perPuzzleCap(area) {
  if (area <= 900) return 30000;
  if (area <= 2500) return 220000;
  return 110000;
}
const GLOBAL_WORK = 520000;

const jobs = [];
for (const id of readdirSync(I).sort()) {
  const p = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  jobs.push({ id, ...p, area: p.W * p.H });
}
jobs.sort((a, b) => a.area - b.area || (a.id < b.id ? -1 : 1)); // bank the cheap puzzles first

let spent = 0;
for (const job of jobs) {
  const solver = new Solver(job.W, job.H, job.rows, job.cols);
  const limit = Math.max(0, Math.min(perPuzzleCap(job.area), GLOBAL_WORK - spent));
  const grid = solver.search(limit);
  spent += solver.work;
  let out = grid, solved = grid !== null;
  if (!solved) {
    // Fall back to the most determined grid the search saw (valid format).
    out = solver.rootBest ?? new Int8Array(job.W * job.H);
  }
  mkdirSync(join(O, job.id), { recursive: true });
  writeFileSync(join(O, job.id, 'solution.txt'), gridText(job.W, job.H, out));
}
