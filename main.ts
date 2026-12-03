import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { join } from 'node:path';

const input = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const output = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const TOTAL_NODES = 36000;

type Puzzle = { id: string; width: number; height: number; clues: number[][] };
type Line = { cells: number[]; next0: Int16Array; next1: Int16Array; accept: number; forward: Uint8Array; backward: Uint8Array };
type Budget = { left: number };

function readPuzzle(id: string): Puzzle {
  const text = readFileSync(join(input, id, 'puzzle.txt'), 'utf8').replace(/\r/g, '');
  const lines = text.split('\n');
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const clues = lines.slice(1, 1 + height + width).map(line => {
    const s = line.trim();
    return s === '' || s === '0' ? [] : s.split(/\s+/).map(Number);
  });
  return { id, width, height, clues };
}

// A finite-state representation of every legal placement of the blocks.
function makeLine(cells: number[], clue: number[]): Line {
  const zero: number[] = [];
  const one: number[] = [];
  const add = () => { zero.push(-1); one.push(-1); return zero.length - 1; };
  let gap = add();
  for (let b = 0; b < clue.length; b++) {
    zero[gap] = gap;
    let state = gap;
    for (let k = 0; k < clue[b]; k++) {
      const next = add();
      one[state] = next;
      state = next;
    }
    if (b + 1 < clue.length) {
      gap = add();
      zero[state] = gap;
    } else {
      gap = state;
    }
  }
  zero[gap] = gap;
  const space = (cells.length + 1) * zero.length;
  return { cells, next0: Int16Array.from(zero), next1: Int16Array.from(one), accept: gap,
    forward: new Uint8Array(space), backward: new Uint8Array(space) };
}

function buildLines(p: Puzzle): Line[] {
  const lines: Line[] = [];
  for (let y = 0; y < p.height; y++) {
    lines.push(makeLine(Array.from({ length: p.width }, (_, x) => y * p.width + x), p.clues[y]));
  }
  for (let x = 0; x < p.width; x++) {
    lines.push(makeLine(Array.from({ length: p.height }, (_, y) => y * p.width + x), p.clues[p.height + x]));
  }
  return lines;
}

// Forward and backward reachability compactly enumerate all consistent placements.
function solveLine(grid: Int8Array, line: Line): Int8Array | null {
  const n = line.cells.length, states = line.next0.length;
  const forward = line.forward, backward = line.backward;
  forward.fill(0);
  backward.fill(0);
  forward[0] = 1;
  for (let i = 0; i < n; i++) {
    const value = grid[line.cells[i]], base = i * states, next = base + states;
    for (let s = 0; s < states; s++) if (forward[base + s]) {
      const a = line.next0[s], b = line.next1[s];
      if (value !== 1 && a >= 0) forward[next + a] = 1;
      if (value !== 0 && b >= 0) forward[next + b] = 1;
    }
  }
  if (!forward[n * states + line.accept]) return null;
  backward[n * states + line.accept] = 1;
  const result = new Int8Array(n);
  result.fill(-1);
  for (let i = n - 1; i >= 0; i--) {
    const value = grid[line.cells[i]], base = i * states, next = base + states;
    let can0 = false, can1 = false;
    for (let s = 0; s < states; s++) {
      const a = line.next0[s], b = line.next1[s];
      const z = value !== 1 && a >= 0 && backward[next + a] !== 0;
      const o = value !== 0 && b >= 0 && backward[next + b] !== 0;
      if (z || o) backward[base + s] = 1;
      if (forward[base + s]) { if (z) can0 = true; if (o) can1 = true; }
    }
    if (!can0) result[i] = 1;
    else if (!can1) result[i] = 0;
  }
  return result;
}

// Returns 1 for fixed point, 0 for contradiction, -1 for exhausted probe budget.
function propagate(grid: Int8Array, lines: Line[], p: Puzzle, dirty: number[], budget?: Budget): number {
  const queue = dirty.slice();
  const queued = new Uint8Array(lines.length);
  for (const line of queue) queued[line] = 1;
  for (let head = 0; head < queue.length; head++) {
    if (budget && budget.left <= 0) return -1;
    if (budget) budget.left--;
    const index = queue[head];
    queued[index] = 0;
    const line = lines[index], values = solveLine(grid, line);
    if (!values) return 0;
    for (let i = 0; i < line.cells.length; i++) {
      const cell = line.cells[i], value = values[i];
      if (value < 0 || grid[cell] === value) continue;
      if (grid[cell] >= 0) return 0;
      grid[cell] = value;
      const other = index < p.height ? p.height + cell % p.width : Math.floor(cell / p.width);
      if (!queued[other]) { queued[other] = 1; queue.push(other); }
    }
  }
  return 1;
}

function affected(cell: number, p: Puzzle): number[] {
  return [Math.floor(cell / p.width), p.height + cell % p.width];
}

function probe(grid: Int8Array, lines: Line[], p: Puzzle): boolean {
  const budget = { left: grid.length <= 900 ? 3000 : 2000 };
  for (let cell = 0; cell < grid.length && budget.left > 0; cell++) {
    if (grid[cell] >= 0) continue;
    const filled = grid.slice(), empty = grid.slice();
    filled[cell] = 1;
    empty[cell] = 0;
    const a = propagate(filled, lines, p, affected(cell, p), budget);
    if (a < 0) break;
    const b = propagate(empty, lines, p, affected(cell, p), budget);
    if (b < 0) break;
    if (a === 0 && b === 0) return false;
    const dirty: number[] = [];
    const marked = new Uint8Array(lines.length);
    for (let i = 0; i < grid.length; i++) {
      const value = a === 0 ? empty[i] : b === 0 ? filled[i] : filled[i] === empty[i] ? filled[i] : -1;
      if (grid[i] < 0 && value >= 0) {
        grid[i] = value;
        for (const line of affected(i, p)) if (!marked[line]) { marked[line] = 1; dirty.push(line); }
      }
    }
    if (dirty.length) {
      const status = propagate(grid, lines, p, dirty, budget);
      if (status === 0) return false;
      if (status < 0) break;
    }
  }
  return true;
}

function search(grid: Int8Array, lines: Line[], p: Puzzle, limit: Budget, dirty: number[]): Int8Array | null {
  if (limit.left <= 0) return null;
  limit.left--;
  if (propagate(grid, lines, p, dirty) !== 1) return null;
  let best = -1, bestCount = Infinity;
  for (const line of lines) {
    let count = 0, first = -1;
    for (const cell of line.cells) if (grid[cell] < 0) { count++; if (first < 0) first = cell; }
    if (count > 0 && count < bestCount) { best = first; bestCount = count; }
  }
  if (best < 0) return grid;
  for (const value of [1, 0]) {
    const branch = grid.slice();
    branch[best] = value;
    const result = search(branch, lines, p, limit, affected(best, p));
    if (result) return result;
    if (limit.left <= 0) break;
  }
  return null;
}

function verify(grid: Int8Array, lines: Line[], p: Puzzle): boolean {
  for (let l = 0; l < lines.length; l++) {
    const runs: number[] = [];
    let run = 0;
    for (const cell of lines[l].cells) {
      if (grid[cell] < 0) return false;
      if (grid[cell] === 1) run++;
      else if (run) { runs.push(run); run = 0; }
    }
    if (run) runs.push(run);
    if (runs.length !== p.clues[l].length || runs.some((v, i) => v !== p.clues[l][i])) return false;
  }
  return true;
}

const puzzles = Array.from({ length: 10 }, (_, i) => readPuzzle(`i${String(i + 1).padStart(3, '0')}`));
const totalCells = puzzles.reduce((sum, p) => sum + p.width * p.height, 0);
for (const p of puzzles) {
  const lines = buildLines(p);
  const grid = new Int8Array(p.width * p.height);
  grid.fill(-1);
  const all = lines.map((_, i) => i);
  const initial = propagate(grid, lines, p, all);
  const good = initial === 1 && probe(grid, lines, p);
  const snapshot = grid.slice();
  const nodes = Math.max(1500, Math.floor(TOTAL_NODES * grid.length / totalCells));
  const answer = good ? search(grid.slice(), lines, p, { left: nodes }, all) : null;
  const result = answer && verify(answer, lines, p) ? answer : snapshot;
  let text = '';
  for (let y = 0; y < p.height; y++) {
    for (let x = 0; x < p.width; x++) text += result[y * p.width + x] === 1 ? '#' : '.';
    text += '\n';
  }
  mkdirSync(join(output, p.id), { recursive: true });
  writeFileSync(join(output, p.id, 'solution.txt'), text);
}
