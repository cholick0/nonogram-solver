// Nonogram solver.
// Engines: exact line-DP propagation; belief-propagation-guided decimation
// with DFS backtracking for loose puzzles; probing DFS as endgame finisher.
// Deterministic: all search is budgeted by counted work units, never by clock.
import { mkdirSync, readdirSync, readFileSync, writeFileSync, existsSync } from 'node:fs';
import { join } from 'node:path';

const IN_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Total work budget across the set, in DP pass units (one pass = n*S cells).
// Calibrated so the set finishes far inside the 60s wall on the grader.
const TOTAL_BUDGET = 2_200_000_000;

// ---------- puzzle parsing ----------
interface Puzzle {
  id: string;
  w: number;
  h: number;
  rowClues: number[][];
  colClues: number[][];
}

function parsePuzzle(id: string, text: string): Puzzle {
  const lines = text.split('\n').map((s) => s.trim()).filter((s) => s.length > 0);
  const head = lines[0]!.split(/\s+/).map(Number);
  const w = head[0]!;
  const h = head[1]!;
  const clue = (s: string): number[] => {
    const nums = s.split(/\s+/).map(Number).filter((x) => Number.isFinite(x));
    if (nums.length === 1 && nums[0] === 0) return [];
    return nums.filter((x) => x > 0);
  };
  const rowClues: number[][] = [];
  const colClues: number[][] = [];
  for (let r = 0; r < h; r++) rowClues.push(clue(lines[1 + r] ?? '0'));
  for (let c = 0; c < w; c++) colClues.push(clue(lines[1 + h + c] ?? '0'));
  return { id, w, h, rowClues, colClues };
}

// ---------- line automaton ----------
interface LineAuto {
  n: number;
  S: number;
  t0: Int32Array;
  t1: Int32Array;
  p1: Int32Array; // predecessor via filled, or -1
  p0a: Int32Array; // predecessors via empty (up to two)
  p0b: Int32Array;
  accept: Uint8Array;
  F: Float64Array;
  B: Float64Array;
}

function buildAuto(clue: number[], n: number): LineAuto {
  const k = clue.length;
  const offset: number[] = [];
  let S = 0;
  for (let j = 0; j < k; j++) {
    offset.push(S);
    S += clue[j]! + 1;
  }
  offset.push(S);
  S += 1;
  const t0 = new Int32Array(S).fill(-1);
  const t1 = new Int32Array(S).fill(-1);
  const accept = new Uint8Array(S);
  const id = (j: number, t: number) => offset[j]! + t;
  for (let j = 0; j < k; j++) {
    for (let t = 0; t <= clue[j]!; t++) {
      const s = id(j, t);
      if (t === 0) t0[s] = id(j, 0);
      else if (t === clue[j]) t0[s] = id(j + 1, 0);
      if (t < clue[j]!) t1[s] = id(j, t + 1);
    }
  }
  t0[id(k, 0)] = id(k, 0);
  accept[id(k, 0)] = 1;
  if (k > 0) accept[id(k - 1, clue[k - 1]!)] = 1;
  const p1 = new Int32Array(S).fill(-1);
  const p0a = new Int32Array(S).fill(-1);
  const p0b = new Int32Array(S).fill(-1);
  for (let s = 0; s < S; s++) {
    const n1 = t1[s]!;
    if (n1 >= 0) p1[n1] = s;
    const n0 = t0[s]!;
    if (n0 >= 0) {
      if (p0a[n0] === -1) p0a[n0] = s;
      else p0b[n0] = s;
    }
  }
  return { n, S, t0, t1, p1, p0a, p0b, accept, F: new Float64Array((n + 1) * S), B: new Float64Array((n + 1) * S) };
}

class Abort extends Error {}
class Restart extends Error {}

const sig = (x: number) => 1 / (1 + Math.exp(-x));

class Solver {
  p: Puzzle;
  grid: Int8Array; // 0 unknown, 1 filled, 2 empty
  autos: LineAuto[] = [];
  lineWays: Float64Array;
  lineProb: Float64Array[] = [];
  lineUnknown: Int32Array;
  msg: Float64Array[] = []; // BP log-odds messages per line
  trail: number[] = [];
  unknownCount = 0;
  work = 0;
  budget = 0;
  enforceBudget = true;
  nodes = 0;
  probes = 0;
  bpRounds = 0;
  damp = 0.65;
  waveCap = 32;
  waveThr = 0.499;
  tieRev = false;
  bpThr = 0.01;
  reason: Int32Array = new Int32Array(0); // -2 decision, -3 entry-forced, >=0 forcing line
  posOf: Int32Array = new Int32Array(0);
  recordReasons = false;
  lastContraLine = -1;
  reasonCells: (Int32Array | null)[] = [];
  actBuf: Int32Array = new Int32Array(0);
  actNextBuf: Int32Array = new Int32Array(0);
  seenBuf: Int32Array = new Int32Array(0);
  fActBuf: Int32Array = new Int32Array(0);
  fActLenBuf: Int32Array = new Int32Array(0);
  stampCounter = 0;
  rootGrid: Int8Array = new Int8Array(0);
  cellBuf: Int8Array;
  forcedPos: Int32Array;
  forcedVal: Int8Array;
  wts: Float64Array;
  marg: Float64Array;
  lineCells: Int32Array[] = [];
  crossLineOf: Int32Array[] = [];
  crossPosOf: Int32Array[] = [];

  constructor(p: Puzzle) {
    this.p = p;
    this.grid = new Int8Array(p.w * p.h);
    this.unknownCount = p.w * p.h;
    for (let r = 0; r < p.h; r++) this.autos.push(buildAuto(p.rowClues[r]!, p.w));
    for (let c = 0; c < p.w; c++) this.autos.push(buildAuto(p.colClues[c]!, p.h));
    const L = p.h + p.w;
    this.lineWays = new Float64Array(L).fill(Infinity);
    this.lineUnknown = new Int32Array(L);
    for (let i = 0; i < L; i++) {
      const n = i < p.h ? p.w : p.h;
      this.lineProb.push(new Float64Array(n).fill(0.5));
      this.msg.push(new Float64Array(n));
      this.lineUnknown[i] = n;
    }
    for (let line = 0; line < L; line++) {
      const n = line < p.h ? p.w : p.h;
      const cells = new Int32Array(n);
      const cl = new Int32Array(n);
      const cp2 = new Int32Array(n);
      for (let i = 0; i < n; i++) {
        cells[i] = line < p.h ? line * p.w + i : i * p.w + (line - p.h);
        cl[i] = line < p.h ? p.h + i : i;
        cp2[i] = line < p.h ? line : line - p.h;
      }
      this.lineCells.push(cells);
      this.crossLineOf.push(cl);
      this.crossPosOf.push(cp2);
    }
    const mx = Math.max(p.w, p.h);
    this.cellBuf = new Int8Array(mx);
    this.forcedPos = new Int32Array(mx);
    this.forcedVal = new Int8Array(mx);
    this.wts = new Float64Array(mx);
    this.marg = new Float64Array(mx);
    this.reason = new Int32Array(p.w * p.h).fill(-1);
    this.posOf = new Int32Array(p.w * p.h).fill(-1);
    this.reasonCells = new Array(p.w * p.h).fill(null);
    {
      let maxS = 0;
      for (const a of this.autos) if (a.S > maxS) maxS = a.S;
      const mxn = Math.max(p.w, p.h);
      this.actBuf = new Int32Array(maxS);
      this.actNextBuf = new Int32Array(maxS);
      this.seenBuf = new Int32Array(maxS);
      this.fActBuf = new Int32Array((mxn + 1) * maxS);
      this.fActLenBuf = new Int32Array(mxn + 1);
    }
  }

  cellIndex(line: number, pos: number): number {
    const { w, h } = this.p;
    if (line < h) return line * w + pos;
    return pos * w + (line - h);
  }

  crossLine(line: number, pos: number): number {
    return line < this.p.h ? this.p.h + pos : pos;
  }

  loadLine(line: number): void {
    const { w, h } = this.p;
    const n = line < h ? w : h;
    if (line < h) {
      const base = line * w;
      for (let i = 0; i < n; i++) this.cellBuf[i] = this.grid[base + i]!;
    } else {
      const c = line - h;
      for (let i = 0; i < n; i++) this.cellBuf[i] = this.grid[i * w + c]!;
    }
  }

  // Exact line solve: forced count or -1 on contradiction. Updates caches.
  solveLine(line: number): number {
    const a = this.autos[line]!;
    const { n, S, t0, t1, accept, F, B } = a;
    this.work += 3 * n * S;
    if (this.enforceBudget && this.work > this.budget) throw new Abort();
    this.loadLine(line);
    const v = this.cellBuf;
    F.fill(0);
    B.fill(0);
    F[0] = 1;
    const act = this.actBuf;
    const actNext = this.actNextBuf;
    const seen = this.seenBuf;
    const stampBase = this.stampCounter;
    this.stampCounter += n + 2;
    let actLen = 1;
    act[0] = 0;
    const fActLen = this.fActLenBuf;
    fActLen[0] = 1;
    for (let i = 0; i < n; i++) {
      const vi = v[i]!;
      const base = i * S;
      const nb = (i + 1) * S;
      let nextLen = 0;
      const stamp = stampBase + i + 1;
      for (let ai = 0; ai < actLen; ai++) {
        const s = act[ai]!;
        const f = F[base + s]!;
        if (vi !== 2) {
          const ns = t1[s]!;
          if (ns >= 0) {
            F[nb + ns] += f;
            if (seen[ns] !== stamp) { seen[ns] = stamp; actNext[nextLen++] = ns; }
          }
        }
        if (vi !== 1) {
          const ns = t0[s]!;
          if (ns >= 0) {
            F[nb + ns] += f;
            if (seen[ns] !== stamp) { seen[ns] = stamp; actNext[nextLen++] = ns; }
          }
        }
      }
      // store active list for position i+1 in F-active buffer
      const off = (i + 1) * S;
      for (let ai = 0; ai < nextLen; ai++) this.fActBuf[off + ai] = actNext[ai]!;
      fActLen[i + 1] = nextLen;
      actLen = nextLen;
      for (let ai = 0; ai < nextLen; ai++) act[ai] = actNext[ai]!;
    }
    const last = n * S;
    const { p1, p0a, p0b } = a;
    let bActLen = 0;
    for (let s = 0; s < S; s++) {
      B[last + s] = accept[s]!;
      if (accept[s]) act[bActLen++] = s;
    }
    for (let i = n - 1; i >= 0; i--) {
      const vi = v[i]!;
      const base = i * S;
      const nb = (i + 1) * S;
      let nextLen = 0;
      const stamp = stampBase + 500 + i;
      for (let ai = 0; ai < bActLen; ai++) {
        const ns = act[ai]!;
        if (vi !== 2) {
          const s = p1[ns]!;
          if (s >= 0 && seen[s] !== stamp) { seen[s] = stamp; actNext[nextLen++] = s; }
        }
        if (vi !== 1) {
          const sa = p0a[ns]!;
          if (sa >= 0 && seen[sa] !== stamp) { seen[sa] = stamp; actNext[nextLen++] = sa; }
          const sb = p0b[ns]!;
          if (sb >= 0 && seen[sb] !== stamp) { seen[sb] = stamp; actNext[nextLen++] = sb; }
        }
      }
      for (let ai = 0; ai < nextLen; ai++) {
        const s = actNext[ai]!;
        let sum = 0;
        if (vi !== 2) {
          const ns = t1[s]!;
          if (ns >= 0) sum += B[nb + ns]!;
        }
        if (vi !== 1) {
          const ns = t0[s]!;
          if (ns >= 0) sum += B[nb + ns]!;
        }
        B[base + s] = sum;
      }
      bActLen = nextLen;
      for (let ai = 0; ai < nextLen; ai++) act[ai] = actNext[ai]!;
    }
    const total = B[0]!;
    this.lineWays[line] = total;
    if (total === 0) return -1;
    let fc = 0;
    let unk = 0;
    const probs = this.lineProb[line]!;
    for (let i = 0; i < n; i++) {
      const vi = v[i]!;
      if (vi === 1) { probs[i] = 1; continue; }
      if (vi === 2) { probs[i] = 0; continue; }
      unk++;
      const base = i * S;
      const nb = (i + 1) * S;
      let fillW = 0;
      let emptyW = 0;
      const alen = fActLen[i]!;
      for (let ai = 0; ai < alen; ai++) {
        const s = this.fActBuf[base + ai]!;
        const f = F[base + s]!;
        const ns1 = t1[s]!;
        if (ns1 >= 0) fillW += f * B[nb + ns1]!;
        const ns0 = t0[s]!;
        if (ns0 >= 0) emptyW += f * B[nb + ns0]!;
      }
      probs[i] = fillW / (fillW + emptyW);
      if (fillW === 0) { this.forcedPos[fc] = i; this.forcedVal[fc] = 2; fc++; }
      else if (emptyW === 0) { this.forcedPos[fc] = i; this.forcedVal[fc] = 1; fc++; }
    }
    this.lineUnknown[line] = unk;
    return fc;
  }

  // Weighted line marginals for BP: weights from the crossing factor's messages.
  weightedMarginals(line: number): void {
    const a = this.autos[line]!;
    const { n, S, t0, t1, accept, F, B } = a;
    const { h } = this.p;
    this.work += 3 * n * S;
    if (this.enforceBudget && this.work > this.budget) throw new Abort();
    const wts = this.wts;
    const cells = this.lineCells[line]!;
    const cl = this.crossLineOf[line]!;
    const cp2 = this.crossPosOf[line]!;
    for (let i = 0; i < n; i++) {
      const g = this.grid[cells[i]!]!;
      if (g === 1) wts[i] = 1;
      else if (g === 2) wts[i] = 0;
      else wts[i] = sig(this.msg[cl[i]!]![cp2[i]!]!);
    }
    F.fill(0);
    B.fill(0);
    F[0] = 1;
    const act = this.actBuf;
    const actNext = this.actNextBuf;
    const seen = this.seenBuf;
    const fActLen = this.fActLenBuf;
    const stampBase = this.stampCounter;
    this.stampCounter += n + 2;
    let actLen = 1;
    act[0] = 0;
    fActLen[0] = 1;
    for (let i = 0; i < n; i++) {
      const base = i * S;
      const nb = (i + 1) * S;
      const wF = wts[i]!;
      const wE = 1 - wF;
      let nextLen = 0;
      const stamp = stampBase + i + 1;
      for (let ai = 0; ai < actLen; ai++) {
        const s = act[ai]!;
        const f = F[base + s]!;
        if (wF > 0) {
          const ns = t1[s]!;
          if (ns >= 0) {
            F[nb + ns] += f * wF;
            if (seen[ns] !== stamp) { seen[ns] = stamp; actNext[nextLen++] = ns; }
          }
        }
        if (wE > 0) {
          const ns = t0[s]!;
          if (ns >= 0) {
            F[nb + ns] += f * wE;
            if (seen[ns] !== stamp) { seen[ns] = stamp; actNext[nextLen++] = ns; }
          }
        }
      }
      // normalize per position: marginals are ratio-invariant to this, and
      // it prevents double underflow when messages saturate
      let mx = 0;
      for (let ai = 0; ai < nextLen; ai++) {
        const val = F[nb + actNext[ai]!]!;
        if (val > mx) mx = val;
      }
      if (mx > 0) for (let ai = 0; ai < nextLen; ai++) F[nb + actNext[ai]!] /= mx;
      for (let ai = 0; ai < nextLen; ai++) this.fActBuf[nb + ai] = actNext[ai]!;
      fActLen[i + 1] = nextLen;
      actLen = nextLen;
      for (let ai = 0; ai < nextLen; ai++) act[ai] = actNext[ai]!;
    }
    const last = n * S;
    const { p1, p0a, p0b } = a;
    let bActLen = 0;
    for (let s = 0; s < S; s++) {
      B[last + s] = accept[s]!;
      if (accept[s]) act[bActLen++] = s;
    }
    for (let i = n - 1; i >= 0; i--) {
      const base = i * S;
      const nb = (i + 1) * S;
      const wF = wts[i]!;
      const wE = 1 - wF;
      let nextLen = 0;
      const stamp = stampBase + 500 + i;
      for (let ai = 0; ai < bActLen; ai++) {
        const ns = act[ai]!;
        if (wF > 0) {
          const s = p1[ns]!;
          if (s >= 0 && seen[s] !== stamp) { seen[s] = stamp; actNext[nextLen++] = s; }
        }
        if (wE > 0) {
          const sa = p0a[ns]!;
          if (sa >= 0 && seen[sa] !== stamp) { seen[sa] = stamp; actNext[nextLen++] = sa; }
          const sb = p0b[ns]!;
          if (sb >= 0 && seen[sb] !== stamp) { seen[sb] = stamp; actNext[nextLen++] = sb; }
        }
      }
      let mx = 0;
      for (let ai = 0; ai < nextLen; ai++) {
        const s = actNext[ai]!;
        let sum = 0;
        const ns1 = t1[s]!;
        if (ns1 >= 0) sum += wF * B[nb + ns1]!;
        const ns0 = t0[s]!;
        if (ns0 >= 0) sum += wE * B[nb + ns0]!;
        B[base + s] = sum;
        if (sum > mx) mx = sum;
      }
      if (mx > 0) for (let ai = 0; ai < nextLen; ai++) B[base + actNext[ai]!] /= mx;
      bActLen = nextLen;
      for (let ai = 0; ai < nextLen; ai++) act[ai] = actNext[ai]!;
    }
    for (let i = 0; i < n; i++) {
      const base = i * S;
      const nb = (i + 1) * S;
      let fW = 0;
      let eW = 0;
      const alen = fActLen[i]!;
      for (let ai = 0; ai < alen; ai++) {
        const s = this.fActBuf[base + ai]!;
        const f = F[base + s]!;
        const ns1 = t1[s]!;
        if (ns1 >= 0) fW += f * wts[i]! * B[nb + ns1]!;
        const ns0 = t0[s]!;
        if (ns0 >= 0) eW += f * (1 - wts[i]!) * B[nb + ns0]!;
      }
      this.marg[i] = fW + eW > 0 ? fW / (fW + eW) : 0.5;
    }
  }

  setCell(idx: number, val: number): void {
    this.grid[idx] = val;
    this.trail.push(idx);
    this.unknownCount--;
    const r = Math.floor(idx / this.p.w);
    this.lineWays[r] = Infinity;
    this.lineWays[this.p.h + (idx % this.p.w)] = Infinity;
  }

  undo(cp: number): void {
    while (this.trail.length > cp) {
      const idx = this.trail.pop()!;
      this.grid[idx] = 0;
      this.unknownCount++;
      const r = Math.floor(idx / this.p.w);
      this.lineWays[r] = Infinity;
      this.lineWays[this.p.h + (idx % this.p.w)] = Infinity;
    }
  }

  // Exact propagation from seed lines, most-constrained first. False on contradiction.
  propagate(seeds: number[]): boolean {
    const { w, h } = this.p;
    const L = h + w;
    const inQ = new Uint8Array(L);
    const heap: number[] = [];
    const less = (a: number, b: number) =>
      this.lineWays[a]! < this.lineWays[b]! ||
      (this.lineWays[a] === this.lineWays[b] && a < b);
    const push = (line: number) => {
      if (inQ[line]) return;
      inQ[line] = 1;
      heap.push(line);
      let i = heap.length - 1;
      while (i > 0) {
        const par = (i - 1) >> 1;
        if (!less(heap[i]!, heap[par]!)) break;
        const t = heap[i]!; heap[i] = heap[par]!; heap[par] = t;
        i = par;
      }
    };
    const pop = (): number => {
      const top = heap[0]!;
      const lastEl = heap.pop()!;
      if (heap.length > 0) {
        heap[0] = lastEl;
        let i = 0;
        for (;;) {
          const l = 2 * i + 1, r = l + 1;
          let m = i;
          if (l < heap.length && less(heap[l]!, heap[m]!)) m = l;
          if (r < heap.length && less(heap[r]!, heap[m]!)) m = r;
          if (m === i) break;
          const t = heap[i]!; heap[i] = heap[m]!; heap[m] = t;
          i = m;
        }
      }
      inQ[top] = 0;
      return top;
    };
    for (const s of seeds) push(s);
    while (heap.length > 0) {
      const line = pop();
      const fc = this.solveLine(line);
      if (fc < 0) {
        this.lastContraLine = line;
        return false;
      }
      let depCells: Int32Array | null = null;
      if (this.recordReasons && fc > 0) {
        const cells = this.lineCells[line]!;
        const deps: number[] = [];
        for (let i = 0; i < cells.length; i++) {
          if (this.grid[cells[i]!] !== 0) deps.push(cells[i]!);
        }
        depCells = Int32Array.from(deps);
      }
      for (let i = 0; i < fc; i++) {
        const pos = this.forcedPos[i]!;
        const idx = this.cellIndex(line, pos);
        if (this.grid[idx] !== 0) continue;
        if (this.recordReasons) {
          this.reason[idx] = line;
          this.reasonCells[idx] = depCells;
        }
        this.setCell(idx, this.forcedVal[i]!);
        push(this.crossLine(line, pos));
      }
    }
    return true;
  }

  allLines(): number[] {
    const out: number[] = [];
    for (let i = 0; i < this.p.h + this.p.w; i++) out.push(i);
    return out;
  }

  belief(idx: number): number {
    const { w, h } = this.p;
    const r = Math.floor(idx / w);
    const c = idx % w;
    return sig(this.msg[r]![c]! + this.msg[h + c]![r]!);
  }

  // BP in sweep-ordered rounds over dirty lines: a line is recomputed when
  // the accumulated change in its incoming messages exceeds the threshold.
  // Rounds stop when the largest message change in a round is small.
  bpRun(seeds: number[], damp: number, maxProcess: number): void {
    const L = this.p.h + this.p.w;
    const dirty = new Uint8Array(L);
    const pending = new Float64Array(L);
    for (const s of seeds) dirty[s] = 1;
    let processed = 0;
    for (;;) {
      let roundMax = 0;
      let anyDirty = false;
      for (let line = 0; line < L; line++) {
        if (!dirty[line]) continue;
        anyDirty = true;
        dirty[line] = 0;
        pending[line] = 0;
        processed++;
        this.bpRounds++;
        this.weightedMarginals(line);
        const n = this.autos[line]!.n;
        const mLine = this.msg[line]!;
        const cells = this.lineCells[line]!;
        const cl = this.crossLineOf[line]!;
        const cp2 = this.crossPosOf[line]!;
        for (let i = 0; i < n; i++) {
          if (this.grid[cells[i]!] !== 0) continue;
          const other = this.msg[cl[i]!]![cp2[i]!]!;
          const m = Math.min(0.999999, Math.max(0.000001, this.marg[i]!));
          let newMsg = Math.log(m / (1 - m)) - other;
          newMsg = Math.max(-30, Math.min(30, newMsg));
          const old = mLine[i]!;
          const upd = old + damp * (newMsg - old);
          mLine[i] = upd;
          const ch = Math.abs(upd - old);
          if (ch > roundMax) roundMax = ch;
          if (ch > 0) {
            const cross = cl[i]!;
            pending[cross] += ch;
            if (pending[cross]! > this.bpThr) dirty[cross] = 1;
          }
        }
        if (processed >= maxProcess) return;
      }
      if (!anyDirty || roundMax < this.bpThr) return;
    }
  }

  // Lines touching trail cells from position cp onward.
  linesSince(cp: number): number[] {
    const set = new Set<number>();
    for (let i = cp; i < this.trail.length; i++) {
      const idx = this.trail[i]!;
      set.add(Math.floor(idx / this.p.w));
      set.add(this.p.h + (idx % this.p.w));
    }
    return [...set].sort((a, b) => a - b);
  }

  snapshotMsg(): Float64Array[] {
    return this.msg.map((m) => Float64Array.from(m));
  }

  restoreMsg(snap: Float64Array[]): void {
    for (let i = 0; i < snap.length; i++) this.msg[i]!.set(snap[i]!);
  }

  // Phase 1: greedy BP decimation (flip on contradiction, restart if both
  // values contradict) until few unknowns remain.
  greedyPhase(): void {
    let seedCp = 0;
    let first = true;
    while (this.unknownCount > 400) {
      this.bpRun(first ? this.allLines() : this.linesSince(seedCp), this.damp, 30 * (this.p.h + this.p.w));
      first = false;
      const conf: { idx: number; b: number }[] = [];
      for (let i = 0; i < this.grid.length; i++) {
        if (this.grid[i] !== 0) continue;
        conf.push({ idx: i, b: this.belief(i) });
      }
      const dir = this.tieRev ? -1 : 1;
      conf.sort((a, b2) => Math.abs(b2.b - 0.5) - Math.abs(a.b - 0.5) || dir * (a.idx - b2.idx));
      let wave = conf.filter((c) => Math.abs(c.b - 0.5) >= this.waveThr).slice(0, this.waveCap);
      if (wave.length === 0) wave = [conf[0]!];
      seedCp = this.trail.length;
      for (const cell of wave) {
        if (this.grid[cell.idx] !== 0) continue;
        if (this.unknownCount <= 400) break;
        const r = Math.floor(cell.idx / this.p.w);
        const c = cell.idx % this.p.w;
        const val = cell.b >= 0.5 ? 1 : 2;
        const cp = this.trail.length;
        this.setCell(cell.idx, val);
        if (this.propagate([r, this.p.h + c])) continue;
        this.undo(cp);
        this.setCell(cell.idx, val === 1 ? 2 : 1);
        if (this.propagate([r, this.p.h + c])) continue;
        this.undo(cp);
        throw new Restart();
      }
    }
  }

  // Phase 2: CBJ search with BP-guided decisions (placement decisions in
  // the endgame). Returns true when solved.
  cbjPhase(): boolean {
    this.recordReasons = true;
    try {
      for (let i = 0; i < this.grid.length; i++) {
        if (this.grid[i] !== 0) this.reason[i] = -3;
        this.posOf[i] = -1;
      }
      for (let round = 0; round < 3; round++) {
        if (this.unknownCount === 0) return this.verify();
        const comps0 = this.components();
        const r = this.probingRound(Math.min(24, comps0[0]!.length));
        if (r === null) return false;
        if (!r) break;
      }
      if (this.unknownCount === 0) return this.verify();
      const res = this.cbj(0, this.trail.length);
      return res === null;
    } finally {
      this.recordReasons = false;
    }
  }

  // ---------- probing DFS (endgame finisher) ----------
  components(): number[][] {
    const { w, h } = this.p;
    const parent = new Int32Array(w * h).fill(-1);
    const find = (x: number): number => {
      let r = x;
      while (parent[r] !== r) r = parent[r]!;
      while (parent[x] !== r) { const nx = parent[x]!; parent[x] = r; x = nx; }
      return r;
    };
    const union = (a: number, b: number) => {
      const ra = find(a), rb = find(b);
      if (ra !== rb) parent[rb] = ra;
    };
    for (let i = 0; i < w * h; i++) if (this.grid[i] === 0) parent[i] = i;
    for (let r = 0; r < h; r++) {
      let first = -1;
      for (let c = 0; c < w; c++) {
        const idx = r * w + c;
        if (this.grid[idx] !== 0) continue;
        if (first < 0) first = idx; else union(first, idx);
      }
    }
    for (let c = 0; c < w; c++) {
      let first = -1;
      for (let r = 0; r < h; r++) {
        const idx = r * w + c;
        if (this.grid[idx] !== 0) continue;
        if (first < 0) first = idx; else union(first, idx);
      }
    }
    const map = new Map<number, number[]>();
    for (let i = 0; i < w * h; i++) {
      if (this.grid[i] !== 0) continue;
      const root = find(i);
      const arr = map.get(root);
      if (arr) arr.push(i); else map.set(root, [i]);
    }
    const comps = [...map.values()];
    comps.sort((a, b) => a.length - b.length || a[0]! - b[0]!);
    return comps;
  }

  combinedProb(idx: number): number {
    const { w, h } = this.p;
    const r = Math.floor(idx / w);
    const c = idx % w;
    const rp = Math.min(0.9999, Math.max(0.0001, this.lineProb[r]![c]!));
    const cp = Math.min(0.9999, Math.max(0.0001, this.lineProb[h + c]![r]!));
    const odds = (rp / (1 - rp)) * (cp / (1 - cp));
    return odds / (1 + odds);
  }

  candidates(comp: number[], cap: number): number[] {
    const { w, h } = this.p;
    const inComp = new Set(comp);
    const lines = new Set<number>();
    for (const idx of comp) {
      lines.add(Math.floor(idx / w));
      lines.add(h + (idx % w));
    }
    const lineList = [...lines].sort((a, b) =>
      (this.lineWays[a]! - this.lineWays[b]!) ||
      (this.lineUnknown[a]! - this.lineUnknown[b]!) ||
      (a - b));
    const seen = new Set<number>();
    const out: number[] = [];
    for (const line of lineList) {
      const n = line < h ? w : h;
      const cells: number[] = [];
      for (let pos = 0; pos < n; pos++) {
        const idx = this.cellIndex(line, pos);
        if (this.grid[idx] === 0 && inComp.has(idx) && !seen.has(idx)) cells.push(idx);
      }
      cells.sort((a, b) => {
        const da = Math.abs(this.combinedProb(a) - 0.5);
        const db = Math.abs(this.combinedProb(b) - 0.5);
        return da - db || a - b;
      });
      for (const idx of cells) {
        seen.add(idx);
        out.push(idx);
        if (out.length >= cap) return out;
      }
    }
    return out;
  }

  probe(idx: number, val: number): Map<number, number> | null {
    const { w, h } = this.p;
    const cp = this.trail.length;
    this.setCell(idx, val);
    const ok = this.propagate([Math.floor(idx / w), h + (idx % w)]);
    this.probes++;
    if (!ok) {
      this.undo(cp);
      return null;
    }
    const forced = new Map<number, number>();
    for (let i = cp + 1; i < this.trail.length; i++) {
      const j = this.trail[i]!;
      forced.set(j, this.grid[j]!);
    }
    this.undo(cp);
    return forced;
  }

  applyForced(forced: Map<number, number>): boolean {
    const { w, h } = this.p;
    const seeds = new Set<number>();
    for (const [idx, val] of forced) {
      const cur = this.grid[idx]!;
      if (cur !== 0) {
        if (cur !== val) return false;
        continue;
      }
      if (this.recordReasons) this.reason[idx] = -3;
      this.setCell(idx, val);
      seeds.add(Math.floor(idx / w));
      seeds.add(h + (idx % w));
    }
    return this.propagate([...seeds]);
  }

  // One probing round over the smallest component's most constrained cells.
  // Returns true if forced cells were applied, false if none learned,
  // null on contradiction. Grid must be propagated on entry.
  probingRound(cap: number): boolean | null {
    const comps = this.components();
    if (comps.length === 0) return false;
    const cands = this.candidates(comps[0]!, cap);
    const learned = new Map<number, number>();
    for (const idx of cands) {
      if (this.grid[idx] !== 0) continue;
      const fFill = this.probe(idx, 1);
      if (fFill === null) {
        learned.set(idx, 2);
        continue;
      }
      const fEmpty = this.probe(idx, 2);
      if (fEmpty === null) {
        learned.set(idx, 1);
        continue;
      }
      for (const [j, val] of fFill) {
        if (fEmpty.get(j) === val) learned.set(j, val);
      }
    }
    for (const [j, val] of learned) {
      const cur = this.grid[j]!;
      if (cur !== 0 && cur !== val) return null;
      if (cur !== 0) learned.delete(j);
    }
    if (learned.size === 0) return false;
    if (!this.applyForced(learned)) return null;
    return true;
  }

  // Enumerate placements of a line (most probable first, by BP belief),
  // using the exact DP backward counts left by solveLine.
  enumeratePlacements(line: number, cap: number): Int8Array[] {
    const a = this.autos[line]!;
    const { n, S, t0, t1, accept, B } = a;
    const cells = this.lineCells[line]!;
    const out: Int8Array[] = [];
    const cur = new Int8Array(n);
    const walk = (i: number, s: number): void => {
      if (out.length >= cap) return;
      if (i === n) {
        if (accept[s]) out.push(Int8Array.from(cur));
        return;
      }
      const g = this.grid[cells[i]!]!;
      const b = g === 0 ? this.belief(cells[i]!) : g === 1 ? 1 : 0;
      const order = b >= 0.5 ? [1, 2] : [2, 1];
      for (const val of order) {
        if (g !== 0 && g !== val) continue;
        const ns = val === 1 ? t1[s]! : t0[s]!;
        if (ns < 0) continue;
        if (B[(i + 1) * S + ns]! <= 0) continue;
        cur[i] = val;
        walk(i + 1, ns);
        if (out.length >= cap) return;
      }
    };
    walk(0, 0);
    return out;
  }

  // Conflict set for a contradiction in `line`: decision positions that
  // (transitively, via forcing reasons) contributed to the line's cells.
  conflictSet(line: number): Set<number> {
    const out = new Set<number>();
    const seen = new Set<number>();
    const stack: number[] = [];
    const cells = this.lineCells[line]!;
    for (let i = 0; i < cells.length; i++) {
      const idx = cells[i]!;
      if (this.grid[idx] !== 0) stack.push(idx);
    }
    while (stack.length > 0) {
      const idx = stack.pop()!;
      if (seen.has(idx)) continue;
      seen.add(idx);
      const r = this.reason[idx]!;
      if (r === -2) {
        const pos = this.posOf[idx]!;
        if (pos >= 0) out.add(pos);
      } else if (r >= 0) {
        const deps = this.reasonCells[idx];
        if (deps) {
          for (let i = 0; i < deps.length; i++) {
            const j = deps[i]!;
            if (!seen.has(j)) stack.push(j);
          }
        }
      }
    }
    return out;
  }

  // Returns null when solved, else a conflict set of decision positions.
  cbj(pos: number, seedCp: number): Set<number> | null {
    this.nodes++;
    if (this.unknownCount === 0) return this.verify() ? null : new Set<number>();
    const { w, h } = this.p;
    const conf = new Set<number>();
    const merge = (s: Set<number>) => {
      for (const p of s) if (p !== pos) conf.add(p);
    };
    if (this.unknownCount > 120) {
      // BP-guided cell decision
      const snap = this.snapshotMsg();
      this.bpRun(pos === 0 ? this.allLines() : this.linesSince(seedCp), this.damp, 10 * (h + w));
      let bestIdx = -1;
      let bestConf = -1;
      let bestVal = 1;
      for (let i = 0; i < this.grid.length; i++) {
        if (this.grid[i] !== 0) continue;
        const b = this.belief(i);
        const cf = Math.abs(b - 0.5);
        if (cf > bestConf || (cf === bestConf && (this.tieRev ? i > bestIdx : i < bestIdx))) {
          bestConf = cf;
          bestIdx = i;
          bestVal = b >= 0.5 ? 1 : 2;
        }
      }
      const r = Math.floor(bestIdx / w);
      const c = bestIdx % w;
      const order = bestVal === 1 ? [1, 2] : [2, 1];
      for (const val of order) {
        const cp = this.trail.length;
        this.reason[bestIdx] = -2;
        this.posOf[bestIdx] = pos;
        this.setCell(bestIdx, val);
        let res: Set<number> | null;
        if (!this.propagate([r, h + c])) {
          res = this.conflictSet(this.lastContraLine);
        } else {
          res = this.cbj(pos + 1, cp);
        }
        if (res === null) return null;
        this.posOf[bestIdx] = -1;
        this.undo(cp);
        this.restoreMsg(snap);
        if (!res.has(pos)) return res;
        merge(res);
      }
      return conf;
    }
    // Endgame: placement / cell decisions on the smallest component.
    const comps = this.components();
    const comp = comps[0]!;
    const inComp = new Set(comp);
    const lineSet = new Set<number>();
    for (const idx of comp) {
      lineSet.add(Math.floor(idx / w));
      lineSet.add(h + (idx % w));
    }
    for (const line of lineSet) {
      if (this.lineWays[line] === Infinity) this.solveLine(line);
    }
    let bestLine = -1;
    for (const line of lineSet) {
      if (bestLine < 0) { bestLine = line; continue; }
      const a = this.lineWays[line]!;
      const b = this.lineWays[bestLine]!;
      if (a < b || (a === b && (this.lineUnknown[line]! < this.lineUnknown[bestLine]! || (this.lineUnknown[line] === this.lineUnknown[bestLine] && line < bestLine)))) bestLine = line;
    }
    if (this.lineWays[bestLine]! <= 256) {
      const placements = this.enumeratePlacements(bestLine, 256);
      const cells = this.lineCells[bestLine]!;
      for (const pl of placements) {
        const cp = this.trail.length;
        const seeds = new Set<number>();
        const setCells: number[] = [];
        for (let i = 0; i < pl.length; i++) {
          const idx = cells[i]!;
          if (this.grid[idx] === 0) {
            this.reason[idx] = -2;
            this.posOf[idx] = pos;
            this.setCell(idx, pl[i]!);
            setCells.push(idx);
            seeds.add(this.crossLine(bestLine, i));
          }
        }
        let res: Set<number> | null;
        if (!this.propagate([...seeds])) {
          res = this.conflictSet(this.lastContraLine);
        } else {
          res = this.cbj(pos + 1, cp);
        }
        if (res === null) return null;
        for (const idx of setCells) this.posOf[idx] = -1;
        this.undo(cp);
        if (!res.has(pos)) return res;
        merge(res);
      }
      return conf;
    }
    const n = this.autos[bestLine]!.n;
    const cells = this.lineCells[bestLine]!;
    let bestCell = -1;
    let bestDist = Infinity;
    for (let i = 0; i < n; i++) {
      const idx = cells[i]!;
      if (this.grid[idx] !== 0 || !inComp.has(idx)) continue;
      const d = Math.abs(this.combinedProb(idx) - 0.5);
      if (d < bestDist || (d === bestDist && idx < bestCell)) { bestDist = d; bestCell = idx; }
    }
    if (bestCell < 0) bestCell = comp[0]!;
    const r0 = Math.floor(bestCell / w);
    const c0 = bestCell % w;
    const order = this.combinedProb(bestCell) >= 0.5 ? [1, 2] : [2, 1];
    for (const val of order) {
      const cp = this.trail.length;
      this.reason[bestCell] = -2;
      this.posOf[bestCell] = pos;
      this.setCell(bestCell, val);
      let res: Set<number> | null;
      if (!this.propagate([r0, h + c0])) {
        res = this.conflictSet(this.lastContraLine);
      } else {
        res = this.cbj(pos + 1, cp);
      }
      if (res === null) return null;
      this.posOf[bestCell] = -1;
      this.undo(cp);
      if (!res.has(pos)) return res;
      merge(res);
    }
    return conf;
  }

  verify(): boolean {
    const { w, h, rowClues, colClues } = this.p;
    const runs = (get: (i: number) => number, n: number): number[] => {
      const out: number[] = [];
      let cur = 0;
      for (let i = 0; i < n; i++) {
        if (get(i) === 1) cur++;
        else if (cur > 0) { out.push(cur); cur = 0; }
      }
      if (cur > 0) out.push(cur);
      return out;
    };
    const eq = (a: number[], b: number[]) => a.length === b.length && a.every((x, i) => x === b[i]);
    for (let r = 0; r < h; r++) if (!eq(runs((i) => this.grid[r * w + i]!, w), rowClues[r]!)) return false;
    for (let c = 0; c < w; c++) if (!eq(runs((i) => this.grid[i * w + c]!, h), colClues[c]!)) return false;
    return true;
  }

  // Most probable valid completion of one line given per-cell fill weights (Viterbi).
  completeLine(line: number, weights: Float64Array): Int8Array | null {
    const a = this.autos[line]!;
    const { n, S, t0, t1, accept } = a;
    this.work += n * S;
    const NEG = -1e18;
    const dp = new Float64Array((n + 1) * S).fill(NEG);
    const back = new Int32Array((n + 1) * S).fill(-1);
    const backVal = new Int8Array((n + 1) * S);
    dp[0] = 0;
    for (let i = 0; i < n; i++) {
      const idx = this.cellIndex(line, i);
      const known = this.rootGrid[idx]!;
      const pFill = Math.min(0.999, Math.max(0.001, weights[i]!));
      const wF = Math.log(pFill);
      const wE = Math.log(1 - pFill);
      for (let s = 0; s < S; s++) {
        const cur = dp[i * S + s]!;
        if (cur === NEG) continue;
        if (known !== 2) {
          const ns = t1[s]!;
          if (ns >= 0 && cur + wF > dp[(i + 1) * S + ns]!) {
            dp[(i + 1) * S + ns] = cur + wF;
            back[(i + 1) * S + ns] = s;
            backVal[(i + 1) * S + ns] = 1;
          }
        }
        if (known !== 1) {
          const ns = t0[s]!;
          if (ns >= 0 && cur + wE > dp[(i + 1) * S + ns]!) {
            dp[(i + 1) * S + ns] = cur + wE;
            back[(i + 1) * S + ns] = s;
            backVal[(i + 1) * S + ns] = 2;
          }
        }
      }
    }
    let bestS = -1;
    let bestV = NEG;
    for (let s = 0; s < S; s++) {
      if (accept[s] && dp[n * S + s]! > bestV) { bestV = dp[n * S + s]!; bestS = s; }
    }
    if (bestS < 0 || bestV === NEG) return null;
    const out = new Int8Array(n);
    let s = bestS;
    for (let i = n; i >= 1; i--) {
      out[i - 1] = backVal[i * S + s]!;
      s = back[i * S + s]!;
    }
    return out;
  }

  // Fallback: BP beliefs + alternating most-probable line completions.
  fallback(): void {
    const { w, h } = this.p;
    this.enforceBudget = false;
    this.grid.set(this.rootGrid);
    this.unknownCount = 0;
    for (let i = 0; i < this.grid.length; i++) if (this.grid[i] === 0) this.unknownCount++;
    this.trail.length = 0;
    // fresh BP from root grid for weights
    for (const m of this.msg) m.fill(0);
    const fbStart = this.work;
    this.bpRun(this.allLines(), 0.65, 25 * (h + w));
    const wts = new Float64Array(w * h);
    for (let i = 0; i < w * h; i++) wts[i] = this.grid[i] === 1 ? 1 : this.grid[i] === 2 ? 0 : this.belief(i);
    const guess = new Int8Array(w * h);
    for (let i = 0; i < w * h; i++) guess[i] = this.rootGrid[i] !== 0 ? this.rootGrid[i]! : (wts[i]! >= 0.5 ? 1 : 2);
    const lineW = new Float64Array(Math.max(w, h));
    for (let pass = 0; pass < 40; pass++) {
      if (this.work - fbStart > 25_000_000) break;
      let changed = false;
      for (let line = 0; line < h + w; line++) {
        const n = line < h ? w : h;
        for (let i = 0; i < n; i++) {
          const idx = this.cellIndex(line, i);
          const g = guess[idx]!;
          lineW[i] = g === 1 ? Math.min(0.98, wts[idx]! + 0.25) : Math.max(0.02, wts[idx]! - 0.25);
        }
        const comp = this.completeLine(line, lineW);
        if (!comp) continue;
        for (let i = 0; i < n; i++) {
          const idx = this.cellIndex(line, i);
          if (this.rootGrid[idx] === 0 && guess[idx] !== comp[i]) { guess[idx] = comp[i]!; changed = true; }
        }
      }
      this.grid.set(guess);
      if (this.verify()) return;
      if (!changed) break;
    }
    this.grid.set(guess);
  }

  solve(budget: number): { solved: boolean; work: number } {
    this.budget = budget;
    this.enforceBudget = false;
    const ok = this.propagate(this.allLines());
    this.rootGrid = Int8Array.from(this.grid);
    if (!ok) {
      this.fallback();
      return { solved: this.verify(), work: this.work };
    }
    if (this.unknownCount === 0) {
      let solved = this.verify();
      if (!solved) { this.fallback(); solved = this.verify(); }
      return { solved, work: this.work };
    }
    this.enforceBudget = true;
    let solved = false;
    const attempts = [
      { damp: 0.65, waveCap: 32, waveThr: 0.499, bpThr: 0.01, tieRev: false },
      { damp: 0.6, waveCap: 8, waveThr: 0.4995, bpThr: 0.005, tieRev: true },
      { damp: 0.55, waveCap: 3, waveThr: 0.499, bpThr: 0.01, tieRev: false },
    ];
    const workStart = this.work;
    for (const at of attempts) {
      if (solved) break;
      this.damp = at.damp;
      this.waveCap = at.waveCap;
      this.waveThr = at.waveThr;
      this.bpThr = at.bpThr;
      this.tieRev = at.tieRev;
      this.budget = workStart + budget;
      // reset to the root-propagated grid and refresh line caches
      this.grid.set(this.rootGrid);
      this.trail.length = 0;
      this.unknownCount = 0;
      for (let i = 0; i < this.grid.length; i++) if (this.grid[i] === 0) this.unknownCount++;
      for (const m of this.msg) m.fill(0);
      this.propagate(this.allLines());
      try {
        if (this.unknownCount > 400) this.greedyPhase();
        solved = this.unknownCount === 0 ? this.verify() : this.cbjPhase();
      } catch (e) {
        if (e instanceof Abort) break;
        if (!(e instanceof Restart)) throw e;
        solved = false;
      }
      if (solved && !this.verify()) solved = false;
    }
    if (!solved) {
      this.fallback();
      solved = this.verify();
    }
    for (let i = 0; i < this.grid.length; i++) if (this.grid[i] === 0) this.grid[i] = 2;
    return { solved, work: this.work };
  }

  toText(): string {
    const { w, h } = this.p;
    const rows: string[] = [];
    for (let r = 0; r < h; r++) {
      let s = '';
      for (let c = 0; c < w; c++) s += this.grid[r * w + c] === 1 ? '#' : '.';
      rows.push(s);
    }
    return rows.join('\n') + '\n';
  }
}

// ---------- main ----------
function main(): void {
  const ids = readdirSync(IN_DIR).sort().filter((id) => existsSync(join(IN_DIR, id, 'puzzle.txt')));
  const puzzles: Puzzle[] = [];
  for (const id of ids) {
    const text = readFileSync(join(IN_DIR, id, 'puzzle.txt'), 'utf8');
    puzzles.push(parsePuzzle(id, text));
  }
  const weights = puzzles.map((p) => Math.pow(p.w * p.h, 1.6));
  const totalW = weights.reduce((a, b) => a + b, 0);
  const shares = weights.map((wt) => Math.floor((TOTAL_BUDGET * wt) / totalW));
  const order = puzzles.map((_, i) => i).sort((a, b) => weights[a]! - weights[b]! || a - b);
  let leftover = 0;
  const results = new Map<string, string>();
  for (const oi of order) {
    const p = puzzles[oi]!;
    const budget = shares[oi]! + leftover;
    const solver = new Solver(p);
    let text: string;
    try {
      const res = solver.solve(budget);
      leftover += shares[oi]! - res.work;
      if (leftover < 0) leftover = 0;
      text = solver.toText();
    } catch {
      text = Array.from({ length: p.h }, () => '.'.repeat(p.w)).join('\n') + '\n';
    }
    results.set(p.id, text);
  }
  for (const p of puzzles) {
    mkdirSync(join(OUT_DIR, p.id), { recursive: true });
    writeFileSync(join(OUT_DIR, p.id, 'solution.txt'), results.get(p.id)!);
  }
}

main();
