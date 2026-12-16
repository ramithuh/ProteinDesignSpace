// Pure JavaScript helper library evaluated INSIDE the QuickJS-WASM guest and deep-frozen.
// Version is bound into `computeVersion` and `ArtifactProvenance.script.helperLib`.
// Any behavioural change to tables or algorithms MUST bump `BIO_LIB_VERSION`.

export const BIO_LIB_VERSION = 'bio@1';

export const BIO_LIB_SOURCE = `
(function initBioLib() {
  "use strict";

  const MAX_SEQ_LEN = 4096;
  const MAX_RESIDUES = 5000;
  const MAX_PAIRWISE = 2000;
  const MAX_PATTERN_LEN = 256;
  const MAX_PDB_LINES = 200000;

  // Average monoisotopic/IUPAC residue masses (Da, residue = AA - H2O; H2O = 18.01528 Da)
  // Source: ExPASy ProtParam / IUPAC 2013 standard atomic weights
  const AA_MASS = Object.freeze({
    A: 71.0788, R: 156.1875, N: 114.1038, D: 115.0886, C: 103.1388,
    E: 129.1155, Q: 128.1307, G: 57.0519,  H: 137.1411, I: 113.1594,
    L: 113.1594, K: 128.1741, M: 131.1926, F: 147.1766, P: 97.1167,
    S: 87.0782,  T: 101.1051, W: 186.2132, Y: 163.1760, V: 99.1326,
    X: 111.1000,
  });
  const WATER_MASS = 18.01528;

  // EMBOSS pKa table (C-term, N-term, and ionizable side chains)
  const PKA = Object.freeze({
    NTERM: 8.6,
    CTERM: 3.6,
    K: 10.8,
    R: 12.5,
    H: 6.5,
    D: 3.9,
    E: 4.1,
    C: 8.5,
    Y: 10.1,
  });

  // Kyte & Doolittle (1982), J. Mol. Biol. 157(1):105-132
  const KD_HYDROPATHY = Object.freeze({
    A:  1.8, R: -4.5, N: -3.5, D: -3.5, C:  2.5,
    E: -3.5, Q: -3.5, G: -0.4, H: -3.2, I:  4.5,
    L:  3.8, K: -3.9, M:  1.9, F:  2.8, P: -1.6,
    S: -0.8, T: -0.7, W: -0.9, Y: -1.3, V:  4.2,
  });

  const THREE_TO_ONE = Object.freeze({
    ALA: "A", ARG: "R", ASN: "N", ASP: "D", CYS: "C",
    GLN: "Q", GLU: "E", GLY: "G", HIS: "H", ILE: "I",
    LEU: "L", LYS: "K", MET: "M", PHE: "F", PRO: "P",
    SER: "S", THR: "T", TRP: "W", TYR: "Y", VAL: "V",
    MSE: "M", SEC: "C", PYL: "K",
  });

  function assertSeq(seq, fnName) {
    if (typeof seq !== "string") {
      throw new TypeError("bio.seq." + fnName + ": sequence must be a string");
    }
    if (seq.length > MAX_SEQ_LEN) {
      throw new RangeError("bio.seq." + fnName + ": sequence exceeds max length " + MAX_SEQ_LEN);
    }
    return seq.toUpperCase();
  }

  function seqMw(seq) {
    const s = assertSeq(seq, "mw");
    if (s.length === 0) return 0;
    let total = WATER_MASS;
    let valid = 0;
    for (let i = 0; i < s.length; i++) {
      const m = AA_MASS[s[i]];
      if (m !== undefined) {
        total += m;
        valid++;
      }
    }
    return valid === 0 ? 0 : total;
  }

  function seqCharge(seq, pH) {
    const s = assertSeq(seq, "charge");
    const ph = pH === undefined ? 7.0 : Number(pH);
    if (!Number.isFinite(ph)) {
      throw new RangeError("bio.seq.charge: pH must be finite");
    }
    if (s.length === 0) return 0;
    let nK = 0, nR = 0, nH = 0, nD = 0, nE = 0, nC = 0, nY = 0;
    for (let i = 0; i < s.length; i++) {
      const ch = s[i];
      if (ch === "K") nK++;
      else if (ch === "R") nR++;
      else if (ch === "H") nH++;
      else if (ch === "D") nD++;
      else if (ch === "E") nE++;
      else if (ch === "C") nC++;
      else if (ch === "Y") nY++;
    }
    const pos =
      1 / (1 + Math.pow(10, ph - PKA.NTERM)) +
      nK / (1 + Math.pow(10, ph - PKA.K)) +
      nR / (1 + Math.pow(10, ph - PKA.R)) +
      nH / (1 + Math.pow(10, ph - PKA.H));
    const neg =
      1 / (1 + Math.pow(10, PKA.CTERM - ph)) +
      nD / (1 + Math.pow(10, PKA.D - ph)) +
      nE / (1 + Math.pow(10, PKA.E - ph)) +
      nC / (1 + Math.pow(10, PKA.C - ph)) +
      nY / (1 + Math.pow(10, PKA.Y - ph));
    return pos - neg;
  }

  function seqPI(seq) {
    const s = assertSeq(seq, "pI");
    if (s.length === 0) return 7.0;
    let lo = 0.0;
    let hi = 14.0;
    for (let iter = 0; iter < 60; iter++) {
      const mid = (lo + hi) * 0.5;
      const q = seqCharge(s, mid);
      if (q > 0) lo = mid;
      else hi = mid;
    }
    return (lo + hi) * 0.5;
  }

  function seqGravy(seq) {
    const s = assertSeq(seq, "gravy");
    let sum = 0;
    let count = 0;
    for (let i = 0; i < s.length; i++) {
      const v = KD_HYDROPATHY[s[i]];
      if (v !== undefined) {
        sum += v;
        count++;
      }
    }
    return count === 0 ? 0 : sum / count;
  }

  function seqComposition(seq) {
    const s = assertSeq(seq, "composition");
    const counts = Object.create(null);
    for (let i = 0; i < s.length; i++) {
      const ch = s[i];
      if (ch >= "A" && ch <= "Z") {
        counts[ch] = (counts[ch] || 0) + 1;
      }
    }
    const out = {};
    const keys = Object.keys(counts).sort();
    for (let i = 0; i < keys.length; i++) {
      out[keys[i]] = counts[keys[i]];
    }
    return out;
  }

  // Linear PROSITE-style motif matcher (bounded DP / NFA step simulation; immune to ReDoS)
  // Supports: literals (A-Z), wildcard (x/X), classes [ABC], negated {ABC}, repeats (n) or (n,m),
  // '-' token separators, '<' N-term anchor, '>' C-term anchor.
  function compileProsite(pattern) {
    if (typeof pattern !== "string" || pattern.length === 0) {
      throw new TypeError("bio.seq.motif: pattern must be a non-empty string");
    }
    if (pattern.length > MAX_PATTERN_LEN) {
      throw new RangeError("bio.seq.motif: pattern exceeds max length " + MAX_PATTERN_LEN);
    }
    let p = pattern.trim();
    if (p.endsWith(".")) p = p.slice(0, -1);
    const anchorStart = p.startsWith("<");
    if (anchorStart) p = p.slice(1);
    const anchorEnd = p.endsWith(">");
    if (anchorEnd) p = p.slice(0, -1);

    const rawTokens = p.split("-").filter((t) => t.length > 0);
    const tokens = [];
    for (let i = 0; i < rawTokens.length; i++) {
      const tok = rawTokens[i];
      let j = 0;
      while (j < tok.length) {
        let matcher;
        const ch = tok[j];
        if (ch === "[") {
          const close = tok.indexOf("]", j + 1);
          if (close === -1) throw new SyntaxError("bio.seq.motif: unclosed '['");
          const set = tok.slice(j + 1, close).toUpperCase();
          matcher = (c) => set.indexOf(c) !== -1;
          j = close + 1;
        } else if (ch === "{") {
          const close = tok.indexOf("}", j + 1);
          if (close === -1) throw new SyntaxError("bio.seq.motif: unclosed '{'");
          const set = tok.slice(j + 1, close).toUpperCase();
          matcher = (c) => set.indexOf(c) === -1;
          j = close + 1;
        } else if (ch === "x" || ch === "X") {
          matcher = () => true;
          j++;
        } else if ((ch >= "A" && ch <= "Z") || (ch >= "a" && ch <= "z")) {
          const lit = ch.toUpperCase();
          matcher = (c) => c === lit;
          j++;
        } else {
          throw new SyntaxError("bio.seq.motif: unexpected character '" + ch + "'");
        }

        let minRep = 1;
        let maxRep = 1;
        if (j < tok.length && tok[j] === "(") {
          const close = tok.indexOf(")", j + 1);
          if (close === -1) throw new SyntaxError("bio.seq.motif: unclosed '('");
          const inner = tok.slice(j + 1, close);
          const parts = inner.split(",");
          if (parts.length === 1) {
            const n = parseInt(parts[0], 10);
            if (!Number.isInteger(n) || n < 0 || n > 100) {
              throw new RangeError("bio.seq.motif: invalid repeat count");
            }
            minRep = n;
            maxRep = n;
          } else if (parts.length === 2) {
            const a = parseInt(parts[0], 10);
            const b = parseInt(parts[1], 10);
            if (!Number.isInteger(a) || !Number.isInteger(b) || a < 0 || b < a || b > 100) {
              throw new RangeError("bio.seq.motif: invalid repeat range");
            }
            minRep = a;
            maxRep = b;
          } else {
            throw new SyntaxError("bio.seq.motif: invalid repeat specifier");
          }
          j = close + 1;
        }

        for (let r = 0; r < minRep; r++) {
          tokens.push({ matcher, optional: false });
        }
        for (let r = minRep; r < maxRep; r++) {
          tokens.push({ matcher, optional: true });
        }
        if (tokens.length > 512) {
          throw new RangeError("bio.seq.motif: expanded pattern too long");
        }
      }
    }
    return { anchorStart, anchorEnd, tokens };
  }

  function seqMotif(seq, pattern) {
    const s = assertSeq(seq, "motif");
    const compiled = compileProsite(pattern);
    const { anchorStart, anchorEnd, tokens } = compiled;
    const T = tokens.length;
    const matches = [];
    if (T === 0) return matches;

    const startMax = anchorStart ? 0 : s.length;
    for (let start = 0; start <= startMax; start++) {
      // Frontier of reachable token indices after consuming characters from start..pos
      let states = new Uint8Array(T + 1);
      states[0] = 1;
      // Epsilon-closure over optional tokens
      for (let t = 0; t < T; t++) {
        if (states[t] && tokens[t].optional) states[t + 1] = 1;
      }
      let bestEnd = -1;
      if (states[T] && (!anchorEnd || start === s.length)) {
        bestEnd = start;
      }
      for (let pos = start; pos < s.length; pos++) {
        const next = new Uint8Array(T + 1);
        let any = false;
        const ch = s[pos];
        for (let t = 0; t < T; t++) {
          if (states[t] && tokens[t].matcher(ch)) {
            next[t + 1] = 1;
            any = true;
          }
        }
        if (!any) break;
        for (let t = 0; t < T; t++) {
          if (next[t] && tokens[t].optional) next[t + 1] = 1;
        }
        states = next;
        if (states[T] && (!anchorEnd || pos + 1 === s.length)) {
          bestEnd = pos + 1;
        }
      }
      if (bestEnd !== -1) {
        matches.push({ start, end: bestEnd });
      }
    }
    return matches;
  }

  function seqHamming(a, b) {
    const sa = assertSeq(a, "hamming");
    const sb = assertSeq(b, "hamming");
    if (sa.length !== sb.length) {
      throw new RangeError("bio.seq.hamming: sequences must have equal length");
    }
    let diff = 0;
    for (let i = 0; i < sa.length; i++) {
      if (sa[i] !== sb[i]) diff++;
    }
    return diff;
  }

  function seqIdentity(a, b) {
    const sa = assertSeq(a, "identity");
    const sb = assertSeq(b, "identity");
    if (sa.length !== sb.length) {
      throw new RangeError("bio.seq.identity: sequences must have equal length");
    }
    if (sa.length === 0) return 1;
    let same = 0;
    for (let i = 0; i < sa.length; i++) {
      if (sa[i] === sb[i]) same++;
    }
    return same / sa.length;
  }

  // ---- bio.pdb ----

  function parseFloatField(line, start, end) {
    if (line.length < end) return NaN;
    const raw = line.slice(start, end).trim();
    if (!raw) return NaN;
    const v = Number(raw);
    return Number.isFinite(v) ? v : NaN;
  }

  function pdbParse(pdbText) {
    if (typeof pdbText !== "string") {
      throw new TypeError("bio.pdb.parse: pdbText must be a string");
    }
    if (pdbText.indexOf("\\0") !== -1) {
      throw new Error("bio.pdb.parse: NUL byte not allowed");
    }
    const residues = [];
    const byKey = Object.create(null);
    let lineStart = 0;
    let lineCount = 0;
    const len = pdbText.length;

    while (lineStart < len && lineCount < MAX_PDB_LINES) {
      let lineEnd = pdbText.indexOf("\\n", lineStart);
      if (lineEnd === -1) lineEnd = len;
      let line = pdbText.slice(lineStart, lineEnd);
      if (line.endsWith("\\r")) line = line.slice(0, -1);
      lineStart = lineEnd + 1;
      lineCount++;

      if (line.length < 54) continue;
      const rec = line.slice(0, 6);
      if (rec !== "ATOM  " && rec !== "HETATM") continue;
      if (line.length > 1000) continue;

      const altLoc = line[16] || " ";
      if (altLoc !== " " && altLoc !== "A" && altLoc !== "1") continue;

      const atomName = line.slice(12, 16).trim();
      const resName = line.slice(17, 20).trim().toUpperCase();
      const chain = (line[21] || "A").trim() || "A";
      const resSeqRaw = line.slice(22, 26).trim();
      const resSeq = parseInt(resSeqRaw, 10);
      if (!Number.isFinite(resSeq)) continue;
      const iCode = (line[26] || "").trim();

      const x = parseFloatField(line, 30, 38);
      const y = parseFloatField(line, 38, 46);
      const z = parseFloatField(line, 46, 54);
      if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue;
      const bfactor = line.length >= 66 ? parseFloatField(line, 60, 66) : NaN;

      const isBackboneAtom =
        atomName === "CA" || atomName === "N" || atomName === "C" || atomName === "O";
      if (!isBackboneAtom && rec === "HETATM") continue;

      const key = chain + ":" + resSeq + ":" + iCode;
      let res = byKey[key];
      if (!res) {
        if (residues.length >= MAX_RESIDUES) break;
        res = {
          chain,
          resSeq,
          iCode,
          resName,
          aa: THREE_TO_ONE[resName] || "X",
          ca: null,
          n: null,
          c: null,
          o: null,
          bfactor: Number.isFinite(bfactor) ? bfactor : null,
        };
        byKey[key] = res;
        residues.push(res);
      }

      const pt = [x, y, z];
      if (atomName === "CA") {
        res.ca = pt;
        if (Number.isFinite(bfactor)) res.bfactor = bfactor;
      } else if (atomName === "N") {
        res.n = pt;
      } else if (atomName === "C") {
        res.c = pt;
      } else if (atomName === "O") {
        res.o = pt;
      }
    }
    return residues.filter((r) => r.ca !== null);
  }

  function extractResidueList(structureOrList) {
    if (Array.isArray(structureOrList)) return structureOrList;
    if (structureOrList && typeof structureOrList === "object" && Array.isArray(structureOrList.residues)) {
      return structureOrList.residues;
    }
    throw new TypeError("bio.pdb: expected structure object with residues[] or residue array");
  }

  function pdbCa(structure) {
    const list = extractResidueList(structure);
    const out = [];
    for (let i = 0; i < list.length && out.length < MAX_RESIDUES; i++) {
      const ca = list[i] && list[i].ca;
      if (Array.isArray(ca) && ca.length >= 3) {
        out.push([Number(ca[0]), Number(ca[1]), Number(ca[2])]);
      }
    }
    return out;
  }

  function pdbBackbone(structure) {
    const list = extractResidueList(structure);
    const out = [];
    for (let i = 0; i < list.length && out.length < MAX_RESIDUES; i++) {
      const r = list[i];
      if (!r) continue;
      out.push({
        n: Array.isArray(r.n) ? [r.n[0], r.n[1], r.n[2]] : null,
        ca: Array.isArray(r.ca) ? [r.ca[0], r.ca[1], r.ca[2]] : null,
        c: Array.isArray(r.c) ? [r.c[0], r.c[1], r.c[2]] : null,
        o: Array.isArray(r.o) ? [r.o[0], r.o[1], r.o[2]] : null,
      });
    }
    return out;
  }

  function pdbBfactors(structure) {
    const list = extractResidueList(structure);
    const out = [];
    for (let i = 0; i < list.length && out.length < MAX_RESIDUES; i++) {
      const b = list[i] && list[i].bfactor;
      out.push(typeof b === "number" && Number.isFinite(b) ? b : 0);
    }
    return out;
  }

  function pdbChains(structure) {
    const list = extractResidueList(structure);
    const seen = Object.create(null);
    const out = [];
    for (let i = 0; i < list.length; i++) {
      const ch = list[i] && list[i].chain;
      if (typeof ch === "string" && !seen[ch]) {
        seen[ch] = true;
        out.push(ch);
      }
    }
    return out;
  }

  function pdbResidues(structure, chain) {
    const list = extractResidueList(structure);
    if (chain === undefined || chain === null) return list.slice(0, MAX_RESIDUES);
    const out = [];
    for (let i = 0; i < list.length && out.length < MAX_RESIDUES; i++) {
      if (list[i] && list[i].chain === chain) out.push(list[i]);
    }
    return out;
  }

  function normalizeCoords(coords, fnName) {
    if (!Array.isArray(coords)) {
      throw new TypeError("bio.pdb." + fnName + ": coords must be an array");
    }
    if (coords.length === 0) return [];
    // Support either [[x,y,z], ...] or flat [x0,y0,z0, ...]
    if (typeof coords[0] === "number") {
      if (coords.length % 3 !== 0) {
        throw new RangeError("bio.pdb." + fnName + ": flat coords length must be a multiple of 3");
      }
      const n = coords.length / 3;
      if (n > MAX_RESIDUES) throw new RangeError("bio.pdb." + fnName + ": too many coordinates");
      const pts = new Array(n);
      for (let i = 0; i < n; i++) {
        pts[i] = [coords[i * 3], coords[i * 3 + 1], coords[i * 3 + 2]];
      }
      return pts;
    }
    if (coords.length > MAX_RESIDUES) {
      throw new RangeError("bio.pdb." + fnName + ": too many coordinates");
    }
    return coords;
  }

  function pdbDistance(a, b) {
    const dx = a[0] - b[0];
    const dy = a[1] - b[1];
    const dz = a[2] - b[2];
    return Math.sqrt(dx * dx + dy * dy + dz * dz);
  }

  function pdbCentroid(coords) {
    const pts = normalizeCoords(coords, "centroid");
    const n = pts.length;
    if (n === 0) return [0, 0, 0];
    let sx = 0, sy = 0, sz = 0;
    for (let i = 0; i < n; i++) {
      sx += pts[i][0];
      sy += pts[i][1];
      sz += pts[i][2];
    }
    return [sx / n, sy / n, sz / n];
  }

  function pdbRg(coords) {
    const pts = normalizeCoords(coords, "rg");
    const n = pts.length;
    if (n === 0) return 0;
    const c = pdbCentroid(pts);
    let acc = 0;
    for (let i = 0; i < n; i++) {
      const dx = pts[i][0] - c[0];
      const dy = pts[i][1] - c[1];
      const dz = pts[i][2] - c[2];
      acc += dx * dx + dy * dy + dz * dz;
    }
    return Math.sqrt(acc / n);
  }

  function pdbPairwise(coords) {
    const pts = normalizeCoords(coords, "pairwise");
    const n = pts.length;
    if (n > MAX_PAIRWISE) {
      throw new RangeError("bio.pdb.pairwise: exceeds max " + MAX_PAIRWISE + " points");
    }
    const mat = new Array(n);
    for (let i = 0; i < n; i++) {
      mat[i] = new Array(n);
      mat[i][i] = 0;
    }
    for (let i = 0; i < n; i++) {
      const pi = pts[i];
      for (let j = i + 1; j < n; j++) {
        const d = pdbDistance(pi, pts[j]);
        mat[i][j] = d;
        mat[j][i] = d;
      }
    }
    return mat;
  }

  function pdbContactMap(coords, cutoff) {
    const pts = normalizeCoords(coords, "contactMap");
    const n = pts.length;
    if (n > MAX_PAIRWISE) {
      throw new RangeError("bio.pdb.contactMap: exceeds max " + MAX_PAIRWISE + " points");
    }
    const c = cutoff === undefined ? 8.0 : Number(cutoff);
    if (!Number.isFinite(c) || c < 0) {
      throw new RangeError("bio.pdb.contactMap: cutoff must be a finite non-negative number");
    }
    const c2 = c * c;
    const mat = new Array(n);
    for (let i = 0; i < n; i++) {
      mat[i] = new Array(n);
      mat[i][i] = 0;
    }
    for (let i = 0; i < n; i++) {
      const pi = pts[i];
      for (let j = i + 1; j < n; j++) {
        const pj = pts[j];
        const dx = pi[0] - pj[0];
        const dy = pi[1] - pj[1];
        const dz = pi[2] - pj[2];
        const hit = (dx * dx + dy * dy + dz * dz) <= c2 ? 1 : 0;
        mat[i][j] = hit;
        mat[j][i] = hit;
      }
    }
    return mat;
  }

  // ---- bio.math ----

  function assertNumArray(xs, fnName) {
    if (!Array.isArray(xs)) {
      throw new TypeError("bio.math." + fnName + ": expected an array of numbers");
    }
    return xs;
  }

  function mathSum(xs) {
    assertNumArray(xs, "sum");
    let s = 0;
    for (let i = 0; i < xs.length; i++) s += Number(xs[i]);
    return s;
  }

  function mathMean(xs) {
    assertNumArray(xs, "mean");
    return xs.length === 0 ? 0 : mathSum(xs) / xs.length;
  }

  function mathQuantile(xs, q) {
    assertNumArray(xs, "quantile");
    if (xs.length === 0) return NaN;
    const qq = Number(q);
    if (!Number.isFinite(qq) || qq < 0 || qq > 1) {
      throw new RangeError("bio.math.quantile: q must be in [0, 1]");
    }
    const sorted = xs.map(Number).sort((a, b) => a - b);
    const pos = qq * (sorted.length - 1);
    const lo = Math.floor(pos);
    const hi = Math.ceil(pos);
    if (lo === hi) return sorted[lo];
    const frac = pos - lo;
    return sorted[lo] * (1 - frac) + sorted[hi] * frac;
  }

  function mathMedian(xs) {
    return mathQuantile(xs, 0.5);
  }

  function mathPercentile(xs, p) {
    const pp = Number(p);
    if (!Number.isFinite(pp) || pp < 0 || pp > 100) {
      throw new RangeError("bio.math.percentile: p must be in [0, 100]");
    }
    return mathQuantile(xs, pp / 100);
  }

  function mathStd(xs, sample) {
    assertNumArray(xs, "std");
    const isSample = sample === undefined ? true : Boolean(sample);
    const n = xs.length;
    if (n === 0 || (isSample && n < 2)) return 0;
    const m = mathMean(xs);
    let acc = 0;
    for (let i = 0; i < n; i++) {
      const d = Number(xs[i]) - m;
      acc += d * d;
    }
    return Math.sqrt(acc / (isSample ? n - 1 : n));
  }

  function mathZscore(xs) {
    assertNumArray(xs, "zscore");
    if (xs.length === 0) return [];
    const m = mathMean(xs);
    const sd = mathStd(xs, true);
    if (sd === 0) return xs.map(() => 0);
    return xs.map((x) => (Number(x) - m) / sd);
  }

  function mathPearson(xs, ys) {
    assertNumArray(xs, "pearson");
    assertNumArray(ys, "pearson");
    const n = xs.length;
    if (n !== ys.length || n < 2) return NaN;
    const mx = mathMean(xs);
    const my = mathMean(ys);
    let num = 0, dx2 = 0, dy2 = 0;
    for (let i = 0; i < n; i++) {
      const dx = Number(xs[i]) - mx;
      const dy = Number(ys[i]) - my;
      num += dx * dy;
      dx2 += dx * dx;
      dy2 += dy * dy;
    }
    const denom = Math.sqrt(dx2 * dy2);
    return denom === 0 ? 0 : num / denom;
  }

  function averageRanks(xs) {
    const n = xs.length;
    const order = new Array(n);
    for (let i = 0; i < n; i++) order[i] = i;
    order.sort((a, b) => Number(xs[a]) - Number(xs[b]));
    const ranks = new Array(n);
    let i = 0;
    while (i < n) {
      let j = i;
      const val = Number(xs[order[i]]);
      while (j + 1 < n && Number(xs[order[j + 1]]) === val) j++;
      const avgRank = (i + j) * 0.5 + 1;
      for (let k = i; k <= j; k++) ranks[order[k]] = avgRank;
      i = j + 1;
    }
    return ranks;
  }

  function mathSpearman(xs, ys) {
    assertNumArray(xs, "spearman");
    assertNumArray(ys, "spearman");
    if (xs.length !== ys.length || xs.length < 2) return NaN;
    return mathPearson(averageRanks(xs), averageRanks(ys));
  }

  function mathClamp(x, lo, hi) {
    return x < lo ? lo : x > hi ? hi : x;
  }

  function mathArgsort(xs) {
    assertNumArray(xs, "argsort");
    const idx = new Array(xs.length);
    for (let i = 0; i < xs.length; i++) idx[i] = i;
    idx.sort((a, b) => Number(xs[a]) - Number(xs[b]));
    return idx;
  }

  // ---- bio.rng (mulberry32) ----

  function createRng(seed) {
    let state = (seed >>> 0);
    let spareNormal = null;
    function next() {
      state = (state + 0x6d2b79f5) | 0;
      let t = Math.imul(state ^ (state >>> 15), 1 | state);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    }
    function int(n) {
      const bound = Math.floor(Number(n));
      if (!Number.isFinite(bound) || bound <= 0) {
        throw new RangeError("bio.rng.int: n must be a positive integer");
      }
      return Math.floor(next() * bound);
    }
    function normal() {
      if (spareNormal !== null) {
        const v = spareNormal;
        spareNormal = null;
        return v;
      }
      let u1 = 0;
      while (u1 === 0) u1 = next();
      const u2 = next();
      const r = Math.sqrt(-2.0 * Math.log(u1));
      const theta = 2.0 * Math.PI * u2;
      spareNormal = r * Math.sin(theta);
      return r * Math.cos(theta);
    }
    function shuffle(xs) {
      if (!Array.isArray(xs)) throw new TypeError("bio.rng.shuffle: expected an array");
      const out = xs.slice();
      for (let i = out.length - 1; i > 0; i--) {
        const j = Math.floor(next() * (i + 1));
        const tmp = out[i];
        out[i] = out[j];
        out[j] = tmp;
      }
      return out;
    }
    function choice(xs) {
      if (!Array.isArray(xs) || xs.length === 0) {
        throw new RangeError("bio.rng.choice: expected a non-empty array");
      }
      return xs[Math.floor(next() * xs.length)];
    }
    return Object.freeze({ next, int, normal, shuffle, choice });
  }

  globalThis.bio = {
    version: "${BIO_LIB_VERSION}",
    seq: {
      mw: seqMw,
      pI: seqPI,
      charge: seqCharge,
      gravy: seqGravy,
      composition: seqComposition,
      motif: seqMotif,
      hamming: seqHamming,
      identity: seqIdentity,
    },
    pdb: {
      parse: pdbParse,
      ca: pdbCa,
      backbone: pdbBackbone,
      bfactors: pdbBfactors,
      chains: pdbChains,
      residues: pdbResidues,
      distance: pdbDistance,
      pairwise: pdbPairwise,
      centroid: pdbCentroid,
      rg: pdbRg,
      contactMap: pdbContactMap,
    },
    math: {
      sum: mathSum,
      mean: mathMean,
      median: mathMedian,
      std: mathStd,
      quantile: mathQuantile,
      percentile: mathPercentile,
      zscore: mathZscore,
      pearson: mathPearson,
      spearman: mathSpearman,
      clamp: mathClamp,
      argsort: mathArgsort,
    },
    rng: createRng,
  };
})();
`;
