// Pure JavaScript helper library evaluated INSIDE the QuickJS-WASM guest and deep-frozen.
// Version is bound into `computeVersion` and `ArtifactProvenance.script.helperLib`.
// Any behavioural change to tables or algorithms MUST bump `BIO_LIB_VERSION`.

export const BIO_LIB_VERSION = 'bio@2';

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

  // ---- bio.pdb all-atom biophysics (bio@2) ----
  // Every helper below accepts PDB text, an atom array from bio.pdb.atoms(), or { atoms: [...] }.
  // Hydrogens (element H/D) and waters are ignored; hot loops run over flat typed arrays and an
  // integer-hashed 3D cell list so cost stays O(N) with bounded allocations.

  const MAX_ATOMS = 50000;
  const MAX_COORD_ABS = 100000;
  const MAX_ITEMS = 1000;
  const EMPTY_OPTS = Object.freeze({});

  // Null-prototype lookup tables (keys may come from untrusted atom/residue names)
  function dict(obj) {
    const out = Object.create(null);
    const keys = Object.keys(obj);
    for (let i = 0; i < keys.length; i++) out[keys[i]] = obj[keys[i]];
    return Object.freeze(out);
  }

  const NUC_TO_ONE = dict({
    A: "A", C: "C", G: "G", U: "U", I: "I", N: "N",
    DA: "A", DC: "C", DG: "G", DT: "T", DI: "I", DN: "N",
    PSU: "U", ADE: "A", CYT: "C", GUA: "G", URA: "U", THY: "T",
  });
  const AA_TO_ONE = dict(THREE_TO_ONE);
  // RNA bases eligible for canonical pairing in bio.pdb.rnaPairs
  const RNA_BASE = dict({
    A: "A", ADE: "A", C: "C", CYT: "C", G: "G", GUA: "G", U: "U", URA: "U", PSU: "U",
  });
  const WATER_NAMES = dict({ HOH: 1, WAT: 1, DOD: 1, H2O: 1 });

  // Bondi (1964) van der Waals radii (Angstrom); unlisted elements use VDW_DEFAULT
  const VDW_RADII = dict({
    C: 1.70, N: 1.55, O: 1.52, S: 1.80, P: 1.80, F: 1.47, CL: 1.75, BR: 1.85, I: 1.98,
  });
  const VDW_DEFAULT = 1.70;
  const VDW_MAX = 1.98;
  const CLASH_CELL = 4.0; // >= max(r1 + r2) = 3.96
  const DISULFIDE_MAX = 2.3;

  const TWO_LETTER_ELEMENTS = dict({
    CL: 1, BR: 1, FE: 1, MG: 1, ZN: 1, CA: 1, NA: 1, MN: 1, CU: 1, NI: 1, CO: 1, SE: 1,
    CD: 1, HG: 1, LI: 1, AL: 1, SI: 1, AS: 1, SR: 1, BA: 1, PT: 1, AU: 1, AG: 1, PB: 1,
    RB: 1, CS: 1,
  });

  // Salt-bridge atom classes: 1 = acidic carboxylate oxygen, 2 = basic side-chain nitrogen
  const SALT_CLASS = dict({
    "ASP:OD1": 1, "ASP:OD2": 1, "GLU:OE1": 1, "GLU:OE2": 1,
    "LYS:NZ": 2, "ARG:NH1": 2, "ARG:NH2": 2, "ARG:NE": 2, "HIS:ND1": 2, "HIS:NE2": 2,
  });

  function isUpperAlpha(ch) {
    return ch >= "A" && ch <= "Z";
  }

  function residueLetter(resName) {
    return AA_TO_ONE[resName] || NUC_TO_ONE[resName] || "X";
  }

  function canonAtomName(name) {
    return name.indexOf("*") === -1 ? name : name.split("*").join("'");
  }

  // Element from PDB columns 77-78 when present, otherwise inferred from the atom name:
  // - polymer residues (amino acids / nucleotides): first letter (CA -> C, C1' -> C, OP1 -> O,
  //   1HB -> H), except SE in MSE/SEC;
  // - everything else: a known two-letter element only when the residue is named after it
  //   (CA/CA, ZN/ZN, CL/CL) or the name is left-justified in column 13 (PDB convention for
  //   two-letter elements, e.g. "FE  " vs " CA "); otherwise first letter.
  function inferElement(elemRaw, nameField, name, resName) {
    if (elemRaw) {
      const e = elemRaw.trim().toUpperCase();
      if (
        (e.length === 1 && isUpperAlpha(e)) ||
        (e.length === 2 && isUpperAlpha(e[0]) && isUpperAlpha(e[1]))
      ) {
        return e;
      }
    }
    const up = name.toUpperCase();
    let p = 0;
    while (p < up.length && !isUpperAlpha(up[p])) p++;
    if (p >= up.length) return "X";
    const first = up[p];
    let q = p + 1;
    while (q < up.length && isUpperAlpha(up[q])) q++;
    const two = q - p >= 2 ? up.slice(p, p + 2) : "";
    if (AA_TO_ONE[resName] !== undefined || NUC_TO_ONE[resName] !== undefined) {
      if (two === "SE" && (resName === "MSE" || resName === "SEC")) return "SE";
      return first;
    }
    if (two && TWO_LETTER_ELEMENTS[two] === 1) {
      const stem = up.slice(p, q);
      if (resName === stem || resName === two) return two;
      if (p === 0 && nameField.length === 4 && nameField[0] !== " " && name.length < 4) return two;
    }
    return first;
  }

  // All-atom PDB parser: first MODEL only, altLoc blank/A/1, waters skipped, ATOM + HETATM kept.
  function parseAtomRecords(pdbText, fnName) {
    if (typeof pdbText !== "string") {
      throw new TypeError("bio.pdb." + fnName + ": pdbText must be a string");
    }
    if (pdbText.indexOf("\\0") !== -1) {
      throw new Error("bio.pdb." + fnName + ": NUL byte not allowed");
    }
    const atoms = [];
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

      const rec = line.slice(0, 6);
      if (rec === "ENDMDL") break;
      if (line.length < 54 || line.length > 1000) continue;
      const hetero = rec === "HETATM";
      if (rec !== "ATOM  " && !hetero) continue;

      const altLoc = line[16] || " ";
      if (altLoc !== " " && altLoc !== "A" && altLoc !== "1") continue;

      const nameField = line.slice(12, 16);
      const name = nameField.trim();
      if (!name) continue;
      const resName = line.slice(17, 20).trim().toUpperCase();
      if (WATER_NAMES[resName] === 1) continue;
      const chain = (line[21] || "A").trim() || "A";
      const resSeq = parseInt(line.slice(22, 26).trim(), 10);
      if (!Number.isFinite(resSeq)) continue;
      const iCode = (line[26] || "").trim();

      const x = parseFloatField(line, 30, 38);
      const y = parseFloatField(line, 38, 46);
      const z = parseFloatField(line, 46, 54);
      if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue;
      if (Math.abs(x) > MAX_COORD_ABS || Math.abs(y) > MAX_COORD_ABS || Math.abs(z) > MAX_COORD_ABS) continue;
      const bfactor = line.length >= 66 ? parseFloatField(line, 60, 66) : NaN;

      if (atoms.length >= MAX_ATOMS) {
        throw new RangeError("bio.pdb." + fnName + ": exceeds max " + MAX_ATOMS + " atoms");
      }
      atoms.push({
        name,
        resName,
        chain,
        resSeq,
        iCode,
        x,
        y,
        z,
        element: inferElement(line.length > 76 ? line.slice(76, 78) : "", nameField, name, resName),
        bfactor: Number.isFinite(bfactor) ? bfactor : null,
        hetero,
      });
    }
    return atoms;
  }

  function pdbAtoms(pdbText) {
    return parseAtomRecords(pdbText, "atoms");
  }

  // Normalizes PDB text | atom[] | { atoms } into a fresh validated atom array (strict on hostile input).
  function loadAtoms(input, fnName) {
    if (typeof input === "string") return parseAtomRecords(input, fnName);
    let list = null;
    if (Array.isArray(input)) list = input;
    else if (input && typeof input === "object" && Array.isArray(input.atoms)) list = input.atoms;
    if (list === null) {
      throw new TypeError(
        "bio.pdb." + fnName + ": expected PDB text, an atom array from bio.pdb.atoms(), or { atoms }",
      );
    }
    const n = list.length;
    if (n > MAX_ATOMS) {
      throw new RangeError("bio.pdb." + fnName + ": exceeds max " + MAX_ATOMS + " atoms");
    }
    const out = new Array(n);
    for (let i = 0; i < n; i++) {
      const a = list[i];
      if (!a || typeof a !== "object") {
        throw new TypeError("bio.pdb." + fnName + ": atom " + i + " is not an object");
      }
      const x = a.x, y = a.y, z = a.z;
      if (
        typeof x !== "number" || typeof y !== "number" || typeof z !== "number" ||
        !Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)
      ) {
        throw new RangeError("bio.pdb." + fnName + ": atom " + i + " has non-finite coordinates");
      }
      if (Math.abs(x) > MAX_COORD_ABS || Math.abs(y) > MAX_COORD_ABS || Math.abs(z) > MAX_COORD_ABS) {
        throw new RangeError("bio.pdb." + fnName + ": atom " + i + " coordinate out of range");
      }
      const rawName = typeof a.name === "string" ? a.name : a.atom;
      if (typeof rawName !== "string") {
        throw new TypeError("bio.pdb." + fnName + ": atom " + i + " is missing a name");
      }
      const name = rawName.trim();
      if (name.length === 0 || name.length > 8) {
        throw new RangeError("bio.pdb." + fnName + ": atom " + i + " has an invalid name");
      }
      const resSeq = a.resSeq;
      if (typeof resSeq !== "number" || !Number.isInteger(resSeq) || Math.abs(resSeq) > 10000000) {
        throw new RangeError("bio.pdb." + fnName + ": atom " + i + " has an invalid resSeq");
      }
      const resName = typeof a.resName === "string" ? a.resName.trim().toUpperCase().slice(0, 8) : "UNK";
      const chain = typeof a.chain === "string" && a.chain.length > 0 ? a.chain.slice(0, 4) : "A";
      const iCode = typeof a.iCode === "string" ? a.iCode.trim().slice(0, 1) : "";
      const bfactor = a.bfactor;
      out[i] = {
        name,
        resName,
        chain,
        resSeq,
        iCode,
        x,
        y,
        z,
        element: inferElement(typeof a.element === "string" ? a.element : "", "", name, resName),
        bfactor: typeof bfactor === "number" && Number.isFinite(bfactor) ? bfactor : null,
        hetero: a.hetero === true,
      };
    }
    return out;
  }

  function optObject(opts, fnName) {
    if (opts === undefined || opts === null) return EMPTY_OPTS;
    if (typeof opts !== "object" || Array.isArray(opts)) {
      throw new TypeError("bio.pdb." + fnName + ": opts must be an object");
    }
    return opts;
  }

  function optNumber(opts, key, def, lo, hi, fnName) {
    const raw = opts[key];
    if (raw === undefined) return def;
    if (typeof raw !== "number" || !Number.isFinite(raw) || raw < lo || raw > hi) {
      throw new RangeError(
        "bio.pdb." + fnName + ": " + key + " must be a finite number in [" + lo + ", " + hi + "]",
      );
    }
    return raw;
  }

  // Integer option, floored and clamped into [lo, hi]
  function optCount(opts, key, def, lo, hi, fnName) {
    const raw = opts[key];
    if (raw === undefined) return def;
    if (typeof raw !== "number" || !Number.isFinite(raw)) {
      throw new RangeError("bio.pdb." + fnName + ": " + key + " must be a finite number");
    }
    const v = Math.floor(raw);
    return v < lo ? lo : v > hi ? hi : v;
  }

  function optString(opts, key, fnName) {
    const raw = opts[key];
    if (raw === undefined || raw === null) return null;
    if (typeof raw !== "string" || raw.length === 0 || raw.length > 16) {
      throw new TypeError("bio.pdb." + fnName + ": " + key + " must be a non-empty string");
    }
    return raw;
  }

  // Flat heavy-atom table (hydrogens dropped) with residue bookkeeping in encounter order.
  function buildHeavyTable(atoms, fnName) {
    const total = atoms.length;
    let n = 0;
    for (let i = 0; i < total; i++) {
      const el = atoms[i].element;
      if (el !== "H" && el !== "D") n++;
    }
    const x = new Float64Array(n);
    const y = new Float64Array(n);
    const z = new Float64Array(n);
    const vdw = new Float64Array(n);
    const polar = new Uint8Array(n);
    const hb = new Uint8Array(n);
    const salt = new Uint8Array(n);
    const sg = new Uint8Array(n);
    const resIdx = new Int32Array(n);
    const chainOf = new Int32Array(n);
    const seqOf = new Int32Array(n);
    const names = new Array(n);
    const residues = [];
    const chains = [];
    const resMap = new Map();
    const chainMap = new Map();
    let lastRes = -1;
    let lastChain = "";
    let lastSeq = 0;
    let lastICode = "";
    let maxVdw = 0;
    let k = 0;
    for (let i = 0; i < total; i++) {
      const a = atoms[i];
      const el = a.element;
      if (el === "H" || el === "D") continue;
      let r;
      if (lastRes !== -1 && a.resSeq === lastSeq && a.chain === lastChain && a.iCode === lastICode) {
        r = lastRes;
      } else {
        const key = a.chain + ":" + a.resSeq + ":" + a.iCode;
        const found = resMap.get(key);
        if (found === undefined) {
          if (residues.length >= MAX_RESIDUES) {
            throw new RangeError("bio.pdb." + fnName + ": exceeds max " + MAX_RESIDUES + " residues");
          }
          let c = chainMap.get(a.chain);
          if (c === undefined) {
            c = chains.length;
            chainMap.set(a.chain, c);
            chains.push(a.chain);
          }
          r = residues.length;
          resMap.set(key, r);
          residues.push({
            chain: a.chain,
            resSeq: a.resSeq,
            iCode: a.iCode,
            resName: a.resName,
            aa: residueLetter(a.resName),
            chainIdx: c,
          });
        } else {
          r = found;
        }
        lastRes = r;
        lastChain = a.chain;
        lastSeq = a.resSeq;
        lastICode = a.iCode;
      }
      x[k] = a.x;
      y[k] = a.y;
      z[k] = a.z;
      const rad = VDW_RADII[el];
      const v = rad === undefined ? VDW_DEFAULT : rad;
      vdw[k] = v;
      if (v > maxVdw) maxVdw = v;
      const isNOS = el === "N" || el === "O" || el === "S";
      hb[k] = isNOS ? 1 : 0;
      polar[k] = isNOS || el === "P" ? 1 : 0;
      const sc = SALT_CLASS[a.resName + ":" + a.name];
      salt[k] = sc === undefined ? 0 : sc;
      sg[k] = a.name === "SG" && a.resName === "CYS" ? 1 : 0;
      resIdx[k] = r;
      chainOf[k] = residues[r].chainIdx;
      seqOf[k] = a.resSeq;
      names[k] = a.name;
      k++;
    }
    return { n, x, y, z, vdw, polar, hb, salt, sg, resIdx, chainOf, seqOf, names, residues, chains, maxVdw };
  }

  function identityIndex(n) {
    const idx = new Int32Array(n);
    for (let i = 0; i < n; i++) idx[i] = i;
    return idx;
  }

  // Integer-hashed 3D cell list over items idx[0..m): open addressing at load factor <= 0.5,
  // counting-sorted so each cell's members are contiguous and in ascending idx order.
  function buildGrid(x, y, z, idx, m, cell) {
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    for (let k = 0; k < m; k++) {
      const i = idx[k];
      if (x[i] < minX) minX = x[i];
      if (y[i] < minY) minY = y[i];
      if (z[i] < minZ) minZ = z[i];
    }
    if (m === 0) {
      minX = 0;
      minY = 0;
      minZ = 0;
    }
    const inv = 1 / cell;
    let cap = 16;
    while (cap < m * 2) cap *= 2;
    const mask = cap - 1;
    const sx = new Int32Array(cap);
    const sy = new Int32Array(cap);
    const sz = new Int32Array(cap);
    const count = new Int32Array(cap);
    const start = new Int32Array(cap);
    const slotOf = new Int32Array(m);
    for (let k = 0; k < m; k++) {
      const i = idx[k];
      const cx = Math.floor((x[i] - minX) * inv);
      const cy = Math.floor((y[i] - minY) * inv);
      const cz = Math.floor((z[i] - minZ) * inv);
      let h = (Math.imul(cx, 73856093) ^ Math.imul(cy, 19349663) ^ Math.imul(cz, 83492791)) & mask;
      while (count[h] !== 0 && (sx[h] !== cx || sy[h] !== cy || sz[h] !== cz)) h = (h + 1) & mask;
      if (count[h] === 0) {
        sx[h] = cx;
        sy[h] = cy;
        sz[h] = cz;
      }
      count[h]++;
      slotOf[k] = h;
    }
    let acc = 0;
    for (let h = 0; h < cap; h++) {
      start[h] = acc;
      acc += count[h];
    }
    const fill = new Int32Array(cap);
    const items = new Int32Array(m);
    for (let k = 0; k < m; k++) {
      const h = slotOf[k];
      items[start[h] + fill[h]] = idx[k];
      fill[h]++;
    }
    return { minX, minY, minZ, inv, cell, mask, sx, sy, sz, count, start, items };
  }

  // Copies the items of the (up to 27) cells around (px, py, pz) into out[]; returns how many.
  // Cells whose nearest face lies farther than reach (<= cell size) are skipped, so the result is
  // a superset of every item within reach of the query point.
  function gridCollect(g, px, py, pz, out, reach) {
    const ux = (px - g.minX) * g.inv;
    const uy = (py - g.minY) * g.inv;
    const uz = (pz - g.minZ) * g.inv;
    const cx = Math.floor(ux);
    const cy = Math.floor(uy);
    const cz = Math.floor(uz);
    const cell = g.cell;
    const lim = reach * reach + 1e-6;
    const lox = (ux - cx) * cell, hix = cell - lox;
    const loy = (uy - cy) * cell, hiy = cell - loy;
    const loz = (uz - cz) * cell, hiz = cell - loz;
    const mask = g.mask, sx = g.sx, sy = g.sy, sz = g.sz, count = g.count, start = g.start, items = g.items;
    let n = 0;
    for (let qz = cz - 1; qz <= cz + 1; qz++) {
      const gz = qz < cz ? loz : qz > cz ? hiz : 0;
      const gz2 = gz * gz;
      if (gz2 > lim) continue;
      const hz = Math.imul(qz, 83492791);
      for (let qy = cy - 1; qy <= cy + 1; qy++) {
        const gy = qy < cy ? loy : qy > cy ? hiy : 0;
        const gyz2 = gz2 + gy * gy;
        if (gyz2 > lim) continue;
        const hyz = Math.imul(qy, 19349663) ^ hz;
        for (let qx = cx - 1; qx <= cx + 1; qx++) {
          const gx = qx < cx ? lox : qx > cx ? hix : 0;
          if (gyz2 + gx * gx > lim) continue;
          let h = (Math.imul(qx, 73856093) ^ hyz) & mask;
          while (count[h] !== 0) {
            if (sx[h] === qx && sy[h] === qy && sz[h] === qz) {
              const s = start[h];
              const e = s + count[h];
              for (let t = s; t < e; t++) out[n++] = items[t];
              break;
            }
            h = (h + 1) & mask;
          }
        }
      }
    }
    return n;
  }

  // Half-stencil variant for all-pairs sweeps over a grid built on identityIndex(n): collects
  // items j > i from i's own cell plus every item of the 13 "forward" neighbour cells, so each
  // unordered pair {i, j} within reach is produced exactly once across all i.
  function gridCollectForward(g, i, px, py, pz, out, reach) {
    const ux = (px - g.minX) * g.inv;
    const uy = (py - g.minY) * g.inv;
    const uz = (pz - g.minZ) * g.inv;
    const cx = Math.floor(ux);
    const cy = Math.floor(uy);
    const cz = Math.floor(uz);
    const cell = g.cell;
    const lim = reach * reach + 1e-6;
    const lox = (ux - cx) * cell, hix = cell - lox;
    const loy = (uy - cy) * cell, hiy = cell - loy;
    const hiz = cell - (uz - cz) * cell;
    const mask = g.mask, sx = g.sx, sy = g.sy, sz = g.sz, count = g.count, start = g.start, items = g.items;
    let n = 0;
    for (let qz = cz; qz <= cz + 1; qz++) {
      const sameZ = qz === cz;
      const gz2 = sameZ ? 0 : hiz * hiz;
      if (gz2 > lim) continue;
      const hz = Math.imul(qz, 83492791);
      for (let qy = sameZ ? cy : cy - 1; qy <= cy + 1; qy++) {
        const gy = qy < cy ? loy : qy > cy ? hiy : 0;
        const gyz2 = gz2 + gy * gy;
        if (gyz2 > lim) continue;
        const sameZY = sameZ && qy === cy;
        const hyz = Math.imul(qy, 19349663) ^ hz;
        for (let qx = sameZY ? cx : cx - 1; qx <= cx + 1; qx++) {
          const gx = qx < cx ? lox : qx > cx ? hix : 0;
          if (gyz2 + gx * gx > lim) continue;
          let h = (Math.imul(qx, 73856093) ^ hyz) & mask;
          while (count[h] !== 0) {
            if (sx[h] === qx && sy[h] === qy && sz[h] === qz) {
              const s = start[h];
              const e = s + count[h];
              if (sameZY && qx === cx) {
                for (let t = s; t < e; t++) {
                  if (items[t] > i) out[n++] = items[t];
                }
              } else {
                for (let t = s; t < e; t++) out[n++] = items[t];
              }
              break;
            }
            h = (h + 1) & mask;
          }
        }
      }
    }
    return n;
  }

  function cmpStr(a, b) {
    return a < b ? -1 : a > b ? 1 : 0;
  }

  // Deterministic atom-pair tie-break: chain1, resSeq1, atom1, chain2, resSeq2, atom2, then indices
  function cmpAtomPair(T, i1, j1, i2, j2) {
    const res = T.residues;
    const ra = res[T.resIdx[i1]], rb = res[T.resIdx[i2]];
    let c = cmpStr(ra.chain, rb.chain);
    if (c !== 0) return c;
    if (ra.resSeq !== rb.resSeq) return ra.resSeq < rb.resSeq ? -1 : 1;
    c = cmpStr(T.names[i1], T.names[i2]);
    if (c !== 0) return c;
    const sa = res[T.resIdx[j1]], sb = res[T.resIdx[j2]];
    c = cmpStr(sa.chain, sb.chain);
    if (c !== 0) return c;
    if (sa.resSeq !== sb.resSeq) return sa.resSeq < sb.resSeq ? -1 : 1;
    c = cmpStr(T.names[j1], T.names[j2]);
    if (c !== 0) return c;
    if (i1 !== i2) return i1 < i2 ? -1 : 1;
    return j1 < j2 ? -1 : j1 > j2 ? 1 : 0;
  }

  // Bounded "best K" atom-pair collector (lower score wins; ties by cmpAtomPair), order-independent.
  function createTopPairs(limit, T) {
    const items = [];
    let worst = -1;
    function cmp(a, b) {
      if (a.s !== b.s) return a.s < b.s ? -1 : 1;
      return cmpAtomPair(T, a.i, a.j, b.i, b.j);
    }
    function offer(i, j, d, s) {
      if (limit === 0) return;
      if (items.length < limit) {
        items.push({ i, j, d, s });
        worst = -1;
        return;
      }
      if (worst === -1) {
        worst = 0;
        for (let k = 1; k < items.length; k++) {
          if (cmp(items[k], items[worst]) > 0) worst = k;
        }
      }
      const w = items[worst];
      if (s < w.s || (s === w.s && cmpAtomPair(T, i, j, w.i, w.j) < 0)) {
        items[worst] = { i, j, d, s };
        worst = -1;
      }
    }
    function sorted() {
      items.sort(cmp);
      return items;
    }
    return { offer, sorted };
  }

  function describePair(T, i, j, d) {
    const ra = T.residues[T.resIdx[i]];
    const rb = T.residues[T.resIdx[j]];
    return {
      chain1: ra.chain,
      resSeq1: ra.resSeq,
      resName1: ra.resName,
      atom1: T.names[i],
      chain2: rb.chain,
      resSeq2: rb.resSeq,
      resName2: rb.resName,
      atom2: T.names[j],
      distance: d,
    };
  }

  // Heavy-atom steric clashes: overlap = r1 + r2 - d > overlapThreshold (Bondi radii).
  // Excluded pairs: same residue; same chain with |resSeq1 - resSeq2| <= 1; and (unless
  // excludeDisulfides === false) CYS SG-SG pairs with d <= 2.3 A.
  function pdbClashes(input, opts) {
    const fn = "clashes";
    const o = optObject(opts, fn);
    const thr = optNumber(o, "overlapThreshold", 0.4, 0, 3, fn);
    const maxClashes = optCount(o, "maxClashes", 20, 0, MAX_ITEMS, fn);
    const skipSS = o.excludeDisulfides === undefined ? true : Boolean(o.excludeDisulfides);
    const T = buildHeavyTable(loadAtoms(input, fn), fn);
    const n = T.n;
    const x = T.x, y = T.y, z = T.z, vdw = T.vdw, resIdx = T.resIdx, chainOf = T.chainOf, seqOf = T.seqOf, sg = T.sg;
    const top = createTopPairs(maxClashes, T);
    let clashCount = 0;
    let worstOverlap = 0;
    if (n > 1) {
      const g = buildGrid(x, y, z, identityIndex(n), n, CLASH_CELL);
      const scratch = new Int32Array(n);
      const maxD2 = CLASH_CELL * CLASH_CELL;
      for (let i = 0; i < n; i++) {
        const xi = x[i], yi = y[i], zi = z[i], vi = vdw[i];
        const ri = resIdx[i], ci = chainOf[i], si = seqOf[i];
        const nc = gridCollectForward(g, i, xi, yi, zi, scratch, CLASH_CELL);
        for (let c = 0; c < nc; c++) {
          const j = scratch[c];
          const dx = xi - x[j], dy = yi - y[j], dz = zi - z[j];
          const d2 = dx * dx + dy * dy + dz * dz;
          if (d2 >= maxD2) continue;
          if (resIdx[j] === ri) continue;
          if (chainOf[j] === ci) {
            const ds = seqOf[j] - si;
            if (ds >= -1 && ds <= 1) continue;
          }
          const d = Math.sqrt(d2);
          const overlap = vi + vdw[j] - d;
          if (!(overlap > thr)) continue;
          if (skipSS && sg[i] === 1 && sg[j] === 1 && d <= DISULFIDE_MAX) continue;
          clashCount++;
          if (overlap > worstOverlap) worstOverlap = overlap;
          if (i < j) top.offer(i, j, d, -overlap);
          else top.offer(j, i, d, -overlap);
        }
      }
    }
    const best = top.sorted();
    const clashes = new Array(best.length);
    for (let k = 0; k < best.length; k++) {
      const e = describePair(T, best[k].i, best[k].j, best[k].d);
      e.overlap = -best[k].s;
      clashes[k] = e;
    }
    return {
      clashCount,
      clashScore: n > 0 ? (clashCount * 1000) / n : 0,
      totalHeavyAtoms: n,
      worstOverlap,
      clashes,
    };
  }

  // Golden-angle Fibonacci sphere: flat [x0, y0, z0, x1, ...] unit vectors
  function fibonacciSphere(nPoints) {
    const dirs = new Float64Array(nPoints * 3);
    const goldenAngle = Math.PI * (3 - Math.sqrt(5));
    for (let k = 0; k < nPoints; k++) {
      const zz = 1 - (2 * (k + 0.5)) / nPoints;
      const r = Math.sqrt(Math.max(0, 1 - zz * zz));
      const theta = k * goldenAngle;
      dirs[k * 3] = r * Math.cos(theta);
      dirs[k * 3 + 1] = r * Math.sin(theta);
      dirs[k * 3 + 2] = zz;
    }
    return dirs;
  }

  // Shrake-Rupley engine over a heavy-atom table. gather() appends the occluding neighbours of
  // atom i found in grid g (distSq < (Ri + Rj)^2, nearest first) at slot offset off; count()
  // tests the sphere points of atom i against slots [0, nA) and then, for points that survive,
  // against slots [nA, nTot), writing both exposed counts to res[0] / res[1].
  function createSasaEngine(T, probe, nPoints) {
    const x = T.x, y = T.y, z = T.z, vdw = T.vdw;
    const dirs = fibonacciSphere(nPoints);
    const scratch = new Int32Array(T.n);
    const reachMax = T.maxVdw + probe;
    const rad2 = new Float64Array(T.n);
    for (let i = 0; i < T.n; i++) rad2[i] = (vdw[i] + probe) * (vdw[i] + probe);
    let cap = 256;
    let ord = new Int32Array(cap);
    let keys = new Float64Array(cap);
    let cand = new Int32Array(cap);

    function grow(need) {
      let next = cap;
      while (next < need) next *= 2;
      const grown = new Int32Array(next);
      grown.set(ord);
      ord = grown;
      keys = new Float64Array(next);
      cand = new Int32Array(next);
      cap = next;
    }

    function gather(g, i, off) {
      const xi = x[i], yi = y[i], zi = z[i];
      const Ri = vdw[i] + probe;
      const nc = gridCollect(g, xi, yi, zi, scratch, Ri + reachMax);
      if (off + nc > cap) grow(off + nc);
      let m = 0;
      for (let c = 0; c < nc; c++) {
        const j = scratch[c];
        if (j === i) continue;
        const dx = xi - x[j], dy = yi - y[j], dz = zi - z[j];
        const d2 = dx * dx + dy * dy + dz * dz;
        const s = Ri + vdw[j] + probe;
        if (d2 < s * s) {
          cand[m] = j;
          keys[m] = Math.floor(d2 * 65536) * 1024 + m;
          m++;
        }
      }
      commit(m, off);
      return m;
    }

    // Same as gather(), but from a precomputed occluder list nbr[from, to) of atom i.
    function gatherList(nbr, from, to, i) {
      const xi = x[i], yi = y[i], zi = z[i];
      const m = to - from;
      if (m > cap) grow(m);
      for (let t = 0; t < m; t++) {
        const j = nbr[from + t];
        const dx = xi - x[j], dy = yi - y[j], dz = zi - z[j];
        cand[t] = j;
        keys[t] = Math.floor((dx * dx + dy * dy + dz * dz) * 65536) * 1024 + t;
      }
      commit(m, 0);
      return m;
    }

    // Moves cand[0, m) into occluder slots ord[off, off + m), nearest first (pure speed-up:
    // buried points exit early). keys[] packs quantized distSq with the candidate slot so the
    // native numeric typed-array sort orders both.
    function commit(m, off) {
      if (m > 1 && m <= 1024) {
        const view = keys.subarray(0, m);
        view.sort();
        for (let t = 0; t < m; t++) ord[off + t] = cand[view[t] % 1024];
      } else {
        for (let t = 0; t < m; t++) ord[off + t] = cand[t];
      }
    }

    function count(i, nA, nTot, res) {
      const xi = x[i], yi = y[i], zi = z[i];
      const Ri = vdw[i] + probe;
      let cA = 0;
      let cAB = 0;
      for (let k3 = 0, end = nPoints * 3; k3 < end; k3 += 3) {
        const px = xi + Ri * dirs[k3];
        const py = yi + Ri * dirs[k3 + 1];
        const pz = zi + Ri * dirs[k3 + 2];
        let buried = false;
        for (let t = 0; t < nA; t++) {
          const j = ord[t];
          const dx = px - x[j], dy = py - y[j], dz = pz - z[j];
          if (dx * dx + dy * dy + dz * dz < rad2[j]) {
            buried = true;
            break;
          }
        }
        if (buried) continue;
        cA++;
        for (let t = nA; t < nTot; t++) {
          const j = ord[t];
          const dx = px - x[j], dy = py - y[j], dz = pz - z[j];
          if (dx * dx + dy * dy + dz * dz < rad2[j]) {
            buried = true;
            break;
          }
        }
        if (!buried) cAB++;
      }
      res[0] = cA;
      res[1] = cAB;
    }

    return { gather, gatherList, count };
  }

  // Occluder lists for every atom (CSR: nbr[start[i], start[i + 1])), where j occludes i when
  // distSq < (R_i + R_j)^2 with R = vdw + probe. Each pair is evaluated once.
  function buildOccluderLists(T, probe, cell) {
    const n = T.n;
    const x = T.x, y = T.y, z = T.z, vdw = T.vdw;
    const g = buildGrid(x, y, z, identityIndex(n), n, cell);
    const scratch = new Int32Array(n);
    const reachMax = T.maxVdw + probe;
    const deg = new Int32Array(n + 1);
    let cap = Math.max(1024, n * 40);
    let pi = new Int32Array(cap);
    let pj = new Int32Array(cap);
    let np = 0;
    for (let i = 0; i < n; i++) {
      const xi = x[i], yi = y[i], zi = z[i];
      const Ri = vdw[i] + probe;
      const nc = gridCollectForward(g, i, xi, yi, zi, scratch, Ri + reachMax);
      if (np + nc > cap) {
        while (np + nc > cap) cap *= 2;
        const gi = new Int32Array(cap);
        const gj = new Int32Array(cap);
        gi.set(pi.subarray(0, np));
        gj.set(pj.subarray(0, np));
        pi = gi;
        pj = gj;
      }
      for (let c = 0; c < nc; c++) {
        const j = scratch[c];
        const dx = xi - x[j], dy = yi - y[j], dz = zi - z[j];
        const s = Ri + vdw[j] + probe;
        if (dx * dx + dy * dy + dz * dz < s * s) {
          pi[np] = i;
          pj[np] = j;
          np++;
          deg[i]++;
          deg[j]++;
        }
      }
    }
    const start = new Int32Array(n + 1);
    let acc = 0;
    for (let i = 0; i < n; i++) {
      start[i] = acc;
      acc += deg[i];
      deg[i] = 0;
    }
    start[n] = acc;
    const nbr = new Int32Array(acc);
    for (let k = 0; k < np; k++) {
      const i = pi[k], j = pj[k];
      nbr[start[i] + deg[i]++] = j;
      nbr[start[j] + deg[j]++] = i;
    }
    return { start, nbr };
  }

  // Shrake-Rupley solvent-accessible surface area on heavy atoms (Bondi radii + probe).
  // Polar = N, O, S, P; apolar = C and every other element.
  function pdbSasa(input, opts) {
    const fn = "sasa";
    const o = optObject(opts, fn);
    const probe = optNumber(o, "probeRadius", 1.4, 0, 3, fn);
    const nPoints = optCount(o, "nPoints", 42, 12, 92, fn);
    const T = buildHeavyTable(loadAtoms(input, fn), fn);
    const n = T.n;
    const perRes = new Float64Array(T.residues.length);
    let total = 0;
    let polar = 0;
    let apolar = 0;
    if (n > 0) {
      const occ = buildOccluderLists(T, probe, Math.max(1, 2 * (T.maxVdw + probe)));
      const eng = createSasaEngine(T, probe, nPoints);
      const res = new Int32Array(2);
      for (let i = 0; i < n; i++) {
        const m = eng.gatherList(occ.nbr, occ.start[i], occ.start[i + 1], i);
        eng.count(i, m, m, res);
        const R = T.vdw[i] + probe;
        const area = 4 * Math.PI * R * R * (res[0] / nPoints);
        total += area;
        if (T.polar[i] === 1) polar += area;
        else apolar += area;
        perRes[T.resIdx[i]] += area;
      }
    }
    const perResidue = new Array(T.residues.length);
    for (let r = 0; r < perResidue.length; r++) {
      const rr = T.residues[r];
      perResidue[r] = { chain: rr.chain, resSeq: rr.resSeq, resName: rr.resName, aa: rr.aa, sasa: perRes[r] };
    }
    return { total, polar, apolar, perResidue };
  }

  function normalizeChainSet(chains, label) {
    let list;
    if (typeof chains === "string") list = [chains];
    else if (Array.isArray(chains)) list = chains;
    else throw new TypeError("bio.pdb.interface: " + label + " must be a chain ID string or string[]");
    if (list.length === 0 || list.length > 64) {
      throw new RangeError("bio.pdb.interface: " + label + " must name 1-64 chains");
    }
    const set = new Set();
    for (let i = 0; i < list.length; i++) {
      const c = list[i];
      if (typeof c !== "string" || c.length === 0 || c.length > 4) {
        throw new TypeError("bio.pdb.interface: " + label + " must contain non-empty chain ID strings");
      }
      set.add(c);
    }
    return set;
  }

  function interfaceResidueList(T, flags, side, sideOfChain) {
    const out = [];
    for (let r = 0; r < T.residues.length; r++) {
      const rr = T.residues[r];
      if (flags[r] === 1 && sideOfChain[rr.chainIdx] === side) {
        out.push({ chain: rr.chain, resSeq: rr.resSeq, iCode: rr.iCode, resName: rr.resName, aa: rr.aa });
      }
    }
    out.sort((a, b) => {
      const c = cmpStr(a.chain, b.chain);
      if (c !== 0) return c;
      if (a.resSeq !== b.resSeq) return a.resSeq < b.resSeq ? -1 : 1;
      return cmpStr(a.iCode, b.iCode);
    });
    return out;
  }

  // Interface metrics between two disjoint chain sets (heavy atoms only). Atom "1" in every
  // listed pair belongs to chainsA and atom "2" to chainsB.
  // buriedSasa = (sasa(A) + sasa(B) - sasa(A+B)) / 2, evaluated exactly but only over atoms with a
  // cross-set neighbour inside R_a + R_b (every other atom has identical occluders in both states).
  function pdbInterface(input, chainsA, chainsB, opts) {
    const fn = "interface";
    const o = optObject(opts, fn);
    const contactCutoff = optNumber(o, "contactCutoff", 4.5, 0.5, 12, fn);
    const hbondCutoff = optNumber(o, "hbondCutoff", 3.5, 0.5, 12, fn);
    const saltCutoff = optNumber(o, "saltBridgeCutoff", 4.0, 0.5, 12, fn);
    const thr = optNumber(o, "overlapThreshold", 0.4, 0, 3, fn);
    const probe = optNumber(o, "probeRadius", 1.4, 0, 3, fn);
    const nPoints = optCount(o, "nPoints", 42, 12, 92, fn);
    const maxItems = optCount(o, "maxItems", 50, 0, MAX_ITEMS, fn);
    const skipSS = o.excludeDisulfides === undefined ? true : Boolean(o.excludeDisulfides);
    const setA = normalizeChainSet(chainsA, "chainsA");
    const setB = normalizeChainSet(chainsB, "chainsB");
    for (const c of setA) {
      if (setB.has(c)) throw new RangeError("bio.pdb.interface: chainsA and chainsB overlap on chain " + c);
    }

    const T = buildHeavyTable(loadAtoms(input, fn), fn);
    const n = T.n;
    const x = T.x, y = T.y, z = T.z, vdw = T.vdw, hb = T.hb, salt = T.salt, sg = T.sg, resIdx = T.resIdx, chainOf = T.chainOf;
    const sideOfChain = new Uint8Array(T.chains.length);
    for (let c = 0; c < T.chains.length; c++) {
      sideOfChain[c] = setA.has(T.chains[c]) ? 1 : setB.has(T.chains[c]) ? 2 : 0;
    }
    const idxA = new Int32Array(n);
    const idxB = new Int32Array(n);
    let nA = 0;
    let nB = 0;
    for (let i = 0; i < n; i++) {
      const side = sideOfChain[chainOf[i]];
      if (side === 1) idxA[nA++] = i;
      else if (side === 2) idxB[nB++] = i;
    }
    if (nA === 0) throw new Error("bio.pdb.interface: no heavy atoms found for chainsA");
    if (nB === 0) throw new Error("bio.pdb.interface: no heavy atoms found for chainsB");

    const sasaReach = 2 * (T.maxVdw + probe);
    const reachMax = T.maxVdw + probe;
    const maxCut = Math.max(contactCutoff, hbondCutoff, saltCutoff, CLASH_CELL);
    const maxCut2 = maxCut * maxCut;
    const gB = buildGrid(x, y, z, idxB, nB, Math.max(maxCut, sasaReach));
    const scratch = new Int32Array(nB);
    const nRes = T.residues.length;
    const affected = new Uint8Array(n);
    const resFlag = new Uint8Array(nRes);
    const pairSet = new Set();
    const hbTop = createTopPairs(maxItems, T);
    const sbTop = createTopPairs(maxItems, T);
    const clTop = createTopPairs(maxItems, T);
    let contactCount = 0;
    let hbondCount = 0;
    let saltBridgeCount = 0;
    let clashCount = 0;
    let anyAffected = false;

    for (let ka = 0; ka < nA; ka++) {
      const a = idxA[ka];
      const xa = x[a], ya = y[a], za = z[a], va = vdw[a];
      const Ra = va + probe;
      const ra = resIdx[a];
      const hbA = hb[a] === 1;
      const saltA = salt[a];
      const sgA = sg[a] === 1;
      const nc = gridCollect(gB, xa, ya, za, scratch, Math.max(maxCut, Ra + reachMax));
      for (let c = 0; c < nc; c++) {
        const b = scratch[c];
        const dx = xa - x[b], dy = ya - y[b], dz = za - z[b];
        const d2 = dx * dx + dy * dy + dz * dz;
        const s = Ra + vdw[b] + probe;
        if (d2 < s * s) {
          affected[a] = 1;
          affected[b] = 1;
          anyAffected = true;
        }
        if (d2 > maxCut2) continue;
        const d = Math.sqrt(d2);
        if (d <= contactCutoff) {
          contactCount++;
          const rb = resIdx[b];
          resFlag[ra] = 1;
          resFlag[rb] = 1;
          pairSet.add(ra * nRes + rb);
        }
        if (hbA && hb[b] === 1 && d <= hbondCutoff) {
          hbondCount++;
          hbTop.offer(a, b, d, d);
        }
        if (saltA !== 0 && saltA + salt[b] === 3 && d <= saltCutoff) {
          saltBridgeCount++;
          sbTop.offer(a, b, d, d);
        }
        const overlap = va + vdw[b] - d;
        if (overlap > thr && !(skipSS && sgA && sg[b] === 1 && d <= DISULFIDE_MAX)) {
          clashCount++;
          clTop.offer(a, b, d, -overlap);
        }
      }
    }

    let buriedA = 0;
    let buriedB = 0;
    if (anyAffected) {
      const sasaCell = Math.max(1, sasaReach);
      const gA = buildGrid(x, y, z, idxA, nA, sasaCell);
      const gBs = buildGrid(x, y, z, idxB, nB, sasaCell);
      const eng = createSasaEngine(T, probe, nPoints);
      const res = new Int32Array(2);
      for (let ka = 0; ka < nA; ka++) {
        const a = idxA[ka];
        if (affected[a] !== 1) continue;
        const m1 = eng.gather(gA, a, 0);
        const m2 = eng.gather(gBs, a, m1);
        eng.count(a, m1, m1 + m2, res);
        const R = vdw[a] + probe;
        buriedA += 4 * Math.PI * R * R * ((res[0] - res[1]) / nPoints);
      }
      for (let kb = 0; kb < nB; kb++) {
        const b = idxB[kb];
        if (affected[b] !== 1) continue;
        const m1 = eng.gather(gBs, b, 0);
        const m2 = eng.gather(gA, b, m1);
        eng.count(b, m1, m1 + m2, res);
        const R = vdw[b] + probe;
        buriedB += 4 * Math.PI * R * R * ((res[0] - res[1]) / nPoints);
      }
    }

    function listPairs(top, withOverlap) {
      const best = top.sorted();
      const out = new Array(best.length);
      for (let k = 0; k < best.length; k++) {
        const e = describePair(T, best[k].i, best[k].j, best[k].d);
        if (withOverlap) e.overlap = -best[k].s;
        out[k] = e;
      }
      return out;
    }

    return {
      atomsA: nA,
      atomsB: nB,
      contactCount,
      residueContacts: pairSet.size,
      interfaceResiduesA: interfaceResidueList(T, resFlag, 1, sideOfChain),
      interfaceResiduesB: interfaceResidueList(T, resFlag, 2, sideOfChain),
      buriedSasa: 0.5 * (buriedA + buriedB),
      buriedSasaA: buriedA,
      buriedSasaB: buriedB,
      hbondCount,
      hbonds: listPairs(hbTop, false),
      saltBridgeCount,
      saltBridges: listPairs(sbTop, false),
      interfaceClashCount: clashCount,
      interfaceClashes: listPairs(clTop, true),
    };
  }

  // ---- Kabsch superposition + TM-score ----

  // Cyclic Jacobi eigendecomposition of a symmetric 3x3 (row-major a[9], destroyed);
  // eigenvectors land in the columns of v[9], eigenvalues on the diagonal of a.
  function jacobiEigen3(a, v) {
    v[0] = 1; v[1] = 0; v[2] = 0;
    v[3] = 0; v[4] = 1; v[5] = 0;
    v[6] = 0; v[7] = 0; v[8] = 1;
    for (let sweep = 0; sweep < 64; sweep++) {
      const off = a[1] * a[1] + a[2] * a[2] + a[5] * a[5];
      const diag = a[0] * a[0] + a[4] * a[4] + a[8] * a[8];
      if (off === 0 || off <= 1e-34 * diag) break;
      for (let pq = 0; pq < 3; pq++) {
        const p = pq === 2 ? 1 : 0;
        const q = pq === 0 ? 1 : 2;
        const r = 3 - p - q;
        const apq = a[p * 3 + q];
        if (apq === 0) continue;
        const theta = (a[q * 3 + q] - a[p * 3 + p]) / (2 * apq);
        const t = (theta >= 0 ? 1 : -1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1);
        const s = t * c;
        a[p * 3 + p] -= t * apq;
        a[q * 3 + q] += t * apq;
        a[p * 3 + q] = 0;
        a[q * 3 + p] = 0;
        const arp = a[r * 3 + p];
        const arq = a[r * 3 + q];
        a[r * 3 + p] = c * arp - s * arq;
        a[p * 3 + r] = a[r * 3 + p];
        a[r * 3 + q] = s * arp + c * arq;
        a[q * 3 + r] = a[r * 3 + q];
        for (let k = 0; k < 3; k++) {
          const vkp = v[k * 3 + p];
          const vkq = v[k * 3 + q];
          v[k * 3 + p] = c * vkp - s * vkq;
          v[k * 3 + q] = s * vkp + c * vkq;
        }
      }
    }
  }

  // Deterministic unit vector perpendicular to unit vector (ux, uy, uz)
  function perpendicular(ux, uy, uz) {
    const ax = Math.abs(ux), ay = Math.abs(uy), az = Math.abs(uz);
    let wx, wy, wz;
    if (ax <= ay && ax <= az) {
      wx = 0; wy = uz; wz = -uy;
    } else if (ay <= az) {
      wx = -uz; wy = 0; wz = ux;
    } else {
      wx = uy; wy = -ux; wz = 0;
    }
    const nrm = Math.sqrt(wx * wx + wy * wy + wz * wz);
    return [wx / nrm, wy / nrm, wz / nrm];
  }

  // Optimal proper rotation R (det = +1, row-major [9]) minimizing sum |R p_i - q_i|^2 for the
  // cross-covariance H = P^T Q (H[a][b] = sum_i p_i[a] * q_i[b], row-major h[9]).
  // With H = U S V^T the optimum is R = V diag(1, 1, det(V U^T)) U^T. V comes from a Jacobi
  // eigendecomposition of H^T H; u1, u2 are Gram-Schmidt-orthonormalized H v1, H v2 and the third
  // axes are completed by cross products (u3 = u1 x u2, v3 = v1 x v2), which applies the
  // reflection fix to the smallest singular direction automatically and keeps R in SO(3) even for
  // rank-deficient (planar / collinear / single-point) inputs.
  function kabschRotation(h) {
    let scale = 0;
    for (let k = 0; k < 9; k++) {
      const m = Math.abs(h[k]);
      if (m > scale) scale = m;
    }
    if (!(scale > 0) || !Number.isFinite(scale)) return [1, 0, 0, 0, 1, 0, 0, 0, 1];
    const hn = new Float64Array(9);
    for (let k = 0; k < 9; k++) hn[k] = h[k] / scale;
    const m = new Float64Array(9);
    for (let a = 0; a < 3; a++) {
      for (let b = 0; b < 3; b++) {
        m[a * 3 + b] = hn[a] * hn[b] + hn[3 + a] * hn[3 + b] + hn[6 + a] * hn[6 + b];
      }
    }
    const v = new Float64Array(9);
    jacobiEigen3(m, v);
    let top = 0;
    if (m[4] > m[top * 4]) top = 1;
    if (m[8] > m[top * 4]) top = 2;

    // v1: dominant right-singular vector
    let v1x = v[top], v1y = v[3 + top], v1z = v[6 + top];
    let nrm = Math.sqrt(v1x * v1x + v1y * v1y + v1z * v1z);
    v1x /= nrm; v1y /= nrm; v1z /= nrm;
    let u1x = hn[0] * v1x + hn[1] * v1y + hn[2] * v1z;
    let u1y = hn[3] * v1x + hn[4] * v1y + hn[5] * v1z;
    let u1z = hn[6] * v1x + hn[7] * v1y + hn[8] * v1z;
    const s1 = Math.sqrt(u1x * u1x + u1y * u1y + u1z * u1z);
    if (!(s1 > 0)) return [1, 0, 0, 0, 1, 0, 0, 0, 1];
    u1x /= s1; u1y /= s1; u1z /= s1;

    // Resolve v2 inside the plane perpendicular to v1 directly from H (not H^T H), so a small
    // second singular value keeps full relative precision.
    const e2 = perpendicular(v1x, v1y, v1z);
    const e3x = v1y * e2[2] - v1z * e2[1];
    const e3y = v1z * e2[0] - v1x * e2[2];
    const e3z = v1x * e2[1] - v1y * e2[0];
    let b2x = hn[0] * e2[0] + hn[1] * e2[1] + hn[2] * e2[2];
    let b2y = hn[3] * e2[0] + hn[4] * e2[1] + hn[5] * e2[2];
    let b2z = hn[6] * e2[0] + hn[7] * e2[1] + hn[8] * e2[2];
    let b3x = hn[0] * e3x + hn[1] * e3y + hn[2] * e3z;
    let b3y = hn[3] * e3x + hn[4] * e3y + hn[5] * e3z;
    let b3z = hn[6] * e3x + hn[7] * e3y + hn[8] * e3z;
    let dot = b2x * u1x + b2y * u1y + b2z * u1z;
    b2x -= dot * u1x; b2y -= dot * u1y; b2z -= dot * u1z;
    dot = b3x * u1x + b3y * u1y + b3z * u1z;
    b3x -= dot * u1x; b3y -= dot * u1y; b3z -= dot * u1z;
    const g22 = b2x * b2x + b2y * b2y + b2z * b2z;
    const g33 = b3x * b3x + b3y * b3y + b3z * b3z;
    const g23 = b2x * b3x + b2y * b3y + b2z * b3z;
    // Principal axis of the 2x2 Gram matrix [[g22, g23], [g23, g33]]
    const phi = 0.5 * Math.atan2(2 * g23, g22 - g33);
    const cp = Math.cos(phi), sp = Math.sin(phi);
    let v2x = cp * e2[0] + sp * e3x;
    let v2y = cp * e2[1] + sp * e3y;
    let v2z = cp * e2[2] + sp * e3z;
    nrm = Math.sqrt(v2x * v2x + v2y * v2y + v2z * v2z);
    v2x /= nrm; v2y /= nrm; v2z /= nrm;
    let u2x = cp * b2x + sp * b3x;
    let u2y = cp * b2y + sp * b3y;
    let u2z = cp * b2z + sp * b3z;
    dot = u2x * u1x + u2y * u1y + u2z * u1z;
    u2x -= dot * u1x; u2y -= dot * u1y; u2z -= dot * u1z;
    const s2 = Math.sqrt(u2x * u2x + u2y * u2y + u2z * u2z);
    if (s2 > 1e-13 * s1) {
      u2x /= s2; u2y /= s2; u2z /= s2;
    } else {
      // Rank <= 1: any rotation about the dominant axis is optimal; pick a deterministic one.
      const w = perpendicular(u1x, u1y, u1z);
      u2x = w[0]; u2y = w[1]; u2z = w[2];
    }
    const v3x = v1y * v2z - v1z * v2y;
    const v3y = v1z * v2x - v1x * v2z;
    const v3z = v1x * v2y - v1y * v2x;
    const u3x = u1y * u2z - u1z * u2y;
    const u3y = u1z * u2x - u1x * u2z;
    const u3z = u1x * u2y - u1y * u2x;
    return [
      v1x * u1x + v2x * u2x + v3x * u3x, v1x * u1y + v2x * u2y + v3x * u3y, v1x * u1z + v2x * u2z + v3x * u3z,
      v1y * u1x + v2y * u2x + v3y * u3x, v1y * u1y + v2y * u2y + v3y * u3y, v1y * u1z + v2y * u2z + v3y * u3z,
      v1z * u1x + v2z * u2x + v3z * u3x, v1z * u1y + v2z * u2y + v3z * u3y, v1z * u1z + v2z * u2z + v3z * u3z,
    ];
  }

  // One representative atom per residue (first occurrence), optionally restricted to one chain.
  function representativeAtoms(atoms, atomName, chain, fnName) {
    const xs = [], ys = [], zs = [], keys = [], seqKeys = [];
    const seen = new Set();
    const chainSeen = new Set();
    for (let i = 0; i < atoms.length; i++) {
      const a = atoms[i];
      if (chain !== null && a.chain !== chain) continue;
      if (canonAtomName(a.name) !== atomName) continue;
      if (atomName === "CA" && a.element !== "C") continue; // calcium ions are not alpha carbons
      const seqKey = a.resSeq + ":" + a.iCode;
      const key = a.chain + ":" + seqKey;
      if (seen.has(key)) continue;
      if (xs.length >= MAX_RESIDUES) {
        throw new RangeError("bio.pdb." + fnName + ": exceeds max " + MAX_RESIDUES + " residues");
      }
      seen.add(key);
      chainSeen.add(a.chain);
      xs.push(a.x);
      ys.push(a.y);
      zs.push(a.z);
      keys.push(key);
      seqKeys.push(seqKey);
    }
    return { n: xs.length, xs, ys, zs, keys, seqKeys, nChains: chainSeen.size };
  }

  function matchByKey(keysA, keysB) {
    const where = new Map();
    for (let j = 0; j < keysB.length; j++) {
      if (!where.has(keysB[j])) where.set(keysB[j], j);
    }
    const ia = [], ib = [];
    for (let i = 0; i < keysA.length; i++) {
      const j = where.get(keysA[i]);
      if (j !== undefined) {
        ia.push(i);
        ib.push(j);
      }
    }
    return { ia, ib };
  }

  function tmD0(polymerType, L) {
    let d0;
    if (polymerType === "rna") {
      if (L < 12) d0 = 0.3;
      else if (L < 16) d0 = 0.4;
      else if (L < 20) d0 = 0.5;
      else if (L < 24) d0 = 0.6;
      else if (L < 30) d0 = 0.7;
      else d0 = Math.max(0.5, 0.6 * Math.sqrt(L - 0.5) - 2.5);
      return d0;
    }
    d0 = L > 21 ? 1.24 * Math.cbrt(L - 15) - 1.8 : 0.5;
    return d0 < 0.5 ? 0.5 : d0;
  }

  // Rigid-body superposition of structure A onto structure B (q ~ R p + t) on one representative
  // atom per residue (CA for protein, C1' for RNA), reporting RMSD and the TM-score of that
  // Kabsch superposition (a lower bound on the TM-optimized score of TM-align / US-align).
  // Pairing (opts.alignBy, default "auto"): residues matched by (chain, resSeq, iCode) when that
  // yields >= 3 pairs; else by (resSeq, iCode) when both sides are single-chain and that yields
  // >= 3 pairs; else sequentially by index over the first min(nA, nB) residues.
  function pdbKabsch(inputA, inputB, opts) {
    const fn = "kabsch";
    const o = optObject(opts, fn);
    const typeOpt = o.polymerType === undefined ? "auto" : o.polymerType;
    if (typeOpt !== "auto" && typeOpt !== "protein" && typeOpt !== "rna") {
      throw new RangeError("bio.pdb.kabsch: polymerType must be 'auto', 'protein', or 'rna'");
    }
    const alignOpt = o.alignBy === undefined ? "auto" : o.alignBy;
    if (alignOpt !== "auto" && alignOpt !== "key" && alignOpt !== "index") {
      throw new RangeError("bio.pdb.kabsch: alignBy must be 'auto', 'key', or 'index'");
    }
    const atomOpt = optString(o, "atom", fn);
    const chainA = optString(o, "chainA", fn);
    const chainB = optString(o, "chainB", fn);
    const atomsA = loadAtoms(inputA, fn);
    const atomsB = loadAtoms(inputB, fn);

    let atom;
    let polymerType;
    let A;
    if (atomOpt !== null) {
      atom = canonAtomName(atomOpt.trim());
      polymerType = typeOpt !== "auto" ? typeOpt : atom === "P" || atom.endsWith("'") ? "rna" : "protein";
      A = representativeAtoms(atomsA, atom, chainA, fn);
    } else if (typeOpt === "protein") {
      atom = "CA";
      polymerType = "protein";
      A = representativeAtoms(atomsA, atom, chainA, fn);
    } else if (typeOpt === "rna") {
      atom = "C1'";
      polymerType = "rna";
      A = representativeAtoms(atomsA, atom, chainA, fn);
    } else {
      atom = "CA";
      polymerType = "protein";
      A = representativeAtoms(atomsA, atom, chainA, fn);
      if (A.n === 0) {
        atom = "C1'";
        polymerType = "rna";
        A = representativeAtoms(atomsA, atom, chainA, fn);
      }
    }
    const B = representativeAtoms(atomsB, atom, chainB, fn);
    if (A.n === 0 || B.n === 0) {
      throw new Error("bio.pdb.kabsch: no " + (atomOpt === null && typeOpt === "auto" ? "CA or C1'" : atom) + " atoms found to superpose");
    }

    let ia = null;
    let ib = null;
    let alignBy = "index";
    if (alignOpt !== "index") {
      let m = matchByKey(A.keys, B.keys);
      if (alignOpt === "key" || m.ia.length >= 3) {
        if (m.ia.length === 0) throw new Error("bio.pdb.kabsch: no residues share (chain, resSeq, iCode)");
        ia = m.ia;
        ib = m.ib;
        alignBy = "key";
      } else if (A.nChains === 1 && B.nChains === 1) {
        m = matchByKey(A.seqKeys, B.seqKeys);
        if (m.ia.length >= 3) {
          ia = m.ia;
          ib = m.ib;
          alignBy = "resSeq";
        }
      }
    }
    const n = ia === null ? Math.min(A.n, B.n) : ia.length;

    let L = B.n;
    if (o.lengthNorm !== undefined && o.lengthNorm !== null) {
      L = optNumber(o, "lengthNorm", B.n, 1, 1000000, fn);
    }

    const px = new Float64Array(n), py = new Float64Array(n), pz = new Float64Array(n);
    const qx = new Float64Array(n), qy = new Float64Array(n), qz = new Float64Array(n);
    let cax = 0, cay = 0, caz = 0, cbx = 0, cby = 0, cbz = 0;
    for (let k = 0; k < n; k++) {
      const i = ia === null ? k : ia[k];
      const j = ib === null ? k : ib[k];
      px[k] = A.xs[i]; py[k] = A.ys[i]; pz[k] = A.zs[i];
      qx[k] = B.xs[j]; qy[k] = B.ys[j]; qz[k] = B.zs[j];
      cax += px[k]; cay += py[k]; caz += pz[k];
      cbx += qx[k]; cby += qy[k]; cbz += qz[k];
    }
    cax /= n; cay /= n; caz /= n;
    cbx /= n; cby /= n; cbz /= n;
    const h = new Float64Array(9);
    for (let k = 0; k < n; k++) {
      const ax = px[k] - cax, ay = py[k] - cay, az = pz[k] - caz;
      const bx = qx[k] - cbx, by = qy[k] - cby, bz = qz[k] - cbz;
      px[k] = ax; py[k] = ay; pz[k] = az;
      qx[k] = bx; qy[k] = by; qz[k] = bz;
      h[0] += ax * bx; h[1] += ax * by; h[2] += ax * bz;
      h[3] += ay * bx; h[4] += ay * by; h[5] += ay * bz;
      h[6] += az * bx; h[7] += az * by; h[8] += az * bz;
    }
    const R = kabschRotation(h);
    const d0 = tmD0(polymerType, L);
    const d02 = d0 * d0;
    let sumSq = 0;
    let tmSum = 0;
    for (let k = 0; k < n; k++) {
      const dx = R[0] * px[k] + R[1] * py[k] + R[2] * pz[k] - qx[k];
      const dy = R[3] * px[k] + R[4] * py[k] + R[5] * pz[k] - qy[k];
      const dz = R[6] * px[k] + R[7] * py[k] + R[8] * pz[k] - qz[k];
      const d2 = dx * dx + dy * dy + dz * dz;
      sumSq += d2;
      tmSum += 1 / (1 + d2 / d02);
    }
    return {
      rmsd: Math.sqrt(sumSq / n),
      tmScore: tmSum / L,
      nAligned: n,
      d0,
      polymerType,
      atom,
      lengthNorm: L,
      alignBy,
      rotation: [[R[0], R[1], R[2]], [R[3], R[4], R[5]], [R[6], R[7], R[8]]],
      translation: [
        cbx - (R[0] * cax + R[1] * cay + R[2] * caz),
        cby - (R[3] * cax + R[4] * cay + R[5] * caz),
        cbz - (R[6] * cax + R[7] * cay + R[8] * caz),
      ],
    };
  }

  // ---- RNA base pairs & backbone ----

  // Slots: 0 C1', 1 N1, 2 N2, 3 N3, 4 N4, 5 N6, 6 O2, 7 O4, 8 O6, 9 O3', 10 P
  const NUC_ATOM_SLOT = dict({
    "C1'": 0, N1: 1, N2: 2, N3: 3, N4: 4, N6: 5, O2: 6, O4: 7, O6: 8, "O3'": 9, P: 10,
  });
  const NUC_SLOTS = 11;
  // Canonical H-bond atom slots as [first-base slot, second-base slot, ...] for G-C, A-U, G-U
  const PAIR_HBONDS = dict({
    GC: [8, 4, 1, 3, 2, 6],
    AU: [5, 7, 1, 3],
    GU: [8, 3, 1, 6],
  });
  const BRACKET_OPEN = "([{<";
  const BRACKET_CLOSE = ")]}>";

  // Nucleotide residues in encounter order with the atoms needed for pairing / backbone checks.
  function buildNucleotides(atoms, baseTable, fnName) {
    const list = [];
    const index = new Map();
    let coords = new Float64Array(64 * NUC_SLOTS * 3);
    let has = new Uint8Array(64 * NUC_SLOTS);
    for (let i = 0; i < atoms.length; i++) {
      const a = atoms[i];
      const base = baseTable[a.resName];
      if (base === undefined) continue;
      const key = a.chain + ":" + a.resSeq + ":" + a.iCode;
      let r = index.get(key);
      if (r === undefined) {
        if (list.length >= MAX_RESIDUES) {
          throw new RangeError("bio.pdb." + fnName + ": exceeds max " + MAX_RESIDUES + " residues");
        }
        r = list.length;
        index.set(key, r);
        list.push({ chain: a.chain, resSeq: a.resSeq, iCode: a.iCode, resName: a.resName, base });
        if ((r + 1) * NUC_SLOTS > has.length) {
          const nc = new Float64Array(coords.length * 2);
          nc.set(coords);
          coords = nc;
          const nh = new Uint8Array(has.length * 2);
          nh.set(has);
          has = nh;
        }
      }
      const slot = NUC_ATOM_SLOT[canonAtomName(a.name)];
      if (slot === undefined) continue;
      const s = r * NUC_SLOTS + slot;
      if (has[s] === 1) continue;
      has[s] = 1;
      coords[s * 3] = a.x;
      coords[s * 3 + 1] = a.y;
      coords[s * 3 + 2] = a.z;
    }
    return { list, coords, has };
  }

  // Canonical Watson-Crick (G-C, A-U) and wobble (G-U) base pairs.
  // Candidates: nucleotides i < j (same chain requires |resSeq_j - resSeq_i| >= 3) whose C1'-C1'
  // distance lies in [c1Min, c1Max] with >= 2 canonical H-bond atom pairs <= hbondCutoff
  // (G-C: O6-N4, N1-N3, N2-O2; A-U: N6-O4, N1-N3; G-U: O6-N3, N1-O2). One partner per base,
  // chosen greedily by most H-bonds, then lowest mean H-bond distance, then (i, j).
  // dotBracket: pairs in 5'->3' order take the first bracket family among () [] {} <> that they
  // do not cross; pairs crossing all four stay "." (still listed in pairs).
  function pdbRnaPairs(input, opts) {
    const fn = "rnaPairs";
    const o = optObject(opts, fn);
    const c1Min = optNumber(o, "c1Min", 8.5, 0, 40, fn);
    const c1Max = optNumber(o, "c1Max", 12.5, 1, 40, fn);
    const hbondCutoff = optNumber(o, "hbondCutoff", 3.6, 0.5, 10, fn);
    if (c1Min > c1Max) throw new RangeError("bio.pdb.rnaPairs: c1Min must be <= c1Max");
    const N = buildNucleotides(loadAtoms(input, fn), RNA_BASE, fn);
    const list = N.list, coords = N.coords, has = N.has;
    const n = list.length;

    const cx = new Float64Array(n), cy = new Float64Array(n), cz = new Float64Array(n);
    const withC1 = new Int32Array(n);
    const chainId = new Int32Array(n);
    const chainMap = new Map();
    let m = 0;
    for (let r = 0; r < n; r++) {
      let c = chainMap.get(list[r].chain);
      if (c === undefined) {
        c = chainMap.size;
        chainMap.set(list[r].chain, c);
      }
      chainId[r] = c;
      if (has[r * NUC_SLOTS] === 1) {
        const s3 = r * NUC_SLOTS * 3;
        cx[r] = coords[s3];
        cy[r] = coords[s3 + 1];
        cz[r] = coords[s3 + 2];
        withC1[m++] = r;
      }
    }

    const candidates = [];
    if (m > 1) {
      const g = buildGrid(cx, cy, cz, withC1, m, c1Max);
      const scratch = new Int32Array(m);
      const min2 = c1Min * c1Min;
      const max2 = c1Max * c1Max;
      for (let k = 0; k < m; k++) {
        const i = withC1[k];
        const bi = list[i].base;
        const nc = gridCollect(g, cx[i], cy[i], cz[i], scratch, c1Max);
        for (let c = 0; c < nc; c++) {
          const j = scratch[c];
          if (j <= i) continue;
          if (chainId[j] === chainId[i]) {
            const ds = list[j].resSeq - list[i].resSeq;
            if (ds > -3 && ds < 3) continue;
          }
          const bj = list[j].base;
          let first = i;
          let second = j;
          let def = PAIR_HBONDS[bi + bj];
          if (def === undefined) {
            def = PAIR_HBONDS[bj + bi];
            if (def === undefined) continue;
            first = j;
            second = i;
          }
          const dx = cx[i] - cx[j], dy = cy[i] - cy[j], dz = cz[i] - cz[j];
          const d2 = dx * dx + dy * dy + dz * dz;
          if (d2 > max2 || d2 < min2) continue;
          const c1Distance = Math.sqrt(d2);
          if (c1Distance < c1Min || c1Distance > c1Max) continue;
          let hbondCount = 0;
          let hbondSum = 0;
          for (let t = 0; t < def.length; t += 2) {
            const sa = first * NUC_SLOTS + def[t];
            const sb = second * NUC_SLOTS + def[t + 1];
            if (has[sa] !== 1 || has[sb] !== 1) continue;
            const ex = coords[sa * 3] - coords[sb * 3];
            const ey = coords[sa * 3 + 1] - coords[sb * 3 + 1];
            const ez = coords[sa * 3 + 2] - coords[sb * 3 + 2];
            const d = Math.sqrt(ex * ex + ey * ey + ez * ez);
            if (d <= hbondCutoff) {
              hbondCount++;
              hbondSum += d;
            }
          }
          if (hbondCount < 2) continue;
          candidates.push({
            i,
            j,
            type: def === PAIR_HBONDS.GU ? "GU" : "WC",
            c1Distance,
            hbondCount,
            meanHbondDistance: hbondSum / hbondCount,
          });
        }
      }
    }

    candidates.sort((a, b) => {
      if (a.hbondCount !== b.hbondCount) return b.hbondCount - a.hbondCount;
      if (a.meanHbondDistance !== b.meanHbondDistance) return a.meanHbondDistance < b.meanHbondDistance ? -1 : 1;
      if (a.i !== b.i) return a.i - b.i;
      return a.j - b.j;
    });
    const taken = new Uint8Array(n);
    const chosen = [];
    for (let k = 0; k < candidates.length; k++) {
      const c = candidates[k];
      if (taken[c.i] === 1 || taken[c.j] === 1) continue;
      taken[c.i] = 1;
      taken[c.j] = 1;
      chosen.push(c);
    }
    chosen.sort((a, b) => a.i - b.i);

    const symbols = new Array(n);
    for (let r = 0; r < n; r++) symbols[r] = ".";
    const stacks = [[], [], [], []];
    let wcCount = 0;
    let guCount = 0;
    const pairs = new Array(chosen.length);
    for (let k = 0; k < chosen.length; k++) {
      const c = chosen[k];
      if (c.type === "GU") guCount++;
      else wcCount++;
      for (let level = 0; level < stacks.length; level++) {
        const st = stacks[level];
        while (st.length > 0 && st[st.length - 1] < c.i) st.pop();
        if (st.length === 0 || c.j < st[st.length - 1]) {
          st.push(c.j);
          symbols[c.i] = BRACKET_OPEN[level];
          symbols[c.j] = BRACKET_CLOSE[level];
          break;
        }
      }
      const ri = list[c.i];
      const rj = list[c.j];
      pairs[k] = {
        i: c.i,
        j: c.j,
        chain1: ri.chain,
        resSeq1: ri.resSeq,
        base1: ri.base,
        chain2: rj.chain,
        resSeq2: rj.resSeq,
        base2: rj.base,
        type: c.type,
        c1Distance: c.c1Distance,
        hbondCount: c.hbondCount,
        meanHbondDistance: c.meanHbondDistance,
      };
    }
    let sequence = "";
    for (let r = 0; r < n; r++) sequence += list[r].base;
    return {
      pairCount: pairs.length,
      wcCount,
      guCount,
      pairs,
      dotBracket: symbols.join(""),
      sequence,
    };
  }

  // O3'(k) - P(k+1) phosphodiester bond lengths between nucleotides adjacent in file order on the
  // same chain (RNA and DNA). A bond is a break when d < minBond or d > maxBond ("short"/"long");
  // a missing O3' or P between residues numbered resSeq and resSeq + 1 is a "missing-atom" break.
  // Statistics cover measured bonds only and are 0 when there are none.
  function pdbRnaBackbone(input, opts) {
    const fn = "rnaBackbone";
    const o = optObject(opts, fn);
    const minBond = optNumber(o, "minBond", 1.2, 0, 10, fn);
    const maxBond = optNumber(o, "maxBond", 2.2, 0, 100, fn);
    if (minBond > maxBond) throw new RangeError("bio.pdb.rnaBackbone: minBond must be <= maxBond");
    const maxBreaks = optCount(o, "maxBreaks", 50, 0, MAX_ITEMS, fn);
    const N = buildNucleotides(loadAtoms(input, fn), NUC_TO_ONE, fn);
    const list = N.list, coords = N.coords, has = N.has;
    const lengths = [];
    const breaks = [];
    let breakCount = 0;
    let sum = 0;
    for (let r = 0; r + 1 < list.length; r++) {
      const a = list[r];
      const b = list[r + 1];
      if (a.chain !== b.chain) continue;
      const sa = r * NUC_SLOTS + 9;
      const sb = (r + 1) * NUC_SLOTS + 10;
      let distance = null;
      let reason = null;
      if (has[sa] === 1 && has[sb] === 1) {
        const dx = coords[sa * 3] - coords[sb * 3];
        const dy = coords[sa * 3 + 1] - coords[sb * 3 + 1];
        const dz = coords[sa * 3 + 2] - coords[sb * 3 + 2];
        distance = Math.sqrt(dx * dx + dy * dy + dz * dz);
        lengths.push(distance);
        sum += distance;
        if (distance > maxBond) reason = "long";
        else if (distance < minBond) reason = "short";
      } else if (b.resSeq === a.resSeq + 1) {
        reason = "missing-atom";
      }
      if (reason !== null) {
        breakCount++;
        if (breaks.length < maxBreaks) {
          breaks.push({
            chain: a.chain,
            resSeq1: a.resSeq,
            resName1: a.resName,
            resSeq2: b.resSeq,
            resName2: b.resName,
            distance,
            reason,
          });
        }
      }
    }
    const nBonds = lengths.length;
    let median = 0, min = 0, max = 0, mean = 0;
    if (nBonds > 0) {
      const sorted = Float64Array.from(lengths).sort();
      const mid = nBonds >> 1;
      median = nBonds % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) * 0.5;
      min = sorted[0];
      max = sorted[nBonds - 1];
      mean = sum / nBonds;
    }
    return { nBonds, median, min, max, mean, breakCount, breaks };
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
      atoms: pdbAtoms,
      clashes: pdbClashes,
      sasa: pdbSasa,
      interface: pdbInterface,
      kabsch: pdbKabsch,
      rnaPairs: pdbRnaPairs,
      rnaBackbone: pdbRnaBackbone,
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
