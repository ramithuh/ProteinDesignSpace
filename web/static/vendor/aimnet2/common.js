/**
 * Pieces shared by the CPU and WebGPU engines: exact GELU, model/tensor lookup,
 * loud input validation, ensemble member selection and float64 aggregation.
 */

// ---------------------------------------------------------------------------
// erf / GELU (float64 reference; the WGSL engine has its own float32 erf)
// ---------------------------------------------------------------------------

const TWO_OVER_SQRT_PI = 1.1283791670955126;
const SQRT1_2 = Math.SQRT1_2;
const INV_SQRT_2PI = 0.3989422804014327;
const ERF_STEP = 0.125;
const ERF_KNOTS = 49; // x = 0, 1/8, ..., 6
const ERF_ORDER = 12;

/**
 * Taylor expansion of erf around x0: returns sum_{n>=1} a_n h^n with
 * a_1 = (2/sqrt(pi)) exp(-x0^2), a_2 = -x0 a_1, a_{n+1} = -(2 x0 a_n + 2 (n-1)/n a_{n-1}) / (n+1).
 */
function erfTaylor(x0, d1, h, order) {
  let prev = d1;
  let cur = -x0 * d1;
  let hn = h * h;
  let sum = d1 * h + cur * hn;
  for (let n = 2; n < order; n++) {
    const next = -(2.0 * x0 * cur + ((2.0 * (n - 1)) / n) * prev) / (n + 1);
    hn *= h;
    sum += next * hn;
    prev = cur;
    cur = next;
  }
  return sum;
}

const ERF_TABLE = new Float64Array(ERF_KNOTS);
const ERF_D1 = new Float64Array(ERF_KNOTS);
for (let k = 0; k < ERF_KNOTS; k++) {
  const xk = k * ERF_STEP;
  ERF_D1[k] = TWO_OVER_SQRT_PI * Math.exp(-xk * xk);
  // March knot to knot with a long expansion: no cancellation, ~1e-16 per step.
  if (k > 0) ERF_TABLE[k] = ERF_TABLE[k - 1] + erfTaylor(xk - ERF_STEP, ERF_D1[k - 1], ERF_STEP, 30);
}

/** Error function, accurate to ~1e-15 absolute. */
export function erf(x) {
  if (x !== x) return NaN;
  const ax = Math.abs(x);
  if (ax >= 6.0) return x > 0 ? 1.0 : -1.0;
  const k = Math.round(ax / ERF_STEP);
  const x0 = k * ERF_STEP;
  const r = ERF_TABLE[k] + erfTaylor(x0, ERF_D1[k], ax - x0, ERF_ORDER);
  return x < 0 ? -r : r;
}

/** Exact (erf-based) GELU: x * Phi(x). */
export function gelu(x) {
  return 0.5 * x * (1.0 + erf(x * SQRT1_2));
}

/** d GELU / dx = Phi(x) + x * phi(x). */
export function dgelu(x) {
  return 0.5 * (1.0 + erf(x * SQRT1_2)) + x * Math.exp(-0.5 * x * x) * INV_SQRT_2PI;
}

// ---------------------------------------------------------------------------
// Model description
// ---------------------------------------------------------------------------

/** Fixed network layout of AIMNet2 wB97M-D3. The WGSL buffer plan is derived from this. */
export const ARCH = Object.freeze({
  NFEATURE: 16, // "a" channels
  NSHIFTS: 16, // radial Gaussians "g"
  NCOMB: 12, // vector combinations "h"
  AFV: 256, // NFEATURE * NSHIFTS
  CONV_A: 448, // 256 scalar + 16 * 12 vector
  CONV_Q: 28, // 16 scalar + 12 vector
  IN0: 704, // [a, conv_a]
  IN1: 733, // [a, conv_a, q, conv_q]
  OUT01: 258, // [q, f, delta a]
  AIM: 256,
  MAX_Z: 64,
  MLPS: Object.freeze([
    Object.freeze({ prefix: "mlps.0", dims: Object.freeze([704, 512, 380, 258]), finalAct: false }),
    Object.freeze({ prefix: "mlps.1", dims: Object.freeze([733, 512, 380, 258]), finalAct: true }),
    Object.freeze({ prefix: "mlps.2", dims: Object.freeze([733, 512, 380, 380, 256]), finalAct: true }),
    Object.freeze({ prefix: "outputs.energy_mlp.mlp", dims: Object.freeze([256, 128, 128, 1]), finalAct: false }),
  ]),
});

function tensor(member, name, shape) {
  const t = member.tensors[name];
  if (!t) throw new Error(`Member ${member.index}: tensor "${name}" is missing from the weights`);
  if (shape && (t.shape.length !== shape.length || t.shape.some((s, i) => s !== shape[i]))) {
    throw new Error(`Member ${member.index}: tensor "${name}" has shape [${t.shape}], expected [${shape}]`);
  }
  return t;
}

/**
 * Typed-array view of one ensemble member, validated against ARCH.
 * `offset` fields are float32 indices into the member shard (used by the WebGPU engine).
 */
export function buildModel(member) {
  const mlps = ARCH.MLPS.map(({ prefix, dims, finalAct }) => {
    const layers = [];
    for (let k = 0; k < dims.length - 1; k++) {
      const w = tensor(member, `${prefix}.${2 * k}.weight`, [dims[k + 1], dims[k]]);
      const b = tensor(member, `${prefix}.${2 * k}.bias`, [dims[k + 1]]);
      layers.push({ nin: dims[k], nout: dims[k + 1], w: w.data, b: b.data, wOffset: w.offset / 4, bOffset: b.offset / 4 });
    }
    return { prefix, layers, finalAct };
  });
  const afv = tensor(member, "afv.weight", [ARCH.MAX_Z, ARCH.AFV]);
  const aghA = tensor(member, "conv_a.agh", [ARCH.NFEATURE, ARCH.NSHIFTS, ARCH.NCOMB]);
  const aghQ = tensor(member, "conv_q.agh", [1, ARCH.NSHIFTS, ARCH.NCOMB]);
  const shifts = tensor(member, "aev.shifts_s", [ARCH.NSHIFTS]);
  const sae = tensor(member, "outputs.atomic_shift.shifts.weight", [ARCH.MAX_Z, 1]);
  if (sae.dtype !== "float64") throw new Error(`Member ${member.index}: self-atomic energies must be float64`);
  const rc = tensor(member, "aev.rc_s", []);
  const eta = tensor(member, "aev.eta_s", []);
  const rcCoul = tensor(member, "outputs.srcoulomb.rc", []);
  return {
    index: member.index,
    rc: rc.data[0],
    eta: eta.data[0],
    shifts: shifts.data,
    rcCoul: rcCoul.data[0],
    afv: afv.data,
    aghA: aghA.data,
    aghQ: aghQ.data,
    sae: sae.data,
    mlps: mlps.slice(0, 3),
    emlp: mlps[3],
    offsets: {
      afv: afv.offset / 4,
      aghA: aghA.offset / 4,
      aghQ: aghQ.offset / 4,
      rc: rc.offset / 4,
      eta: eta.offset / 4,
      shifts: shifts.offset / 4,
      rcCoul: rcCoul.offset / 4,
    },
    /** Number of leading bytes of the shard that hold float32 data (everything before the SAE). */
    f32Bytes: sae.offset,
  };
}

// ---------------------------------------------------------------------------
// Input validation (fail loud: NaN embeddings would otherwise poison everything silently)
// ---------------------------------------------------------------------------

/**
 * Validate and normalise one molecule.
 * `coords` may be flat (length 3N) or an array of N [x, y, z] triples, in angstrom.
 * @returns {{ N: number, numbers: Int32Array, coords: Float64Array, charge: number }}
 */
export function normalizeInput({ numbers, coords, charge = 0 } = {}, implementedSpecies) {
  if (numbers == null || typeof numbers.length !== "number" || numbers.length === 0) {
    throw new Error("AIMNet2: `numbers` must be a non-empty array of atomic numbers");
  }
  if (coords == null || typeof coords.length !== "number" || coords.length === 0) {
    throw new Error("AIMNet2: `coords` must be a non-empty array of coordinates in angstrom");
  }
  const N = numbers.length;
  let flat;
  if (typeof coords[0] === "number") {
    if (coords.length !== 3 * N) throw new Error(`AIMNet2: coords has ${coords.length} values but ${N} atoms need ${3 * N}`);
    flat = Float64Array.from(coords);
  } else {
    if (coords.length !== N) throw new Error(`AIMNet2: coords has ${coords.length} rows but numbers has ${N} atoms`);
    flat = new Float64Array(3 * N);
    for (let i = 0; i < N; i++) {
      if (coords[i] == null || coords[i].length !== 3) throw new Error(`AIMNet2: coords[${i}] is not an [x, y, z] triple`);
      flat[3 * i] = coords[i][0];
      flat[3 * i + 1] = coords[i][1];
      flat[3 * i + 2] = coords[i][2];
    }
  }
  const z = new Int32Array(N);
  for (let i = 0; i < N; i++) {
    const zi = Number(numbers[i]);
    if (!Number.isInteger(zi) || !implementedSpecies.includes(zi)) {
      throw new Error(
        `AIMNet2: unsupported element Z=${numbers[i]} at atom ${i}; this model implements only Z in [${implementedSpecies.join(", ")}]`,
      );
    }
    z[i] = zi;
  }
  for (let k = 0; k < 3 * N; k++) {
    if (!Number.isFinite(flat[k])) throw new Error(`AIMNet2: non-finite coordinate ${flat[k]} for atom ${Math.floor(k / 3)}`);
  }
  if (typeof charge !== "number" || !Number.isFinite(charge)) throw new Error(`AIMNet2: total charge must be a finite number, got ${charge}`);
  for (let i = 0; i < N; i++) {
    for (let j = i + 1; j < N; j++) {
      if (flat[3 * i] === flat[3 * j] && flat[3 * i + 1] === flat[3 * j + 1] && flat[3 * i + 2] === flat[3 * j + 2]) {
        throw new Error(`AIMNet2: atoms ${i} and ${j} have identical coordinates`);
      }
    }
  }
  return { N, numbers: z, coords: flat, charge };
}

/**
 * Which ensemble members an evaluation uses.
 *   members: [..]   explicit list (wins over `ensemble`)
 *   ensemble: true  every member of the model (all of them must be loaded)
 *   default         member 0, the model upstream uses by default
 * Throws when a requested member's weights were not loaded.
 */
export function resolveMembers(weights, { ensemble = false, members = null } = {}) {
  let list;
  if (members != null) {
    if (!Array.isArray(members) || members.length === 0) throw new Error("AIMNet2: `members` must be a non-empty array of member indices");
    list = [...new Set(members)];
  } else if (ensemble) {
    list = weights.manifest.members.map((m) => m.index);
  } else {
    list = [0];
  }
  for (const m of list) {
    if (!weights.members.has(m)) {
      throw new Error(
        `AIMNet2: weights for ensemble member ${m} are not loaded (loaded: [${[...weights.members.keys()].join(", ")}]); ` +
          "load them with loadWeights({ members: [...] })",
      );
    }
  }
  return list;
}

/**
 * Combine per-member results in float64.
 * Means are arithmetic means over members; standard deviations are POPULATION standard
 * deviations (numpy `std(ddof=0)`), and are `null` when a single member was evaluated.
 */
export function aggregateMembers(perMember, N, wantForces) {
  const M = perMember.length;
  const mean = (get) => perMember.reduce((s, r) => s + get(r), 0) / M;
  const std = (get, mu) => Math.sqrt(perMember.reduce((s, r) => s + (get(r) - mu) ** 2, 0) / M);
  const meanArray = (get, n) => {
    const out = new Float64Array(n);
    for (const r of perMember) {
      const a = get(r);
      for (let k = 0; k < n; k++) out[k] += a[k];
    }
    for (let k = 0; k < n; k++) out[k] /= M;
    return out;
  };
  const stdArray = (get, mu, n) => {
    const out = new Float64Array(n);
    for (const r of perMember) {
      const a = get(r);
      for (let k = 0; k < n; k++) out[k] += (a[k] - mu[k]) ** 2;
    }
    for (let k = 0; k < n; k++) out[k] = Math.sqrt(out[k] / M);
    return out;
  };
  const energy = mean((r) => r.energy);
  const charges = meanArray((r) => r.charges, N);
  const forces = wantForces ? meanArray((r) => r.forces, 3 * N) : null;
  const multi = M > 1;
  return {
    energy,
    energyNoSae: mean((r) => r.energyNoSae),
    energyStd: multi ? std((r) => r.energy, energy) : null,
    forces,
    forcesStd: multi && wantForces ? stdArray((r) => r.forces, forces, 3 * N) : null,
    charges,
    chargesStd: multi ? stdArray((r) => r.charges, charges, N) : null,
    components: {
      nn: mean((r) => r.components.nn),
      sae: mean((r) => r.components.sae),
      coulombLr: mean((r) => r.components.coulombLr),
      d3: mean((r) => r.components.d3),
    },
    membersUsed: perMember.map((r) => r.member),
    perMember,
  };
}

/** Assemble one member's result from float64 partial sums. */
export function memberResult(member, { nn, sae, coulombLr, d3 }, charges, forces) {
  const energyNoSae = nn + coulombLr + d3;
  return { member, energy: energyNoSae + sae, energyNoSae, forces, charges, components: { nn, sae, coulombLr, d3 } };
}
