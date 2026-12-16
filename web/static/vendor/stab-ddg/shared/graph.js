// Backend-neutral StaB-ddG scheduling: ProteinMPNN encoder (3 layers), random-order
// autoregressive decoder (3 layers) and the Monte Carlo ddG estimators of
// stabddg.model.StaBddG. A backend supplies the tensor operations (cpu/ops.js).
import { checkAbort } from "./loader.js";
import {
  DEFAULT_MAX_LENGTH,
  parseMutations,
  validateMutations,
  mutantSequences,
  prepareBinding,
  prepareStability,
} from "./structure.js";
import {
  validateRunOptions,
  bindingResult,
  stabilityResult,
} from "./results.js";
export { TRACE_NAMES } from "./results.js";

const f = Math.fround;

// ---- random draws -------------------------------------------------------------
// The draws are standard normal like upstream, but the stream is not torch's:
// pass `schedule` to replay exact PyTorch draws.
export function createRandom(seed) {
  let a = seed >>> 0;
  const uniform = () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  let spare = null;
  return () => {
    if (spare !== null) {
      const v = spare;
      spare = null;
      return v;
    }
    const r = Math.sqrt(-2 * Math.log(1 - uniform())),
      phi = 2 * Math.PI * uniform();
    spare = r * Math.sin(phi);
    return r * Math.cos(phi);
  };
}
// argsort(weight * |randn|); weight is 1 for StaBddG._get_decoding_order and
// chain_M * mask + 0.0001 for ProteinMPNN's own (non-antithetic) order.
function randomOrder(normal, L, weight) {
  const key = Float64Array.from({ length: L }, (_, i) =>
    f((weight ? weight[i] : 1) * Math.abs(f(normal()))),
  );
  return Int32Array.from({ length: L }, (_, i) => i).sort(
    (x, y) => key[x] - key[y] || x - y,
  );
}
function randomNoise(normal, L, level) {
  const noise = new Float32Array(L * 12);
  for (let i = 0; i < noise.length; i++) noise[i] = level * f(normal());
  return noise;
}
function checkOrder(order, L, what) {
  if (!order || order.length !== L)
    throw new Error(`${what} must hold ${L} residue indices`);
  const rank = new Int32Array(L).fill(-1);
  for (let i = 0; i < L; i++) {
    const p = order[i];
    if (!Number.isInteger(p) || p < 0 || p >= L || rank[p] >= 0)
      throw new Error(`${what} must be a permutation of 0..${L - 1}`);
    rank[p] = i;
  }
  return rank;
}
function checkNoise(noise, L, what) {
  if (!noise || noise.length !== L * 12)
    throw new Error(`${what} must hold ${L}*4*3 values`);
  let zero = true;
  for (let i = 0; i < noise.length; i++) {
    if (!Number.isFinite(noise[i])) throw new Error(`${what} must be finite`);
    if (noise[i] !== 0) zero = false;
  }
  return zero ? null : Float32Array.from(noise);
}

// ---- network --------------------------------------------------------------------
async function encode(o, input, noise, trace) {
  const L = input.length,
    { geometry, indices } = o.geometry(input, noise);
  await trace("E_idx", indices);
  let x = o.dense(geometry, "features.edge_embedding");
  o.free(geometry);
  const E = o.norm(x, null, "features.norm_edges");
  o.free(x);
  await trace("E", E);
  let edges = o.dense(E, "W_e");
  o.free(E);
  let nodes = o.zeros(L, 128);
  for (let i = 0; i < 3; i++) {
    const p = `encoder_layers.${i}`;
    let message = o.encoderMessage(nodes, edges, indices, p, "W1", "W2");
    let delta = o.aggregate(message, p + ".W3", indices, input, true);
    o.free(message);
    const v = o.norm(nodes, delta, p + ".norm1");
    o.free(nodes);
    o.free(delta);
    x = o.dense(v, p + ".dense.W_in", "gelu");
    delta = o.dense(x, p + ".dense.W_out");
    o.free(x);
    nodes = o.norm(v, delta, p + ".norm2", input);
    o.free(v);
    o.free(delta);
    message = o.encoderMessage(nodes, edges, indices, p, "W11", "W12");
    delta = o.dense(message, p + ".W13");
    o.free(message);
    x = o.norm(edges, delta, p + ".norm3");
    o.free(edges);
    o.free(delta);
    edges = x;
    await trace(`enc_${i}_hV`, nodes);
    await trace(`enc_${i}_hE`, edges);
    await o.checkpoint();
  }
  return { nodes, edges, indices };
}
// One teacher-forced pass of the decoder for sequence S under a fixed context.
async function decode(o, ctx, input, S, trace) {
  const embedding = o.embed(S, "W_s.weight");
  let nodes = ctx.nodes;
  for (let i = 0; i < 3; i++) {
    const p = `decoder_layers.${i}`,
      message = o.decoderMessage(ctx, i, nodes, embedding);
    let delta = o.aggregate(message, p + ".W3", ctx.indices, input, false);
    o.free(message);
    const v = o.norm(nodes, delta, p + ".norm1");
    if (nodes !== ctx.nodes) o.free(nodes);
    o.free(delta);
    const x = o.dense(v, p + ".dense.W_in", "gelu");
    delta = o.dense(x, p + ".dense.W_out");
    o.free(x);
    nodes = o.norm(v, delta, p + ".norm2", input);
    o.free(v);
    o.free(delta);
    await trace(`dec_${i}_hV`, nodes);
    await o.checkpoint();
  }
  o.free(embedding);
  const logits = o.dense(nodes, "W_out");
  o.free(nodes);
  await trace("logits", logits);
  const logProbs = o.logSoftmax(logits);
  o.free(logits);
  await trace("log_probs", logProbs);
  return logProbs;
}

// ---- Monte Carlo estimator ---------------------------------------------------------
// StaBddG.folding_ddG for one structure and one MC sample. `unit` carries the
// structure, its sequences [wild type, mutant 1..N] and the encoder cache.
async function foldingSample(o, unit, draw, run, prefix) {
  const { input, sequences } = unit,
    L = input.length,
    N = sequences.length - 1,
    wants = (name) => run.keep && (run.keep === true || run.keep.has(name)),
    put = (key, value) => (run.intermediates[`${prefix}.${key}`] = value);
  // Encoder outputs depend on the structure and the noise only: one encoder pass
  // serves the wild type and all mutants, and all samples when there is no noise.
  let encoded = draw.noise ? null : unit.clean;
  const fresh = !encoded;
  if (fresh) {
    const traces = {};
    encoded = await encode(o, input, draw.noise, async (name, t) => {
      if (wants(name)) traces[name] = await o.read(t);
    });
    encoded.traces = traces;
    if (!draw.noise) unit.clean = encoded;
  }
  for (const [name, value] of Object.entries(encoded.traces))
    put(`wt.${name}`, value);
  const dG = new Float32Array(N + 1),
    mutLogProbs =
      wants("log_probs") && N ? new Float32Array(N * L * 21) : null;
  let ctx = null;
  for (let n = 0; n <= N; n++) {
    // Antithetic variates: one decoding order for the wild type and every mutant.
    const rank = draw.ranks[draw.ranks.length === 1 ? 0 : n];
    if (!ctx || draw.ranks.length > 1) {
      if (ctx) o.free(ctx);
      ctx = o.context(encoded.nodes, encoded.edges, encoded.indices, rank, input);
    }
    const logProbs = await decode(o, ctx, input, sequences[n], async (name, t) => {
      if (n === 0 && wants(name)) put(`wt.${name}`, await o.read(t));
    });
    if (n > 0 && mutLogProbs)
      mutLogProbs.set(await o.read(logProbs), (n - 1) * L * 21);
    dG[n] = await o.score(logProbs, sequences[n]);
    o.free(logProbs);
    if (!Number.isFinite(dG[n])) throw new Error("Nonfinite model output");
    run.done++;
    await o.checkpoint({
      phase: "decode",
      structure: unit.name,
      sample: run.sample,
      samples: run.samples,
      sequence: n,
      sequences: N + 1,
      completed: run.done,
      total: run.total,
    });
  }
  o.free(ctx);
  if (fresh && draw.noise) {
    o.free(encoded.nodes);
    o.free(encoded.edges);
    o.free(encoded.indices);
  }
  const ddG = Float32Array.from({ length: N }, (_, n) => dG[n + 1] - dG[0]);
  if (run.keep) {
    put("decoding_order", draw.orders[0]);
    if (draw.orders.length > 1) put("decoding_orders", draw.orders);
    put("backbone_noise", draw.noise ?? new Float32Array(L * 12));
    put("wt_dG", dG.slice(0, 1));
    put("mut_dG", dG.slice(1));
    put("folding_ddG", ddG);
    if (mutLogProbs) put("mut.log_probs", mutLogProbs);
  }
  return { wtDG: dG[0], mutDG: dG.slice(1), ddG };
}
// The draws of one structure in one MC sample: injected, or drawn in the upstream
// order (decoding order first, then backbone noise).
function drawFor(unit, entry, run, where) {
  const { input, sequences } = unit,
    L = input.length,
    given = entry?.[unit.name],
    what = `${where}.${unit.name}`;
  if (entry && given !== undefined && (typeof given !== "object" || !given))
    throw new Error(`${what} must be an object`);
  let orders, noise;
  if (run.antithetic) {
    orders = [
      given?.decodingOrder
        ? Int32Array.from(given.decodingOrder)
        : randomOrder(run.normal, L),
    ];
    noise = given?.backboneNoise
      ? checkNoise(given.backboneNoise, L, `${what}.backboneNoise`)
      : run.noiseLevel > 0
        ? randomNoise(run.normal, L, run.noiseLevel)
        : null;
  } else {
    // Upstream without antithetic variates: no backbone noise (augment_eps = 0)
    // and an independent ProteinMPNN order for every sequence.
    if (given?.backboneNoise)
      throw new Error(`${what}.backboneNoise requires antithetic: true`);
    if (given?.decodingOrder)
      throw new Error(
        `${what}.decodingOrder requires antithetic: true (use decodingOrders)`,
      );
    if (given?.decodingOrders && given.decodingOrders.length !== sequences.length)
      throw new Error(
        `${what}.decodingOrders must hold ${sequences.length} orders (wild type first)`,
      );
    const weight = Float32Array.from(input.mask, (m, i) =>
      f(f(input.chain_M[i] * m) + f(0.0001)),
    );
    orders = sequences.map((_, n) =>
      given?.decodingOrders
        ? Int32Array.from(given.decodingOrders[n])
        : randomOrder(run.normal, L, weight),
    );
    noise = null;
  }
  return {
    orders,
    noise,
    ranks: orders.map((order) => checkOrder(order, L, `${what} decoding order`)),
  };
}
async function estimate(createOps, units, options, combine) {
  const run = validateRunOptions(options);
  checkAbort(run.signal);
  const start = performance.now(),
    o = createOps(options);
  run.normal = createRandom(run.seed);
  run.intermediates = {};
  run.done = 0;
  run.total =
    run.samples * units.reduce((n, unit) => n + unit.sequences.length, 0);
  for (const unit of units) {
    if (run.keep)
      for (const [key, value] of [
        ["X", unit.input.X],
        ["S_wt", unit.input.S],
        ["mask", unit.input.mask],
        ["chain_M", unit.input.chain_M],
        ["residue_idx", unit.input.residue_idx],
        ["chain_encoding_all", unit.input.chain_encoding_all],
        ["S_mut", unit.mutantS],
      ])
        run.intermediates[`${unit.name}.${key}`] = value.slice();
  }
  const samples = [];
  try {
    for (let s = 0; s < run.samples; s++) {
      run.sample = s;
      const sample = {};
      // Upstream order: complex, binder1, binder2 — each draws, then predicts.
      for (const unit of units) {
        const draw = drawFor(unit, run.schedule?.[s], run, `schedule[${s}]`);
        sample[unit.name] = await foldingSample(o, unit, draw, run, `s${s}.${unit.name}`);
      }
      samples.push(sample);
    }
  } finally {
    for (const unit of units)
      if (unit.clean) {
        o.free(unit.clean.nodes);
        o.free(unit.clean.edges);
        o.free(unit.clean.indices);
        unit.clean = null;
      }
    o.destroy?.();
  }
  return combine(samples, run, performance.now() - start);
}
function unitFor(name, input, mutants) {
  const L = input.length,
    mutantS = mutantSequences(input, mutants);
  return {
    name,
    input,
    mutantS,
    sequences: [
      input.S,
      ...mutants.map((_, n) => mutantS.subarray(n * L, (n + 1) * L)),
    ],
  };
}
const maxLengthOf = (options) => options.maxLength ?? DEFAULT_MAX_LENGTH;

// createOps(options) -> backend ops for one prediction. The returned functions are
// what an engine exposes.
export function createPredictor(createOps) {
  return {
    // Binding ddG of mutants of a two-binder complex.
    //   chains: "AB_C" | [["A","B"],["C"]]; mutations: "EA63Q,QD30V" (one mutant),
    //   or an array with one entry per mutant.
    async predictBinding(structureText, options = {}) {
      checkAbort(options.signal);
      const prepared = prepareBinding(structureText, {
          chains: options.chains,
          format: options.format,
          maxLength: maxLengthOf(options),
        }),
        mutants = validateMutations(
          prepared.complex,
          parseMutations(options.mutations),
        ),
        units = ["complex", "binder1", "binder2"].map((name) =>
          unitFor(name, prepared[name], mutants),
        );
      return estimate(createOps, units, options, (samples, run, timingMs) =>
        bindingResult(prepared, mutants, samples, run, timingMs),
      );
    },
    // Folding ddG of mutants of one structure. Without `chains` the whole file is
    // the domain; with `chains` those chains are extracted first.
    async predictStability(structureText, options = {}) {
      checkAbort(options.signal);
      const prepared = prepareStability(structureText, {
          chains: options.chains,
          format: options.format,
          maxLength: maxLengthOf(options),
        }),
        mutants = validateMutations(
          prepared.domain,
          parseMutations(options.mutations),
        ),
        units = [unitFor("domain", prepared.domain, mutants)];
      return estimate(createOps, units, options, (samples, run, timingMs) =>
        stabilityResult(prepared, mutants, samples, run, timingMs),
      );
    },
  };
}
