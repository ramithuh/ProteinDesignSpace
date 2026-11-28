// Dyna-1 parity: the vendored WebGPU engine (web/static/vendor/dyna1 — ESM-3-small backbone + Dyna-1
// head + ESM-3 VQ-VAE structure encoder) against the frozen upstream PyTorch oracles of
// denovo-webgpu-models/models/dyna1 (CPU FP32 PyTorch on the original checkpoints — ONE oracle for
// all precisions, so fp16 / int8 are held to the sibling's wider, per-precision bounds):
//   sequence-only     — trp-cage (L20) and ubiquitin (L76) from oracle_dyna1 (fp32: every one of the
//                       38 layer traces; fp16 / int8: logits + probabilities), plus 1OCA (L165, the
//                       M > 160 GEMM kernel) and 1RYK (L69) from the structure oracle
//   structure encoder — backbone N/CA/C → VQ tokens (must be exact) and the pre-VQ projection, for
//                       1UBQ, 1OCA, 1RYK and 1UBQ with missing residues; plus the > 192-residue
//                       chunked path (3 × 1UBQ, 100 Å apart, L228)
//   seq+struct        — sequence + structure tokens → logits / probabilities
//   struct-only       — masked sequence + structure tokens → logits / probabilities
// The engine is built exactly as dyna1.worker.ts does (createDyna1Engine with an external device,
// useF16 = device has shader-f16, custom `read`), and the structure-conditioned cases take both the
// plugin's route (encodeStructure → predict(…, { mode, structureTokens })) and the engine's fused
// route (predict(…, { structureCoords })); a row reports the worse of the two.
// shader-f16 only changes the F16 weight kernels (`native = dtype === "F16" && useF16`): the fp16
// bundle and the structure encoder's nine F16 tensors. fp16 therefore runs on both a shader-f16
// device and one without (which also covers the packed-F16 structure encoder); fp32 / int8 use the
// plugin's default device.
//
// Weights are local (monorepo weights/{fp32,fp16,int8} are symlinks to the sibling
// dyna1-webgpu/weights; structure_encoder lives in the monorepo).
//
// Isomorphic file: served to the page as /parity/adapters/dyna1.mjs — no Node imports.

const PRECISIONS = ['int8', 'fp16', 'fp32'];
const SETUP = 'in denovo-webgpu-models/models/dyna1: tools/download_weights.py + tools/export_dyna1.py + tools/export_structure_encoder.py → weights/, `.venv/bin/python tools/dump_oracle.py` and `.venv/bin/python tools/dump_struct_oracle.py` → fixtures/';

// test/gpu-harness.js (sequence-only): logits / probs relRms < 1e-4 (fp32), 5e-4 (fp16), 0.01 (int8);
// int8 additionally correlation > 0.99; fp32 every intermediate < 1e-4.
const SEQ_BOUNDS = {
  fp32: { relRMS: 1e-4, logitsRelRMS: 1e-4 },
  fp16: { relRMS: 5e-4, logitsRelRMS: 5e-4 },
  int8: { relRMS: 0.01, logitsRelRMS: 0.01, corrDeficit: 0.01 },
};
// test/gpu-struct-harness.js (seq+struct, struct-only): probs relRms < 1e-4 / 5e-4 / 0.12,
// logits relRms < 1e-4 / 5e-4 / 0.05, correlation ≥ 0.99999 (fp32, fp16) / 0.97 (int8);
// structure tokens exact and pre_vq relRms < 1e-4 at every precision.
const STRUCT_BOUNDS = {
  fp32: { relRMS: 1e-4, logitsRelRMS: 1e-4, corrDeficit: 1e-5 },
  fp16: { relRMS: 5e-4, logitsRelRMS: 5e-4, corrDeficit: 1e-5 },
  int8: { relRMS: 0.12, logitsRelRMS: 0.05, corrDeficit: 0.03 },
};
const PRE_VQ = 1e-4;
const PROTEINS = ['1UBQ', '1OCA', '1RYK', '1UBQ_missing'];

export function plan(env) {
  const root = env.join(env.siblingsRoot, 'denovo-webgpu-models/models/dyna1');
  return {
    mounts: {
      '/dyna1/fixtures/': env.join(root, 'fixtures'),
      '/dyna1/weights/': env.join(root, 'weights'),
    },
    requires: [{ path: env.join(root, 'fixtures/oracle_dyna1.json'), hint: SETUP }],
    args: { root },
    timeoutMs: 20 * 60_000,
  };
}

async function openOracle(kit, name) {
  const meta = await kit.fetchJson(`/dyna1/fixtures/${name}.json`);
  const buf = await kit.fetchBuffer(`/dyna1/fixtures/${name}.bin`);
  return {
    meta,
    has: (key) => key in meta.tensors,
    ref(key) {
      const r = meta.tensors[key];
      if (!r) throw new Error(`${name}: missing oracle tensor ${key}`);
      const b = buf.slice(r.byteOffset, r.byteOffset + r.byteLength);
      return r.dtype === 'I32' ? new Int32Array(b) : new Float32Array(b);
    },
  };
}

// Pearson correlation, as the sibling's shared `diffStats`.
function correlation(a, b) {
  let sa = 0, sb = 0, aa = 0, bb = 0, ab = 0;
  for (let i = 0; i < a.length; i++) { sa += a[i]; sb += b[i]; aa += a[i] * a[i]; bb += b[i] * b[i]; ab += a[i] * b[i]; }
  return (ab - (sa * sb) / a.length) / Math.sqrt(Math.max(1e-30, (aa - (sa * sa) / a.length) * (bb - (sb * sb) / a.length)));
}

function mismatches(a, b) {
  if (a.length !== b.length) return Math.max(a.length, b.length);
  let n = 0;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) n++;
  return n;
}

export async function page(kit, args) {
  const gpuMod = await import('/vendor/dyna1/webgpu/index.js');
  const seqOracle = await openOracle(kit, 'oracle_dyna1');
  const structOracle = (await kit.exists('/dyna1/fixtures/oracle_dyna1_struct.json')) && (await kit.exists('/dyna1/fixtures/oracle_dyna1_struct.bin'))
    ? await openOracle(kit, 'oracle_dyna1_struct')
    : null;
  const hasStructEncoder = await kit.exists('/dyna1/weights/structure_encoder/manifest.json');

  const devices = [];
  if (kit.hasF16()) devices.push({ label: 'shader-f16 on', device: await kit.requestDevice({ f16: true }) });
  else kit.skip({ condition: 'all cases · shader-f16 on', reason: 'adapter lacks shader-f16' });
  devices.push({ label: 'shader-f16 off', device: await kit.requestDevice({ f16: false }) });

  // Sequence-only cases: [row label, sequence, oracle, key prefix, has layer traces]
  const seqCases = Object.entries(seqOracle.meta.sequences).map(([name, sequence]) => ({
    title: `${name} L${sequence.length}`, sequence, oracle: seqOracle, logits: `${name}.logits`, probs: `${name}.probs`, trace: name,
  }));
  if (structOracle) {
    for (const name of ['1OCA', '1RYK']) {
      const sequence = structOracle.meta.proteins[name].sequence;
      if (!structOracle.has(`${name}.seq_only.logits`)) continue;
      seqCases.push({ title: `${name} L${sequence.length}`, sequence, oracle: structOracle, logits: `${name}.seq_only.logits`, probs: `${name}.seq_only.probs`, trace: null });
    }
  }
  const seqRow = (c, label) => `sequence-only · ${c.title} · ${label}`;
  const structRows = (name, label) => {
    const L = structOracle?.meta.proteins[name].length;
    return {
      encoder: `structure encoder · ${name} L${L} · ${label}`,
      both: `seq+struct · ${name} L${L} · ${label}`,
      structOnly: `struct-only · ${name} L${L} · ${label}`,
    };
  };
  const chunkRow = (label) => `structure encoder · chunked 3×1UBQ L228 · ${label}`;
  const allRows = (label) => [
    ...seqCases.map((c) => seqRow(c, label)),
    ...PROTEINS.flatMap((name) => Object.values(structRows(name, label))),
    chunkRow(label),
  ];

  // logits + probs of one or more engine outputs against the oracle; the worst is reported.
  const headMetrics = (outs, logitsRef, probsRef) => {
    const m = { n: 0, relRMS: 0, logitsRelRMS: 0, maxAbs: 0, nanInfCount: 0, cosineSim: 1, corrDeficit: 0 };
    for (const out of outs) {
      const p = kit.metrics.compare(out.probs, probsRef, { bits: false });
      const l = kit.metrics.compare(out.logits, logitsRef, { bits: false });
      m.n += p.n + l.n;
      m.relRMS = Number.isNaN(p.relRMS) ? NaN : Math.max(m.relRMS, p.relRMS);
      m.logitsRelRMS = Number.isNaN(l.relRMS) ? NaN : Math.max(m.logitsRelRMS, l.relRMS);
      m.maxAbs = Math.max(m.maxAbs, p.maxAbs); // probabilities
      m.nanInfCount += p.nanInfCount + l.nanInfCount;
      m.cosineSim = Math.min(m.cosineSim, p.cosineSim, l.cosineSim);
      m.corrDeficit = Math.max(m.corrDeficit, 1 - correlation(out.probs, probsRef), 1 - correlation(out.logits, logitsRef));
    }
    return m;
  };

  for (const precision of PRECISIONS) {
    // Only the F16 weight kernels differ between device kinds.
    const variants = precision === 'fp16' ? devices : devices.slice(0, 1);
    const wanted = variants.filter((d) => allRows(d.label).some((r) => kit.want(r, precision)));
    if (wanted.length === 0) continue;
    if (!(await kit.exists(`/dyna1/weights/${precision}/manifest.json`))) {
      kit.skip({ condition: '(all)', precision, reason: `missing weights: ${args.root}/weights/${precision}/manifest.json — ${SETUP}` });
      continue;
    }

    for (const { label, device } of wanted) {
      const [engine, loadMs] = await kit.timed(() =>
        gpuMod.createDyna1Engine({
          baseUrl: '/dyna1/weights',
          precision,
          device,
          cache: 'none',
          useF16: device.features.has('shader-f16'),
          read: (url) => kit.fetchBuffer(url),
        }),
      );
      kit.log(`loaded ${precision} on ${label} in ${(loadMs / 1000).toFixed(1)} s`);
      try {
        // ── sequence-only ────────────────────────────────────────────────────────────────────
        for (const c of seqCases) {
          const condition = seqRow(c, label);
          if (!kit.want(condition, precision)) continue;
          const [out, ms] = await kit.timed(() => engine.predict(c.sequence, { mode: 'seq-only', returnIntermediates: Boolean(c.trace) }));
          const metrics = headMetrics([out], c.oracle.ref(c.logits), c.oracle.ref(c.probs));
          const thresholds = { ...SEQ_BOUNDS[precision] };
          let note = `p(exchange); maxAbs on probabilities`;
          if (c.trace) {
            // Layer traces: gated for fp32 (as the sibling), informational for fp16 / int8.
            let worst = 0, worstKey = '', count = 0;
            let tokenMismatch = 0;
            for (const [key, values] of Object.entries(out.intermediates)) {
              const ref = c.oracle.ref(`${c.trace}.${key}`);
              if (ref instanceof Int32Array) { tokenMismatch += mismatches(values, ref); continue; }
              const m = kit.metrics.compare(values, ref, { bits: false });
              count++;
              if (m.relRMS > worst || Number.isNaN(m.relRMS)) { worst = m.relRMS; worstKey = key; }
            }
            metrics.tokenMismatch = tokenMismatch;
            thresholds.tokenMismatch = 0;
            if (precision === 'fp32') {
              metrics.traceRelRMS = worst;
              thresholds.traceRelRMS = 1e-4;
              note = `worst of ${count} layer traces: ${worstKey}`;
            } else {
              note = `worst of ${count} layer traces (not gated at ${precision}): ${worstKey} relRMS=${worst.toExponential(2)}`;
            }
          }
          kit.record({ condition, precision, metrics, thresholds, note, ms });
        }

        // ── structure-conditioned ────────────────────────────────────────────────────────────
        const structWanted = [...PROTEINS.flatMap((name) => Object.values(structRows(name, label))), chunkRow(label)].filter((r) => kit.want(r, precision));
        if (structWanted.length === 0) continue;
        if (!structOracle || !hasStructEncoder) {
          const reason = !structOracle
            ? `missing oracle: ${args.root}/fixtures/oracle_dyna1_struct.{json,bin} — ${SETUP}`
            : `missing weights: ${args.root}/weights/structure_encoder/manifest.json — ${SETUP}`;
          for (const condition of structWanted) kit.skip({ condition, precision, reason });
          continue;
        }
        for (const name of PROTEINS) {
          const rows = structRows(name, label);
          if (!Object.values(rows).some((r) => kit.want(r, precision))) continue;
          const sequence = structOracle.meta.proteins[name].sequence;
          const coords = structOracle.ref(`${name}.coords`);
          const refTokens = structOracle.ref(`${name}.structure_tokens`);

          // Plugin route: encode once, then predict from the tokens.
          const [enc, encMs] = await kit.timed(() => engine.encodeStructure(coords));
          const tokens = enc.structureTokens;
          // Fused route, with the encoder's pre-VQ projection read back.
          const [fused] = await kit.timed(() => engine.predict(sequence, { structureCoords: coords, returnIntermediates: true }));

          if (kit.want(rows.encoder, precision)) {
            const m = kit.metrics.compare(fused.intermediates.pre_vq, structOracle.ref(`${name}.pre_vq`), { bits: false });
            kit.record({
              condition: rows.encoder,
              precision,
              metrics: {
                n: m.n,
                relRMS: m.relRMS,
                maxAbs: m.maxAbs,
                nanInfCount: m.nanInfCount,
                cosineSim: m.cosineSim,
                tokenMismatch: mismatches(tokens, refTokens) + mismatches(fused.structureTokens, refTokens),
              },
              thresholds: { relRMS: PRE_VQ, tokenMismatch: 0 },
              note: `pre-VQ projection; VQ tokens via encodeStructure and via predict(structureCoords), ${refTokens.length} each`,
              ms: encMs,
            });
          }

          if (kit.want(rows.both, precision)) {
            const [viaTokens, ms] = await kit.timed(() => engine.predict(sequence, { mode: 'seq+struct', structureTokens: tokens }));
            if (viaTokens.mode !== 'seq+struct' || fused.mode !== 'seq+struct') throw new Error(`expected seq+struct for ${name}`);
            const metrics = headMetrics([viaTokens, fused], structOracle.ref(`${name}.seq_struct.logits`), structOracle.ref(`${name}.seq_struct.probs`));
            const thresholds = { ...STRUCT_BOUNDS[precision] };
            let note = 'worse of token route / fused coords route; maxAbs on probabilities';
            // Only 1UBQ carries seq+struct layer traces; the sibling validates them for FP32
            // (test/cpu_struct_parity.test.mjs, relRms < 1e-4).
            if (precision === 'fp32' && structOracle.has(`${name}.seq_struct.embedding`)) {
              let worst = 0;
              for (const key of ['embedding', 'final_embeddings']) {
                const m = kit.metrics.compare(fused.intermediates[key], structOracle.ref(`${name}.seq_struct.${key}`), { bits: false });
                worst = Number.isNaN(m.relRMS) ? NaN : Math.max(worst, m.relRMS);
              }
              metrics.traceRelRMS = worst;
              thresholds.traceRelRMS = 1e-4;
              note += '; trace = embedding + final_embeddings';
            }
            kit.record({ condition: rows.both, precision, metrics, thresholds, note, ms });
          }

          if (kit.want(rows.structOnly, precision)) {
            const [viaTokens, ms] = await kit.timed(() => engine.predict(null, { mode: 'struct-only', structureTokens: tokens }));
            const viaCoords = await engine.predict(null, { structureCoords: coords });
            if (viaTokens.mode !== 'struct-only' || viaCoords.mode !== 'struct-only') throw new Error(`expected struct-only for ${name}`);
            const metrics = headMetrics([viaTokens, viaCoords], structOracle.ref(`${name}.struct_only.logits`), structOracle.ref(`${name}.struct_only.probs`));
            metrics.tokenMismatch = mismatches(viaCoords.structureTokens, refTokens);
            kit.record({
              condition: rows.structOnly,
              precision,
              metrics,
              thresholds: { ...STRUCT_BOUNDS[precision], tokenMismatch: 0 },
              note: 'worse of token route / fused coords route; maxAbs on probabilities',
              ms,
            });
          }
        }

        // > 192 residues takes the chunked encoder. Three copies of 1UBQ 100 Å apart: each copy's
        // 16-nearest-neighbour graph equals isolated 1UBQ, so its oracle tokens repeat exactly
        // (test/gpu-struct-harness.js step 4).
        if (kit.want(chunkRow(label), precision)) {
          const ubq = structOracle.ref('1UBQ.coords');
          const refTokens = structOracle.ref('1UBQ.structure_tokens');
          const chunk = new Float32Array(228 * 9);
          for (let rep = 0; rep < 3; rep++) {
            for (let i = 0; i < 76 * 9; i++) chunk[rep * 76 * 9 + i] = ubq[i] + (i % 3 === 0 ? rep * 100 : 0);
          }
          const expected = new Int32Array(228);
          for (let rep = 0; rep < 3; rep++) expected.set(refTokens, rep * 76);
          const [enc, ms] = await kit.timed(() => engine.encodeStructure(chunk));
          const tokenMismatch = mismatches(enc.structureTokens, expected);
          kit.record({
            condition: chunkRow(label),
            precision,
            metrics: { n: 228, tokenMismatch },
            thresholds: { tokenMismatch: 0 },
            note: 'VQ tokens only (relRMS not applicable); expected = PyTorch 1UBQ tokens × 3',
            ms,
          });
        }
      } finally {
        engine.destroy();
      }
    }
  }
  for (const { device } of devices) device.destroy();
}
