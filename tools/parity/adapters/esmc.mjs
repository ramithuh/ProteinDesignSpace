// ESM-C 300M parity: the vendored WebGPU engine (web/static/vendor/esmc) against the frozen PyTorch
// oracle of esmc-webgpu (tools/dump_oracle.py: upstream ESMC with the SAME exported bundle loaded back,
// so every precision has its own oracle and is held to the same bound).
//
// Per precision bundle (fp32 / fp16 / int8) × device (shader-f16 on / off — the engine reads FP16 weights
// natively as f16 when the device has the feature, as the plugin's `useF16: hasF16` does):
//   tokens     raw token ids with packed sequence ids / padding: logits, embeddings, pooled, every trace
//   trp_cage   (L=22, quadratic attention) and
//   ubiquitin  (L=78, the streaming-attention path the plugin hits at L>=64 when attentions are not requested):
//              wildtype (plugin call), all 30 block + attention traces, fill, full masked-LM sweep.
// The engine is built exactly as esmc.worker.ts does: createEsmcEngine({ baseUrl, precision, cache: 'none',
// device, useF16 }) and driven through engine.run(sequence, { mode }).
//
// Isomorphic file: served to the page as /parity/adapters/esmc.mjs — no Node imports.

const PRECISIONS = ['fp32', 'fp16', 'int8'];
const INPUTS = ['tokens', 'trp_cage', 'ubiquitin'];
// esmc-webgpu/test/parity.js: `check(stats.relRms < 1e-4, …)` for every tensor at every precision.
const REL_RMS = 1e-4;
// Derived task outputs the sibling compares separately (not engine traces).
const DERIVED = new Set(['llr', 'wt_logp', 'naturalness', 'pseudo_perplexity', 'probabilities', 'predictions']);
const AA = 'ACDEFGHIKLMNPQRSTVWY';

export function plan(env) {
  const root = env.join(env.siblingsRoot, 'esmc-webgpu');
  const weightsHint = 'in esmc-webgpu: .venv/bin/python tools/download_weights.py && .venv/bin/python tools/export_esmc.py';
  const oracleHint = 'in esmc-webgpu: .venv/bin/python tools/dump_oracle.py';
  return {
    mounts: { '/esmc/': root },
    requires: [
      ...PRECISIONS.map((p) => ({ path: env.join(root, `weights/esmc-300m/${p}/manifest.json`), hint: weightsHint })),
      ...PRECISIONS.flatMap((p) => INPUTS.flatMap((n) => ['json', 'bin'].map((ext) => ({ path: env.join(root, `fixtures/oracle_${p}_${n}.${ext}`), hint: oracleHint })))),
    ],
    timeoutMs: 30 * 60_000,
  };
}

/** Accessor over one oracle .bin: ref(name) or ref(name, index) for one leading-dim slice. */
function oracleReader(meta, buffer) {
  if (buffer.byteLength !== meta.byteLength) throw new Error(`oracle length ${buffer.byteLength} != ${meta.byteLength}`);
  return (name, index) => {
    const r = meta.tensors[name];
    if (!r) throw new Error(`missing oracle tensor ${name}`);
    let n = r.length;
    let offset = r.offset;
    if (index !== undefined) {
      n /= r.shape[0];
      offset += index * n * 4;
    }
    const b = buffer.slice(offset, offset + n * 4);
    return r.dtype === 'I32' ? new Int32Array(b) : new Float32Array(b);
  };
}

export async function page(kit) {
  const { createEsmcEngine } = await import('/vendor/esmc/webgpu/index.js');
  const tol = { relRMS: REL_RMS };

  const devices = [];
  if (kit.hasF16()) devices.push({ label: 'shader-f16 on', f16: true });
  else kit.skip({ condition: 'all cases · shader-f16 on', reason: 'adapter lacks shader-f16' });
  devices.push({ label: 'shader-f16 off', f16: false });

  for (const precision of PRECISIONS) {
    const fixtures = {};
    for (const name of INPUTS) {
      if (!kit.want(name, precision)) continue;
      const meta = await kit.fetchJson(`/esmc/fixtures/oracle_${precision}_${name}.json`);
      fixtures[name] = { meta, ref: oracleReader(meta, await kit.fetchBuffer(`/esmc/fixtures/oracle_${precision}_${name}.bin`)) };
    }
    if (Object.keys(fixtures).length === 0) continue;

    for (const { label, f16 } of devices) {
      const device = await kit.requestDevice({ f16 });
      const engine = await createEsmcEngine({ baseUrl: '/esmc/weights/esmc-300m', precision, cache: 'none', device, useF16: f16 });
      if (engine.useF16 !== f16) kit.fail({ condition: `engine useF16 · ${label}`, precision, reason: `engine.useF16=${engine.useF16}, wanted ${f16}` });
      const rec = (condition, actual, expected, extra = {}) =>
        kit.record({ condition: `${condition} · ${label}`, precision, actual, expected, thresholds: tol, ...extra });

      /** One row for all per-layer traces of a forward: the worst relRMS over every expected oracle tensor. */
      const traces = (condition, prefix, got, ms) => {
        let worst = 0;
        let worstName = '';
        let count = 0;
        let bad = 0;
        const missing = [];
        for (const key of Object.keys(got.__meta.tensors).filter((k) => k.startsWith(`${prefix}/`))) {
          const k = key.slice(prefix.length + 1);
          if (DERIVED.has(k) || k === 'tokens' || k === 'sequence_id') continue;
          const a = got.intermediates[k];
          if (a === undefined) {
            missing.push(k);
            continue;
          }
          const e = got.__ref(key);
          bad += kit.metrics.nanInfCount(a) + kit.metrics.nanInfCount(e);
          const r = kit.metrics.relRMS(a, e);
          count++;
          if (!(r <= worst)) {
            worst = r;
            worstName = k;
          }
        }
        if (missing.length || count === 0) {
          kit.fail({ condition: `${condition} · ${label}`, precision, reason: `engine returned no trace for ${missing.join(', ') || 'any tensor'}` });
          return;
        }
        kit.record({ condition: `${condition} · ${label}`, precision, metrics: { relRMS: worst, nanInfCount: bad }, thresholds: tol, note: `worst of ${count} tensors: ${worstName}`, ms });
      };

      try {
        // --- raw token ids: packed sequence ids (two chains + a pad) and plain padding ---------------
        if (fixtures.tokens) {
          const { meta, ref } = fixtures.tokens;
          for (const name of ['packed', 'padding']) {
            const [out, ms] = await kit.timed(() => engine.forward(ref(`${name}/tokens`), { sequenceIds: ref(`${name}/sequence_id`), returnIntermediates: true, returnAttentions: true }));
            rec(`tokens ${name} · masked-LM logits`, out.logits, ref(`${name}/logits`), { classes: 64, thresholds: { ...tol, top1Match: 1 }, ms });
            rec(`tokens ${name} · embeddings`, out.embeddings, ref(`${name}/residue_embeddings`));
            rec(`tokens ${name} · pooled embedding`, out.pooled, ref(`${name}/pooled`));
            traces(`tokens ${name} · all block/attention/head traces`, name, { ...out, __meta: meta, __ref: ref });
          }
        }

        for (const name of ['trp_cage', 'ubiquitin']) {
          if (!fixtures[name]) continue;
          const { meta, ref } = fixtures[name];
          const seq = meta.sequence;
          const L = seq.length;

          // Plugin call (mode 'wildtype', no attentions → streaming attention at L>=64).
          const [wt, ms] = await kit.timed(() => engine.run(seq, { mode: 'wildtype' }));
          rec(`${name} · wildtype masked-LM logits`, wt.logits, ref('wt/logits'), { classes: 64, thresholds: { ...tol, top1Match: 1 }, ms });
          rec(`${name} · wildtype embeddings`, wt.embeddings, ref('wt/residue_embeddings'));
          rec(`${name} · wildtype pooled embedding`, wt.pooled, ref('wt/pooled'));
          rec(`${name} · wildtype LLR`, wt.llr, ref('wt/llr'));

          // Every layer, with attention maps (forces the quadratic attention path).
          const [full, msFull] = await kit.timed(() => engine.run(seq, { mode: 'embeddings', returnIntermediates: true, returnAttentions: true, hiddenLayer: 12 }));
          traces(`${name} · all block/attention/head traces`, 'wt', { ...full, __meta: meta, __ref: ref }, msFull);
          rec(`${name} · hidden layer 12`, full.hiddenState, ref('wt/block.12'));

          // Fill: mask two positions, compare the canonical-20 probabilities and the argmax tokens there.
          const [fill, msFill] = await kit.timed(() => engine.run(seq, { mode: 'fill', positions: meta.mask_positions }));
          const nMask = meta.mask_positions.length;
          const probs = new Float32Array(nMask * 20);
          const pred = new Int32Array(nMask);
          meta.mask_positions.forEach((p, j) => {
            probs.set(fill.canonicalProbabilities.subarray(p * 20, (p + 1) * 20), j * 20);
            pred[j] = fill.predictions[p];
          });
          rec(`${name} · fill logits (all tokens)`, fill.logits, ref('fill/logits'), { classes: 64, thresholds: { ...tol, top1Match: 1 }, ms: msFill });
          rec(`${name} · fill probabilities @mask`, probs, ref('fill/probabilities'), { classes: 20, thresholds: { ...tol, top1Match: 1 } });
          kit.record({ condition: `${name} · fill predicted tokens · ${label}`, precision, metrics: { exactMatch: kit.metrics.exactMatch(pred, ref('fill/predictions')) }, thresholds: { exactMatch: 1 } });

          // Full masked-LM sweep (L forwards, one masked position each) — the plugin's 'masked' mode.
          const [masked, msMasked] = await kit.timed(() => engine.run(seq, { mode: 'masked' }));
          rec(`${name} · masked sweep logits @mask`, masked.maskedLogits, ref('masked/logits'), { classes: 64, thresholds: { ...tol, top1Match: 1 }, ms: msMasked });
          rec(`${name} · masked sweep LLR`, masked.llr, ref('masked/llr'));
          rec(`${name} · masked sweep wt log-prob`, masked.wtLogProbs, ref('masked/wt_logp'));
          rec(`${name} · naturalness + pseudo-perplexity`, [masked.naturalness, masked.pseudoPerplexity], [ref('masked/naturalness')[0], ref('masked/pseudo_perplexity')[0]]);
          // The wild-type residue's own LLR is defined as exactly 0.
          let diag = 0;
          for (let p = 0; p < L; p++) diag = Math.max(diag, Math.abs(masked.llr[p * 20 + AA.indexOf(seq[p])]));
          kit.record({ condition: `${name} · masked sweep WT diagonal == 0 · ${label}`, precision, oracle: 'invariant', metrics: { maxAbs: diag }, thresholds: { maxAbs: 0 } });
        }
      } finally {
        engine.destroy();
        device.destroy();
      }
    }
  }
}
