// GNINA 1.3 CNN-scoring parity: the vendored WebGPU engine (web/static/vendor/gnina) against the frozen
// PyTorch oracles of denovo-webgpu-models/models/gnina (tools/dump_oracle.py: libmolgrid grid + the
// default 3-model ensemble dense_1.3 / dense_1.3_PT_KD_3 / crossdock_default2018_KD_4, each precision's
// exported bundle reloaded into the PyTorch modules).
// Complexes 184l and 10gs, each as the crystal pose ("native") and the decoy of the sibling harness
// (transformPose(native, [0,0,π/2], [9,6,0])). Per pose and precision:
//   traced    scorePose(rec, lig, { trace }) — the 28×48³ atom-density grid, every traced block of the
//             three networks, and the 12 outputs (ensemble + 3 models × cnnScore / cnnAffinity / cnnVS);
//   plugin    scorePose(rec, lig, { contributions: true }) — the fused/batched readMany path that
//             gnina.worker.ts actually runs — outputs vs the same PyTorch scores;
//   batched   scorePoses(rec, [native, decoy]) — the multi-pose chunk path used when rescoring docked
//             poses — outputs vs the same PyTorch scores.
// Engines are built the way gnina.worker.ts does (createGninaEngine({ baseUrl, precision, device,
// cache: 'none', read })). The WGSL has no shader-f16 path (fp16/int8 bundles are dequantised to f32 at
// load), so there is no f16 on/off variant. There is no vendored CPU engine.
//
// Vina terms: NOT gated. The empirical Vina terms are plain JS (shared/scoring.js vinaBreakdown) and no
// independent reference exists locally — fixtures/oracle_scores.json holds CNN heads only, and the
// vinaScore values in fixtures/{gpu,cpu}_parity.json were written by this same JS port. They SKIP with
// the recipe rather than being compared with themselves.
//
// Isomorphic file: served to the page as /parity/adapters/gnina.mjs — no Node imports.

const PRECISIONS = ['fp32', 'fp16', 'int8'];
const COMPLEXES = ['184l', '10gs'];
const HEADS = ['cnnScore', 'cnnAffinity', 'cnnVS'];
// models/gnina/test/parity.js `verify()`: grid, every traced layer and every output relRMS < 1e-4 at
// every precision (each oracle was dumped from that precision's own bundle); native − decoy cnnScore
// separation ≥ 0.5.
const REL_RMS = 1e-4;
const MIN_SEPARATION = 0.5;

export function plan(env) {
  const root = env.join(env.siblingsRoot, 'denovo-webgpu-models/models/gnina');
  const dump = `in ${root}: .venv/bin/python tools/dump_oracle.py`;
  const weights = {};
  for (const p of PRECISIONS) {
    const manifest = env.join(root, 'weights/default', p, 'manifest.json');
    weights[p] = { manifest, present: env.exists(manifest) };
  }
  const requires = [{ path: env.join(root, 'fixtures/oracle_scores.json'), hint: dump }];
  for (const id of COMPLEXES) {
    requires.push({ path: env.join(root, `fixtures/${id}_rec.pdb`), hint: `restore ${root}/fixtures from the denovo-webgpu-models checkout` });
    requires.push({ path: env.join(root, `fixtures/${id}_lig.sdf`), hint: `restore ${root}/fixtures from the denovo-webgpu-models checkout` });
    for (const label of ['native', 'decoy']) requires.push({ path: env.join(root, `.cache/fixtures/${id}_${label}.json`), hint: dump });
  }
  return {
    // `weights` is a symlink into the /home/ruh/flame SSHFS archive: mounted, never traversed.
    mounts: { '/gnina/': root },
    requires,
    args: {
      weights,
      exportHint: `in ${root}: .venv/bin/python tools/export_gnina.py (or remount /home/ruh/flame)`,
      vinaHint: `no independent Vina reference: fixtures/oracle_scores.json has CNN heads only and vinaScore in fixtures/{gpu,cpu}_parity.json comes from this same JS port. To add one, run upstream gnina on x86-64 (the binary cached at ${root}/.cache/gnina-x86 cannot run on this aarch64 host): gnina --score_only --cnn_scoring none -r fixtures/<id>_rec.pdb -l fixtures/<id>_lig.sdf, and freeze Affinity + the term breakdown as a fixture`,
    },
    timeoutMs: 15 * 60_000,
  };
}

export async function page(kit, args) {
  const mod = await import('/vendor/gnina/webgpu/index.js?v=2');
  const baseUrl = `${location.origin}/gnina/weights/default`;
  const oracle = await kit.fetchJson('/gnina/fixtures/oracle_scores.json');

  // Inputs exactly as models/gnina/test/parity.js builds them, parsed by the vendored parsers.
  const poses = [];
  for (const id of COMPLEXES) {
    const rec = mod.parseReceptor(await kit.fetchText(`/gnina/fixtures/${id}_rec.pdb`));
    const [native] = mod.parseLigands(await kit.fetchText(`/gnina/fixtures/${id}_lig.sdf`));
    const decoy = mod.transformPose(native, [0, 0, Math.PI / 2], [9, 6, 0]);
    for (const [label, lig] of [['native', native], ['decoy', decoy]]) {
      const key = `${id}_${label}`;
      poses.push({ id, label, key, rec, lig, trace: await kit.fetchJson(`/gnina/.cache/fixtures/${key}.json`) });
    }
  }
  const f32 = (rel) => kit.fetchArray(`/gnina/.cache/fixtures/${rel}`, Float32Array);

  for (const { id } of poses.filter((p) => p.label === 'native')) {
    for (const precision of PRECISIONS) if (kit.want(`${id} Vina terms`, precision)) kit.skip({ condition: `${id} · Vina terms`, precision, reason: args.vinaHint });
  }

  for (const precision of PRECISIONS) {
    if (!kit.want('', precision)) continue;
    if (!args.weights[precision].present) {
      kit.skip({ condition: '(all CNN cases)', precision, reason: `missing weights: ${args.weights[precision].manifest} — ${args.exportHint}` });
      continue;
    }
    const device = await kit.requestDevice({ f16: 'auto' });
    const engine = await mod.createGninaEngine({ baseUrl, precision, device, cache: 'none', read: (url) => kit.fetchBuffer(url) });
    const names = ['ensemble', ...engine.ensemble];

    /** The 12 PyTorch outputs of one pose, flattened in a fixed order, next to the engine's. */
    const outputs = (result, key) => {
      const exp = oracle[key]?.[precision];
      if (!exp) throw new Error(`oracle_scores.json has no entry ${key}/${precision}`);
      const a = [];
      const e = [];
      let worstRel = 0;
      for (const name of names) {
        const got = name === 'ensemble' ? result : result.models[name];
        const want = name === 'ensemble' ? exp : exp.models[name];
        for (const head of HEADS) {
          a.push(got[head]);
          e.push(want[head]);
          // parity.js gates each scalar on its own relRMS, not the pooled one.
          worstRel = Math.max(worstRel, kit.metrics.relRMS([got[head]], [want[head]]));
        }
      }
      return { a, e, worstRel };
    };
    const recordOutputs = (condition, result, key, ms) => {
      const { a, e, worstRel } = outputs(result, key);
      kit.record({
        condition, precision,
        metrics: { relRMS: worstRel, maxAbs: kit.metrics.maxAbs(a, e), nanInfCount: kit.metrics.nanInfCount(a) + kit.metrics.nanInfCount(e), n: a.length },
        thresholds: { relRMS: REL_RMS }, ms,
        note: `worst of ${a.length} scalars; cnnScore ${result.cnnScore.toFixed(4)} cnnAffinity ${result.cnnAffinity.toFixed(3)}`,
      });
    };

    try {
      const cnnScore = {};
      for (const p of poses) {
        const tag = `${p.id} ${p.label}`;
        if (kit.want(`${tag} traced`, precision)) {
          const expectedLayers = 1 + engine.ensemble.reduce((n, m) => n + Object.keys(p.trace.models[`${precision}/${m}`]).length, 0);
          const layer = { relRMS: 0, maxAbs: 0, nanInfCount: 0, n: 0, layers: 0, worst: '' };
          let grid = null;
          const [result, ms] = await kit.timed(() => engine.scorePose(p.rec, p.lig, {
            trace: async (name, values) => {
              if (name === 'grid') {
                const expected = await f32(p.trace.grid.file);
                grid = { relRMS: kit.metrics.relRMS(values, expected), maxAbs: kit.metrics.maxAbs(values, expected), nanInfCount: kit.metrics.nanInfCount(values), n: values.length, lengthMismatch: values.length === expected.length ? 0 : 1 };
                return;
              }
              const [model, block] = name.split('/');
              const ref = p.trace.models[`${precision}/${model}`]?.[block];
              if (!ref) throw new Error(`no oracle for traced layer ${name} (${p.key}, ${precision})`);
              const expected = await f32(ref.file);
              if (values.length !== expected.length) throw new Error(`${name}: ${values.length} values vs oracle ${expected.length}`);
              const r = kit.metrics.relRMS(values, expected);
              if (r >= layer.relRMS) { layer.relRMS = r; layer.worst = name; }
              layer.maxAbs = Math.max(layer.maxAbs, kit.metrics.maxAbs(values, expected));
              layer.nanInfCount += kit.metrics.nanInfCount(values);
              layer.n += values.length;
              layer.layers++;
            },
          }));
          if (!grid) throw new Error(`${p.key}: engine never traced the grid`);
          kit.record({ condition: `${tag} · traced · atom-density grid`, precision, metrics: grid, thresholds: { relRMS: REL_RMS, lengthMismatch: 0 }, ms });
          const { worst: worstName, ...m } = layer;
          m.missingLayers = Math.abs(expectedLayers - 1 - layer.layers);
          kit.record({ condition: `${tag} · traced · worst of ${expectedLayers - 1} network blocks`, precision, metrics: m, thresholds: { relRMS: REL_RMS, missingLayers: 0 }, note: `worst ${worstName}` });
          recordOutputs(`${tag} · traced · CNN score/affinity/VS (ensemble + 3 models)`, result, p.key);
        }
        if (kit.want(`${tag} plugin path`, precision)) {
          const [result, ms] = await kit.timed(() => engine.scorePose(p.rec, p.lig, { contributions: true }));
          cnnScore[p.key] = result.cnnScore;
          recordOutputs(`${tag} · plugin path (fused, readMany) · CNN score/affinity/VS`, result, p.key, ms);
        }
      }
      for (const id of COMPLEXES) {
        const pair = poses.filter((p) => p.id === id);
        if (kit.want(`${id} batched`, precision)) {
          const [results, ms] = await kit.timed(() => engine.scorePoses(pair[0].rec, pair.map((p) => p.lig)));
          if (results.length !== pair.length) throw new Error(`${id}: scorePoses returned ${results.length} results for ${pair.length} poses`);
          pair.forEach((p, i) => recordOutputs(`${id} ${p.label} · batched scorePoses · CNN score/affinity/VS`, results[i], p.key, i ? undefined : ms));
        }
        const [n, d] = [cnnScore[`${id}_native`], cnnScore[`${id}_decoy`]];
        if (n !== undefined && d !== undefined && kit.want(`${id} separation`, precision)) {
          // parity.js: the crystal pose must outscore the decoy by ≥ 0.5 (gated as a shortfall ≤ 0).
          kit.record({ condition: `${id} · native − decoy cnnScore separation ≥ ${MIN_SEPARATION}`, precision, oracle: 'invariant', metrics: { separationShortfall: Math.max(0, MIN_SEPARATION - (n - d)), nanInfCount: Number.isFinite(n - d) ? 0 : 1 }, thresholds: { separationShortfall: 0 }, note: `native ${n.toFixed(4)} decoy ${d.toFixed(4)}` });
        }
      }
    } finally {
      engine.destroy();
      device.destroy();
    }
  }
}
