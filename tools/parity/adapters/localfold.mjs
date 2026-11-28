// LocalFold parity: the vendored WebGPU engine (web/static/vendor/localfold, pinned by upstream.lock.json) against the
// float32 CPU-JS reference that ships in the same vendored tree. Tier: cpu-ref.
//
// What has a genuine independent reference on this machine — and therefore what is gated here:
//   ESMFold2 language model   ESM-C 600M tower (36 blocks) + ESMFold2's layer-mix shim, `EsmcTowerGpu` driven through
//                             the plugin's own `languageModelRunner`, against `cpu/esmc/tower.js` (`towerStates` +
//                             `shimSingle`, "the reference the WebGPU tower is checked against") on IDENTICAL weights
//                             (the pinned int3 pack; its shards match the vendored manifest's sha-256 digests).
// What has none locally — explicit SKIP rows with the recipe, nothing invented:
//   AF2 (single-seq / + MSA / + template), the ESMFold2 trunk and full fold, the AF3-family folds, and the
//   PyTorch anchor of the CPU tower itself.
//
// The engine is loaded and driven as the plugin does (localfold.worker.ts + localfold-esmfold2.ts):
// `requestAlphaFoldDevice(adapter)` on a high-performance adapter, `loadEsmfold2Weights(onProgress, { family:
// 'ef2-fast-600m', languageModel: true })`, `featuriseForEsmfold2(chains.join(':'))` → `languageModelInput(features)`
// (what foldEsmfold2 hands its `tower` callback) → `languageModelRunner(device, undefined, loaded, pairChannels)`.
// The bundles are the registry's pinned Hugging Face revisions; nothing is downloaded — those URLs are routed to the
// identical local copies in ~/.cache/localfold for the duration of the page (data location only).
//
// Weight precision. The tower uploads its four big matrices per block at f16 on a shader-f16 device and at f32 without
// it (webgpu/esmc/tower.js `weightPrecision`), so each device variant gets a CPU reference on the weights that device
// actually reads: the store's own float16 decode (`tensorAsFloat16Sync`, the tower's host fallback) for the f16
// device, the float32 decode for the other. Everything else (norms, embedding, shim) is float32 on both sides.
//
// Isomorphic file: served to the page as /parity/adapters/localfold.mjs — no Node imports.

const FAMILY = 'ef2-fast-600m';
const PRECISION = 'int3 tower + int5 fold (upstream packed)';
const UPSTREAM = 'sokrypton/localfold';
const PACKS = { [FAMILY]: 'model-esmfold2-int5', esmc: 'model-esmc-600m-int3' };

// The vendored tree carries no numeric gate for the tower (upstream's tools/check-esmc-reference.js is outside the
// sparse sync, and there is no local upstream checkout). The bound is the one the same architecture is held to in the
// sibling port: esmc-webgpu/test/parity.js `check(stats.relRms < 1e-4, …)`, GPU against a float reference on identical
// weights, at every precision. It is not loosened here.
const TOL = { relRMS: 1e-4 };

/** Small inputs (the CPU tower is 16 M multiply-adds per row per block, 36 blocks). */
const CASES = [
  { id: 'monomer trp-cage (22 rows)', chains: ['NLYIQWLKDGGPSSGRPPPS'] },
  { id: 'complex 2 chains (36 rows, chain-masked attention)', chains: ['NLYIQWLKDGGPSSGRPPPS', 'GSHMKELLEKAG'] },
];

export function plan(env) {
  const cache = env.join(env.home, '.cache/localfold');
  const hint = (dir) => `LocalFold weight cache: fetch manifest.json and the weights-*.bin shards of the pinned Hugging Face revision of ${UPSTREAM} (web/static/vendor/localfold/shared/bundles/manifests/index.js, MODEL_BUNDLES remote) into ${cache}/${dir}/`;
  return {
    mounts: { '/lfw/': cache },
    requires: Object.values(PACKS).flatMap((dir) => [
      { path: env.join(cache, dir, 'manifest.json'), hint: hint(dir) },
      { path: env.join(cache, dir, dir.includes('int3') ? 'weights-00.int3.bin' : 'weights-00.int5.bin'), hint: hint(dir) },
    ]),
    timeoutMs: 30 * 60_000,
  };
}

export async function page(kit) {
  const V = '/vendor/localfold';
  const [model, bundles, storeMod, featurise, cpu, deviceMod] = await Promise.all([
    import(`${V}/web/esmfold2-model.js`),
    import(`${V}/shared/bundles/manifests/index.js`),
    import(`${V}/shared/bundles/http-tensor-store.js`),
    import(`${V}/shared/esmfold2/featurise.js`),
    import(`${V}/cpu/esmc/tower.js`),
    import(`${V}/webgpu/runtime/device.js`),
  ]);
  const M = kit.metrics;

  // --- SKIP rows: modes with no independent reference on this machine --------------------------------------------
  const noCheckout = `the vendored sparse sync (LICENSE, web/esmfold2-model.js, webgpu, shared, cpu) carries no reference for it and there is no local ${UPSTREAM} checkout`;
  for (const [condition, precision, reason] of [
    ['af2 single-seq / af2 + MSA / af2 + template', 'int5 (upstream packed, ~/.cache/localfold/model)',
      `no AF2 reference: cpu/ has no AF2 implementation and no JAX goldens ship; ${noCheckout}. Recipe: clone https://github.com/${UPSTREAM} at the upstream.lock.json pin, produce its AlphaFold2 JAX/reference dumps with upstream's own checker tooling for a short monomer, an MSA and a template input, write them under /tmp/parity-oracles/localfold/af2/, then compare webgpu/af2/model/monomer.js outputs (positions, pLDDT, PAE, distogram) against them`],
    ['esmfold2 trunk + diffusion + confidence (full fold)', PRECISION,
      `no reference for the pairformer trunk (cpu/esmfold2 has only the atom transformer, denoiser, sampler, distogram and confidence pieces, each needing trunk activations as input) and no golden fold; ${noCheckout}. Recipe: with the upstream checkout and the vendor's esm (3.4.1) python env, dump per-stage activations of ESMFold2-fast-600M for one sequence (upstream tools/esmc/probe-esmfold2-lm-pair.py is the language-pair probe its comments cite) into /tmp/parity-oracles/localfold/esmfold2/ and replay them through webgpu/esmfold2/{trunk,diffusion,confidence}.js and cpu/esmfold2/*.js`],
    ['af3-family folds (Boltz-2, Protenix-v2, …)', 'upstream packed (~/.cache/localfold/af3am-*)',
      `not wired: cpu/af3/{trunk,diffusion,confidence,structure} exist as stage references, but a like-for-like run needs the per-family weight loaders and featurised inputs replayed stage by stage; ${noCheckout} to take the stage harness and its tolerances from. Recipe: clone https://github.com/${UPSTREAM} at the pin and port its AF3 stage checkers (the vendored comments cite tools/gpu/fold-af3-webgl.js --seams) to compare webgpu/af3 against cpu/af3 on ~/.cache/localfold/af3am-*`],
    ['pytorch anchor of the CPU-JS ESM-C tower', 'fp32 (biohub ESM-C 600M)',
      `no dump on this machine: cpu/esmc/tower.js cites tools/check-esmc-reference.js "against a dump from a reference that agrees with transformers' own ESMC to 2.1e-6" and tools/esmc/esmc_forward.py, neither in the vendored tree. Recipe: in an ${UPSTREAM} checkout with its python env, run tools/esmc/esmc_forward.py to write the reference dump, then node tools/check-esmc-reference.js`],
  ]) kit.skip({ condition, precision, reason });

  // --- weights: the registry's pinned bundles, served from the local cache -------------------------------------
  const routes = Object.entries(PACKS).map(([family, dir]) => [bundles.bundleBaseUrl(family), `/lfw/${dir}/`]);
  const realFetch = globalThis.fetch;
  const route = (input) => {
    const url = typeof input === 'string' ? input : input instanceof URL ? input.href : null;
    if (url === null) return input;
    for (const [remote, local] of routes) if (url.startsWith(remote)) return local + url.slice(remote.length);
    return input;
  };
  globalThis.fetch = (input, init) => realFetch(route(input), init);

  try {
    const loaded = await model.loadEsmfold2Weights(() => {}, { family: FAMILY, languageModel: true });
    const lmManifest = loaded.language.manifest;
    const dims = {
      model: lmManifest.width,
      heads: lmManifest.heads ?? lmManifest.width / 64,
      ffn: loaded.language.ffn,
      layers: lmManifest.layers,
      pair: loaded.shape.pairChannels,
    };

    // The CPU reference's own view of the SAME tower pack: a second store on the same manifest and shards.
    const towerFamily = bundles.MODEL_BUNDLES[FAMILY].companion;
    const towerManifest = await bundles.loadManifest(towerFamily);
    const store = await storeMod.HttpTensorStore.fromManifest(bundles.bundleBaseUrl(towerFamily), towerManifest);
    const NARROW = new Set(['qkv/weights', 'attn_out/weights', 'fc1/weights', 'fc2/weights']);
    for (const name of Object.keys(towerManifest.tensors)) await store.open(name);
    /**
     * `weights[name]` for cpu/esmc/tower.js, decoded on demand and held one block at a time (all 36 blocks as float32
     * are 2.2 GB). `half`: the four block matrices as the f16 device reads them (float16-rounded), else float32.
     */
    const cpuWeights = (half) => {
      let heldLayer = '';
      let held = new Map();
      return new Proxy({}, {
        get(_, name) {
          if (typeof name !== 'string') return undefined;
          const layer = /^blocks\/(\d+)\//.exec(name)?.[1] ?? 'shared';
          if (layer !== heldLayer && layer !== 'shared') {
            heldLayer = layer;
            held = new Map();
          }
          const cache = layer === 'shared' ? (cpuWeights.shared ??= new Map()) : held;
          let value = cache.get(name);
          if (value === undefined) {
            const leaf = name.replace(/^blocks\/\d+\//, '');
            value = half && layer !== 'shared' && NARROW.has(leaf) ? Float32Array.from(store.tensorAsFloat16Sync(name)) : store.tensorSync(name);
            cache.set(name, value);
          }
          return value;
        },
      });
    };

    // --- inputs, as foldEsmfold2 builds them ------------------------------------------------------------------
    const inputs = CASES.map((c) => {
      const features = featurise.featuriseForEsmfold2(c.chains.join(':'));
      const lm = featurise.languageModelInput(features);
      return { ...c, lm };
    });

    const refs = new Map();
    async function reference(c, half) {
      const key = `${c.id} ${half ? 'f16' : 'f32'}`;
      if (!refs.has(key)) {
        const [single, ms] = await kit.timed(async () => {
          const rows = c.lm.ids.length;
          const w = cpuWeights(half);
          const d = { ...dims, ...(c.lm.chains > 1 ? { sequenceId: c.lm.sequenceId } : {}) };
          const states = cpu.towerStates(c.lm.ids, w, d);
          return cpu.shimSingle(states, rows, w, d);
        });
        kit.log(`cpu-js reference ${key}: ${(ms / 1000).toFixed(1)} s`);
        refs.set(key, single);
      }
      return refs.get(key);
    }

    // --- device variants ------------------------------------------------------------------------------------------
    const variants = [];
    if (kit.hasF16()) variants.push({ label: 'shader-f16 on (f16 block weights)', withhold: [], half: true });
    else kit.skip({ condition: 'all cases · shader-f16 on', precision: PRECISION, reason: 'adapter lacks shader-f16' });
    variants.push({ label: 'shader-f16 off (f32 block weights)', withhold: ['shader-f16'], half: false });

    for (const { label, withhold, half } of variants) {
      const names = inputs.map((c) => `esmfold2 language model · ${c.id} · single (rows × ${dims.pair}) · ${label}`);
      if (!names.some((n) => kit.want(n, PRECISION))) continue;
      const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
      if (!adapter) throw new Error('requestAdapter() returned null');
      const device = await deviceMod.requestAlphaFoldDevice(adapter, withhold.length ? { withholdFeatures: withhold } : {});
      try {
        if (device.features.has('shader-f16') !== half) kit.fail({ condition: `device features · ${label}`, precision: PRECISION, reason: `shader-f16=${device.features.has('shader-f16')}` });
        const runner = model.languageModelRunner(device, undefined, loaded, loaded.shape.pairChannels);
        for (const [i, c] of inputs.entries()) {
          if (!kit.want(names[i], PRECISION)) continue;
          const expected = await reference(c, half);
          let blocks = 0;
          const [actual, ms] = await kit.timed(() => runner(c.lm.ids, c.lm.sequenceId, () => { blocks += 1; }));
          kit.record({ condition: names[i], precision: PRECISION, oracle: 'cpu-js', actual, expected, thresholds: TOL, ms, note: `rows=${c.lm.ids.length} chains=${c.lm.chains} blocks=${blocks}` });
        }
      } finally {
        device.destroy();
      }
    }
  } finally {
    globalThis.fetch = realFetch;
  }
}
