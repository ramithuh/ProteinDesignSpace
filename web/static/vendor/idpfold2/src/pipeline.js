// End-to-end pipeline: sequence -> ESM-2 650M embedding -> IDPFold2 flow sampling -> C-alpha PDB.
//
// The two models never share VRAM: ESM-2 is loaded, run and disposed before the IDPFold2
// weights are uploaded. IDPFold2 then stays resident, so further conformers of a sequence whose
// embedding is known (options.plmEmb) only cost the sampling loop.

import { Esm2Gpu } from './esm2/model-gpu.js';
import { createGpu, workDone } from './gpu/device.js';
import { IdpFold2Gpu } from './idpfold2/model-gpu.js';
import { sample } from './idpfold2/sampler-gpu.js';
import { nmToAngstrom, toPdb } from './io/pdb.js';
import { parseSequence } from './io/sequence.js';
import { WeightStore, loadWeights } from './weights/loader.js';

/**
 * @param options.weights     { esm2, idpfold2 }: each a URL of a weight directory (manifest.json
 *                            + shards) or an already loaded WeightStore. esm2 may be omitted
 *                            when every run passes its own plmEmb.
 * @param options.gpu         context from createGpu (default: a new one, destroyed by dispose())
 * @param options.fetchImpl   fetch-compatible function for the weights
 * @param options.cache       optional Cache (Cache Storage API) for the weight shards
 * @param options.onProgress  called with { stage, ... }; stage is 'weights' (plus `model` and the
 *                            loader's progress fields), 'esm2', 'sampling' (plus step, nsteps) or 'done'
 * @returns { gpu, run(sequence, options), dispose() }
 */
export async function createIDPFold2(options = {}) {
  const { weights = {}, fetchImpl, cache = null, onProgress = null } = options;
  if (!weights.idpfold2) throw new Error('createIDPFold2: weights.idpfold2 is required');
  const ownsGpu = !options.gpu;
  const gpu = options.gpu ?? (await createGpu());
  const progress = (stage, detail = {}) => onProgress?.({ stage, ...detail });
  let idpfold2 = null;
  let disposed = false;

  const loadStore = async (source, model) => {
    if (source instanceof WeightStore) {
      source.resetBindings();
      return source;
    }
    return loadWeights(source, { fetchImpl, cache, onProgress: (p) => progress('weights', { model, ...p }) });
  };

  /**
   * Samples one conformer.
   *
   * @param sequence  'SEQ' or 'SEQA:SEQB:...' (20 canonical amino acids)
   * @param runOptions.plmEmb  precomputed ESM-2 embedding [L, 1280], chains concatenated; skips ESM-2
   * @param runOptions.x0      starting coordinates [L, 3] in nm (default: Gaussian from `seed`)
   * @param runOptions.seed    seed of the reference sample and of any stochastic noise (default 0)
   *                           ... and every other sampler option (nsteps, samplingMode, ...)
   * @returns { pdb, coords (Angstrom, [L, 3]), coordsNm, plmEmb, seq, nonFinite, steps, timings (ms),
   *            vram: { peakBytes, liveBytes, esm2WeightBytes, idpfold2WeightBytes, afterEsm2DisposeBytes } }
   */
  async function run(sequence, runOptions = {}) {
    if (disposed) throw new Error('createIDPFold2: the pipeline has been disposed');
    const { plmEmb: givenPlm = null, ...samplerOptions } = runOptions;
    const seq = parseSequence(sequence);
    const timings = {};
    const vram = { esm2WeightBytes: 0, afterEsm2DisposeBytes: null };
    const tStart = performance.now();
    gpu.buffers.resetPeak();

    let plmEmb = givenPlm;
    if (!plmEmb) {
      if (!weights.esm2) throw new Error('createIDPFold2: weights.esm2 is required unless plmEmb is given');
      let t = performance.now();
      let esm2 = new Esm2Gpu(gpu, await loadStore(weights.esm2, 'esm2'));
      timings.esm2LoadMs = performance.now() - t;
      vram.esm2WeightBytes = esm2.weightBytes;
      progress('esm2', { chains: seq.chains.length });
      t = performance.now();
      try {
        plmEmb = await esm2.embedChains(seq.chains);
      } finally {
        // release the encoder before the IDPFold2 weights go up
        esm2.dispose();
        esm2 = null;
        await workDone(gpu);
      }
      timings.esm2Ms = performance.now() - t;
      vram.afterEsm2DisposeBytes = gpu.buffers.liveBytes;
    }

    if (!idpfold2) {
      const t = performance.now();
      idpfold2 = new IdpFold2Gpu(gpu, await loadStore(weights.idpfold2, 'idpfold2'));
      timings.idpfold2LoadMs = performance.now() - t;
    }
    const ctx = idpfold2.prepare(seq, plmEmb);
    let result;
    try {
      result = await sample(idpfold2, ctx, {
        ...samplerOptions,
        onProgress: (p) => progress('sampling', p),
      });
    } finally {
      ctx.dispose();
    }
    timings.samplingMs = result.ms;
    timings.msPerStep = result.ms / result.steps;
    timings.totalMs = performance.now() - tStart;

    const coords = nmToAngstrom(result.x);
    const out = {
      pdb: toPdb(coords, seq),
      coords,
      coordsNm: result.x,
      plmEmb,
      seq,
      nonFinite: result.nonFinite,
      steps: result.steps,
      timings,
      vram: {
        ...vram,
        idpfold2WeightBytes: idpfold2.weightBytes,
        peakBytes: gpu.buffers.peakBytes,
        liveBytes: gpu.buffers.liveBytes,
      },
    };
    progress('done', { timings });
    return out;
  }

  /** Releases the IDPFold2 weights, and the device when the pipeline created it. */
  function dispose() {
    if (disposed) return;
    disposed = true;
    idpfold2?.dispose();
    idpfold2 = null;
    if (ownsGpu) gpu.destroy();
  }

  return { gpu, run, dispose };
}
