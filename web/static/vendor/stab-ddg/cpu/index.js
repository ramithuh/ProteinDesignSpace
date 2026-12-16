import { loadWeights, tensorToFloat, checkAbort } from "../shared/loader.js";
import { createPredictor } from "../shared/graph.js";
import { CPUOps } from "./ops.js";
export { topk } from "./topk.js";
// baseUrl is one model variant, e.g. ".../weights/stabddg" (binding) or
// ".../weights/stability_finetuned" (monomer stability); precision picks the
// fp32 / fp16 / int8 bundle below it.
export async function createStabDdgCpuEngine(options = {}) {
  const { manifest, tensors } = await loadWeights(options);
  let weights = Object.fromEntries(
      Object.entries(tensors).map(([k, v]) => [k, tensorToFloat(v)]),
    ),
    busy = false;
  const predictor = createPredictor((runOptions) => {
    if (!weights) throw new Error("Engine is destroyed");
    return new CPUOps(weights, runOptions);
  });
  // One prediction at a time: the encoder cache and progress state are per run.
  const exclusive = (predict) => async (structureText, runOptions = {}) => {
    if (!weights) throw new Error("Engine is destroyed");
    if (busy) throw new Error("Inference already in progress");
    checkAbort(runOptions.signal);
    busy = true;
    try {
      return await predict(structureText, runOptions);
    } finally {
      busy = false;
    }
  };
  return {
    backend: "cpu",
    manifest,
    precision: manifest.precision,
    variant: manifest.variant,
    predictBinding: exclusive(predictor.predictBinding),
    predictStability: exclusive(predictor.predictStability),
    destroy() {
      weights = null;
    },
    memoryUsage() {
      return {
        residentBytes: weights ? manifest.total_params * 4 : 0,
        transientBuffers: 0,
        transientBytes: 0,
      };
    },
  };
}
