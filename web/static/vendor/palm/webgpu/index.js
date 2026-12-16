/**
 * Package entry point: the pure-WGSL WebGPU runtime.
 *
 * `createPalmEngine` runs the full PALM pipeline (ESM-2 8M or OneHot embedder +
 * 5-fold LightAttention head) and `createEsm2Engine` the reusable MIT ESM-2
 * backbone on its own, both entirely as WGSL compute shaders. The dependency-free
 * shared layer (sharded safetensors loader, ESM-2 presets, tokenizer,
 * post-processing) is re-exported so a vendored copy needs no second import path.
 *
 * Zero npm dependencies and zero Node built-ins.
 */
export * from "../shared/index.js";
export * from "./esm2-shaders.js";
export * from "./palm-shaders.js";
export {
  ATTENTION_MODES,
  Esm2Engine,
  Esm2Gpu,
  GpuRuntime,
  MATERIALIZED_ATTENTION_LIMIT,
  PRECISIONS,
  createEsm2Engine,
  openGpuBundle,
  requestWebGpuDevice,
  uploadTensor,
} from "./esm2-engine.js";
export {
  ESM_BATCHING,
  PalmEngine,
  TIMING_MODES,
  createPalmEngine,
  encodeLightAttention,
} from "./palm-engine.js";
