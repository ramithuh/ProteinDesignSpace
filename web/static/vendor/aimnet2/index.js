/**
 * aimnet2-webgpu: AIMNet2 (wB97M-D3) energies, forces and charges in the browser.
 *
 *   import { loadAIMNet2, parseSDF, minimize } from "aimnet2-webgpu";
 *   const engine = await loadAIMNet2({ baseUrl: "./weights" });
 *   const mol = parseSDF(sdfText);
 *   const { energy, forces, charges } = await engine.evaluate(mol);
 *   const relaxed = await minimize(engine, mol);
 */
import { createAimnet2CPU } from "./cpu.js";
import { loadWeights } from "./loader.js";
import { createAimnet2WebGPU } from "./webgpu.js";

export * from "./constants.js";
export { computeD3, makeD3Table } from "./d3.js";
export { parsePDBLigand, parseSDF, parseSDFAll, parseXYZ, validateExplicitHydrogens, writePDB, writeSDF, writeXYZ } from "./io.js";
export { MAX_SHARD_BYTES, WEIGHTS_FORMAT, loadManifest, loadWeights, sha256Hex } from "./loader.js";
export { minimize } from "./optimize.js";
export { createAimnet2CPU, createAimnet2WebGPU };

/**
 * Create an engine from already loaded weights.
 *
 * @param {object} weights result of `loadWeights`
 * @param {object} [options]
 * @param {"auto"|"webgpu"|"cpu"} [options.backend="auto"] "auto" picks WebGPU whenever
 *   `navigator.gpu` exists and the pure-JS engine otherwise. It never falls back silently:
 *   if WebGPU exists but only offers a software adapter, creation fails (see `requireHardware`).
 * @param {GPUDevice} [options.device] reuse an existing WebGPU device
 * @param {boolean} [options.requireHardware=true] reject software (fallback) adapters
 * @returns {Promise<object>} engine: `{ backend, evaluate, energy, energyForces, memoryUsage, destroy, ... }`
 */
export async function createAimnet2Engine(weights, { backend = "auto", device, requireHardware = true } = {}) {
  if (backend !== "auto" && backend !== "webgpu" && backend !== "cpu") {
    throw new Error(`createAimnet2Engine: unknown backend "${backend}" (use "auto", "webgpu" or "cpu")`);
  }
  const hasWebGPU = device !== undefined || globalThis.navigator?.gpu !== undefined;
  if (backend === "cpu" || (backend === "auto" && !hasWebGPU)) return createAimnet2CPU(weights);
  return createAimnet2WebGPU(weights, { device, requireHardware });
}

/**
 * One-call setup: download + verify the weights, then create an engine.
 *
 * @param {object} [options] everything `loadWeights` accepts (`baseUrl`, `members`, `fetchShard`,
 *   `onProgress`, `verifyHash`, ...) plus everything `createAimnet2Engine` accepts
 *   (`backend`, `device`, `requireHardware`)
 * @returns {Promise<object>} engine, with the loaded weights attached as `engine.weights`
 */
export async function loadAIMNet2({ backend, device, requireHardware, ...loadOptions } = {}) {
  const weights = await loadWeights(loadOptions);
  const engine = await createAimnet2Engine(weights, { backend, device, requireHardware });
  engine.weights = weights;
  return engine;
}
