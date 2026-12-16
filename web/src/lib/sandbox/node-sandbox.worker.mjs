// Dedicated node:worker_threads worker for Node/Vitest SandboxHost.
// Executes the exact same `runInQuickJSCore` used by `sandbox.worker.ts` in the browser.

import { parentPort, workerData } from 'node:worker_threads';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { newQuickJSWASMModuleFromVariant, newVariant } from 'quickjs-emscripten-core';
import baseVariant from '@jitl/quickjs-wasmfile-release-sync';
import { runInQuickJSCore } from './quickjs-runner-core.mjs';

async function main() {
  const { req, prepared } = /** @type {{
    req: import('./types').SandboxRequest;
    prepared: { bioLibSource: string; preludeSource: string; wrappedCode: string; headerLines: number };
  }} */ (workerData);
  try {
    const require = createRequire(import.meta.url);
    const wasmPath = require.resolve('@jitl/quickjs-wasmfile-release-sync/wasm');
    const wasmBytes = readFileSync(wasmPath);
    const wasmModule = await WebAssembly.compile(wasmBytes);
    const customVariant = newVariant(baseVariant, { wasmModule });
    const mod = await newQuickJSWASMModuleFromVariant(customVariant);
    const result = runInQuickJSCore(mod, req, prepared);
    parentPort?.postMessage(result);
  } catch (err) {
    /** @type {import('./types').SandboxResult} */
    const result = {
      ok: false,
      code: 'SANDBOX_THROW',
      message: err instanceof Error ? err.message : String(err),
    };
    parentPort?.postMessage(result);
  }
}

void main();
