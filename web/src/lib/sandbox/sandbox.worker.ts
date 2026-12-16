// Dedicated Web Worker entry for QuickJS-WASM `code-transform` execution.
// SECURITY INVARIANTS:
// - Isolated worker entry: never uses worker-harness, never receives host API tokens, OPFS, or IDB handles.
// - Receives a precompiled `WebAssembly.Module` from the main thread (zero worker network I/O).
// - Overwrites ambient browser I/O APIs with throwing tripwires before executing guest code.

import { newQuickJSWASMModuleFromVariant, newVariant } from 'quickjs-emscripten-core';
import baseVariant from '@jitl/quickjs-wasmfile-release-sync';
import { runInQuickJS } from './quickjs-runner';
import type { SandboxRequest, SandboxResult } from './types';

interface SandboxWorkerMessage {
  wasmModule: WebAssembly.Module;
  req: SandboxRequest;
}

let tripwiresInstalled = false;

function installAmbientIoTripwires(): void {
  if (tripwiresInstalled) return;
  tripwiresInstalled = true;

  const blockedNames = [
    'fetch',
    'XMLHttpRequest',
    'WebSocket',
    'WebSocketStream',
    'WebTransport',
    'EventSource',
    'importScripts',
    'indexedDB',
    'caches',
    'BroadcastChannel',
    'Worker',
    'SharedWorker',
  ];

  const root = globalThis as unknown as Record<string, unknown>;
  for (const name of blockedNames) {
    try {
      Object.defineProperty(root, name, {
        value: () => {
          throw new Error(`Sandbox worker blocked ambient API: ${name}`);
        },
        writable: false,
        configurable: false,
      });
    } catch {
      // ignore non-configurable host properties
    }
  }

  // Fail-closed verification that fetch tripwire actually took effect
  let fetchBlocked = false;
  try {
    (root.fetch as () => void)();
  } catch (err) {
    if (err instanceof Error && err.message.includes('Sandbox worker blocked ambient API: fetch')) {
      fetchBlocked = true;
    }
  }
  if (!fetchBlocked) {
    throw new Error('Sandbox worker failed to lock down ambient fetch API.');
  }

  try {
    const nav = (globalThis as unknown as { navigator?: { storage?: object; locks?: object } }).navigator;
    if (nav?.storage) {
      Object.defineProperty(nav.storage, 'getDirectory', {
        value: () => {
          throw new Error('Sandbox worker blocked ambient API: navigator.storage.getDirectory');
        },
        writable: false,
        configurable: false,
      });
    }
    if (nav && 'locks' in nav) {
      Object.defineProperty(nav, 'locks', {
        value: undefined,
        writable: false,
        configurable: false,
      });
    }
  } catch {
    // ignore if navigator properties are read-only
  }
}

self.addEventListener('message', async (ev: MessageEvent<SandboxWorkerMessage>) => {
  const data = ev.data as Partial<SandboxWorkerMessage> | null | undefined;
  if (
    !data ||
    typeof data !== 'object' ||
    !(data.wasmModule instanceof WebAssembly.Module) ||
    !data.req ||
    typeof data.req !== 'object' ||
    typeof data.req.code !== 'string' ||
    typeof data.req.inputJson !== 'string'
  ) {
    const bad: SandboxResult = {
      ok: false,
      code: 'SANDBOX_THROW',
      message: 'Malformed sandbox worker request payload.',
    };
    self.postMessage(bad);
    return;
  }
  const { wasmModule, req } = data as SandboxWorkerMessage;
  try {
    installAmbientIoTripwires();
    const customVariant = newVariant(baseVariant, { wasmModule });
    const mod = await newQuickJSWASMModuleFromVariant(customVariant);
    const result: SandboxResult = runInQuickJS(mod, req);
    self.postMessage(result);
  } catch (err) {
    const result: SandboxResult = {
      ok: false,
      code: 'SANDBOX_THROW',
      message: err instanceof Error ? err.message : String(err),
    };
    self.postMessage(result);
  }
});
