// Browser SandboxHost: compiles the QuickJS WASM module ONCE on the main thread,
// spawns a fresh isolated Worker per execution, enforces hardKillMs worker.terminate(),
// and wires AbortSignal cancellation.

import quickJsWasmUrl from '@jitl/quickjs-wasmfile-release-sync/wasm?url';
import type { SandboxHost, SandboxRequest, SandboxResult } from './types';

let cachedWasmModulePromise: Promise<WebAssembly.Module> | null = null;

async function loadCompiledQuickJsModule(): Promise<WebAssembly.Module> {
  if (!cachedWasmModulePromise) {
    cachedWasmModulePromise = (async () => {
      const response = await globalThis.fetch(quickJsWasmUrl);
      if (!response.ok) {
        throw new Error(`Failed to load QuickJS WASM binary (HTTP ${response.status}).`);
      }
      if (typeof WebAssembly.compileStreaming === 'function') {
        try {
          return await WebAssembly.compileStreaming(response.clone());
        } catch {
          // Fall back to ArrayBuffer compile if MIME type is not application/wasm
        }
      }
      const bytes = await response.arrayBuffer();
      return await WebAssembly.compile(bytes);
    })().catch((err) => {
      cachedWasmModulePromise = null;
      throw err;
    });
  }
  return cachedWasmModulePromise;
}

export class BrowserSandboxHost implements SandboxHost {
  async run(req: SandboxRequest, signal?: AbortSignal): Promise<SandboxResult> {
    if (req.runtime !== 'quickjs-v1') {
      return {
        ok: false,
        code: 'SANDBOX_THROW',
        message: `Unsupported sandbox runtime "${req.runtime}".`,
      };
    }
    if (signal?.aborted) {
      return {
        ok: false,
        code: 'SANDBOX_KILLED',
        message: 'Script execution cancelled before start.',
      };
    }

    const wasmModule = await loadCompiledQuickJsModule();

    if (signal?.aborted) {
      return {
        ok: false,
        code: 'SANDBOX_KILLED',
        message: 'Script execution cancelled before start.',
      };
    }

    return await new Promise<SandboxResult>((resolve) => {
      let settled = false;
      const worker = new Worker(new URL('./sandbox.worker.ts', import.meta.url), {
        type: 'module',
        name: 'denovo-quickjs-sandbox',
      });

      let watchdog: ReturnType<typeof setTimeout> | null = null;

      const finish = (res: SandboxResult) => {
        if (settled) return;
        settled = true;
        if (watchdog !== null) {
          clearTimeout(watchdog);
          watchdog = null;
        }
        signal?.removeEventListener('abort', onAbort);
        try {
          worker.terminate();
        } catch {
          /* ignore */
        }
        resolve(res);
      };

      const onAbort = () => {
        finish({
          ok: false,
          code: 'SANDBOX_KILLED',
          message: 'Script execution cancelled.',
        });
      };

      signal?.addEventListener('abort', onAbort, { once: true });

      watchdog = setTimeout(() => {
        finish({
          ok: false,
          code: 'SANDBOX_KILLED',
          message: `Script terminated by hard watchdog after ${req.limits.hardKillMs} ms.`,
        });
      }, req.limits.hardKillMs);

      worker.onmessage = (ev: MessageEvent<SandboxResult>) => {
        const d = ev.data as Partial<SandboxResult> | null | undefined;
        if (!d || typeof d !== 'object' || typeof d.ok !== 'boolean') {
          finish({
            ok: false,
            code: 'SANDBOX_THROW',
            message: 'Sandbox worker returned a malformed response.',
          });
          return;
        }
        finish(d as SandboxResult);
      };

      worker.onerror = (ev: ErrorEvent) => {
        const raw = typeof ev.message === 'string' ? ev.message.trim() : '';
        const looksLikeLoadFailure =
          !raw || /failed to fetch|imported module|load failed|network|syntaxerror/i.test(raw);
        finish({
          ok: false,
          code: 'SANDBOX_THROW',
          message: looksLikeLoadFailure
            ? `Sandbox worker failed to load — if denovo.run was just updated, reload the page and re-run.${raw ? ` (${raw})` : ''}`
            : raw,
        });
      };

      worker.postMessage({ wasmModule, req });
    });
  }
}

export function createBrowserSandboxHost(): SandboxHost {
  return new BrowserSandboxHost();
}
