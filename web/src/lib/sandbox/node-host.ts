// Node/Vitest SandboxHost backed by isolated `node:worker_threads` with identical
// hardKillMs worker.terminate() watchdog and AbortSignal handling.
// Never imported in browser bundles (tests & Node CLI tools only).

import { Worker } from 'node:worker_threads';
import { fileURLToPath } from 'node:url';
import { prepareSandboxSources } from './quickjs-runner';
import type { SandboxHost, SandboxRequest, SandboxResult } from './types';

const WORKER_FILE_PATH = fileURLToPath(new URL('./node-sandbox.worker.mjs', import.meta.url));

export class NodeSandboxHost implements SandboxHost {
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

    const prepared = prepareSandboxSources(req);

    return await new Promise<SandboxResult>((resolve) => {
      let settled = false;
      const worker = new Worker(WORKER_FILE_PATH, {
        workerData: { req, prepared },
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
        void worker.terminate().catch(() => {});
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

      worker.once('message', (msg: SandboxResult) => {
        finish(msg);
      });

      worker.once('error', (err: Error) => {
        finish({
          ok: false,
          code: 'SANDBOX_THROW',
          message: err.message || 'Node sandbox worker crashed.',
        });
      });

      worker.once('exit', (code) => {
        if (!settled) {
          finish({
            ok: false,
            code: 'SANDBOX_KILLED',
            message: `Node sandbox worker exited unexpectedly (code ${code}).`,
          });
        }
      });
    });
  }
}

export function createNodeSandboxHost(): SandboxHost {
  return new NodeSandboxHost();
}
