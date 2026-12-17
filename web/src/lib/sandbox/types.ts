// Shared types for the capability-secure WASM `code-transform` sandbox.
// Language-neutral JSON-in / JSON-out contract so future runtimes plug into the same host boundary.

import type { SandboxLimits } from './limits';

export type SandboxRuntimeId =
  | 'quickjs-v1'
  | 'quickjs-ng-v1'
  | 'micropython-v1'
  | 'pyodide-v1';

export const QUICKJS_RUNTIME_ID: SandboxRuntimeId = 'quickjs-v1';
export const QUICKJS_RUNTIME_PACKAGE = '@jitl/quickjs-wasmfile-release-sync@0.32.0';

export type CodeTransformMode =
  | 'filter-sequences'
  | 'transform-sequences'
  | 'filter-folds'
  | 'filter-metrics'
  | 'score-residues'
  | 'assay';

export interface SandboxRequest {
  runtime: SandboxRuntimeId;
  code: string;
  /** Host-built allow-listed JSON projection; the guest only ever sees this parsed & frozen. */
  inputJson: string;
  /** Deterministic unsigned 32-bit PRNG seed. */
  seed: number;
  limits: SandboxLimits;
}

export type SandboxErrorCode =
  | 'SANDBOX_SYNTAX'
  | 'SANDBOX_THROW'
  | 'SANDBOX_FUEL'
  | 'SANDBOX_WALL_TIMEOUT'
  | 'SANDBOX_MEMORY'
  | 'SANDBOX_STACK'
  | 'SANDBOX_OUTPUT_TOO_LARGE'
  | 'SANDBOX_KILLED';

export type SandboxResult =
  | {
      ok: true;
      outputJson: string;
      fuelUsed: number;
      logs: string[];
    }
  | {
      ok: false;
      code: SandboxErrorCode;
      message: string;
      line?: number;
      fuelUsed?: number;
      logs?: string[];
    };

export interface SandboxHost {
  run(req: SandboxRequest, signal?: AbortSignal): Promise<SandboxResult>;
}
