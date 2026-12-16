// Typed wrapper around the host-agnostic QuickJS-WASM execution core.

import type { QuickJSWASMModule } from 'quickjs-emscripten-core';
import { BIO_LIB_SOURCE } from './bio-lib.source';
import { buildPreludeSource, USER_WRAPPER_HEADER_LINES, wrapUserScript } from './prelude';
import { runInQuickJSCore } from './quickjs-runner-core.mjs';
import type { SandboxRequest, SandboxResult } from './types';

export interface PreparedSandboxSources {
  bioLibSource: string;
  preludeSource: string;
  wrappedCode: string;
  headerLines: number;
}

export function prepareSandboxSources(req: SandboxRequest): PreparedSandboxSources {
  return {
    bioLibSource: BIO_LIB_SOURCE,
    preludeSource: buildPreludeSource(req.seed),
    wrappedCode: wrapUserScript(req.code),
    headerLines: USER_WRAPPER_HEADER_LINES,
  };
}

export function runInQuickJS(mod: QuickJSWASMModule, req: SandboxRequest): SandboxResult {
  return runInQuickJSCore(mod, req, prepareSandboxSources(req));
}
