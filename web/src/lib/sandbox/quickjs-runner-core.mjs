// Host-agnostic QuickJS-WASM execution core (pure ESM so both Vite browser workers
// and Node `worker_threads` execute the exact same bytecode & interrupt logic).
// Enforces memory limit, stack limit, deterministic fuel ticks, soft wall-clock deadline,
// zero ambient authority, bounded console.log, and JSON-only string marshaling.

const utf8Encoder = new TextEncoder();

/** @param {string} str */
function utf8ByteLength(str) {
  return utf8Encoder.encode(str).byteLength;
}

/**
 * @param {string | undefined} stack
 * @param {number} headerLines
 * @returns {number | undefined}
 */
function extractLineNumber(stack, headerLines) {
  if (!stack) return undefined;
  const m = /user-script\.js:(\d+)/.exec(stack);
  if (!m) return undefined;
  const raw = Number(m[1]);
  if (!Number.isFinite(raw)) return undefined;
  return Math.max(1, raw - headerLines);
}

const MAX_ERROR_MESSAGE_CHARS = 500;

/** @param {string} str */
function clipErrorText(str) {
  if (typeof str !== 'string') return '';
  return str.length > MAX_ERROR_MESSAGE_CHARS ? `${str.slice(0, MAX_ERROR_MESSAGE_CHARS)}…` : str;
}

/**
 * Classify errors from trusted engine signals (`interruptReason`, native QuickJS error class),
 * NOT guest-controlled message substrings like `throw new Error("out of memory")`.
 * @param {string} name
 * @param {string} message
 * @param {'none' | 'fuel' | 'wall'} interruptReason
 * @returns {import('./types').SandboxErrorCode}
 */
function classifyQuickJsError(name, message, interruptReason) {
  if (interruptReason === 'fuel') return 'SANDBOX_FUEL';
  if (interruptReason === 'wall') return 'SANDBOX_WALL_TIMEOUT';
  const lowMsg = message.toLowerCase();
  const lowName = name.toLowerCase();
  if (lowName === 'syntaxerror') return 'SANDBOX_SYNTAX';
  // QuickJS throws InternalError (never plain Error) for OOM, stack overflow, and interrupts.
  if (lowName === 'internalerror') {
    if (
      lowMsg.includes('out of memory') ||
      lowMsg.includes('memory limit') ||
      lowMsg.includes('string too long') ||
      lowMsg.includes('invalid string length') ||
      lowMsg.includes('array buffer allocation failed')
    ) {
      return 'SANDBOX_MEMORY';
    }
    if (lowMsg.includes('stack overflow') || lowMsg.includes('maximum call stack')) {
      return 'SANDBOX_STACK';
    }
    if (lowMsg.includes('interrupted')) {
      return 'SANDBOX_FUEL';
    }
  }
  if (
    lowName === 'rangeerror' &&
    (lowMsg.includes('invalid array length') ||
      lowMsg.includes('invalid typed array length') ||
      lowMsg.includes('string too long') ||
      lowMsg.includes('invalid string length'))
  ) {
    return 'SANDBOX_MEMORY';
  }
  return 'SANDBOX_THROW';
}

/**
 * Safely extract bounded `name`, `message`, and `stack` via direct own/prototype string reads
 * WITHOUT `ctx.dump()` (which can double-dispose Promises or invoke unbounded toJSON walks).
 * @param {import('quickjs-emscripten-core').QuickJSContext} ctx
 * @param {import('quickjs-emscripten-core').QuickJSHandle} errHandle
 * @returns {{ name: string; message: string; stack?: string }}
 */
function readErrorDetails(ctx, errHandle) {
  /** @param {string} prop */
  const readStringProp = (prop) => {
    let h = null;
    try {
      h = ctx.getProp(errHandle, prop);
      if (ctx.typeof(h) === 'string') {
        return clipErrorText(ctx.getString(h));
      }
      return undefined;
    } catch {
      return undefined;
    } finally {
      if (h && h.alive) {
        try {
          h.dispose();
        } catch {
          /* ignore */
        }
      }
    }
  };

  try {
    const t = ctx.typeof(errHandle);
    if (t === 'string') {
      return { name: 'Error', message: clipErrorText(ctx.getString(errHandle)) };
    }
    if (t === 'object') {
      const name = readStringProp('name') || 'Error';
      const message = readStringProp('message') || 'Sandbox execution failed';
      const stack = readStringProp('stack');
      return { name, message, ...(stack ? { stack } : {}) };
    }
    return { name: 'Error', message: `Thrown ${t}` };
  } catch {
    return { name: 'Error', message: 'Sandbox execution failed' };
  }
}

/**
 * @param {import('quickjs-emscripten-core').QuickJSWASMModule} mod
 * @param {import('./types').SandboxRequest} req
 * @param {{ bioLibSource: string; preludeSource: string; wrappedCode: string; headerLines: number }} prepared
 * @returns {import('./types').SandboxResult}
 */
export function runInQuickJSCore(mod, req, prepared) {
  const { limits } = req;

  if (utf8ByteLength(req.code) > limits.maxScriptBytes) {
    return {
      ok: false,
      code: 'SANDBOX_SYNTAX',
      message: `Script exceeds maximum size of ${limits.maxScriptBytes} bytes.`,
    };
  }
  if (utf8ByteLength(req.inputJson) > limits.maxInputJsonBytes) {
    return {
      ok: false,
      code: 'SANDBOX_THROW',
      message: `Input payload exceeds maximum size of ${limits.maxInputJsonBytes} bytes.`,
    };
  }

  /** @type {string[]} */
  const logs = [];
  let fuelUsed = 0;
  let userPhaseActive = false;
  let startMs = 0;
  /** @type {'none' | 'fuel' | 'wall'} */
  let interruptReason = 'none';

  const rt = mod.newRuntime();
  /** @type {import('quickjs-emscripten-core').QuickJSContext | null} */
  let ctx = null;
  /** @type {import('quickjs-emscripten-core').QuickJSHandle | null} */
  let jsonStringifyHandle = null;

  try {
    rt.setMemoryLimit(limits.memoryLimitBytes);
    rt.setMaxStackSize(limits.maxStackBytes);
    rt.removeModuleLoader();

    rt.setInterruptHandler(() => {
      if (!userPhaseActive) return false;
      fuelUsed += 1;
      if (fuelUsed > limits.fuelTicks) {
        interruptReason = 'fuel';
        return true;
      }
      if (Date.now() - startMs > limits.softDeadlineMs) {
        interruptReason = 'wall';
        return true;
      }
      return false;
    });

    // Eval: true is required by Bellard QuickJS for ctx.evalCode(); prelude locks down globalThis.eval & Function.
    // Promise: true prevents a Bellard QuickJS C assertion in JS_FreeRuntime on dynamic import();
    // prelude locks down globalThis.Promise & Promise.prototype.*, and we reject any rt.hasPendingJob().
    ctx = rt.newContext({
      intrinsics: {
        BaseObjects: true,
        StringNormalize: true,
        RegExp: true,
        RegExpCompiler: true,
        JSON: true,
        MapSet: true,
        TypedArrays: true,
        Date: false,
        Eval: true,
        Proxy: false,
        Promise: true,
      },
    });

    const activeCtx = ctx;

    // Capture native JSON.stringify before user code runs
    const jsonObj = activeCtx.getProp(activeCtx.global, 'JSON');
    jsonStringifyHandle = activeCtx.getProp(jsonObj, 'stringify');
    jsonObj.dispose();

    // Only host callback: bounded string-only console.log sink
    const hostLogFn = activeCtx.newFunction('__denovoHostLog', (arg) => {
      if (logs.length >= limits.maxConsoleLines) return;
      const raw = activeCtx.typeof(arg) === 'string' ? activeCtx.getString(arg) : '';
      logs.push(raw.slice(0, limits.maxConsoleCharsPerLine));
    });
    activeCtx.setProp(activeCtx.global, '__denovoHostLog', hostLogFn);
    hostLogFn.dispose();

    // Inject raw input JSON string (parsed & deep-frozen inside guest by prelude)
    const inputHandle = activeCtx.newString(req.inputJson);
    activeCtx.setProp(activeCtx.global, '__denovoRawInputJson', inputHandle);
    inputHandle.dispose();

    // 1. Evaluate pure bio@1 helper library inside guest
    const bioRes = activeCtx.evalCode(prepared.bioLibSource, 'bio-lib.js');
    if (bioRes.error) {
      const err = readErrorDetails(activeCtx, bioRes.error);
      bioRes.error.dispose();
      return {
        ok: false,
        code: 'SANDBOX_THROW',
        message: `Sandbox helper initialization failed: ${err.message}`,
      };
    }
    bioRes.value.dispose();

    // 2. Evaluate deterministic lockdown prelude
    const preludeRes = activeCtx.evalCode(prepared.preludeSource, 'prelude.js');
    if (preludeRes.error) {
      const err = readErrorDetails(activeCtx, preludeRes.error);
      preludeRes.error.dispose();
      return {
        ok: false,
        code: 'SANDBOX_THROW',
        message: `Sandbox prelude initialization failed: ${err.message}`,
      };
    }
    preludeRes.value.dispose();

    // 3. Freeze JSON and fail-closed verify banned globals are truly locked down before user code runs
    const lockVerifyRes = activeCtx.evalCode(
      `Object.freeze(JSON);
      if (
        typeof globalThis.eval !== 'undefined' ||
        typeof globalThis.Function !== 'undefined' ||
        typeof globalThis.Promise !== 'undefined' ||
        typeof globalThis.Proxy !== 'undefined' ||
        typeof globalThis.SharedArrayBuffer !== 'undefined' ||
        typeof globalThis.Atomics !== 'undefined' ||
        typeof (function(){}).constructor !== 'undefined'
      ) {
        throw new Error('Sandbox lockdown post-condition failed');
      }`,
      'lockdown-verify.js',
    );
    if (lockVerifyRes.error) {
      const err = readErrorDetails(activeCtx, lockVerifyRes.error);
      if (lockVerifyRes.error.alive) lockVerifyRes.error.dispose();
      return {
        ok: false,
        code: 'SANDBOX_THROW',
        message: `Sandbox lockdown verification failed: ${err.message}`,
      };
    }
    if (lockVerifyRes.value.alive) lockVerifyRes.value.dispose();

    // 4. Execute user script under fuel + soft wall-clock deadline
    fuelUsed = 0;
    interruptReason = 'none';
    startMs = Date.now();
    userPhaseActive = true;

    const evalRes = activeCtx.evalCode(prepared.wrappedCode, 'user-script.js', {
      type: 'global',
      strict: true,
    });

    if (evalRes.error) {
      // Keep interrupt handler active while inspecting guest error object so looping getters cannot hang
      const err = readErrorDetails(activeCtx, evalRes.error);
      userPhaseActive = false;
      if (evalRes.error.alive) evalRes.error.dispose();
      const code = classifyQuickJsError(err.name, err.message, interruptReason);
      const line = extractLineNumber(err.stack, prepared.headerLines);
      const msg =
        code === 'SANDBOX_FUEL'
          ? `Script exceeded deterministic CPU fuel budget (${limits.fuelTicks} ticks).`
          : code === 'SANDBOX_WALL_TIMEOUT'
            ? `Script exceeded execution time limit (${limits.softDeadlineMs} ms).`
            : code === 'SANDBOX_MEMORY'
              ? `Script exceeded memory limit (${Math.round(limits.memoryLimitBytes / (1024 * 1024))} MiB).`
              : code === 'SANDBOX_STACK'
                ? 'Script exceeded maximum call stack depth.'
                : clipErrorText(`${err.name}: ${err.message}`);
      return {
        ok: false,
        code,
        message: msg,
        ...(line !== undefined ? { line } : {}),
        fuelUsed,
        logs,
      };
    }

    // Reject any deferred async/dynamic import jobs created during execution
    if (rt.hasPendingJob()) {
      userPhaseActive = false;
      if (evalRes.value.alive) evalRes.value.dispose();
      return {
        ok: false,
        code: 'SANDBOX_THROW',
        message: 'Async operations and dynamic import() are not supported in the sandbox.',
        fuelUsed,
        logs,
      };
    }

    // 5. Serialize return value inside guest under remaining fuel & memory caps
    const stringifyRes = activeCtx.callFunction(jsonStringifyHandle, activeCtx.undefined, evalRes.value);
    if (evalRes.value.alive) evalRes.value.dispose();

    if (stringifyRes.error) {
      const err = readErrorDetails(activeCtx, stringifyRes.error);
      userPhaseActive = false;
      if (stringifyRes.error.alive) stringifyRes.error.dispose();
      const code = classifyQuickJsError(err.name, err.message, interruptReason);
      const msg =
        code === 'SANDBOX_FUEL'
          ? `Script output serialization exceeded deterministic CPU fuel budget (${limits.fuelTicks} ticks).`
          : code === 'SANDBOX_WALL_TIMEOUT'
            ? `Script output serialization exceeded execution time limit (${limits.softDeadlineMs} ms).`
            : code === 'SANDBOX_MEMORY'
              ? `Script output serialization exceeded memory limit (${Math.round(limits.memoryLimitBytes / (1024 * 1024))} MiB).`
              : clipErrorText(`Output serialization failed (${err.name}: ${err.message})`);
      return {
        ok: false,
        code,
        message: msg,
        fuelUsed,
        logs,
      };
    }
    userPhaseActive = false;

    if (activeCtx.typeof(stringifyRes.value) !== 'string') {
      stringifyRes.value.dispose();
      return {
        ok: false,
        code: 'SANDBOX_THROW',
        message: 'Script must return a JSON-serializable object (returned undefined or non-serializable value).',
        fuelUsed,
        logs,
      };
    }

    const outputJson = activeCtx.getString(stringifyRes.value);
    stringifyRes.value.dispose();

    if (utf8ByteLength(outputJson) > limits.maxOutputJsonBytes) {
      return {
        ok: false,
        code: 'SANDBOX_OUTPUT_TOO_LARGE',
        message: `Script output exceeds maximum size of ${limits.maxOutputJsonBytes} bytes.`,
        fuelUsed,
        logs,
      };
    }

    return {
      ok: true,
      outputJson,
      fuelUsed,
      logs,
    };
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    const code = classifyQuickJsError('Error', msg, interruptReason);
    return {
      ok: false,
      code,
      message: msg,
      fuelUsed,
      logs,
    };
  } finally {
    userPhaseActive = false;
    try {
      jsonStringifyHandle?.dispose();
    } catch {
      /* best-effort cleanup */
    }
    try {
      ctx?.dispose();
    } catch {
      /* best-effort cleanup */
    }
    try {
      rt.dispose();
    } catch {
      /* best-effort cleanup */
    }
  }
}
