// Deterministic prelude evaluated inside QuickJS-WASM BEFORE user code runs.
// Locks down dynamic code execution / concurrency primitives, installs a frozen deterministic
// Date stub pinned to epoch 0, wires Math.random to bio.rng(seed), and deep-freezes globals.

export const USER_WRAPPER_HEADER_LINES = 2;

export function buildPreludeSource(seed: number): string {
  const safeSeed = (seed >>> 0);
  return `
(function initSandboxPrelude() {
  "use strict";

  function deepFreeze(obj, seen) {
    if (obj === null || (typeof obj !== "object" && typeof obj !== "function")) {
      return obj;
    }
    if (!seen) seen = new Set();
    if (seen.has(obj)) return obj;
    seen.add(obj);
    Object.freeze(obj);
    const keys = Object.getOwnPropertyNames(obj);
    for (let i = 0; i < keys.length; i++) {
      const k = keys[i];
      if (k === "caller" || k === "callee" || k === "arguments") continue;
      let val;
      try {
        val = obj[k];
      } catch {
        continue;
      }
      if (val && (typeof val === "object" || typeof val === "function")) {
        deepFreeze(val, seen);
      }
    }
    return obj;
  }

  function lockUndefined(obj, prop) {
    try {
      Object.defineProperty(obj, prop, {
        value: undefined,
        writable: false,
        enumerable: false,
        configurable: false,
      });
    } catch {
      // ignore if already non-configurable
    }
  }

  // 1. Seeded deterministic Math.random backed by bio.rng(seed)
  const seededRng = globalThis.bio.rng(${safeSeed});
  Object.defineProperty(Math, "random", {
    value: function random() { return seededRng.next(); },
    writable: false,
    enumerable: false,
    configurable: false,
  });

  // 2. Deterministic frozen Date stub pinned to epoch 0
  function DeterministicDate() {
    if (!(this instanceof DeterministicDate)) {
      return "Thu Jan 01 1970 00:00:00 GMT+0000 (UTC)";
    }
  }
  DeterministicDate.now = function now() { return 0; };
  DeterministicDate.parse = function parse() { return 0; };
  DeterministicDate.UTC = function UTC() { return 0; };
  DeterministicDate.prototype.getTime = function getTime() { return 0; };
  DeterministicDate.prototype.valueOf = function valueOf() { return 0; };
  DeterministicDate.prototype.toISOString = function toISOString() { return "1970-01-01T00:00:00.000Z"; };
  DeterministicDate.prototype.toString = function toString() { return "Thu Jan 01 1970 00:00:00 GMT+0000 (UTC)"; };
  deepFreeze(DeterministicDate);
  Object.defineProperty(globalThis, "Date", {
    value: DeterministicDate,
    writable: false,
    enumerable: false,
    configurable: false,
  });

  // 3. Parse and deep-freeze guest input from host-supplied JSON string
  const parsedInput = JSON.parse(globalThis.__denovoRawInputJson);
  delete globalThis.__denovoRawInputJson;
  deepFreeze(parsedInput);
  Object.defineProperty(globalThis, "input", {
    value: parsedInput,
    writable: false,
    enumerable: true,
    configurable: false,
  });

  // 4. Freeze bounded console shim (only host bridge is __denovoHostLog)
  const hostLog = globalThis.__denovoHostLog;
  delete globalThis.__denovoHostLog;
  const safeConsole = Object.freeze({
    log: function log() {
      const parts = [];
      let total = 0;
      for (let i = 0; i < arguments.length && total < 260; i++) {
        const a = arguments[i];
        let s;
        if (typeof a === "string") {
          s = a.slice(0, 260 - total);
        } else {
          try {
            s = String(JSON.stringify(a)).slice(0, 260 - total);
          } catch {
            s = String(a).slice(0, 260 - total);
          }
        }
        parts.push(s);
        total += s.length + 1;
      }
      hostLog(parts.join(" ").slice(0, 256));
    },
  });
  Object.defineProperty(globalThis, "console", {
    value: safeConsole,
    writable: false,
    enumerable: true,
    configurable: false,
  });

  // 5. Deep-freeze bio and Math
  deepFreeze(globalThis.bio);
  Object.defineProperty(globalThis, "bio", {
    value: globalThis.bio,
    writable: false,
    enumerable: true,
    configurable: false,
  });
  Object.freeze(Math);

  // 6. Lock down dynamic code execution, concurrency, and Promise constructors
  const fnProtos = [
    Object.getPrototypeOf(function () {}),
    Object.getPrototypeOf(function* () {}),
    Object.getPrototypeOf(async function () {}),
    Object.getPrototypeOf(async function* () {}),
  ];
  for (let i = 0; i < fnProtos.length; i++) {
    if (fnProtos[i]) lockUndefined(fnProtos[i], "constructor");
  }
  if (globalThis.Promise && globalThis.Promise.prototype) {
    lockUndefined(globalThis.Promise.prototype, "constructor");
    lockUndefined(globalThis.Promise.prototype, "then");
    lockUndefined(globalThis.Promise.prototype, "catch");
    lockUndefined(globalThis.Promise.prototype, "finally");
  }
  const bannedGlobals = [
    "eval",
    "Function",
    "SharedArrayBuffer",
    "Atomics",
    "Proxy",
    "Promise",
  ];
  for (let i = 0; i < bannedGlobals.length; i++) {
    lockUndefined(globalThis, bannedGlobals[i]);
  }
})();
`;
}

/**
 * Wrap user code as a strict function body so `return { ... }` works directly,
 * and JSON.stringify the result INSIDE the guest under fuel/memory limits.
 */
export function wrapUserScript(code: string): string {
  // Exact 2-line header before user code (matching USER_WRAPPER_HEADER_LINES = 2)
  return `(function __denovoUserScript(input, bio, console) {\n"use strict";\n${code}\n})(globalThis.input, globalThis.bio, globalThis.console);`;
}
