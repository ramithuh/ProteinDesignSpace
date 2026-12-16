// Resource and payload bounds for the QuickJS-WASM `code-transform` sandbox.
// Strictly relative-import-safe (zero host/UI dependencies).

export interface SandboxLimits {
  readonly maxScriptBytes: number;
  readonly maxScriptLines: number;
  readonly maxFlowInlineScriptBytes: number;
  readonly maxInputJsonBytes: number;
  readonly maxOutputJsonBytes: number;
  readonly memoryLimitBytes: number;
  readonly maxStackBytes: number;
  readonly fuelTicks: number;
  readonly softDeadlineMs: number;
  readonly hardKillMs: number;
  readonly maxConsoleLines: number;
  readonly maxConsoleCharsPerLine: number;
}

export const SANDBOX_LIMITS: SandboxLimits = Object.freeze({
  /** Maximum UTF-8 byte length of user script source. */
  maxScriptBytes: 16_384,
  /** Maximum line count of user script source. */
  maxScriptLines: 400,
  /** Maximum inline byte length in `?flow=` DSL (`code_b64`); above this emits `code_sha`. */
  maxFlowInlineScriptBytes: 2_048,
  /** Maximum UTF-8 byte length of serialized host-to-guest input JSON. */
  maxInputJsonBytes: 8 * 1024 * 1024,
  /** Maximum UTF-8 byte length of serialized guest-to-host output JSON. */
  maxOutputJsonBytes: 4 * 1024 * 1024,
  /** QuickJS heap allocation cap (`runtime.setMemoryLimit`). */
  memoryLimitBytes: 64 * 1024 * 1024,
  /** QuickJS call stack cap (`runtime.setMaxStackSize`). */
  maxStackBytes: 512 * 1024,
  /** Deterministic interrupt-handler tick budget for user code execution. */
  fuelTicks: 20_000,
  /** Soft wall-clock deadline (ms) checked inside the interrupt handler. */
  softDeadlineMs: 2_000,
  /** Hard external worker-termination watchdog (ms) covering non-interruptible hangs / ReDoS. */
  hardKillMs: 3_500,
  /** Maximum console.log lines retained per run. */
  maxConsoleLines: 64,
  /** Maximum characters retained per console.log line. */
  maxConsoleCharsPerLine: 256,
});
