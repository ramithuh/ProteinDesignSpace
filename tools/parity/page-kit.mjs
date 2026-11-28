// The `kit` handed to every adapter's `page(kit, args)` (browser) and `node(kit, args)` (Node).
// Isomorphic: served to the browser as /parity/page-kit.mjs, so no Node imports here.
import * as metrics from './metrics.mjs';

/**
 * @param {object} o
 * @param {string} o.model   manifest id; stamped on every row
 * @param {string[]} [o.filter] case-insensitive substrings; a case runs when any matches "condition precision"
 * @param {(line: string) => void} [o.log]
 */
export function createKit({ model, filter = [], log = (line) => console.log(line) }) {
  const rows = [];
  const needles = filter.map((f) => f.toLowerCase());

  const kit = {
    model,
    rows,
    metrics,
    log: (msg) => log(`[${model}] ${msg}`),

    /** Honour `--filter`: adapters call this before doing the work of a case. */
    want(condition, precision = '') {
      if (needles.length === 0) return true;
      const hay = `${condition} ${precision}`.toLowerCase();
      return needles.some((n) => hay.includes(n));
    },

    /**
     * Record one comparison. Give `actual` + `expected` (metrics are computed here) and/or precomputed
     * `metrics`; `thresholds` are mandatory — a row that asserts nothing is a FAIL, never a PASS.
     */
    record({ condition, precision = '—', backend = 'webgpu', oracle = 'pytorch', actual, expected, thresholds, ms, note, coords, mask, classes, rowMask, bits, metrics: extra }) {
      let m = {};
      let failures = [];
      try {
        if (actual !== undefined || expected !== undefined) {
          if (actual == null || expected == null) throw new Error('record() needs both actual and expected');
          m = metrics.compare(actual, expected, { coords, mask, classes, rowMask, bits });
        }
        Object.assign(m, extra ?? {});
        failures = metrics.gate(m, thresholds).failures;
      } catch (e) {
        failures = [`metric error: ${e?.message ?? e}`];
      }
      const row = { model, condition, precision, backend, oracle, metrics: m, thresholds: thresholds ?? {}, status: failures.length ? 'FAIL' : 'PASS', failures, ms, note };
      rows.push(row);
      log(`[${model}] ${row.status} ${condition} ${precision} ${Object.entries(m).filter(([k]) => thresholds && k in thresholds).map(([k, v]) => `${k}=${metrics.fmt(v)}`).join(' ')}${failures.length ? ` ✗ ${failures.join('; ')}` : ''}`);
      return row;
    },

    /** An explicit, visible SKIP (missing fixture, unsupported GPU feature, …). Never counts as PASS. */
    skip({ condition, precision = '—', reason }) {
      const row = { model, condition, precision, status: 'SKIP', note: reason, metrics: {}, thresholds: {}, failures: [] };
      rows.push(row);
      log(`[${model}] SKIP ${condition} ${precision}: ${reason}`);
      return row;
    },

    /** A failure not tied to a metric (crash, validation error, contract violation). */
    fail({ condition, precision = '—', backend, oracle, reason, ms }) {
      const row = { model, condition, precision, backend, oracle, status: 'FAIL', metrics: {}, thresholds: {}, failures: [reason], ms };
      rows.push(row);
      log(`[${model}] FAIL ${condition} ${precision}: ${reason}`);
      return row;
    },

    async timed(fn) {
      const t0 = performance.now();
      const value = await fn();
      return [value, performance.now() - t0];
    },
  };
  return kit;
}

/** Browser-only extras: fetch helpers and WebGPU device creation on the already-validated adapter. */
export function createPageKit(options) {
  const kit = createKit(options);

  async function get(url) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`GET ${url}: HTTP ${res.status}`);
    return res;
  }
  kit.fetchJson = async (url) => (await get(url)).json();
  kit.fetchText = async (url) => (await get(url)).text();
  kit.fetchBytes = async (url) => new Uint8Array(await (await get(url)).arrayBuffer());
  kit.fetchBuffer = async (url) => (await get(url)).arrayBuffer();
  kit.exists = async (url) => (await fetch(url, { method: 'HEAD' })).ok;

  /** Typed view over a fetched .bin: kit.fetchArray(url, Float32Array, byteOffset?, length?) */
  kit.fetchArray = async (url, Ctor = Float32Array, byteOffset = 0, length = undefined) => {
    const buf = await kit.fetchBuffer(url);
    return new Ctor(buf, byteOffset, length ?? Math.floor((buf.byteLength - byteOffset) / Ctor.BYTES_PER_ELEMENT));
  };

  kit.adapterInfo = options.adapterInfo ?? null;
  kit.hasF16 = () => Boolean(kit.adapterInfo?.features?.includes('shader-f16'));

  /**
   * A GPUDevice on the real adapter with the adapter's full storage/buffer limits.
   *   f16: true  → require shader-f16 (throws when the adapter lacks it)
   *   f16: false → do NOT enable shader-f16 (exercises the engine's f32 shader path)
   *   f16: 'auto' (default) → enable it when available
   * uncapturederror is reported through console.error by the hook the harness injects into every
   * realm, which the Node side turns into a FAIL.
   */
  kit.requestDevice = async ({ f16 = 'auto', features = [], limits = {} } = {}) => {
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error('navigator.gpu.requestAdapter() returned null');
    const requiredFeatures = [...features];
    if (f16 === true && !adapter.features.has('shader-f16')) throw new Error('adapter lacks shader-f16');
    if ((f16 === true || f16 === 'auto') && adapter.features.has('shader-f16')) requiredFeatures.push('shader-f16');
    const requiredLimits = {};
    for (const k of ['maxStorageBufferBindingSize', 'maxBufferSize', 'maxComputeWorkgroupsPerDimension', 'maxStorageBuffersPerShaderStage', 'maxComputeInvocationsPerWorkgroup', 'maxComputeWorkgroupStorageSize', 'maxBindGroups', 'maxUniformBufferBindingSize']) {
      if (adapter.limits[k] !== undefined) requiredLimits[k] = adapter.limits[k];
    }
    Object.assign(requiredLimits, limits);
    const device = await adapter.requestDevice({ requiredFeatures: [...new Set(requiredFeatures)], requiredLimits });
    device.__parityAdapter = adapter;
    return device;
  };
  return kit;
}

/** Entry point evaluated by webgpu-browser.mjs inside the page. */
export async function runAdapterPage({ adapterUrl, model, args, filter, adapterInfo }) {
  const kit = createPageKit({ model, filter, adapterInfo });
  globalThis.__parityRows = kit.rows;
  const mod = await import(adapterUrl);
  if (typeof mod.page !== 'function') throw new Error(`${adapterUrl} does not export page(kit, args)`);
  await mod.page(kit, args);
  return kit.rows;
}
