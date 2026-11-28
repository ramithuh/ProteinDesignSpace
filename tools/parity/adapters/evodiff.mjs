// EvoDiff OA_DM_38M parity: the vendored WebGPU ByteNet (web/static/vendor/evodiff) against the frozen
// PyTorch oracles of denovo-webgpu-models/models/evodiff (tools/dump_oracle.py: the unmodified pinned
// upstream ByteNetLMTime with the exported bundle of each precision reloaded into it).
//   A  forward logits + all 20 intermediates (embedding, projection, 16 blocks, final norm, logits) on
//      five sequences, including the padding-mask path and an L=257 case that reaches the ±2·128 taps;
//   B  unconditional order-agnostic generation (L=24, frozen order + uniforms): per-step logits and the
//      exact sampled tokens;
//   C  scaffold / inpaint ("####ACDE####"), both as the plugin sends it (a '#' template) and with
//      explicit maskPositions.
// Engines are built the way evodiff.worker.ts does (createEvoDiffEngine({ baseUrl, precision, cache:
// 'none', device, useF16: device has shader-f16, read })). Only the FP16 convolution shader has a
// distinct shader-f16 path, so fp16 also runs on a device without shader-f16. The plugin's CPU
// fallback (cpu/index.js) is anchored to the same oracle on the short cases.
//
// Isomorphic file: served to the page as /parity/adapters/evodiff.mjs — no Node imports.

const PRECISIONS = ['fp32', 'fp16', 'int8'];
// models/evodiff/test/parity.js `parity()`: relRMS < 1e-4 at every precision (each oracle was dumped
// from that precision's own bundle), sampled sequences/tokens exact.
const REL_RMS = 1e-4;
const VOCAB = 31;
// CPU-JS is ~1 s per residue-forward at width 1024; anchor it on the short cases only.
const CPU_FORWARD_CASES = ['gfp', 'padding_mask'];

export function plan(env) {
  const root = env.join(env.siblingsRoot, 'denovo-webgpu-models/models/evodiff');
  const dump = `in ${root}: .venv/bin/python tools/dump_oracle.py`;
  const weights = {};
  for (const p of PRECISIONS) {
    const manifest = env.join(root, 'weights/oa_dm_38m', p, 'manifest.json');
    weights[p] = { manifest, present: env.exists(manifest) };
  }
  return {
    // `weights` is a symlink into the /home/ruh/flame SSHFS archive: mounted, never traversed.
    mounts: { '/evodiff/': root },
    requires: PRECISIONS.flatMap((p) => [
      { path: env.join(root, `fixtures/oracle_${p}.json`), hint: dump },
      { path: env.join(root, `.cache/fixtures/${p}.bin`), hint: dump },
    ]),
    args: { weights, exportHint: `in ${root}: .venv/bin/python tools/export_evodiff.py (or remount /home/ruh/flame)` },
    timeoutMs: 20 * 60_000,
  };
}

/** Worst relRMS / maxAbs over a set of (actual, expected) pairs; NaN/Inf are counted, not hidden. */
function worst(kit, pairs) {
  const out = { relRMS: 0, maxAbs: 0, nanInfCount: 0, n: 0 };
  for (const [actual, expected] of pairs) {
    if (actual.length !== expected.length) throw new Error(`length mismatch (actual ${actual.length} vs expected ${expected.length})`);
    out.nanInfCount += kit.metrics.nanInfCount(actual) + kit.metrics.nanInfCount(expected);
    out.relRMS = Math.max(out.relRMS, kit.metrics.relRMS(actual, expected));
    out.maxAbs = Math.max(out.maxAbs, kit.metrics.maxAbs(actual, expected));
    out.n += actual.length;
  }
  return out;
}

const mismatches = (a, b) => {
  let n = Math.abs(a.length - b.length);
  for (let i = 0; i < Math.min(a.length, b.length); i++) if (a[i] !== b[i]) n++;
  return n;
};

export async function page(kit, args) {
  const gpuMod = await import('/vendor/evodiff/webgpu/index.js');
  const cpuMod = await import('/vendor/evodiff/cpu/index.js');
  const baseUrl = `${location.origin}/evodiff/weights/oa_dm_38m`;

  const f16Device = kit.hasF16() ? await kit.requestDevice({ f16: true }) : null;
  const plainDevice = await kit.requestDevice({ f16: false });

  for (const precision of PRECISIONS) {
    if (!kit.want('', precision)) continue;
    if (!args.weights[precision].present) {
      kit.skip({ condition: '(all)', precision, reason: `missing weights: ${args.weights[precision].manifest} — ${args.exportHint}` });
      continue;
    }
    const meta = await kit.fetchJson(`/evodiff/fixtures/oracle_${precision}.json`);
    const blob = await kit.fetchBuffer(`/evodiff/${meta.binary.file}`);
    if (blob.byteLength !== meta.binary.byteLength) throw new Error(`oracle ${meta.binary.file}: ${blob.byteLength} bytes, manifest says ${meta.binary.byteLength}`);
    const tensor = (name) => {
      const r = meta.binary.tensors[name];
      if (!r) throw new Error(`oracle_${precision}: missing tensor ${name}`);
      return new Float32Array(blob, r.offset, r.byteLength / 4);
    };

    // Each shard crosses SSHFS once per precision; every engine of this precision reads from here
    // (the engine still verifies size + sha256 of every shard against the manifest).
    const fetched = new Map();
    const read = (url) => {
      if (!fetched.has(url)) fetched.set(url, kit.fetchBuffer(url));
      return fetched.get(url);
    };

    /** The cases of models/evodiff/test/parity.js `checkEngine`, one row each. */
    async function check(engine, label, backend, { forwardCases = null, generation = ['B', 'C'] } = {}) {
      const tag = (s) => `${s} · ${label}`;
      const tol = { relRMS: REL_RMS };
      for (const c of meta.A) {
        if (forwardCases && !forwardCases.includes(c.name)) continue;
        if (!kit.want(tag(`forward ${c.name}`), precision)) continue;
        const [out, ms] = await kit.timed(() => engine.forward(c.sequence, { returnIntermediates: true, inputMask: c.inputMask ?? undefined }));
        const name = `forward ${c.name} (L=${c.sequence.length}${c.inputMask ? ', padding mask' : ''})`;
        kit.record({ condition: tag(`${name} · logits`), precision, backend, actual: out.logits, expected: tensor(c.trace.logits), thresholds: tol, classes: VOCAB, ms });
        const layers = Object.entries(c.trace).filter(([k]) => k !== 'logits');
        kit.record({ condition: tag(`${name} · worst of ${layers.length} intermediates`), precision, backend, metrics: worst(kit, layers.map(([k, key]) => [out.intermediates[k], tensor(key)])), thresholds: tol });
      }

      const sample = async (name, c, input) => {
        if (!kit.want(tag(name), precision)) return;
        const [out, ms] = await kit.timed(() => engine.generate({ ...input, order: c.order, uniforms: c.uniforms }));
        const m = worst(kit, out.steps.map((s, i) => [s.logits, tensor(c.steps[i].logits)]));
        m.tokenMismatches = mismatches(Array.from(out.tokens), c.tokens) + (out.sequence === c.sequence ? 0 : 1);
        m.stepMismatches = mismatches(out.steps.map((s) => `${s.position}:${s.token}`), c.steps.map((s) => `${s.position}:${s.token}`));
        kit.record({ condition: tag(`${name} (L=${c.tokens.length}, ${c.order.length} steps) · step logits + tokens`), precision, backend, metrics: m, thresholds: { ...tol, tokenMismatches: 0, stepMismatches: 0 }, ms, note: out.sequence });
      };
      if (generation.includes('B')) await sample('unconditional generation', meta.B, { length: meta.B.initialSequence.length });
      if (generation.includes('C')) {
        // The plugin's infill call: a '#' template, optionally with explicit (0-based) mask positions.
        await sample('scaffold/inpaint · # template', meta.C, { fixedSequence: meta.C.initialSequence });
        await sample('scaffold/inpaint · maskPositions', meta.C, { fixedSequence: meta.C.initialSequence.replaceAll('#', 'X'), maskPositions: meta.C.order });
      }
    }

    // fp16 is the only bundle whose convolution shader depends on shader-f16.
    const variants = [];
    if (f16Device) variants.push({ label: 'shader-f16 on', device: f16Device });
    else kit.skip({ condition: 'all cases · shader-f16 on', precision, reason: 'adapter lacks shader-f16' });
    if (precision === 'fp16' || !f16Device) variants.push({ label: 'shader-f16 off', device: plainDevice });

    for (const { label, device } of variants) {
      if (!kit.want(label, precision)) continue;
      const engine = await gpuMod.createEvoDiffEngine({ baseUrl, precision, cache: 'none', device, useF16: device.features.has('shader-f16'), read });
      try {
        await check(engine, label, 'webgpu');
      } finally {
        engine.destroy();
      }
    }

    if (kit.want('cpu-js', precision)) {
      const cpu = await cpuMod.createEvoDiffCPU({ baseUrl, precision, cache: 'none', read });
      try {
        await check(cpu, 'cpu-js', 'cpu-js', { forwardCases: CPU_FORWARD_CASES, generation: ['C'] });
      } finally {
        cpu.destroy();
      }
    }
    fetched.clear();
  }
  f16Device?.destroy();
  plainDevice.destroy();
}
