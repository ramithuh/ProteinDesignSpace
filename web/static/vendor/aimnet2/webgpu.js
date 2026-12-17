/**
 * WebGPU engine for AIMNet2 (wB97M-D3): float32 WGSL forward pass, long-range Coulomb and
 * a hand-coded reverse pass (analytic forces), with DFT-D3 in float64 on the CPU.
 *
 * Execution model
 *   - Each ensemble member's float32 tensors live in one read-only storage buffer `W`.
 *   - Every activation, gradient and result lives in one float32 "arena" buffer `A`, laid
 *     out per atom count N by `buildPlan`; pair quantities live in the pair table `P`
 *     (24 floats per ordered pair, see shaders/common.wgsl).
 *   - An evaluation is a fixed list of compute dispatches (30 forward, 26 reverse per member).
 *     All members are encoded into ONE command buffer; each member's result block
 *     [e_atom (N) | coulomb_atom (N) | charges (N) | forces (3N)] is copied into one staging
 *     buffer, so an evaluation costs one `queue.submit` and one `mapAsync`.
 *   - While the GPU works, the CPU computes DFT-D3. Per-atom energies come back as float32
 *     and are summed in float64 together with the float64 self-atomic energies.
 *
 * The reverse pass mirrors src/cpu.js (the readable reference) step by step.
 */
import { KC } from "./constants.js";
import { computeD3 } from "./d3.js";
import { ARCH, aggregateMembers, buildModel, memberResult, normalizeInput, resolveMembers } from "./common.js";
import { SHADERS } from "./shaders/index.js";

const UNIFORM_STRIDE = 256; // bytes per dispatch parameter block (minUniformBufferOffsetAlignment)
const PAIR_STRIDE = 24; // floats per ordered pair; must match shaders/common.wgsl
const MAX_CACHED_SIZES = 4;
const SHADER_NAMES = Object.keys(SHADERS).filter((name) => name !== "common");

const { AFV, CONV_A, IN0, IN1, OUT01, NSHIFTS: NG, NCOMB: NH, NFEATURE: NA } = ARCH;
const QCOL = AFV + CONV_A; // 704: charge column of the pass 1 / 2 inputs
const NT = NA * NG * 4; // 1024 floats of T per atom (feature convolution)
const NV = NA * NH * 3; // 576 floats of V per atom

// ---------------------------------------------------------------------------
// Per-N plan: arena layout + dispatch list
// ---------------------------------------------------------------------------

/**
 * Lay out the arena for N atoms and list every dispatch with its parameters.
 * Pure function of (model tensor offsets, N); exported for tests and tooling.
 *
 * @returns {{ N, arenaFloats, pairFloats, header, res, forward: object[], reverse: object[] }}
 *   each dispatch is `{ shader, params: number[] (u32, in WGSL struct order), groups: [x, y, z] }`
 */
export function buildPlan(model, N) {
  let top = 0;
  const alloc = (floats) => {
    const off = top;
    top += floats;
    return off;
  };
  const cols = (n) => Math.ceil(n / 64);

  // Header written by the CPU on every evaluation: coordinates, atomic numbers, total charge.
  const X = alloc(3 * N);
  const ZNUM = alloc(N);
  const CHARGE = alloc(1);
  const header = { offset: X, floats: 4 * N + 1 };
  // Result block read back by the CPU.
  const RES = alloc(6 * N);
  const res = { offset: RES, eAtom: 0, coulomb: N, charges: 2 * N, forces: 3 * N, floats: 6 * N };

  const IN = [alloc(IN0 * N), alloc(IN1 * N), alloc(IN1 * N)];
  const inStride = [IN0, IN1, IN1];
  const T = [alloc(NT * N), alloc(NT * N), alloc(NT * N)];
  const V = [alloc(NV * N), alloc(NV * N), alloc(NV * N)];
  const TQ = [0, alloc(NG * 4 * N), alloc(NG * 4 * N)];
  const VQ = [0, alloc(NH * 3 * N), alloc(NH * 3 * N)];
  const SC = [alloc(2), alloc(2)]; // (F, dQ) of the two charge equilibrations
  const WQ = alloc(N);
  const GQ = alloc(N);
  const GQU = alloc(N);
  const GA = alloc(AFV * N);
  const scratch = [alloc(IN1 * N), alloc(IN1 * N)]; // gradient ping-pong

  // MLP activations. zs[l] / hs[l] are the pre-/post-activation rows of layer l.
  const mlps = [...model.mlps, model.emlp].map((mlp, k) => {
    const L = mlp.layers.length;
    const zs = [];
    const hs = [];
    mlp.layers.forEach((layer, l) => {
      const act = l < L - 1 || mlp.finalAct;
      const isAtomEnergy = k === 3 && l === L - 1;
      zs.push(isAtomEnergy ? RES + res.eAtom : alloc(layer.nout * N));
      hs.push(act ? alloc(layer.nout * N) : -1);
    });
    return { mlp, L, zs, hs, out: mlp.finalAct ? hs[L - 1] : zs[L - 1] };
  });

  const W = model.offsets;
  const forward = [];
  const reverse = [];
  const fwd = (shader, params, groups) => forward.push({ shader, params, groups });
  const bwd = (shader, params, groups) => reverse.push({ shader, params, groups });

  const convForward = (p) => {
    fwd("conv_t", [N, AFV, IN[p], inStride[p], 1, T[p], IN[p] + AFV, inStride[p]], [cols(AFV), N, 1]);
    fwd("conv_v", [N, NA, T[p], V[p], W.aghA, IN[p] + 2 * AFV, inStride[p]], [cols(NA * NH), N, 1]);
    if (p > 0) {
      fwd("conv_t", [N, NG, IN[p] + QCOL, inStride[p], 0, TQ[p], IN[p] + QCOL + 1, inStride[p]], [1, N, 1]);
      fwd("conv_v", [N, 1, TQ[p], VQ[p], W.aghQ, IN[p] + QCOL + 1 + NG, inStride[p]], [1, N, 1]);
    }
  };
  const mlpForward = (k, xOff) => {
    const { mlp, L, zs, hs } = mlps[k];
    let x = xOff;
    mlp.layers.forEach((layer, l) => {
      const act = l < L - 1 || mlp.finalAct;
      fwd("gemm", [N, layer.nin, layer.nout, x, layer.wOffset, layer.bOffset, zs[l], act ? hs[l] : 0, act ? 1 : 0], [cols(layer.nout), N, 1]);
      x = act ? hs[l] : zs[l];
    });
  };

  // ---- forward ----
  fwd("embed", [N, ZNUM, W.afv, IN[0], IN0], [cols(AFV), N, 1]);
  fwd("pair", [N, X, W.rc, W.eta, W.shifts], [Math.ceil(N / 8), Math.ceil(N / 8), 1]);
  convForward(0);
  mlpForward(0, IN[0]);
  fwd("nse", [N, mlps[0].out, OUT01, 0, 0, 0, IN[1] + QCOL, IN1, SC[0], CHARGE, 0, 0], [1, 1, 1]);
  fwd("feat_update", [N, IN[0], IN0, mlps[0].out, OUT01, IN[1], IN1], [cols(AFV), N, 1]);
  convForward(1);
  mlpForward(1, IN[1]);
  fwd("nse", [N, mlps[1].out, OUT01, IN[1] + QCOL, IN1, 1, IN[2] + QCOL, IN1, SC[1], CHARGE, RES + res.charges, 1], [1, 1, 1]);
  fwd("feat_update", [N, IN[1], IN1, mlps[1].out, OUT01, IN[2], IN1], [cols(AFV), N, 1]);
  convForward(2);
  mlpForward(2, IN[2]);
  mlpForward(3, mlps[2].out);
  fwd("coulomb", [N, IN[2] + QCOL, IN1, W.rcCoul, WQ, RES + res.coulomb], [cols(N), 1, 1]);

  // ---- reverse ----
  // `g` is the region holding the gradient with respect to the pre-activations of the layer
  // about to be reversed; results ping-pong between the two scratch regions.
  let g = -1;
  let side = 0;
  /**
   * Reverse MLP k. `below` is the pre-activation region of the activated layer that feeds
   * this MLP's input (or -1 when the input is a pass input, whose gradient is wanted raw).
   */
  const mlpReverse = (k, below, seed = false) => {
    const { mlp, L, zs } = mlps[k];
    for (let l = L - 1; l >= 0; l--) {
      const layer = mlp.layers[l];
      const zPrev = l > 0 ? zs[l - 1] : below;
      const out = scratch[side];
      const isSeed = seed && l === L - 1;
      bwd("gemm_t", [N, layer.nin, layer.nout, isSeed ? 0 : g, layer.wOffset, out, zPrev < 0 ? 0 : zPrev, zPrev < 0 ? 0 : 1, isSeed ? 1 : 0], [cols(layer.nin), N, 1]);
      g = out;
      side = 1 - side;
    }
  };
  /** Reverse the convolutions of pass p (gradient of the pass input is in `g`). */
  const convReverse = (p) => {
    bwd("conv_v_bwd", [N, NA, g, inStride[p], AFV, 2 * AFV, V[p], W.aghA, T[p]], [cols(AFV), N, 1]);
    if (p === 0) return; // the embedding does not depend on the coordinates
    bwd("conv_v_bwd", [N, 1, g, IN1, QCOL + 1, QCOL + 1 + NG, VQ[p], W.aghQ, TQ[p]], [1, N, 1]);
    // Gradient of the output [q, f, delta a] of MLP p-1, assembled in the other scratch region.
    const prev = mlps[p - 1];
    const act = prev.mlp.finalAct ? 1 : 0;
    const zOut = prev.zs[prev.L - 1];
    const gz = scratch[side];
    bwd("conv_f_bwd", [N, T[p], g, IN1, GA, p === 2 ? 0 : 1, gz, OUT01, zOut, act], [cols(AFV), N, 1]);
    bwd("convq_f_bwd", [N, TQ[p], g, IN1, QCOL, p === 2 ? WQ : GQU, p === 2 ? 1 : 0, GQ], [cols(N), 1, 1]);
    bwd("nse_bwd", [N, GQ, prev.out, OUT01, SC[p - 1], GQU, gz, zOut, act], [cols(N), 1, 1]);
    g = gz;
    side = 1 - side;
  };

  mlpReverse(3, mlps[2].zs[mlps[2].L - 1], true); // dE/d aim, times GELU' of MLP 2's output
  mlpReverse(2, -1);
  convReverse(2);
  mlpReverse(1, -1);
  convReverse(1);
  mlpReverse(0, -1);
  convReverse(0);
  bwd("pair_grad", [N, W.rc, W.eta, W.shifts, W.rcCoul, T[0], T[1], T[2], TQ[1], TQ[2], IN[0], IN0, IN[1], IN[2], IN1, QCOL], [Math.ceil(N / 8), Math.ceil(N / 8), 1]);
  bwd("force_sum", [N, RES + res.forces], [cols(N), 1, 1]);

  return { N, arenaFloats: top, pairFloats: PAIR_STRIDE * N * N, header, res, forward, reverse };
}

// ---------------------------------------------------------------------------
// Device
// ---------------------------------------------------------------------------

const SOFTWARE_RE = /swiftshader|llvmpipe|lavapipe|software|basic render/i;

function describeAdapter(adapter, info) {
  const isFallbackAdapter = info?.isFallbackAdapter ?? adapter?.isFallbackAdapter ?? null;
  return {
    vendor: info?.vendor ?? "",
    architecture: info?.architecture ?? "",
    device: info?.device ?? "",
    description: info?.description ?? "",
    isFallbackAdapter,
  };
}

function isSoftware(info) {
  return info.isFallbackAdapter === true || SOFTWARE_RE.test(`${info.vendor} ${info.architecture} ${info.device} ${info.description}`);
}

async function acquireDevice(requireHardware) {
  const gpu = globalThis.navigator?.gpu;
  if (!gpu) throw new Error("WebGPU is not available (navigator.gpu is undefined); use the CPU engine or a WebGPU-enabled browser");
  const adapter =
    (await gpu.requestAdapter({ powerPreference: "high-performance" })) ??
    (await gpu.requestAdapter());
  if (!adapter) throw new Error("WebGPU: no adapter available");
  const info = describeAdapter(adapter, adapter.info ?? (adapter.requestAdapterInfo ? await adapter.requestAdapterInfo() : null));
  if (requireHardware && isSoftware(info)) {
    throw new Error(
      `WebGPU: only a software adapter is available (${info.vendor} ${info.description || info.architecture}); ` +
        "refusing to run AIMNet2 on it. Pass { requireHardware: false } to allow it, or use the CPU engine.",
    );
  }
  const device = await adapter.requestDevice({
    requiredLimits: {
      maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
      maxBufferSize: adapter.limits.maxBufferSize,
    },
  });
  return { device, info };
}

// ---------------------------------------------------------------------------
// Engine
// ---------------------------------------------------------------------------

/**
 * Create the WebGPU AIMNet2 engine.
 *
 * @param {object} weights result of `loadWeights`
 * @param {object} [options]
 * @param {GPUDevice} [options.device] use this device instead of requesting one (it is then
 *   not destroyed by `engine.destroy()`)
 * @param {boolean} [options.requireHardware=true] fail when only a software (fallback) adapter exists
 * @returns {Promise<object>} engine: `{ backend: "webgpu", adapterInfo, evaluate, energy, energyForces,
 *   memoryUsage, destroy }`; `evaluate` takes and returns the same objects as the CPU engine.
 */
export async function createAimnet2WebGPU(weights, { device: userDevice, requireHardware = true } = {}) {
  if (!weights || !weights.members || weights.members.size === 0) throw new Error("createAimnet2WebGPU: no member weights loaded");
  const models = new Map();
  for (const [index, member] of weights.members) models.set(index, buildModel(member));
  // One dispatch plan serves every member, so the float32 tensor layout must be identical.
  const layoutOf = (m) => JSON.stringify([m.offsets, m.f32Bytes, [...m.mlps, m.emlp].map((p) => p.layers.map((l) => [l.wOffset, l.bOffset]))]);
  const [firstModel] = models.values();
  for (const model of models.values()) {
    if (layoutOf(model) !== layoutOf(firstModel)) throw new Error(`createAimnet2WebGPU: member ${model.index} has a different tensor layout than member ${firstModel.index}`);
  }

  let device;
  let adapterInfo;
  if (userDevice) {
    device = userDevice;
    adapterInfo = describeAdapter(null, device.adapterInfo ?? null);
    if (requireHardware && isSoftware(adapterInfo)) throw new Error("WebGPU: the supplied device belongs to a software adapter (pass { requireHardware: false } to allow it)");
  } else {
    ({ device, info: adapterInfo } = await acquireDevice(requireHardware));
  }
  const ownsDevice = !userDevice;
  let destroyed = false;
  let lost = null;
  device.lost.then((info) => {
    if (!destroyed) lost = `WebGPU device lost: ${info.message || info.reason}`;
  });

  // ---- pipelines (one shared bind group layout, explicit so unused bindings are fine) ----
  device.pushErrorScope("validation");
  const bindGroupLayout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform", hasDynamicOffset: true, minBindingSize: UNIFORM_STRIDE } },
      { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
      { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
      { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
    ],
  });
  const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [bindGroupLayout] });
  const pipelines = {};
  await Promise.all(
    SHADER_NAMES.map(async (name) => {
      const module = device.createShaderModule({ label: `aimnet2/${name}`, code: `${SHADERS.common}\n${SHADERS[name]}` });
      const messages = (await module.getCompilationInfo?.())?.messages ?? [];
      const errors = messages.filter((m) => m.type === "error");
      if (errors.length > 0) throw new Error(`WGSL compile error in ${name}.wgsl: ${errors.map((m) => `${m.lineNum}:${m.linePos} ${m.message}`).join("; ")}`);
      pipelines[name] = await device.createComputePipelineAsync({ label: `aimnet2/${name}`, layout: pipelineLayout, compute: { module, entryPoint: "main" } });
    }),
  );

  // ---- weights: the float32 prefix of every member shard ----
  const weightBuffers = new Map();
  let weightBytes = 0;
  for (const [index, member] of weights.members) {
    const bytes = models.get(index).f32Bytes;
    const buffer = device.createBuffer({ label: `aimnet2/W${index}`, size: bytes, usage: GPUBufferUsage.STORAGE, mappedAtCreation: true });
    new Uint8Array(buffer.getMappedRange()).set(new Uint8Array(member.buffer, 0, bytes));
    buffer.unmap();
    weightBuffers.set(index, buffer);
    weightBytes += bytes;
  }
  const setupError = await device.popErrorScope();
  if (setupError) throw new Error(`WebGPU setup failed: ${setupError.message}`);

  const loadedMembers = [...weights.members.keys()];
  const plans = new Map(); // N -> GPU resources, most recently used last

  function destroyPlan(plan) {
    for (const buffer of [plan.arena, plan.pairs, plan.uniforms, plan.staging]) buffer.destroy();
  }

  function getPlan(N) {
    const cached = plans.get(N);
    if (cached) {
      plans.delete(N);
      plans.set(N, cached);
      return cached;
    }
    const plan = buildPlan(firstModel, N);
    const arenaBytes = plan.arenaFloats * 4;
    const pairBytes = plan.pairFloats * 4;
    const limit = Math.min(device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize);
    if (arenaBytes > limit || pairBytes > limit) {
      throw new Error(
        `AIMNet2 WebGPU: ${N} atoms need a ${Math.ceil(Math.max(arenaBytes, pairBytes) / 2 ** 20)} MiB buffer, ` +
          `above this device's limit of ${Math.floor(limit / 2 ** 20)} MiB`,
      );
    }
    const dispatches = [...plan.forward, ...plan.reverse];
    const uniformData = new Uint32Array((dispatches.length * UNIFORM_STRIDE) / 4);
    dispatches.forEach((d, k) => {
      if (d.params.length * 4 > UNIFORM_STRIDE) throw new Error(`internal: parameter block of ${d.shader} is too large`);
      for (const v of d.params) {
        if (!Number.isInteger(v) || v < 0 || v > 0xffffffff) throw new Error(`internal: bad parameter ${v} for ${d.shader}`);
      }
      uniformData.set(d.params, (k * UNIFORM_STRIDE) / 4);
      d.uniformOffset = k * UNIFORM_STRIDE;
    });
    plan.arena = device.createBuffer({ label: `aimnet2/arena${N}`, size: arenaBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    plan.pairs = device.createBuffer({ label: `aimnet2/pairs${N}`, size: pairBytes, usage: GPUBufferUsage.STORAGE });
    plan.uniforms = device.createBuffer({ label: `aimnet2/params${N}`, size: uniformData.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(plan.uniforms, 0, uniformData);
    plan.staging = device.createBuffer({ label: `aimnet2/staging${N}`, size: loadedMembers.length * plan.res.floats * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    plan.bindGroups = new Map(
      loadedMembers.map((m) => [
        m,
        device.createBindGroup({
          layout: bindGroupLayout,
          entries: [
            { binding: 0, resource: { buffer: plan.uniforms, offset: 0, size: UNIFORM_STRIDE } },
            { binding: 1, resource: { buffer: weightBuffers.get(m) } },
            { binding: 2, resource: { buffer: plan.arena } },
            { binding: 3, resource: { buffer: plan.pairs } },
          ],
        }),
      ]),
    );
    plan.bytes = arenaBytes + pairBytes + uniformData.byteLength + plan.staging.size;
    plan.headerData = new Float32Array(plan.header.floats);
    plans.set(N, plan);
    while (plans.size > MAX_CACHED_SIZES) {
      const [oldN, old] = plans.entries().next().value;
      plans.delete(oldN);
      destroyPlan(old);
    }
    return plan;
  }

  async function run(input = {}) {
    if (destroyed) throw new Error("AIMNet2 WebGPU engine was destroyed");
    if (lost) throw new Error(lost);
    const { forces = true, ensemble = false, members = null, withD3 = true } = input;
    const { N, numbers, coords, charge } = normalizeInput(input, weights.implementedSpecies);
    const used = resolveMembers(weights, { ensemble, members });
    const plan = getPlan(N);
    const { res } = plan;

    // The network sees float32 coordinates, like upstream.
    const header = plan.headerData;
    header.set(coords, 0);
    header.set(numbers, 3 * N);
    header[4 * N] = charge;

    device.pushErrorScope("validation");
    device.queue.writeBuffer(plan.arena, plan.header.offset * 4, header);
    const encoder = device.createCommandEncoder();
    const dispatches = forces ? [...plan.forward, ...plan.reverse] : plan.forward;
    const readFloats = forces ? res.floats : res.forces;
    used.forEach((m, slot) => {
      const pass = encoder.beginComputePass();
      const bindGroup = plan.bindGroups.get(m);
      for (const d of dispatches) {
        pass.setPipeline(pipelines[d.shader]);
        pass.setBindGroup(0, bindGroup, [d.uniformOffset]);
        pass.dispatchWorkgroups(d.groups[0], d.groups[1], d.groups[2]);
      }
      pass.end();
      encoder.copyBufferToBuffer(plan.arena, res.offset * 4, plan.staging, slot * res.floats * 4, readFloats * 4);
    });
    device.queue.submit([encoder.finish()]);
    const scope = device.popErrorScope();
    const mapped = plan.staging.mapAsync(GPUMapMode.READ, 0, used.length * res.floats * 4);

    // DFT-D3 on the CPU in float64 while the GPU is busy.
    let d3 = null;
    let d3Error = null;
    try {
      d3 = withD3 ? computeD3({ numbers, coords, table: weights.d3, params: weights.d3Params, forces }) : null;
    } catch (error) {
      d3Error = error;
    }
    const [gpuError] = await Promise.all([scope, mapped]);
    const raw = new Float32Array(plan.staging.getMappedRange(0, used.length * res.floats * 4)).slice();
    plan.staging.unmap();
    if (gpuError) throw new Error(`AIMNet2 WebGPU validation error: ${gpuError.message}`);
    if (d3Error) throw d3Error;

    const perMember = used.map((m, slot) => {
      const model = models.get(m);
      const base = slot * res.floats;
      let nn = 0.0;
      let coul = 0.0;
      let sae = 0.0;
      const charges = new Float64Array(N);
      for (let n = 0; n < N; n++) {
        nn += raw[base + res.eAtom + n];
        coul += raw[base + res.coulomb + n];
        charges[n] = raw[base + res.charges + n];
        sae += model.sae[numbers[n]];
      }
      let f = null;
      let finite = Number.isFinite(nn) && Number.isFinite(coul) && charges.every(Number.isFinite);
      if (forces) {
        f = new Float64Array(3 * N);
        for (let k = 0; k < 3 * N; k++) f[k] = raw[base + res.forces + k] + (d3 ? d3.forces[k] : 0.0);
        finite = finite && f.every(Number.isFinite);
      }
      if (!finite) throw new Error(`AIMNet2 WebGPU: non-finite result from ensemble member ${m} (check the input geometry)`);
      return memberResult(m, { nn, sae, coulombLr: KC * coul, d3: d3 ? d3.energy : 0.0 }, charges, f);
    });
    return aggregateMembers(perMember, N, forces);
  }

  // Evaluations share the arena and the staging buffer, so they run strictly one at a time.
  let tail = Promise.resolve();
  /**
   * Evaluate one molecule. Same input and output as the CPU engine's `evaluate`:
   * `{ numbers, coords, charge = 0, forces = true, ensemble = false, members = null, withD3 = true }`
   * -> `{ energy, energyNoSae, energyStd, forces, forcesStd, charges, chargesStd, components, membersUsed, perMember }`.
   */
  function evaluate(input) {
    const result = tail.then(() => run(input));
    tail = result.catch(() => {});
    return result;
  }

  return {
    backend: "webgpu",
    implementedSpecies: [...weights.implementedSpecies],
    /** `{ vendor, architecture, device, description, isFallbackAdapter }` of the adapter in use. */
    adapterInfo: () => ({ ...adapterInfo }),
    device,
    evaluate,
    /** Energy only (skips the reverse pass). */
    energy: (input) => evaluate({ ...input, forces: false }),
    /** Energy + forces. */
    energyForces: (input) => evaluate({ ...input, forces: true }),
    /** GPU memory held by this engine, in bytes. */
    memoryUsage: () => {
      const workBytes = [...plans.values()].reduce((s, p) => s + p.bytes, 0);
      return { weightBytes, workBytes, gpuBytes: weightBytes + workBytes, cachedSizes: [...plans.keys()] };
    },
    destroy: () => {
      if (destroyed) return;
      destroyed = true;
      for (const plan of plans.values()) destroyPlan(plan);
      plans.clear();
      for (const buffer of weightBuffers.values()) buffer.destroy();
      weightBuffers.clear();
      if (ownsDevice) device.destroy();
    },
  };
}
