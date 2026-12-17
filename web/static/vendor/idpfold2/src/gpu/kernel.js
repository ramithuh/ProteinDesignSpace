// Kernel plumbing shared by the WGSL modules in ./kernels and by both GPU models.
//
// A kernel is declared once as
//
//   defineKernel({
//     name, defaults,                       template parameters ("defines") and their defaults
//     params: [['M', 'u32'], ...],          the uniform struct `p`; packed from JS by name
//     bindings: (d) => [['X', 'read', 'array<vec4<f32>>'], ...],
//     body: (d) => '...WGSL...',
//   })
//
// which generates the binding declarations and keeps the JS side (parameter packing, bind group
// entries by name) in step with the shader text. An op is one dispatch of one kernel with its
// uniform buffer and bind group already built; a model step is a flat list of ops.

const PARAM_TYPES = new Set(['u32', 'i32', 'f32']);

export function defineKernel({ name, defaults = {}, params, bindings, body }) {
  for (const [field, type] of params) {
    if (!PARAM_TYPES.has(type)) throw new Error(`${name}: parameter ${field} has unsupported type ${type}`);
  }
  const resolve = (defines = {}) => {
    for (const key of Object.keys(defines)) {
      if (!(key in defaults)) throw new Error(`${name}: unknown define '${key}'`);
    }
    return { ...defaults, ...defines };
  };
  const kernel = {
    name,
    defaults,
    params,
    resolve,
    /** Binding names in binding order, after the uniform at binding 0. */
    bindingNames(defines) {
      return bindings(resolve(defines)).map(([bindingName]) => bindingName);
    },
    /** WGSL source for a set of defines. */
    source(defines) {
      const d = resolve(defines);
      const decls = bindings(d).map(([bindingName, access, type], i) =>
        `@group(0) @binding(${i + 1}) var<storage, ${access}> ${bindingName}: ${type};`);
      return [
        `// kernel ${name} ${JSON.stringify(d)}`,
        `struct Params {\n${params.map(([field, type]) => `  ${field}: ${type},`).join('\n')}\n};`,
        '@group(0) @binding(0) var<uniform> p: Params;',
        ...decls,
        body(d),
      ].join('\n');
    },
    /** Packs { field: value } into the bytes of the uniform struct. Missing fields are 0. */
    packParams(values = {}) {
      const index = new Map(params.map(([field], i) => [field, i]));
      for (const key of Object.keys(values)) {
        if (!index.has(key)) throw new Error(`${name}: unknown parameter '${key}'`);
      }
      const bytes = new ArrayBuffer(Math.ceil(params.length / 4) * 16);
      const view = new DataView(bytes);
      params.forEach(([field, type], i) => {
        const value = values[field] ?? 0;
        if (typeof value !== 'number' || Number.isNaN(value)) throw new Error(`${name}: parameter ${field} = ${value}`);
        if (type === 'f32') view.setFloat32(4 * i, value, true);
        else if (type === 'i32') view.setInt32(4 * i, value, true);
        else {
          if (!Number.isInteger(value) || value < 0 || value > 0xffffffff) throw new Error(`${name}: parameter ${field} = ${value} is not a u32`);
          view.setUint32(4 * i, value, true);
        }
      });
      return bytes;
    },
  };
  return kernel;
}

/**
 * Builds one dispatch.
 *
 * @param gpu      context from createGpu
 * @param scope    BufferScope that owns the uniform buffer
 * @param kernel   from defineKernel
 * @param spec     { defines, overrides, params, buffers: { bindingName: GPUBuffer }, dispatch: [x, y?, z?], label }
 */
export function createOp(gpu, scope, kernel, { defines = {}, overrides = {}, params = {}, buffers, dispatch, label = kernel.name }) {
  let d = kernel.resolve(defines);
  if ('UNPACK' in kernel.defaults && !('UNPACK' in defines)) d = { ...d, UNPACK: gpu.unpack };
  const pipeline = gpu.pipelines.get(kernel, { defines: d, overrides });
  const names = kernel.bindingNames(d);
  for (const key of Object.keys(buffers)) {
    if (!names.includes(key)) throw new Error(`${label}: kernel ${kernel.name} has no binding '${key}' for these defines`);
  }
  const uniform = scope.uniform(kernel.packParams(params), `${label}.params`);
  const entries = [{ binding: 0, resource: { buffer: uniform } }];
  names.forEach((bindingName, i) => {
    const buffer = buffers[bindingName];
    if (!buffer) throw new Error(`${label}: binding '${bindingName}' of kernel ${kernel.name} is not set`);
    entries.push({ binding: i + 1, resource: { buffer } });
  });
  const counts = [dispatch[0], dispatch[1] ?? 1, dispatch[2] ?? 1];
  const max = gpu.device.limits.maxComputeWorkgroupsPerDimension;
  if (counts.some((n) => !Number.isInteger(n) || n < 1 || n > max)) throw new Error(`${label}: bad dispatch [${counts}]`);
  return {
    label,
    pipeline,
    bindGroup: gpu.device.createBindGroup({ label, layout: pipeline.getBindGroupLayout(0), entries }),
    dispatch: counts,
  };
}

/**
 * A tap marks a point in an op list where a buffer can be copied out for inspection:
 * { tap: name, buffer, bytes, Type }. Taps are skipped unless a Readback is passed to encodeOps.
 */
export function tapOp(name, buffer, bytes, Type = Float32Array) {
  return { tap: name, buffer, bytes, Type };
}

/** Encodes ops into as few compute passes as the taps allow. */
export function encodeOps(encoder, ops, readback = null) {
  let pass = null;
  for (const op of ops) {
    if (op.tap) {
      if (!readback) continue;
      pass?.end();
      pass = null;
      readback.copy(encoder, op.tap, op.buffer, op.bytes, op.Type);
      continue;
    }
    pass ??= encoder.beginComputePass();
    pass.setPipeline(op.pipeline);
    pass.setBindGroup(0, op.bindGroup);
    pass.dispatchWorkgroups(op.dispatch[0], op.dispatch[1], op.dispatch[2]);
  }
  pass?.end();
}

/**
 * Packs many small float vectors (row scales, biases, norm weights, ...) into one buffer that
 * kernels index in vec4 units. `add` returns the offset of a vector in vec4s.
 */
export class VecTable {
  constructor() {
    this._chunks = [];
    this.length4 = 0;
  }

  /** Appends `data` (array-like of numbers), zero padded to a multiple of 4. Returns its vec4 offset. */
  add(data) {
    const offset = this.length4;
    this._chunks.push([offset, data]);
    this.length4 += Math.ceil(data.length / 4);
    return offset;
  }

  /** Appends several vectors back to back (each padded to a multiple of 4). Returns the first offset. */
  addAll(list) {
    const offset = this.length4;
    for (const data of list) this.add(data);
    return offset;
  }

  build() {
    const out = new Float32Array(Math.max(this.length4, 1) * 4);
    for (const [offset, data] of this._chunks) out.set(data, offset * 4);
    return out;
  }
}

export const ceilDiv = (a, b) => Math.ceil(a / b);
