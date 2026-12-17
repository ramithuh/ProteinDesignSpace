// Compute-pipeline cache.
//
// A kernel is { name, source(defines) }: `defines` are template parameters that change the WGSL
// text (weight format, activation, epilogue, ...), `overrides` are WGSL `override` constants
// handed to the pipeline as specialization constants (static dims such as K4 and R).
//
// The cache key carries all three. Keying on the kernel name alone would let a pipeline
// specialized for one K4 be reused for another and read out of bounds silently.

/** JSON with object keys sorted, so equal objects give equal text whatever their key order. */
export function stableJson(value) {
  if (value === null || typeof value !== 'object') {
    if (typeof value === 'number' && !Number.isFinite(value)) throw new TypeError(`pipeline key: non-finite number ${value}`);
    if (value === undefined) throw new TypeError('pipeline key: undefined value');
    return JSON.stringify(value);
  }
  if (Array.isArray(value)) return `[${value.map(stableJson).join(',')}]`;
  const keys = Object.keys(value).filter((k) => value[k] !== undefined).sort();
  return `{${keys.map((k) => `${JSON.stringify(k)}:${stableJson(value[k])}`).join(',')}}`;
}

/** kernel name + defines + override specialization constants. */
export function pipelineKey(name, defines = {}, overrides = {}) {
  if (typeof name !== 'string' || !name || name.includes('|')) throw new TypeError(`pipeline key: bad kernel name '${name}'`);
  return `${name}|${stableJson(defines)}|${stableJson(overrides)}`;
}

export class PipelineCache {
  constructor(device) {
    this.device = device;
    this._pipelines = new Map();
    this._modules = new Map();
    this._diagnostics = [];
    this.hits = 0;
    this.misses = 0;
  }

  get size() {
    return this._pipelines.size;
  }

  keys() {
    return [...this._pipelines.keys()];
  }

  has(kernel, { defines = {}, overrides = {} } = {}) {
    return this._pipelines.has(pipelineKey(kernel.name, defines, overrides));
  }

  _module(kernel, defines) {
    // The shader text depends on the defines only; overrides specialize it at pipeline creation.
    const key = `${kernel.name}|${stableJson(defines)}`;
    let module = this._modules.get(key);
    if (!module) {
      module = this.device.createShaderModule({ label: key, code: kernel.source(defines) });
      this._modules.set(key, module);
      const info = module.getCompilationInfo?.();
      if (info) this._diagnostics.push(info.then((i) => ({ key, messages: i.messages })));
    }
    return module;
  }

  /** The pipeline for (kernel, defines, overrides), compiled on first use. */
  get(kernel, { defines = {}, overrides = {} } = {}) {
    for (const [name, value] of Object.entries(overrides)) {
      if (typeof value !== 'number' || !Number.isFinite(value)) throw new TypeError(`${kernel.name}: override ${name} = ${value}`);
    }
    const key = pipelineKey(kernel.name, defines, overrides);
    let pipeline = this._pipelines.get(key);
    if (pipeline) {
      this.hits += 1;
      return pipeline;
    }
    this.misses += 1;
    pipeline = this.device.createComputePipeline({
      label: key,
      layout: 'auto',
      compute: { module: this._module(kernel, defines), entryPoint: 'main', constants: { ...overrides } },
    });
    this._pipelines.set(key, pipeline);
    return pipeline;
  }

  /** Shader compilation errors seen so far, as [{ key, message, line }]. */
  async compilationErrors() {
    const out = [];
    for (const { key, messages } of await Promise.all(this._diagnostics)) {
      for (const m of messages) if (m.type === 'error') out.push({ key, message: m.message, line: m.lineNum });
    }
    return out;
  }

  clear() {
    this._pipelines.clear();
    this._modules.clear();
    this._diagnostics = [];
  }
}
