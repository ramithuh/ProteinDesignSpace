// GPU buffer allocation with byte accounting.
//
// Every buffer the library creates goes through one BufferTracker per device, so "how much VRAM
// do the weights and activations hold right now" and "what was the peak" are exact sums of buffer
// sizes rather than estimates. Owners (a model, a prepared sequence, one forward call) allocate
// through a scope and release everything they own with scope.destroyAll().

const USAGE = {
  STORAGE: 0x80,
  UNIFORM: 0x40,
  COPY_SRC: 0x04,
  COPY_DST: 0x08,
  MAP_READ: 0x01,
};

/** Buffer sizes are rounded up to whole vec4<f32> elements (16 bytes). */
export function alignedSize(bytes) {
  return Math.max(16, Math.ceil(bytes / 16) * 16);
}

export class BufferTracker {
  constructor(device) {
    this.device = device;
    this.liveBytes = 0;
    this.peakBytes = 0;
    this.liveCount = 0;
    this.createdCount = 0;
    this._sizes = new Map();
  }

  /** Creates a buffer of at least `bytes` and counts it. */
  create(bytes, usage, label) {
    const size = alignedSize(bytes);
    const buffer = this.device.createBuffer({ size, usage, label });
    this._sizes.set(buffer, size);
    this.liveBytes += size;
    this.liveCount += 1;
    this.createdCount += 1;
    if (this.liveBytes > this.peakBytes) this.peakBytes = this.liveBytes;
    return buffer;
  }

  /** Destroys a buffer created here. Destroying twice is harmless. */
  destroy(buffer) {
    const size = this._sizes.get(buffer);
    if (size === undefined) return;
    this._sizes.delete(buffer);
    this.liveBytes -= size;
    this.liveCount -= 1;
    buffer.destroy();
  }

  /** Starts a new peak measurement from the current live size. */
  resetPeak() {
    this.peakBytes = this.liveBytes;
  }

  stats() {
    return { liveBytes: this.liveBytes, peakBytes: this.peakBytes, liveCount: this.liveCount, createdCount: this.createdCount };
  }

  scope(label) {
    return new BufferScope(this, label);
  }
}

/** The buffers of one owner. */
export class BufferScope {
  constructor(tracker, label) {
    this.tracker = tracker;
    this.device = tracker.device;
    this.label = label;
    this.liveBytes = 0;
    this._owned = new Set();
  }

  create(bytes, usage, name) {
    const buffer = this.tracker.create(bytes, usage, `${this.label}/${name}`);
    this._owned.add(buffer);
    this.liveBytes += buffer.size;
    return buffer;
  }

  /** Zero-initialized storage buffer that can also be copied from and written to. */
  storage(bytes, name) {
    return this.create(bytes, USAGE.STORAGE | USAGE.COPY_SRC | USAGE.COPY_DST, name);
  }

  /** Storage buffer holding `data` (any typed array), optionally at `byteOffset` of a larger buffer. */
  upload(data, name, { bytes = data.byteLength, byteOffset = 0 } = {}) {
    const buffer = this.storage(bytes, name);
    writeTyped(this.device, buffer, byteOffset, data);
    return buffer;
  }

  /** Uniform buffer holding `data` (an ArrayBuffer or typed array). */
  uniform(data, name) {
    const buffer = this.create(data.byteLength, USAGE.UNIFORM | USAGE.COPY_DST, name);
    writeTyped(this.device, buffer, 0, data);
    return buffer;
  }

  destroy(buffer) {
    if (!this._owned.delete(buffer)) return;
    this.liveBytes -= buffer.size;
    this.tracker.destroy(buffer);
  }

  destroyAll() {
    for (const buffer of this._owned) this.tracker.destroy(buffer);
    this._owned.clear();
    this.liveBytes = 0;
  }
}

/** queue.writeBuffer for a typed array or ArrayBuffer of any length (the tail is zero padded to 4 bytes). */
export function writeTyped(device, buffer, byteOffset, data) {
  const view = ArrayBuffer.isView(data) ? data : new Uint8Array(data);
  if (view.byteLength % 4 === 0) {
    device.queue.writeBuffer(buffer, byteOffset, view.buffer, view.byteOffset, view.byteLength);
    return;
  }
  const padded = new Uint8Array(Math.ceil(view.byteLength / 4) * 4);
  padded.set(new Uint8Array(view.buffer, view.byteOffset, view.byteLength));
  device.queue.writeBuffer(buffer, byteOffset, padded.buffer, 0, padded.byteLength);
}

/**
 * Collects copies of GPU buffers made while commands are encoded and maps them all afterwards:
 * `copy` between passes, submit, then `read`.
 */
export class Readback {
  constructor(tracker) {
    this.tracker = tracker;
    this._pending = [];
  }

  /** Schedules a copy of `bytes` bytes of `buffer`; `Type` is the typed array the result is viewed as. */
  copy(encoder, name, buffer, bytes, Type = Float32Array, byteOffset = 0) {
    const size = Math.ceil(bytes / 4) * 4;
    const staging = this.tracker.create(size, USAGE.MAP_READ | USAGE.COPY_DST, `readback/${name}`);
    encoder.copyBufferToBuffer(buffer, byteOffset, staging, 0, size);
    this._pending.push({ name, staging, bytes, size, Type });
  }

  /** Resolves to { name: typed array } and releases the staging buffers. */
  async read() {
    const out = {};
    const pending = this._pending;
    this._pending = [];
    try {
      await Promise.all(pending.map((p) => p.staging.mapAsync(USAGE.MAP_READ, 0, p.size)));
      for (const p of pending) {
        const copy = p.staging.getMappedRange(0, p.size).slice(0, p.bytes);
        out[p.name] = new p.Type(copy, 0, p.bytes / p.Type.BYTES_PER_ELEMENT);
        p.staging.unmap();
      }
    } finally {
      for (const p of pending) this.tracker.destroy(p.staging);
    }
    return out;
  }
}

/** One-off readback of `bytes` bytes of a buffer. */
export async function readBuffer(tracker, buffer, bytes, Type = Float32Array, byteOffset = 0) {
  const readback = new Readback(tracker);
  const encoder = tracker.device.createCommandEncoder();
  readback.copy(encoder, 'data', buffer, bytes, Type, byteOffset);
  tracker.device.queue.submit([encoder.finish()]);
  return (await readback.read()).data;
}

/**
 * Several typed arrays laid end to end in one storage buffer (the weight matrices of a layer,
 * for instance). `add` returns the offset of an array in 4-byte words; every array is padded to
 * a whole number of vec4s so the buffer can be viewed as array<u32> or array<vec4<f32>>.
 */
export class PackedUpload {
  constructor() {
    this._parts = [];
    this.words = 0;
  }

  add(data) {
    if (data.byteLength % 4) throw new Error(`PackedUpload: ${data.byteLength} bytes is not a whole number of words`);
    const offset = this.words;
    this._parts.push([offset, data]);
    this.words += Math.ceil(data.byteLength / 16) * 4;
    return offset;
  }

  /** Creates the buffer in `scope` and writes every array at its offset. */
  upload(scope, name) {
    const buffer = scope.storage(this.words * 4, name);
    for (const [offset, data] of this._parts) writeTyped(scope.device, buffer, offset * 4, data);
    this._parts = [];
    return buffer;
  }
}
