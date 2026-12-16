// Module Web Worker around createStabDdgEngine.
//   request:  { id, command, options?, text? }
//   commands: init | predictBinding | predictStability | memoryUsage | destroy | cancel
//   replies:  { id, progress } while running, then { id, result } or { id, error }
// Typed arrays of a result are transferred, not copied.
import { createStabDdgEngine } from "./index.js";
let engine = null,
  controller = null,
  busy = false;
function transferables(value, out = new Set()) {
  if (ArrayBuffer.isView(value)) {
    if (value.buffer instanceof ArrayBuffer) out.add(value.buffer);
  } else if (value instanceof ArrayBuffer) out.add(value);
  else if (value && typeof value === "object")
    for (const v of Object.values(value)) transferables(v, out);
  return [...out];
}
const memory = () =>
  engine?.memoryUsage() ?? {
    residentBytes: 0,
    residentBuffers: 0,
    transientBytes: 0,
    transientBuffers: 0,
    totalBytes: 0,
  };
self.onmessage = async ({ data: { id, command, options, text } }) => {
  if (command === "cancel") {
    controller?.abort();
    return;
  }
  if (command === "memoryUsage") {
    self.postMessage({ id, result: memory() });
    return;
  }
  if (busy) {
    self.postMessage({ id, error: "Worker is busy", name: "Error" });
    return;
  }
  busy = true;
  controller = new AbortController();
  try {
    const run = {
      ...options,
      signal: controller.signal,
      onProgress: (event) => self.postMessage({ id, progress: event }),
    };
    let result;
    if (command === "init") {
      engine?.destroy();
      engine = null;
      engine = await createStabDdgEngine(run);
      result = {
        backend: engine.backend,
        precision: engine.precision,
        variant: engine.variant,
        useF16: engine.useF16,
        adapterInfo: engine.adapterInfo,
        memory: memory(),
      };
    } else if (command === "predictBinding" || command === "predictStability") {
      if (!engine) throw new Error("Initialize the engine first");
      result = await engine[command](text, run);
      result.memory = memory();
    } else if (command === "destroy") {
      engine?.destroy();
      result = { memory: memory() };
      engine = null;
    } else throw new Error(`Unknown worker command: ${command}`);
    self.postMessage({ id, result }, transferables(result));
  } catch (error) {
    self.postMessage({
      id,
      error: error?.message ?? String(error),
      name: error?.name ?? "Error",
      memory: memory(),
    });
  } finally {
    busy = false;
    controller = null;
  }
};
self.postMessage({ ready: true });
