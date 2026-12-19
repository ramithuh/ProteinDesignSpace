export interface LocalFoldOccupancyRuntime {
  deviceTuning?: (device: GPUDevice) => { diffusionSplitK?: number | null } | null | undefined;
  deviceDerivationsAllowed?: (device: GPUDevice) => boolean;
  measureDeviceOccupancy?: (device: GPUDevice) => Promise<unknown>;
}

// Remember attempted devices so a failed probe is never retried between two folds
// on the same GPUDevice (which could mutate ROW_TILE mid-session and re-open the collision).
const ATTEMPTED_DEVICES = new WeakSet<GPUDevice>();

/**
 * Joins the in-flight WebGPU occupancy probe started by `requestAlphaFoldDevice`
 * before any AF3/diffusion compute pipeline is compiled on `device`.
 *
 * Vendored `atom-encoder.js` / `atom-decoder.js` embed a fixed `:rtd:` segment
 * in their cache key even though `ROW_TILE` depends on `deviceSaturationWorkgroups`.
 * Waiting for `measureDeviceOccupancy` to settle after weight load ensures the
 * first and subsequent folds on the same worker/device share an immutable
 * occupancy width and never hit a `ComputePipelineCache` WGSL collision.
 */
export async function awaitDeviceOccupancyIfNeeded(
  device: GPUDevice | null | undefined,
  runtime: LocalFoldOccupancyRuntime | null | undefined,
): Promise<boolean> {
  if (!device || !runtime) return false;
  if (ATTEMPTED_DEVICES.has(device)) return false;
  if (
    typeof runtime.deviceTuning !== 'function' ||
    typeof runtime.deviceDerivationsAllowed !== 'function' ||
    typeof runtime.measureDeviceOccupancy !== 'function'
  ) {
    return false;
  }
  const tuning = runtime.deviceTuning(device);
  if (tuning?.diffusionSplitK !== null) return false;
  if (!runtime.deviceDerivationsAllowed(device)) return false;
  ATTEMPTED_DEVICES.add(device);
  await runtime.measureDeviceOccupancy(device).catch(() => {});
  return true;
}
