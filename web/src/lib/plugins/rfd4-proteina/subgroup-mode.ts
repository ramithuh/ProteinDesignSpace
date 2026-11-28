// Subgroup reduction mode for RFD4-Proteina's WebGPU engines on NVIDIA, set on the device from the worker.
//
// Upstream lays every kernel out as 32-lane rows and picks the row reduction per device (`subgroupMode`,
// static/vendor/rfd4-proteina/webgpu/rfd4p/engine.js): 'native' on NVIDIA, the bare subgroup op behind a wrapper
// function. NVIDIA's Vulkan shader compiler (seen on 580.159.03, GB10) miscompiles the one kernel that feeds a native
// `subgroupMax(u32)` result into a table offset four times, the Cα-distance binning of `pairToBiasSource`:
//
//   let bin_k = r32MaxU(select(0u, lane + 1u, lane < 29u && lim < dist_k));   // fn r32MaxU(x) { return subgroupMax(x); }
//   let binOff_k = (1u + bin_k) * 96u + lane;
//
// `bin_k` is right, but `binOff_1..3` are computed from `bin_0`, so three of every four pair rows read row 0's
// distance-bin weights and designs land 3–6.6 Å from the CPU reference. Tint's SPIR-V is correct and SwiftShader runs
// it correctly. The vendor tree is re-synced verbatim from upstream (tools/sync-upstream.mjs), so the fix lives here:
// upstream's own `device.subgroupModeOverride` hook selects its 'xor' reduction (a shuffle butterfly, what it already
// ships for Adreno and AMD), which this driver compiles correctly at no measurable cost (trunk and 6-step generate at
// n = 64–256 are within 1% of native on GB10).

/** What `subgroupMode` reads off a device. */
export interface Rfd4SubgroupDevice {
  features?: { has(name: string): boolean } | null;
  adapterInfo?: { vendor?: string; subgroupMinSize?: number; subgroupMaxSize?: number } | null;
  subgroupModeOverride?: string;
}

/** True when upstream's `subgroupMode` would pick 'native' for `device` and its driver is NVIDIA's. */
export function needsRfd4XorSubgroups(device: Rfd4SubgroupDevice | null | undefined): boolean {
  if (!device || device.subgroupModeOverride) return false;
  if (!device.features?.has('subgroups')) return false;
  const info = device.adapterInfo ?? {};
  if (info.vendor?.toLowerCase() !== 'nvidia') return false;
  const lo = info.subgroupMinSize;
  const hi = info.subgroupMaxSize;
  return !Number.isFinite(lo) || !Number.isFinite(hi) || (lo === 32 && hi === 32);
}

/**
 * Selects upstream's 'xor' reduction on a device that needs it. Call before `Rfd4pGeneratorGpu.create`: the engines
 * read the mode when they are constructed. Returns whether the override was set.
 */
export function pinRfd4SubgroupMode(device: Rfd4SubgroupDevice | null | undefined): boolean {
  if (!device || !needsRfd4XorSubgroups(device)) return false;
  device.subgroupModeOverride = 'xor';
  return true;
}
