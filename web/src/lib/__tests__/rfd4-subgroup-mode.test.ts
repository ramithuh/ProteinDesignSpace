import { describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

// Regression guard for the NVIDIA Vulkan SPIR-V compiler miscompilation (Chromium 591244204 / NVIDIA 7165191):
// Calling `subgroupMax(u32)` through a WGSL helper function (`fn r32MaxU`) miscompiled subsequent offset arithmetic in
// `pair-to-bias-za` on NVIDIA Ampere/Blackwell GPUs. Upstream (`sokrypton/colabfold-js` 0fd95d5) fixed this by
// inlining `subgroupAdd`/`subgroupMax` in place for `native` and `pin32` modes. This test guards against any future
// upstream bump re-introducing a helper wrapper in `native` mode.

describe('upstream RFD4-Proteina native subgroup inlining (NVIDIA Vulkan regression guard)', () => {
  const enginePath = resolve(process.cwd(), 'static/vendor/localfold/webgpu/rfd4p/engine.js');

  it('picks native subgroup mode on 32-lane NVIDIA devices without needing a plugin override', async () => {
    const { subgroupMode } = await import(pathToFileURL(enginePath).href);
    const dev = {
      features: new Set(['subgroups', 'shader-f16']),
      adapterInfo: { vendor: 'nvidia', subgroupMinSize: 32, subgroupMaxSize: 32 },
    };
    expect(subgroupMode(dev)).toEqual({ mode: 'native', size: 32 });
  });

  it('inlines subgroupAdd / subgroupMax directly in native & pin32 WGSL instead of emitting fn r32MaxU', () => {
    const src = readFileSync(enginePath, 'utf8');
    // Verify the in-place rewrite branch exists in applySubgroupMode before subgroupLib helper emission
    expect(src).toMatch(
      /if\s*\(\s*sg\.mode\s*===\s*'native'\s*\|\|\s*sg\.mode\s*===\s*'pin32'\s*\)\s*\{\s*return\s+src\.replace\([^)]*r32\(Add4\?\|MaxU\|MaxF\)/s,
    );
  });
});
