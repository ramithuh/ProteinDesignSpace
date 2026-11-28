import { beforeAll, describe, expect, it } from 'vitest';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import {
  needsRfd4XorSubgroups,
  pinRfd4SubgroupMode,
  type Rfd4SubgroupDevice,
} from '$lib/plugins/rfd4-proteina/subgroup-mode';

// The pin against the real upstream `subgroupMode` (synced into static/vendor): it must change what the engine picks
// on NVIDIA and nothing anywhere else.

let subgroupMode: (device: Rfd4SubgroupDevice) => { mode: string; size: number };

beforeAll(async () => {
  const enginePath = resolve(process.cwd(), 'static/vendor/rfd4-proteina/webgpu/rfd4p/engine.js');
  ({ subgroupMode } = await import(pathToFileURL(enginePath).href));
});

function device(
  vendor: string,
  sizes: [number, number] | null,
  features = ['subgroups', 'shader-f16'],
): Rfd4SubgroupDevice {
  return {
    features: new Set(features),
    adapterInfo: sizes ? { vendor, subgroupMinSize: sizes[0], subgroupMaxSize: sizes[1] } : { vendor },
  };
}

describe('pinRfd4SubgroupMode', () => {
  it("moves NVIDIA from upstream's native reduction to xor", () => {
    const dev = device('nvidia', [32, 32]);
    expect(subgroupMode(dev).mode).toBe('native');
    expect(pinRfd4SubgroupMode(dev)).toBe(true);
    expect(dev.subgroupModeOverride).toBe('xor');
    expect(subgroupMode(dev)).toEqual({ mode: 'xor', size: 32 });
  });

  it('pins NVIDIA when the adapter reports no subgroup sizes (upstream assumes native)', () => {
    const dev = device('NVIDIA', null);
    expect(subgroupMode(dev).mode).toBe('native');
    expect(pinRfd4SubgroupMode(dev)).toBe(true);
    expect(subgroupMode(dev).mode).toBe('xor');
  });

  it('leaves every other device as upstream configures it', () => {
    const others = [
      device('apple', [32, 32]),
      device('qualcomm', [64, 64]),
      device('amd', [64, 64]),
      device('intel', [8, 32], ['subgroups', 'subgroup-size-control']),
      device('arm', [16, 16]),
      device('nvidia', [32, 32], ['shader-f16']),
    ];
    for (const dev of others) {
      const before = subgroupMode(dev);
      expect(needsRfd4XorSubgroups(dev)).toBe(false);
      expect(pinRfd4SubgroupMode(dev)).toBe(false);
      expect(dev.subgroupModeOverride).toBeUndefined();
      expect(subgroupMode(dev)).toEqual(before);
    }
  });

  it('keeps a mode something else already forced', () => {
    const dev = { ...device('nvidia', [32, 32]), subgroupModeOverride: 'shared' };
    expect(pinRfd4SubgroupMode(dev)).toBe(false);
    expect(dev.subgroupModeOverride).toBe('shared');
  });

  it('ignores a missing device', () => {
    expect(pinRfd4SubgroupMode(null)).toBe(false);
    expect(pinRfd4SubgroupMode(undefined)).toBe(false);
  });
});
