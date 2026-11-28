import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { describe, expect, it } from 'vitest';

describe('Genie 3 half-packing: float32ToFloat16Bits is IEEE round-to-nearest-even', () => {
  it('matches binary16 conversion on ties, subnormals, overflow and specials', async () => {
    const url = pathToFileURL(resolve(process.cwd(), 'static/vendor/genie3/webgpu/genie3/ops.js')).href;
    const { float32ToFloat16Bits: bits } = (await import(/* @vite-ignore */ url)) as {
      float32ToFloat16Bits: (value: number) => number;
    };
    const ulp = 2 ** -10; // f16 spacing in [1, 2)
    // Exact ties go to the even mantissa (the old packer rounded them away from zero).
    expect(bits(1 + 0.5 * ulp)).toBe(0x3c00);
    expect(bits(1 + 1.5 * ulp)).toBe(0x3c02);
    expect(bits(-(1 + 0.5 * ulp))).toBe(0xbc00);
    expect(bits(-(1 + 2.5 * ulp))).toBe(0xbc02);
    // Just past a tie rounds up; just short of it rounds down.
    expect(bits(1 + 0.5 * ulp + 2 ** -23)).toBe(0x3c01);
    expect(bits(1 + 1.5 * ulp - 2 ** -23)).toBe(0x3c01);
    // Mantissa carry into the exponent.
    expect(bits(2 - 0.5 * ulp)).toBe(0x4000);
    // Subnormals: spacing 2^-24, ties to even, sticky bits honoured.
    expect(bits(2 ** -24)).toBe(0x0001);
    expect(bits(0.5 * 2 ** -24)).toBe(0x0000);
    expect(bits(1.5 * 2 ** -24)).toBe(0x0002);
    expect(bits(0.5 * 2 ** -24 + 2 ** -40)).toBe(0x0001);
    expect(bits(2 ** -14 - 2 ** -25)).toBe(0x0400);
    // Overflow boundary: 65520 is the tie between the largest finite f16 (65504) and infinity.
    expect(bits(65504)).toBe(0x7bff);
    expect(bits(65519.99)).toBe(0x7bff);
    expect(bits(65520)).toBe(0x7c00);
    expect(bits(-1e10)).toBe(0xfc00);
    expect(bits(0)).toBe(0x0000);
    expect(bits(-0)).toBe(0x8000);
    expect(bits(Infinity)).toBe(0x7c00);
    expect(bits(NaN) & 0x7c00).toBe(0x7c00);
    expect(bits(NaN) & 0x03ff).not.toBe(0);
  });
});
