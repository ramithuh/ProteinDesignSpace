const HEX = Array.from({ length: 256 }, (_, i) => i.toString(16).padStart(2, '0'));

/** Lower-case hex of an ArrayBuffer or typed array. */
export function toHex(bytes) {
  const u8 = bytes instanceof ArrayBuffer
    ? new Uint8Array(bytes)
    : new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let out = '';
  for (let i = 0; i < u8.length; i++) out += HEX[u8[i]];
  return out;
}

/** Inverse of toHex. */
export function fromHex(hex) {
  if (hex.length % 2 || /[^0-9a-f]/i.test(hex)) throw new Error('fromHex: not a hex string');
  const out = new Uint8Array(hex.length / 2);
  for (let i = 0; i < out.length; i++) out[i] = parseInt(hex.slice(2 * i, 2 * i + 2), 16);
  return out;
}

/** SHA-256 of an ArrayBuffer as lower-case hex, through Web Crypto. */
export async function sha256Hex(buf) {
  return toHex(await crypto.subtle.digest('SHA-256', buf));
}
