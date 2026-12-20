#!/usr/bin/env node
/**
 * Cloudflare Pages pre-deploy verification script.
 * Ensures web/build exists, required vendor engines are present, and NO single
 * asset exceeds Cloudflare Pages' 25 MiB per-file limit.
 */

import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs';
import { dirname, relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = dirname(fileURLToPath(import.meta.url));
const buildDir = resolve(__dirname, '../web/build');
const CF_MAX_FILE_BYTES = 25 * 1024 * 1024; // 25 MiB

if (!existsSync(resolve(buildDir, 'index.html'))) {
  console.error('[check:deploy] FAIL: web/build/index.html not found. Run `npm run build` first.');
  process.exit(1);
}

for (const req of [
  '_headers',
  '_worker.js',
  '_routes.json',
  'og-default.png',
  'llms.txt',
  'skill.md',
  'denovo-mcp.mjs',
  'vendor/ort/ort-wasm-simd-threaded.jspi.mjs',
  'vendor/ort/ort-wasm-simd-threaded.jspi.wasm',
  'vendor/ort/ort-wasm-simd-threaded.mjs',
  'vendor/ort/ort-wasm-simd-threaded.wasm',
  'vendor/localfold/webgpu/index.js',
  'vendor/localfold/fold/esmfold2/model.js',
  'vendor/localfold/webgpu/esmfold2/fold.js',
  'vendor/localfold/fold/rfd4p/index.js',
  'vendor/rfd3/webgpu/index.js',
  'vendor/rfd3/fixtures/architecture.json',
  'vendor/genie3/webgpu/index.js',
  'vendor/protpardelle/webgpu/index.js',
  'vendor/esmc/webgpu/index.js',
  'vendor/dyna1/webgpu/index.js',
]) {
  if (!existsSync(resolve(buildDir, req))) {
    console.error(`[check:deploy] FAIL: required build asset missing: ${req}`);
    process.exit(1);
  }
}

const buildHeadersText = readFileSync(resolve(buildDir, '_headers'), 'utf8');
if (buildHeadersText.includes('__INLINE_SCRIPT_HASHES__')) {
  console.error('[check:deploy] FAIL: web/build/_headers still contains unreplaced __INLINE_SCRIPT_HASHES__ placeholder.');
  process.exit(1);
}
const topCspLine = buildHeadersText
  .split('\n')
  .find((l) => /^\s+Content-Security-Policy:\s*default-src 'self';/.test(l));
if (!topCspLine) {
  console.error('[check:deploy] FAIL: web/build/_headers is missing top-level Content-Security-Policy header.');
  process.exit(1);
}
const scriptSrcMatch = topCspLine.match(/script-src\s+([^;]+)/);
if (!scriptSrcMatch || !scriptSrcMatch[1].includes("'sha256-") || scriptSrcMatch[1].includes("'unsafe-inline'")) {
  console.error(`[check:deploy] FAIL: unexpected script-src in web/build/_headers: ${topCspLine.trim()}`);
  process.exit(1);
}

const llmsTxtSize = statSync(resolve(buildDir, 'llms.txt')).size;
if (llmsTxtSize <= 500) {
  console.error(`[check:deploy] FAIL: web/build/llms.txt is too small (${llmsTxtSize} bytes <= 500).`);
  process.exit(1);
}

const skillMdSize = statSync(resolve(buildDir, 'skill.md')).size;
if (skillMdSize <= 500) {
  console.error(`[check:deploy] FAIL: web/build/skill.md is too small (${skillMdSize} bytes <= 500).`);
  process.exit(1);
}

// Verify single-source-of-truth parity between server/denovo-mcp.mjs, web/static/denovo-mcp.mjs, and web/build/denovo-mcp.mjs
const repoRootDir = resolve(__dirname, '..');
const serverMcpBytes = readFileSync(resolve(repoRootDir, 'server/denovo-mcp.mjs'));
const staticMcpBytes = readFileSync(resolve(repoRootDir, 'web/static/denovo-mcp.mjs'));
const buildMcpBytes = readFileSync(resolve(buildDir, 'denovo-mcp.mjs'));
if (!serverMcpBytes.equals(staticMcpBytes)) {
  console.error(
    '[check:deploy] FAIL: web/static/denovo-mcp.mjs drifted from server/denovo-mcp.mjs. Run `cp server/denovo-mcp.mjs web/static/denovo-mcp.mjs`.',
  );
  process.exit(1);
}
if (!serverMcpBytes.equals(buildMcpBytes)) {
  console.error(
    '[check:deploy] FAIL: web/build/denovo-mcp.mjs does not match server/denovo-mcp.mjs. Run `npm --prefix web run build`.',
  );
  process.exit(1);
}

// Dynamically forbid any bundled model weights directory anywhere under web/build/vendor/*/weights
const vendorDir = resolve(buildDir, 'vendor');
if (existsSync(vendorDir)) {
  for (const entry of readdirSync(vendorDir, { withFileTypes: true })) {
    if (!entry.isDirectory()) continue;
    const weightsDir = resolve(vendorDir, entry.name, 'weights');
    if (existsSync(weightsDir)) {
      console.error(
        `[check:deploy] FAIL: vendor/${entry.name}/weights should not be bundled in Cloudflare Pages output (serve weights from HuggingFace).`,
      );
      process.exit(1);
    }
  }
}

/** @type {Array<{ path: string; bytes: number }>} */
const files = [];
let totalBytes = 0;

function walk(dir) {
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const full = resolve(dir, entry.name);
    if (entry.isDirectory()) {
      walk(full);
    } else if (entry.isFile()) {
      const size = statSync(full).size;
      totalBytes += size;
      files.push({ path: relative(buildDir, full), bytes: size });
    }
  }
}

walk(buildDir);
files.sort((a, b) => b.bytes - a.bytes);

const oversized = files.filter((f) => f.bytes > CF_MAX_FILE_BYTES);
if (oversized.length > 0) {
  console.error('[check:deploy] FAIL: Files exceed Cloudflare Pages 25 MiB limit:');
  for (const f of oversized) {
    console.error(`  - ${f.path}: ${(f.bytes / 1024 / 1024).toFixed(2)} MiB`);
  }
  process.exit(1);
}

// Ensure every ONNX Runtime Web WASM/MJS runtime filename referenced by built app/worker JS
// actually exists under `web/build/vendor/ort/` (prevents silent runtime 404/SPA-HTML failures
// like onnxruntime-web/webgpu trying to fetch an unshipped >25 MiB asyncify binary).
const ortRefsMissing = [];
const ortRefRe = /ort-wasm-[a-z0-9.-]+\.(?:mjs|wasm)\b/g;
for (const f of files) {
  if (!f.path.startsWith('_app/') || !f.path.endsWith('.js')) continue;
  const text = readFileSync(resolve(buildDir, f.path), 'utf8');
  const refs = new Set(text.match(ortRefRe) || []);
  for (const ref of refs) {
    if (!existsSync(resolve(buildDir, 'vendor/ort', ref))) {
      ortRefsMissing.push({ chunk: f.path, ref });
    }
  }
}
if (ortRefsMissing.length > 0) {
  console.error('[check:deploy] FAIL: Built JS references ORT runtime files missing from vendor/ort/:');
  for (const m of ortRefsMissing) {
    console.error(`  - ${m.chunk} -> vendor/ort/${m.ref}`);
  }
  process.exit(1);
}

// Ensure QuickJS-WASM binary for `code-transform` is present and strictly under 2 MiB
// (catches accidental debug or asyncify variants).
const MAX_QUICKJS_WASM_BYTES = 2 * 1024 * 1024;
const quickJsWasmFiles = files.filter(
  (f) => f.path.includes('emscripten-module') && f.path.endsWith('.wasm'),
);
if (quickJsWasmFiles.length === 0) {
  console.error('[check:deploy] FAIL: QuickJS WASM asset (emscripten-module*.wasm) not found in web/build.');
  process.exit(1);
}
for (const qf of quickJsWasmFiles) {
  if (qf.bytes > MAX_QUICKJS_WASM_BYTES) {
    console.error(
      `[check:deploy] FAIL: QuickJS WASM asset ${qf.path} is ${(qf.bytes / 1024 / 1024).toFixed(2)} MiB (> 2 MiB guard).`,
    );
    process.exit(1);
  }
}

console.log(
  `[check:deploy] PASS: ${files.length} files, ${(totalBytes / 1024 / 1024).toFixed(2)} MiB total (max ${(files[0].bytes / 1024 / 1024).toFixed(2)} MiB < 25 MiB; QuickJS WASM ${(quickJsWasmFiles[0].bytes / 1024).toFixed(1)} KiB)`,
);
console.log('[check:deploy] Largest 5 assets:');
for (const f of files.slice(0, 5)) {
  console.log(`  ${(f.bytes / 1024 / 1024).toFixed(2).padStart(6)} MiB  ${f.path}`);
}
