#!/usr/bin/env node
/**
 * Real-browser E2E smoke suite for denovo.run (Chromium & WebKit).
 * Boots `vite preview` against `web/build` and verifies:
 *  1. Clean SPA hydration with 0 pageerrors and 0 failed same-origin asset loads
 *  2. Welcome modal renders & dismisses cleanly
 *  3. Straight-edge click selection off-center (Issue #104 Safari SVG hit-test regression)
 *  4. Canvas panning works even with Shift held, never drawing .svelte-flow__selection (Issue #104)
 *  5. `?flow=` URL hydration + Model Card Recommended Operating Envelope + 1-click Reset recovery
 *  6. Unsafe `?flow=` step count degrades gracefully with 0 uncaught errors
 *  7. Live `/llms.txt`, ORT WASM/MJS parity, and post-`colabfold-js` vendored ESM imports
 *  8. RFD4 + Artios + BioEmu2 `?flow=` hydration, propagation params, Model Card & Node Studio Input Preview
 *  9. Planner Bar (`WorkflowPlannerBar.svelte`) starter compilation, apply, and non-empty edit mode
 * 10. Mol* Viewer (`MolSuperposeViewer.svelte`) CPU `pdb-input` run, non-zero canvas & zero uncaught Mol* errors
 */

import { spawn } from 'node:child_process';
import { existsSync } from 'node:fs';
import { createServer } from 'node:net';
import { resolve } from 'node:path';
import { chromium, webkit } from 'playwright';

const WEB_DIR = resolve(import.meta.dirname, '..');
const BUILD_INDEX = resolve(WEB_DIR, 'build', 'index.html');

if (!existsSync(BUILD_INDEX)) {
  console.error('[e2e] Missing web/build/index.html — run `npm run build` first.');
  process.exit(1);
}

async function getFreePort() {
  return new Promise((resolvePort, reject) => {
    const srv = createServer();
    srv.unref();
    srv.on('error', reject);
    srv.listen(0, '127.0.0.1', () => {
      const addr = srv.address();
      const port = typeof addr === 'object' && addr ? addr.port : 4185;
      srv.close(() => resolvePort(port));
    });
  });
}

async function waitForServer(url, timeoutMs = 15000) {
  const start = Date.now();
  while (Date.now() - start < timeoutMs) {
    try {
      const res = await fetch(url);
      if (res.ok) return;
    } catch {
      /* server starting */
    }
    await new Promise((r) => setTimeout(r, 200));
  }
  throw new Error(`Preview server did not become ready at ${url} within ${timeoutMs}ms`);
}

function assert(cond, msg) {
  if (!cond) throw new Error(`Assertion failed: ${msg}`);
}

const BROWSER_TYPES = { chromium, webkit };
const requestedBrowsers = (process.env.E2E_BROWSERS || 'chromium,webkit')
  .split(',')
  .map((s) => s.trim().toLowerCase())
  .filter(Boolean);

for (const name of requestedBrowsers) {
  if (!BROWSER_TYPES[name]) {
    console.error(`[e2e] Unknown browser "${name}" (supported: chromium, webkit)`);
    process.exit(1);
  }
}

async function runSuiteForBrowser(browserName, baseUrl) {
  const launchOpts = { headless: true };
  if (browserName === 'chromium' && process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH) {
    launchOpts.executablePath = process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH;
  }
  if (browserName === 'webkit' && process.env.PLAYWRIGHT_WEBKIT_EXECUTABLE_PATH) {
    launchOpts.executablePath = process.env.PLAYWRIGHT_WEBKIT_EXECUTABLE_PATH;
  }

  const browser = await BROWSER_TYPES[browserName].launch(launchOpts);
  try {
    const context = await browser.newContext({ viewport: { width: 1280, height: 800 } });
    const page = await context.newPage();
    page.setDefaultTimeout(15000);

    const pageErrors = [];
    const failedAssets = [];
    page.on('pageerror', (err) => pageErrors.push(String(err)));
    page.on('response', (res) => {
      if (res.url().startsWith(baseUrl) && res.status() >= 400 && !res.url().includes('/api/')) {
        failedAssets.push(`${res.status()} ${res.url()}`);
      }
    });

    // 1. Clean SPA boot & welcome modal
    console.log(`[e2e] (${browserName}) 1/5 boot & welcome modal...`);
    await page.goto(baseUrl, { waitUntil: 'domcontentloaded', timeout: 20000 });
    await page.waitForSelector('.svelte-flow__edge', { timeout: 15000 });
    await page.waitForSelector('.onb-backdrop', { timeout: 10000 });
    await page.waitForTimeout(300);

    const welcomeText = await page.evaluate(
      () => document.querySelector('.onb-backdrop')?.textContent ?? '',
    );
    assert(
      welcomeText.includes('Prototype protein design, prediction, and docking workflows'),
      `[${browserName}] Welcome modal missing expected subtitle`,
    );

    // Dismiss welcome modal via the explicit "Skip & explore" button
    await page.locator('.onb-backdrop .btn-skip').click();
    await page.waitForSelector('.onb-backdrop', { state: 'detached', timeout: 5000 });
    await page.waitForTimeout(250);

    // 2. Straight-edge click selection off-center (Issue #104 Safari SVG hit-test regression)
    console.log(`[e2e] (${browserName}) 2/5 straight-edge click selection...`);
    const straightEdge = await page.evaluate(() => {
      const edges = [...document.querySelectorAll('.svelte-flow__edge')];
      for (const g of edges) {
        const rectEl = g.querySelector('.smart-edge-hit-rect');
        if (!rectEl) continue;
        const r = rectEl.getBoundingClientRect();
        if (r.width >= 10 && r.height >= 10) {
          return {
            id: g.getAttribute('data-id'),
            cx: r.left + r.width / 2,
            cy: r.top + r.height / 2,
          };
        }
      }
      return null;
    });
    assert(straightEdge !== null, `[${browserName}] Expected at least one straight edge with .smart-edge-hit-rect`);

    await page.mouse.click(straightEdge.cx, straightEdge.cy + 6);
    await page.waitForTimeout(250);
    const edgeSelection = await page.evaluate((id) => {
      const g = document.querySelector(`.svelte-flow__edge[data-id="${CSS.escape(id)}"]`);
      return {
        selected: Boolean(g?.classList.contains('selected')),
        hasDeleteBtn: Boolean(document.querySelector('.edge-delete-btn')),
      };
    }, straightEdge.id);
    assert(
      edgeSelection.selected && edgeSelection.hasDeleteBtn,
      `[${browserName}] Straight edge click (+6px) failed: ${JSON.stringify(edgeSelection)}`,
    );

    // 3. Canvas pan drag with Shift held (Issue #104 stuck marquee selection regression)
    console.log(`[e2e] (${browserName}) 3/5 canvas pan with Shift held...`);
    await page.mouse.click(120, 680);
    await page.waitForTimeout(150);
    const vpBefore = await page.evaluate(
      () => document.querySelector('.svelte-flow__viewport')?.getAttribute('style') ?? '',
    );
    await page.keyboard.down('Shift');
    await page.mouse.move(260, 620);
    await page.mouse.down();
    await page.mouse.move(420, 560, { steps: 10 });
    const selectionBoxVisible = await page.evaluate(() =>
      Boolean(document.querySelector('.svelte-flow__selection')),
    );
    await page.mouse.up();
    await page.keyboard.up('Shift');
    const vpAfter = await page.evaluate(
      () => document.querySelector('.svelte-flow__viewport')?.getAttribute('style') ?? '',
    );
    assert(!selectionBoxVisible, `[${browserName}] Marquee .svelte-flow__selection appeared during Shift+drag`);
    assert(vpBefore !== vpAfter, `[${browserName}] Canvas failed to pan during Shift+drag (${vpBefore})`);

    // 4. ?flow= hydration + Model Card Recommended Operating Envelope + Inspector 1-click Reset
    console.log(`[e2e] (${browserName}) 4/5 ?flow= hydration + Model Card envelope + reset...`);
    const flowPage = await context.newPage();
    flowPage.setDefaultTimeout(15000);
    flowPage.on('pageerror', (err) => pageErrors.push(String(err)));
    flowPage.on('response', (res) => {
      if (res.url().startsWith(baseUrl) && res.status() >= 400 && !res.url().includes('/api/')) {
        failedAssets.push(`${res.status()} ${res.url()}`);
      }
    });
    await flowPage.goto(`${baseUrl}?flow=laproteina:mode=sde,steps=250~mpnn~af2`, {
      waitUntil: 'domcontentloaded',
      timeout: 20000,
    });
    await flowPage.waitForSelector('.svelte-flow__node', { timeout: 15000 });
    await flowPage.waitForFunction(
      () => document.querySelectorAll('.svelte-flow__node').length === 3,
      { timeout: 10000 },
    );
    // Dismiss welcome modal if shown on fresh navigation
    if (await flowPage.locator('.onb-backdrop .btn-skip').count()) {
      await flowPage.locator('.onb-backdrop .btn-skip').click();
      await flowPage.waitForSelector('.onb-backdrop', { state: 'detached', timeout: 5000 });
    }
    const flowNodeCount = await flowPage.evaluate(
      () => document.querySelectorAll('.svelte-flow__node').length,
    );
    assert(flowNodeCount === 3, `[${browserName}] Expected 3 nodes from ?flow=, got ${flowNodeCount}`);

    // Select La-Proteina node (first node) and inspect Model Card pill + modal
    await flowPage.locator('.svelte-flow__node').first().click();
    await flowPage.waitForTimeout(250);
    const mcPill = flowPage.locator('.mc-pill').first();
    assert((await mcPill.count()) > 0, `[${browserName}] Expected Model Card pill in Inspector`);
    await mcPill.click();
    await flowPage.waitForSelector('.mc-modal', { timeout: 5000 });
    const modalText = await flowPage.evaluate(
      () => document.querySelector('.mc-modal')?.textContent ?? '',
    );
    assert(
      modalText.includes('Recommended Operating Envelope') && modalText.includes('BELOW RECOMMENDED'),
      `[${browserName}] Model Card modal missing Operating Envelope or BELOW RECOMMENDED banner`,
    );
    await flowPage.keyboard.press('Escape');
    await flowPage.waitForSelector('.mc-modal', { state: 'detached', timeout: 5000 });

    // Click 1-click Reset to 400 in Inspector
    const resetBtn = flowPage.locator('.warn-fix-btn').first();
    assert((await resetBtn.count()) > 0, `[${browserName}] Expected .warn-fix-btn for steps=250 in SDE mode`);
    await resetBtn.click();
    await flowPage.waitForTimeout(200);
    const stepsVal = await flowPage.locator('#param-steps').inputValue();
    assert(stepsVal === '400', `[${browserName}] Expected Reset button to set steps=400, got ${stepsVal}`);
    await flowPage.close();

    // 5. Unsafe ?flow= URL degrades gracefully without crashing
    // Note: returning visitors in this shared BrowserContext intentionally fall back to a
    // clean blank canvas + dismissible Shared link error banner rather than flashing starter nodes.
    console.log(`[e2e] (${browserName}) 5/9 unsafe ?flow= graceful handling...`);
    const badFlowPage = await context.newPage();
    badFlowPage.setDefaultTimeout(15000);
    badFlowPage.on('pageerror', (err) => pageErrors.push(String(err)));
    await badFlowPage.goto(`${baseUrl}?flow=boltzgen:numSteps=50`, {
      waitUntil: 'domcontentloaded',
      timeout: 20000,
    });
    await badFlowPage.waitForSelector('.svelte-flow', { timeout: 15000 });
    await badFlowPage.waitForSelector('.error-banner', { timeout: 15000 });
    const badFlowBanner = await badFlowPage.locator('.error-banner').first().textContent();
    assert(
      Boolean(badFlowBanner?.includes('Shared link error')),
      `[${browserName}] Expected Shared link error banner for invalid ?flow=, got: ${badFlowBanner}`,
    );
    await badFlowPage.waitForTimeout(300);
    await badFlowPage.close();

    // 6. Live /llms.txt, ORT WASM/MJS assets & post-colabfold-js vendored ESM imports
    console.log(`[e2e] (${browserName}) 6/9 /llms.txt, ORT parity & vendored ESM imports...`);
    const llmsRes = await fetch(`${baseUrl}llms.txt`);
    assert(llmsRes.status === 200, `[${browserName}] Expected /llms.txt 200, got ${llmsRes.status}`);
    const llmsText = await llmsRes.text();
    assert(llmsText.length > 500, `[${browserName}] /llms.txt too small (${llmsText.length} bytes)`);
    for (const modelToken of ['artios-backbone', 'artios-potts', 'proton-pottsmpnn', 'bioemu2']) {
      assert(llmsText.includes(modelToken), `[${browserName}] /llms.txt missing ${modelToken}`);
    }
    assert(
      /https:\/\/denovo\.run\/\?flow=/.test(llmsText),
      `[${browserName}] /llms.txt missing canonical ?flow= example URLs`,
    );
    for (const ortRel of [
      'vendor/ort/ort-wasm-simd-threaded.jspi.mjs',
      'vendor/ort/ort-wasm-simd-threaded.jspi.wasm',
      'vendor/ort/ort-wasm-simd-threaded.mjs',
      'vendor/ort/ort-wasm-simd-threaded.wasm',
    ]) {
      const ortRes = await fetch(`${baseUrl}${ortRel}`);
      assert(ortRes.status === 200, `[${browserName}] Missing ORT runtime asset ${ortRel}: ${ortRes.status}`);
    }
    const vendorImportReport = await page.evaluate(async () => {
      const entrypoints = [
        '/vendor/localfold/webgpu/index.js',
        '/vendor/localfold/fold/esmfold2/model.js',
        '/vendor/localfold/webgpu/esmfold2/fold.js',
        '/vendor/localfold/fold/rfd4p/index.js',
        '/vendor/admet-ai/webgpu/index.js',
        '/vendor/aimnet2/index.js',
        '/vendor/stab-ddg/webgpu/index.js',
        '/vendor/palm/webgpu/index.js',
        '/vendor/ablang2/webgpu/index.js',
        '/vendor/idpfold2/src/index.js',
      ];
      const results = [];
      for (const ep of entrypoints) {
        try {
          const mod = await import(ep);
          results.push({ ep, ok: Boolean(mod && typeof mod === 'object'), keys: Object.keys(mod).length });
        } catch (err) {
          results.push({ ep, ok: false, error: String(err) });
        }
      }
      return results;
    });
    for (const r of vendorImportReport) {
      assert(r.ok && r.keys > 0, `[${browserName}] Vendored ESM import failed for ${r.ep}: ${JSON.stringify(r)}`);
    }

    // 7. RFD4 + ArtiosPotts + BioEmu2 propagation ?flow= hydration, params & Node Studio Input Preview
    console.log(`[e2e] (${browserName}) 7/9 RFD4 + Artios + BioEmu2 propagation + Node Studio...`);
    const bioFlowPage = await context.newPage();
    bioFlowPage.setDefaultTimeout(15000);
    bioFlowPage.on('pageerror', (err) => pageErrors.push(String(err)));
    bioFlowPage.on('response', (res) => {
      if (res.url().startsWith(baseUrl) && res.status() >= 400 && !res.url().includes('/api/')) {
        failedAssets.push(`${res.status()} ${res.url()}`);
      }
    });
    await bioFlowPage.goto(
      `${baseUrl}?flow=src:p:mode=demo-bundle~rfd4:rfd4-proteina:nsteps=60~ap:artios-potts:numSequences=4~bio:bioemu2:bioemu2Mode=propagation,numSamples=2,propagationSteps=4;src.structure~bio.template`,
      { waitUntil: 'domcontentloaded', timeout: 20000 },
    );
    await bioFlowPage.waitForFunction(
      () => document.querySelectorAll('.svelte-flow__node').length === 4,
      { timeout: 10000 },
    );
    if (await bioFlowPage.locator('.onb-backdrop .btn-skip').count()) {
      await bioFlowPage.locator('.onb-backdrop .btn-skip').click();
      await bioFlowPage.waitForSelector('.onb-backdrop', { state: 'detached', timeout: 5000 });
    }
    // Check RFD4 node params & Model Card
    const rfd4Node = bioFlowPage.locator('.svelte-flow__node', { hasText: /RFD4/i }).first();
    await rfd4Node.click();
    await bioFlowPage.waitForTimeout(250);
    await bioFlowPage.locator('button[role="tab"]:has-text("Params")').click();
    await bioFlowPage.locator('.adv-details summary').first().click();
    const rfd4Steps = await bioFlowPage.locator('input[aria-label="Diffusion steps"]').first().inputValue();
    assert(rfd4Steps === '60', `[${browserName}] Expected RFD4 nsteps=60, got ${rfd4Steps}`);
    await bioFlowPage.locator('.mc-pill').first().click();
    await bioFlowPage.waitForSelector('.mc-modal', { timeout: 5000 });
    await bioFlowPage.keyboard.press('Escape');
    await bioFlowPage.waitForSelector('.mc-modal', { state: 'detached', timeout: 5000 });

    // Check BioEmu2 propagation params & Node Studio Input Preview
    const bioNode = bioFlowPage.locator('.svelte-flow__node', { hasText: /BioEmu2|LocalFold/i }).first();
    await bioNode.click();
    await bioFlowPage.waitForTimeout(250);
    const bioModeVal = await bioFlowPage
      .locator('label', { hasText: /^Mode\b/ })
      .locator('select')
      .first()
      .inputValue();
    const bioSamplesVal = await bioFlowPage.locator('input[aria-label="BioEmu2 trajectories"]').inputValue();
    const bioPropStepsVal = await bioFlowPage.locator('input[aria-label="BioEmu2 trajectory steps"]').inputValue();
    assert(bioModeVal === 'propagation', `[${browserName}] Expected bioemu2Mode=propagation, got ${bioModeVal}`);
    assert(bioSamplesVal === '2', `[${browserName}] Expected numSamples=2, got ${bioSamplesVal}`);
    assert(bioPropStepsVal === '4', `[${browserName}] Expected propagationSteps=4, got ${bioPropStepsVal}`);

    await bioFlowPage.locator('.studio-launch-btn').click();
    await bioFlowPage.waitForSelector('.studio-shell', { timeout: 5000 });
    await bioFlowPage.waitForTimeout(250);
    await bioFlowPage.keyboard.press('Escape');
    await bioFlowPage.waitForSelector('.studio-shell', { state: 'detached', timeout: 5000 });
    await bioFlowPage.close();

    // 8. Planner Bar (WorkflowPlannerBar.svelte): starter apply & non-empty edit mode
    console.log(`[e2e] (${browserName}) 8/9 Planner Bar starter apply & edit mode...`);
    const plannerPage = await context.newPage();
    plannerPage.setDefaultTimeout(15000);
    plannerPage.on('pageerror', (err) => pageErrors.push(String(err)));
    plannerPage.on('response', (res) => {
      if (res.url().startsWith(baseUrl) && res.status() >= 400 && !res.url().includes('/api/')) {
        failedAssets.push(`${res.status()} ${res.url()}`);
      }
    });
    await plannerPage.goto(baseUrl, { waitUntil: 'domcontentloaded', timeout: 20000 });
    // Returning visitors in this shared BrowserContext intentionally land on a blank canvas;
    // wait for the Planner Bar dock button instead of starter canvas nodes (WebKit clears synchronously).
    await plannerPage.waitForSelector('.dock-ai-btn', { timeout: 15000 });
    if (await plannerPage.locator('.onb-backdrop .btn-skip').count()) {
      await plannerPage.locator('.onb-backdrop .btn-skip').click();
      await plannerPage.waitForSelector('.onb-backdrop', { state: 'detached', timeout: 5000 });
    }
    await plannerPage.locator('.dock-ai-btn').click();
    await plannerPage.waitForSelector('.planner-bar-root .ex-pill', { timeout: 5000 });
    const starterChips = plannerPage.locator('.planner-bar-root .ex-pill');
    const chipCount = await starterChips.count();
    assert(chipCount >= 2, `[${browserName}] Expected >=2 Planner Bar starter chips, got ${chipCount}`);
    const artiosChip = plannerPage.locator('.planner-bar-root .ex-pill', { hasText: /Artios|BioEmu2/i });
    if ((await artiosChip.count()) > 0) {
      await artiosChip.first().click();
    } else {
      await starterChips.first().click();
    }
    await plannerPage.waitForSelector('.planner-bar-root .review-row', { timeout: 5000 });
    const reviewSummary = await plannerPage.locator('.planner-bar-root .review-summary').textContent();
    assert(Boolean(reviewSummary?.trim()), `[${browserName}] Expected non-empty Planner Bar review summary`);
    await plannerPage.locator('.planner-bar-root .btn-apply').click();
    await plannerPage.waitForSelector('.planner-bar-root', { state: 'detached', timeout: 5000 });
    const postApplyNodes = await plannerPage.locator('.svelte-flow__node').count();
    assert(postApplyNodes >= 2, `[${browserName}] Expected >=2 nodes after applying starter plan, got ${postApplyNodes}`);

    // Re-open Planner Bar with non-empty canvas to exercise $state.snapshot + edit chips
    await plannerPage.locator('.dock-ai-btn').click();
    await plannerPage.waitForSelector('.planner-bar-root .bar-textarea', { timeout: 5000 });
    await plannerPage.locator('.planner-bar-root .bar-textarea').fill('add BioEmu2 refold');
    await plannerPage.keyboard.press('Escape');
    await plannerPage.waitForSelector('.planner-bar-root', { state: 'detached', timeout: 5000 });
    await plannerPage.close();

    // 9. Mol* Viewer (MolSuperposeViewer.svelte): auto-loaded pdb-input demo & canvas mount
    console.log(`[e2e] (${browserName}) 9/9 Mol* viewer pdb-input demo render & canvas check...`);
    const molPage = await context.newPage();
    molPage.setDefaultTimeout(15000);
    molPage.on('pageerror', (err) => pageErrors.push(String(err)));
    molPage.on('response', (res) => {
      if (res.url().startsWith(baseUrl) && res.status() >= 400 && !res.url().includes('/api/')) {
        failedAssets.push(`${res.status()} ${res.url()}`);
      }
    });
    await molPage.goto(`${baseUrl}?flow=p:mode=demo-bundle~ap:numSequences=2`, {
      waitUntil: 'domcontentloaded',
      timeout: 20000,
    });
    await molPage.waitForFunction(
      () => document.querySelectorAll('.svelte-flow__node').length === 2,
      { timeout: 10000 },
    );
    if (await molPage.locator('.onb-backdrop .btn-skip').count()) {
      await molPage.locator('.onb-backdrop .btn-skip').click();
      await molPage.waitForSelector('.onb-backdrop', { state: 'detached', timeout: 5000 });
    }
    await molPage.locator('.svelte-flow__node', { hasText: /PDB Input/i }).first().click();
    await molPage.waitForSelector('.geom-strip', { timeout: 10000 });
    const geomText = await molPage.locator('.geom-strip').textContent();
    assert(geomText?.includes('53 aa'), `[${browserName}] Expected 53 aa in .geom-strip, got: ${geomText}`);
    await molPage.waitForSelector('canvas.mol-canvas', { timeout: 10000 });
    await molPage.waitForTimeout(500);
    const canvasBox = await molPage.locator('canvas.mol-canvas').boundingBox();
    assert(
      Boolean(canvasBox && canvasBox.width > 50 && canvasBox.height > 50),
      `[${browserName}] Mol* canvas bounding box too small: ${JSON.stringify(canvasBox)}`,
    );
    const viewerErrCount = await molPage.locator('.mol-card .err-overlay').count();
    assert(
      viewerErrCount === 0,
      `[${browserName}] Mol* viewer rendered error overlay: ${await molPage.locator('.mol-card .err-overlay').allTextContents()}`,
    );
    await molPage.close();

    assert(pageErrors.length === 0, `[${browserName}] Uncaught pageerrors: ${pageErrors.join(' | ')}`);
    assert(failedAssets.length === 0, `[${browserName}] Failed same-origin assets: ${failedAssets.join(' | ')}`);

    console.log(
      `[e2e] PASS (${browserName}): boot, straight-edge click, Shift+drag pan, ?flow= + Model Card envelope + reset, /llms.txt + ORT + vendored ESM, RFD4 + BioEmu2, Planner Bar, Mol* viewer`,
    );
  } finally {
    await browser.close();
  }
}

const port = await getFreePort();
const baseUrl = `http://127.0.0.1:${port}/`;
const viteBin = resolve(WEB_DIR, 'node_modules', 'vite', 'bin', 'vite.js');
const previewProc = spawn(
  process.execPath,
  [viteBin, 'preview', '--host', '127.0.0.1', '--port', String(port), '--strictPort'],
  { cwd: WEB_DIR, stdio: ['ignore', 'pipe', 'pipe'] },
);

let previewLogs = '';
previewProc.stdout.on('data', (d) => (previewLogs += String(d)));
previewProc.stderr.on('data', (d) => (previewLogs += String(d)));

let exitCode = 0;
try {
  await waitForServer(baseUrl);
  for (const name of requestedBrowsers) {
    await runSuiteForBrowser(name, baseUrl);
  }
} catch (err) {
  console.error('[e2e] FAILED:', err);
  if (previewLogs.trim()) {
    console.error('[e2e] vite preview output:\n' + previewLogs.slice(-1500));
  }
  exitCode = 1;
} finally {
  previewProc.kill('SIGTERM');
  process.exit(exitCode);
}
