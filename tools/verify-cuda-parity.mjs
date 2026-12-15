#!/usr/bin/env node
/**
 * Live end-to-end parity & abort verifier for the v1 native CUDA kernel swap.
 *
 * Boots `server/selfhost-server.mjs` twice sequentially on loopback:
 *   1. WebGPU tier (DENOVO_CUDA_BIN_DIR unset)
 *   2. CUDA tier   (DENOVO_CUDA_BIN_DIR set to --cuda-bin-dir)
 *
 * Runs 5 diverse proteins through `/api/run-node` for both AF2 (`monomer`) and ESMFold2
 * (`ef2-fast-600m`), checks Kabsch CA RMSD & mean pLDDT deltas, verifies provenance.executionTier,
 * and exercises mid-fold `/api/cancel` to verify zero orphan `cf-*` processes within 1 s.
 *
 * Usage:
 *   node tools/verify-cuda-parity.mjs --cuda-bin-dir=/tmp/colabfold-cuda-phase0 [--weights-dir=~/.cache/localfold]
 */

import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { execFileSync, spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { decodeWireValue, encodeWireValue } from '../web/src/lib/engine/remote-codec.ts';
import { kabschAlign } from '../web/src/lib/protein-ops/kabsch.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..');

const TEST_SEQUENCES = [
  {
    id: '6MRR',
    sequence: 'GWSTELEKHREELKEFLKKEGITNVEIRIDNGRLEVRVEGGTERLKRFLEELRQKLEKKGYTVDIKIE',
  },
  {
    id: '1UBQ',
    sequence: 'MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG',
  },
  {
    id: '2GB1',
    sequence: 'MTYKLILNGKTLKGETTTEAVDAATAEKVFKQYANDNGVDGEWTYDDATKTFTVTE',
  },
  {
    id: '1ENH',
    sequence: 'RPRTAFSSEQLARLKREFNENRYLTERRRQQLSSELGLNEAQIKIWFQNKRAKI',
  },
  {
    id: '1VII',
    sequence: 'MLSDEDFKAVFGMTRSAFANLPLWKQQNLKKEKGLF',
  },
];

function parseArg(name, fallback = '') {
  const prefix = `--${name}=`;
  const found = process.argv.slice(2).find((a) => a.startsWith(prefix));
  return found ? found.slice(prefix.length) : fallback;
}

const cudaBinDir = path.resolve(
  parseArg('cuda-bin-dir', process.env.DENOVO_CUDA_BIN_DIR || '/tmp/colabfold-cuda-phase0'),
);
const weightsDir = path.resolve(
  parseArg('weights-dir', process.env.DENOVO_CUDA_WEIGHTS_DIR || path.join(os.homedir(), '.cache', 'localfold')),
);
const dataDir = path.resolve(
  parseArg('data-dir', path.join(os.homedir(), '.cache', 'denovo-selfhost', 'profile')),
);
const maxRmsdDelta = Number(parseArg('max-rmsd', '0.1'));
const maxPlddtDelta = Number(parseArg('max-plddt', '1.0'));

function httpGetJson(port, pathname) {
  return new Promise((resolve, reject) => {
    const req = http.request({ host: '127.0.0.1', port, method: 'GET', path: pathname }, (res) => {
      const chunks = [];
      res.on('data', (c) => chunks.push(c));
      res.on('end', () => {
        try {
          resolve({ status: res.statusCode ?? 0, body: JSON.parse(Buffer.concat(chunks).toString('utf8')) });
        } catch (err) {
          reject(err);
        }
      });
    });
    req.on('error', reject);
    req.end();
  });
}

function httpPostJson(port, pathname, body) {
  return new Promise((resolve, reject) => {
    const raw = JSON.stringify(body);
    const req = http.request(
      {
        host: '127.0.0.1',
        port,
        method: 'POST',
        path: pathname,
        headers: { 'Content-Type': 'application/json', 'Content-Length': Buffer.byteLength(raw) },
      },
      (res) => {
        const chunks = [];
        res.on('data', (c) => chunks.push(c));
        res.on('end', () => {
          try {
            resolve({ status: res.statusCode ?? 0, body: JSON.parse(Buffer.concat(chunks).toString('utf8')) });
          } catch {
            resolve({ status: res.statusCode ?? 0, body: Buffer.concat(chunks).toString('utf8') });
          }
        });
      },
    );
    req.on('error', reject);
    req.write(raw);
    req.end();
  });
}

function runSseNode(port, node, inputs, { onStarted } = {}) {
  return new Promise((resolve, reject) => {
    const raw = JSON.stringify({ node, inputs: encodeWireValue(inputs) });
    const req = http.request(
      {
        host: '127.0.0.1',
        port,
        method: 'POST',
        path: '/api/run-node',
        headers: { 'Content-Type': 'application/json', 'Content-Length': Buffer.byteLength(raw) },
      },
      (res) => {
        if ((res.statusCode ?? 0) !== 200) {
          const chunks = [];
          res.on('data', (c) => chunks.push(c));
          res.on('end', () =>
            reject(new Error(`HTTP ${res.statusCode}: ${Buffer.concat(chunks).toString('utf8')}`)),
          );
          return;
        }
        let buf = '';
        let eventName = 'message';
        let settled = false;
        const handleBlock = (block) => {
          let ev = 'message';
          const dataLines = [];
          for (const line of block.split('\n')) {
            if (line.startsWith('event:')) ev = line.slice(6).trim();
            else if (line.startsWith('data:')) dataLines.push(line.slice(5).trim());
          }
          if (dataLines.length === 0) return;
          const payload = JSON.parse(dataLines.join('\n'));
          eventName = ev;
          if (ev === 'started') {
            onStarted?.(payload, req);
          } else if (ev === 'result') {
            settled = true;
            resolve({
              outputs: decodeWireValue(payload.outputs),
              elapsedMs: payload.elapsedMs,
            });
          } else if (ev === 'error') {
            settled = true;
            reject(new Error(payload.message || 'Remote node failed'));
          }
        };
        res.on('data', (chunk) => {
          buf += chunk.toString('utf8');
          let idx;
          while ((idx = buf.indexOf('\n\n')) !== -1) {
            const block = buf.slice(0, idx);
            buf = buf.slice(idx + 2);
            if (block.trim() && !block.trim().startsWith(':')) {
              handleBlock(block);
            }
          }
        });
        res.on('end', () => {
          if (!settled) {
            reject(new Error(`SSE stream ended without result (last event: ${eventName})`));
          }
        });
      },
    );
    req.on('error', reject);
    req.write(raw);
    req.end();
  });
}

async function startServer(envOverrides) {
  const child = spawn(process.execPath, [path.join(REPO_ROOT, 'server', 'selfhost-server.mjs')], {
    cwd: REPO_ROOT,
    env: {
      ...process.env,
      HOST: '127.0.0.1',
      PORT: '18787',
      DENOVO_DATA_DIR: dataDir,
      DENOVO_CUDA_BIN_DIR: '',
      DENOVO_CUDA_WEIGHTS_DIR: '',
      DENOVO_CUDA_MODELS: '',
      ...envOverrides,
    },
    stdio: ['ignore', 'pipe', 'pipe'],
  });

  let logs = '';
  let port = 0;
  const readyPort = await new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error(`Server startup timeout.\nLogs:\n${logs}`)), 60_000);
    const onData = (chunk) => {
      const text = chunk.toString('utf8');
      logs += text;
      const m = text.match(/Listening on http:\/\/127\.0\.0\.1:(\d+)/);
      if (m) port = Number(m[1]);
      if (port > 0 && /Host GPU ready:|software WebGPU/i.test(logs)) {
        clearTimeout(timer);
        resolve(port);
      }
    };
    child.stdout.on('data', onData);
    child.stderr.on('data', onData);
    child.on('exit', (code) => {
      clearTimeout(timer);
      reject(new Error(`Server exited early (code ${code}).\nLogs:\n${logs}`));
    });
  });

  // Wait until /api/health reports ok=true
  for (let i = 0; i < 60; i++) {
    const h = await httpGetJson(readyPort, '/api/health').catch(() => null);
    if (h?.status === 200 && h.body?.ok) {
      return {
        port: readyPort,
        health: h.body,
        logs: () => logs,
        stop: async () => {
          if (child.exitCode === null) {
            child.kill('SIGTERM');
            await new Promise((r) => {
              const t = setTimeout(() => {
                child.kill('SIGKILL');
                r();
              }, 5000);
              child.once('exit', () => {
                clearTimeout(t);
                r();
              });
            });
          }
        },
      };
    }
    await new Promise((r) => setTimeout(r, 500));
  }
  throw new Error(`Health check never became ok.\nLogs:\n${logs}`);
}

function listActiveCfProcesses() {
  try {
    const out = execFileSync('pgrep', ['-fa', 'cf-(af2|ef2)'], { encoding: 'utf8' });
    return out
      .split('\n')
      .map((l) => l.trim())
      .filter((l) => l && !l.includes('pgrep') && !l.includes('verify-cuda-parity'));
  } catch {
    return [];
  }
}

function makeSequenceSet(seqs) {
  return {
    kind: 'SequenceSet',
    id: 'parity-seqset',
    sourceModelId: 'sequence-input',
    candidates: seqs.map((s) => ({
      id: s.id,
      key: s.id,
      sequence: s.sequence,
      chainLengths: [s.sequence.length],
    })),
  };
}

async function runBatchOnServer(port, model, extraParams = {}) {
  const node = {
    id: `parity-${model}`,
    adapterId: 'localfold-af2',
    label: `Parity ${model}`,
    params: {
      model,
      msaMode: 'single',
      seed: 0,
      maxSequences: TEST_SEQUENCES.length,
      maxTotalFolds: TEST_SEQUENCES.length,
      ...extraParams,
    },
  };
  const t0 = Date.now();
  const res = await runSseNode(port, node, { sequences: makeSequenceSet(TEST_SEQUENCES) });
  const folds = res.outputs.folds?.folds ?? [];
  const byId = new Map();
  for (const f of folds) {
    byId.set(f.sequenceId, f);
  }
  return { byId, totalMs: Date.now() - t0 };
}

async function main() {
  console.log(`[parity] CUDA bin dir: ${cudaBinDir}`);
  console.log(`[parity] Weights dir:  ${weightsDir}`);
  console.log(`[parity] Sequences:    ${TEST_SEQUENCES.map((s) => `${s.id}(${s.sequence.length})`).join(', ')}`);

  // 1. Run WebGPU baseline
  console.log('\n[parity] Starting selfhost-server (WebGPU baseline)...');
  const webgpuSrv = await startServer({});
  let webgpuAf2, webgpuEf2;
  try {
    console.log(`[parity] WebGPU server ready on :${webgpuSrv.port} (${webgpuSrv.health.gpu?.description})`);
    webgpuAf2 = await runBatchOnServer(webgpuSrv.port, 'monomer', { recycles: 3, tolerance: 0 });
    console.log(`[parity] WebGPU AF2 monomer finished in ${webgpuAf2.totalMs} ms`);
    webgpuEf2 = await runBatchOnServer(webgpuSrv.port, 'ef2-fast-600m', { esmfold2Steps: 15 });
    console.log(`[parity] WebGPU ESMFold2 finished in ${webgpuEf2.totalMs} ms`);
  } finally {
    await webgpuSrv.stop();
  }

  // 2. Run CUDA kernel-swap tier
  console.log('\n[parity] Starting selfhost-server (CUDA kernel-swap tier)...');
  const cudaSrv = await startServer({
    DENOVO_CUDA_BIN_DIR: cudaBinDir,
    DENOVO_CUDA_WEIGHTS_DIR: weightsDir,
    DENOVO_CUDA_MODELS: 'monomer,ef2-fast-600m',
  });
  let cudaAf2, cudaEf2;
  let abortClean = false;
  let abortElapsedMs = -1;
  try {
    console.log(`[parity] CUDA server ready on :${cudaSrv.port}`);
    cudaAf2 = await runBatchOnServer(cudaSrv.port, 'monomer', { recycles: 3, tolerance: 0 });
    console.log(`[parity] CUDA AF2 monomer finished in ${cudaAf2.totalMs} ms`);
    cudaEf2 = await runBatchOnServer(cudaSrv.port, 'ef2-fast-600m', { esmfold2Steps: 15 });
    console.log(`[parity] CUDA ESMFold2 finished in ${cudaEf2.totalMs} ms`);

    // 3. Live mid-fold abort check (200-step ESMFold2 on 5 sequences -> cancel after 400 ms)
    console.log('\n[parity] Testing mid-fold /api/cancel SIGKILL cleanup...');
    const longNode = {
      id: 'parity-abort-test',
      adapterId: 'localfold-af2',
      label: 'Abort Test',
      params: {
        model: 'ef2-fast-600m',
        msaMode: 'single',
        seed: 0,
        esmfold2Steps: 200,
        maxSequences: 5,
        maxTotalFolds: 5,
      },
    };
    let cancelSentAt = 0;
    await new Promise((resolve) => {
      runSseNode(cudaSrv.port, longNode, { sequences: makeSequenceSet(TEST_SEQUENCES) }, {
        onStarted: (info) => {
          setTimeout(async () => {
            cancelSentAt = Date.now();
            await httpPostJson(cudaSrv.port, '/api/cancel', {
              jobId: info.jobId,
              cancelToken: info.cancelToken,
            });
          }, 400);
        },
      })
        .then(() => resolve())
        .catch(() => resolve());
    });
    // Wait up to 1000 ms for 0 active cf-* processes
    const pollStart = cancelSentAt || Date.now();
    while (Date.now() - pollStart < 1000) {
      if (listActiveCfProcesses().length === 0) {
        abortClean = true;
        abortElapsedMs = Date.now() - pollStart;
        break;
      }
      await new Promise((r) => setTimeout(r, 50));
    }
    if (!abortClean) {
      abortClean = listActiveCfProcesses().length === 0;
      abortElapsedMs = Date.now() - pollStart;
    }
  } finally {
    await cudaSrv.stop();
  }

  // 4. Report exact parity table
  const failures = [];
  const checkModel = (label, webRes, cudaRes) => {
    console.log(`\n=== ${label} (WebGPU ${webRes.totalMs} ms vs CUDA ${cudaRes.totalMs} ms, ${(webRes.totalMs / Math.max(1, cudaRes.totalMs)).toFixed(2)}x) ===`);
    console.log('ID     | Len | CA RMSD (A) | WebGPU pLDDT | CUDA pLDDT | |d_pLDDT| | |d_pTM| | Tier');
    console.log('-------+-----+-------------+--------------+------------+-----------+---------+-----');
    for (const s of TEST_SEQUENCES) {
      const wf = webRes.byId.get(s.id);
      const cf = cudaRes.byId.get(s.id);
      if (!wf || !cf) {
        failures.push(`${label} ${s.id}: missing fold`);
        continue;
      }
      const rmsd = kabschAlign(wf.caCoords, cf.caCoords).rmsd;
      const dPlddt = Math.abs(wf.meanPlddt - cf.meanPlddt);
      const dPtm =
        typeof wf.ptm === 'number' && typeof cf.ptm === 'number'
          ? Math.abs(wf.ptm - cf.ptm)
          : Number.NaN;
      const tier = cf.provenance?.executionTier ?? 'MISSING';
      console.log(
        `${s.id.padEnd(6)} | ${String(s.sequence.length).padStart(3)} | ${rmsd.toFixed(4).padStart(11)} | ${wf.meanPlddt.toFixed(2).padStart(12)} | ${cf.meanPlddt.toFixed(2).padStart(10)} | ${dPlddt.toFixed(3).padStart(9)} | ${(Number.isFinite(dPtm) ? dPtm.toFixed(4) : 'n/a').padStart(7)} | ${tier}`,
      );
      if (tier !== 'cuda') failures.push(`${label} ${s.id}: expected executionTier=cuda, got ${tier}`);
      if (rmsd > maxRmsdDelta) failures.push(`${label} ${s.id}: CA RMSD ${rmsd.toFixed(4)} > ${maxRmsdDelta}`);
      if (dPlddt > maxPlddtDelta) failures.push(`${label} ${s.id}: |d_pLDDT| ${dPlddt.toFixed(3)} > ${maxPlddtDelta}`);
    }
  };

  checkModel('AF2 monomer', webgpuAf2, cudaAf2);
  checkModel('ESMFold2 (ef2-fast-600m)', webgpuEf2, cudaEf2);

  console.log(`\n=== Mid-fold abort check ===`);
  console.log(`Zero orphan cf-* processes within 1s: ${abortClean ? 'PASS' : 'FAIL'} (${abortElapsedMs} ms)`);
  if (!abortClean) failures.push('Mid-fold abort left orphan cf-* process after 1 s');

  if (failures.length > 0) {
    console.error('\n[parity] FAILED:');
    for (const f of failures) console.error('  -', f);
    process.exit(1);
  }
  console.log('\n[parity] ALL GATES PASSED!');
}

main().catch((err) => {
  console.error('[parity] Fatal error:', err);
  process.exit(1);
});
