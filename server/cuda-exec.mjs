// Native CUDA single-fold executor for `server/selfhost-server.mjs`.
// Spawns one isolated `cf-af2` or `cf-ef2` process per fold (no shell, detached process group,
// minimal env, stdin ignored, per-job 0700 mkdtemp), SIGKILLs the process group on abort/shutdown,
// and returns PDB + confidence metrics matching LocalFold WebGPU semantics.

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawn } from 'node:child_process';

/** Map PDS LocalFold modelKey -> upstream colabfold-cuda binary, --model value, and required weight dirs. */
export const CUDA_MODEL_SPECS = Object.freeze({
  monomer: {
    binary: 'cf-af2',
    family: 'af2',
    cfModel: 'model_1_ptm',
    weightDirs: ['model'],
  },
  'monomer-2': {
    binary: 'cf-af2',
    family: 'af2',
    cfModel: 'model_2_ptm',
    weightDirs: ['model', 'model-mono-2-delta'],
  },
  'monomer-3': {
    binary: 'cf-af2',
    family: 'af2',
    cfModel: 'model_3_ptm',
    weightDirs: ['model', 'model-mono-3-delta'],
  },
  'monomer-4': {
    binary: 'cf-af2',
    family: 'af2',
    cfModel: 'model_4_ptm',
    weightDirs: ['model', 'model-mono-4-delta'],
  },
  'monomer-5': {
    binary: 'cf-af2',
    family: 'af2',
    cfModel: 'model_5_ptm',
    weightDirs: ['model', 'model-mono-5-delta'],
  },
  multimer: {
    binary: 'cf-af2',
    family: 'af2',
    cfModel: 'model_1_multimer_v3',
    weightDirs: ['model-multimer'],
  },
  'multimer-2': {
    binary: 'cf-af2',
    family: 'af2',
    cfModel: 'model_2_multimer_v3',
    weightDirs: ['model-multimer', 'model-multi-2-delta'],
  },
  'multimer-3': {
    binary: 'cf-af2',
    family: 'af2',
    cfModel: 'model_3_multimer_v3',
    weightDirs: ['model-multimer', 'model-multi-3-delta'],
  },
  'multimer-4': {
    binary: 'cf-af2',
    family: 'af2',
    cfModel: 'model_4_multimer_v3',
    weightDirs: ['model-multimer', 'model-multi-4-delta'],
  },
  'multimer-5': {
    binary: 'cf-af2',
    family: 'af2',
    cfModel: 'model_5_multimer_v3',
    weightDirs: ['model-multimer', 'model-multi-5-delta'],
  },
  'ef2-fast-600m': {
    binary: 'cf-ef2',
    family: 'ef2',
    cfModel: 'ef2-fast-600m',
    weightDirs: ['model-esmfold2-int5', 'model-esmc-600m-int3'],
  },
  'ef2-fast-300m': {
    binary: 'cf-ef2',
    family: 'ef2',
    cfModel: 'ef2-fast-300m',
    weightDirs: ['model-ef2-fast-300m-int5', 'model-esmc-300m-int3'],
  },
});

const AF2_SEQ_RE = /^[ACDEFGHIKLMNPQRSTVWYX]+$/;
const EF2_SEQ_RE = /^[ACDEFGHIKLMNPQRSTVWY]+$/;
const CHAIN_ID_RE = /^[A-Za-z0-9]{1,4}$/;
const MAX_OUTPUT_LOG_BYTES = 256 * 1024;
// Above 1024 tokens, L*L float32 PAE exceeds 4 MiB raw; keep v1 loopback payloads bounded.
const MAX_PAE_TOKENS = 1536;

/** Build a minimal allowlisted env for cf-* binaries (never leaking DENOVO_API_TOKEN or secrets). */
export function buildMinimalCudaEnv(baseEnv = process.env) {
  const allow = [
    'PATH',
    'HOME',
    'USER',
    'LOGNAME',
    'TMPDIR',
    'TEMP',
    'TMP',
    'LANG',
    'LC_ALL',
    'TZ',
    'LD_LIBRARY_PATH',
    'CUDA_VISIBLE_DEVICES',
    'CUDA_DEVICE_ORDER',
    'CUDA_CACHE_PATH',
    'CUDA_CACHE_MAXSIZE',
  ];
  const env = {};
  for (const k of allow) {
    if (typeof baseEnv[k] === 'string' && baseEnv[k].length > 0) {
      env[k] = baseEnv[k];
    }
  }
  return env;
}

function isExecutableFile(filePath) {
  try {
    const st = fs.statSync(filePath);
    if (!st.isFile()) return false;
    fs.accessSync(filePath, fs.constants.X_OK);
    return true;
  } catch {
    return false;
  }
}

function hasBundleManifest(weightsDir, bundleSubdir) {
  try {
    const manifestPath = path.join(weightsDir, bundleSubdir, 'manifest.json');
    return fs.statSync(manifestPath).isFile();
  } catch {
    return false;
  }
}

/**
 * Probe configured CUDA binary directory + weights directory without mutating anything.
 * Only models whose binary is executable AND whose weight bundle manifests already exist on disk
 * are enabled (prevents silent mid-job network downloads against the 600 s job deadline).
 */
export function probeCudaConfig(options = {}) {
  const binDir = String(options.binDir ?? process.env.DENOVO_CUDA_BIN_DIR ?? '').trim();
  if (!binDir) {
    return {
      enabled: false,
      binDir: '',
      weightsDir: '',
      models: [],
      binaries: {},
      missingWeights: {},
    };
  }

  const resolvedBinDir = path.resolve(binDir);
  const rawWeightsDir = String(
    options.weightsDir ?? process.env.DENOVO_CUDA_WEIGHTS_DIR ?? path.join(os.homedir(), '.cache', 'localfold'),
  ).trim();
  const resolvedWeightsDir = path.resolve(rawWeightsDir);

  const rawAllowlist = options.models ?? process.env.DENOVO_CUDA_MODELS ?? '';
  const requestedList = Array.isArray(rawAllowlist)
    ? rawAllowlist.map((s) => String(s).trim()).filter(Boolean)
    : String(rawAllowlist)
        .split(',')
        .map((s) => s.trim())
        .filter(Boolean);
  const allowSet = requestedList.length > 0 ? new Set(requestedList) : null;

  const binaries = {
    'cf-af2': isExecutableFile(path.join(resolvedBinDir, 'cf-af2'))
      ? path.join(resolvedBinDir, 'cf-af2')
      : null,
    'cf-ef2': isExecutableFile(path.join(resolvedBinDir, 'cf-ef2'))
      ? path.join(resolvedBinDir, 'cf-ef2')
      : null,
  };

  const models = [];
  const missingWeights = {};

  for (const [modelKey, spec] of Object.entries(CUDA_MODEL_SPECS)) {
    if (allowSet && !allowSet.has(modelKey)) continue;
    if (!binaries[spec.binary]) continue;
    const missing = spec.weightDirs.filter((sub) => !hasBundleManifest(resolvedWeightsDir, sub));
    if (missing.length > 0) {
      missingWeights[modelKey] = missing;
      continue;
    }
    models.push(modelKey);
  }

  return {
    enabled: models.length > 0,
    binDir: resolvedBinDir,
    weightsDir: resolvedWeightsDir,
    models,
    binaries,
    missingWeights,
  };
}

/** Extract per-residue CA B-factors from a cf-af2 PDB file (AF2 writes residue pLDDT on [0, 100]). */
export function extractCaPlddtFromPdb(pdbText) {
  const out = [];
  const lines = String(pdbText || '').split(/\r?\n/);
  for (const line of lines) {
    if (!line.startsWith('ATOM  ')) continue;
    if (line.slice(12, 16).trim() !== 'CA') continue;
    const raw = Number(line.slice(60, 66).trim());
    if (!Number.isFinite(raw)) {
      throw new Error('Nonfinite CA B-factor in CUDA PDB output.');
    }
    out.push(raw);
  }
  return out;
}

/** Parse pass count from cf-af2 stdout: `-> out.pdb  (4 passes, 84.1 ms)`. */
export function parseAf2PassesRun(stdoutText) {
  const m = String(stdoutText || '').match(/\((\d+)\s+passes?,/);
  if (!m) return null;
  const n = Number(m[1]);
  return Number.isInteger(n) && n >= 1 ? n : null;
}

/** Parse executed diffusion steps from cf-ef2 stdout: `sampler 27.5 ms (11 steps)`. */
export function parseEf2StepsRun(stdoutText) {
  const m = String(stdoutText || '').match(/sampler\s+[\d.]+\s*ms\s*\((\d+)\s+steps?\)/i);
  if (!m) return null;
  const n = Number(m[1]);
  return Number.isInteger(n) && n >= 1 ? n : null;
}

/** Flatten a numeric LxL nested PAE matrix to a base64-encoded Float32Array (little-endian). */
export function encodePaeMatrixBase64(paeMatrix, expectedTokens) {
  if (!Array.isArray(paeMatrix) || paeMatrix.length !== expectedTokens) {
    return null;
  }
  if (expectedTokens > MAX_PAE_TOKENS) {
    return null;
  }
  const f32 = new Float32Array(expectedTokens * expectedTokens);
  let idx = 0;
  for (let r = 0; r < expectedTokens; r++) {
    const row = paeMatrix[r];
    if (!Array.isArray(row) || row.length !== expectedTokens) {
      return null;
    }
    for (let c = 0; c < expectedTokens; c++) {
      const v = Number(row[c]);
      if (!Number.isFinite(v)) {
        throw new Error('Nonfinite PAE value returned by CUDA binary.');
      }
      f32[idx++] = v;
    }
  }
  return Buffer.from(f32.buffer, f32.byteOffset, f32.byteLength).toString('base64');
}

function killProcessGroup(pgid) {
  if (!Number.isInteger(pgid) || pgid <= 1) return;
  try {
    process.kill(-pgid, 'SIGKILL');
  } catch (err) {
    if (err && err.code !== 'ESRCH') {
      try {
        process.kill(pgid, 'SIGKILL');
      } catch {
        /* ignore */
      }
    }
  }
}

function readPidFileEntries(pidFilePath) {
  if (!pidFilePath) return [];
  try {
    const raw = fs.readFileSync(pidFilePath, 'utf8');
    return raw
      .split(/\r?\n/)
      .map((line) => Number(line.trim()))
      .filter((n) => Number.isInteger(n) && n > 1);
  } catch {
    return [];
  }
}

function writePidFileEntries(pidFilePath, pids) {
  if (!pidFilePath) return;
  try {
    if (pids.size === 0) {
      fs.rmSync(pidFilePath, { force: true });
      return;
    }
    fs.mkdirSync(path.dirname(pidFilePath), { recursive: true });
    fs.writeFileSync(pidFilePath, `${[...pids].join('\n')}\n`, { mode: 0o600 });
  } catch {
    /* best effort */
  }
}

/** Validate and normalize a single CUDA fold request payload. */
export function validateCudaFoldRequest(body, enabledModels, maxFoldResidues = 1536) {
  if (!body || typeof body !== 'object') {
    throw new Error('CUDA fold request body must be a JSON object.');
  }
  const modelKey = typeof body.modelKey === 'string' ? body.modelKey.trim() : '';
  if (!modelKey || !enabledModels.includes(modelKey)) {
    throw new Error(`CUDA model "${modelKey || '(empty)'}" is not enabled on this host.`);
  }
  const spec = CUDA_MODEL_SPECS[modelKey];
  if (!spec) {
    throw new Error(`Unsupported CUDA model "${modelKey}".`);
  }

  if (!Array.isArray(body.chainSeqs) || body.chainSeqs.length === 0 || body.chainSeqs.length > 62) {
    throw new Error('CUDA fold requires 1 to 62 protein chain sequences.');
  }
  const seqRe = spec.family === 'ef2' ? EF2_SEQ_RE : AF2_SEQ_RE;
  const chainSeqs = [];
  let totalResidues = 0;
  for (let i = 0; i < body.chainSeqs.length; i++) {
    const seq = typeof body.chainSeqs[i] === 'string' ? body.chainSeqs[i].trim().toUpperCase() : '';
    if (!seq || !seqRe.test(seq)) {
      throw new Error(`Invalid protein sequence for chain #${i + 1} in CUDA fold request.`);
    }
    chainSeqs.push(seq);
    totalResidues += seq.length;
  }
  if (totalResidues < 5 || totalResidues > maxFoldResidues) {
    throw new Error(
      `CUDA fold length ${totalResidues} aa is outside allowed bounds [5, ${maxFoldResidues}].`,
    );
  }
  if (spec.family === 'af2' && spec.cfModel.endsWith('_ptm') && chainSeqs.length > 1) {
    throw new Error('AF2 monomer multi-chain folding is routed to WebGPU in v1.');
  }

  let chainIds = [];
  if (Array.isArray(body.chainIds) && body.chainIds.length === chainSeqs.length) {
    const seen = new Set();
    for (let i = 0; i < body.chainIds.length; i++) {
      const id = typeof body.chainIds[i] === 'string' ? body.chainIds[i].trim() : '';
      if (!CHAIN_ID_RE.test(id) || seen.has(id)) {
        throw new Error(`Invalid or duplicate chain ID "${id}" in CUDA fold request.`);
      }
      seen.add(id);
      chainIds.push(id);
    }
  } else {
    chainIds = chainSeqs.map((_, i) =>
      i < 26 ? String.fromCharCode(65 + i) : `C${i + 1}`,
    );
  }

  const rawSeed = Number(body.seed ?? 0);
  const seed = Number.isFinite(rawSeed) ? Math.max(0, Math.trunc(rawSeed)) : 0;

  if (spec.family === 'af2') {
    const rawRecycles = Number(body.recycles ?? 3);
    const recycles = Number.isFinite(rawRecycles)
      ? Math.max(0, Math.min(20, Math.round(rawRecycles)))
      : 3;
    const rawMaxMsa = Number(body.maxMsaSequences ?? 512);
    const maxMsaSequences = Number.isFinite(rawMaxMsa)
      ? Math.max(1, Math.min(512, Math.round(rawMaxMsa)))
      : 512;
    const rawMaxExtra = Number(body.maxExtraSequences ?? 1024);
    const maxExtraSequences = Number.isFinite(rawMaxExtra)
      ? Math.max(1, Math.min(5120, Math.round(rawMaxExtra)))
      : 1024;
    const rawMask = Number(body.maskFraction ?? 0.15);
    const maskFraction = Number.isFinite(rawMask) ? Math.max(0, Math.min(1, rawMask)) : 0.15;
    const rawTol = Number(body.tolerance ?? 0);
    const tolerance = Number.isFinite(rawTol) && rawTol > 0 ? Math.min(20, rawTol) : 0;
    const a3m = typeof body.a3m === 'string' && body.a3m.length > 0 ? body.a3m : null;

    return {
      spec,
      modelKey,
      chainSeqs,
      chainIds,
      totalResidues,
      seed,
      recycles,
      maxMsaSequences,
      maxExtraSequences,
      maskFraction,
      tolerance,
      a3m,
    };
  }

  // ESMFold2
  const rawSteps = Number(body.steps ?? 15);
  const steps = Number.isFinite(rawSteps) ? Math.max(15, Math.min(200, Math.round(rawSteps))) : 15;
  return {
    spec,
    modelKey,
    chainSeqs,
    chainIds,
    totalResidues,
    seed,
    steps,
  };
}

/**
 * Create a native CUDA executor bound to a probed `colabfold-cuda` installation.
 * Sweeps stale child process groups recorded in `pidFilePath` on startup and guarantees
 * synchronous SIGKILL of all active child process groups on `killAll()`.
 */
export function createCudaExecutor(options = {}) {
  const probe = probeCudaConfig(options);
  const pidFilePath = options.pidFilePath ? path.resolve(options.pidFilePath) : null;
  const maxFoldResidues =
    typeof options.maxFoldResidues === 'number' && Number.isFinite(options.maxFoldResidues)
      ? Math.max(64, Math.round(options.maxFoldResidues))
      : 1536;
  const noFp8 = options.noFp8 !== false; // default true: keeps parity with WebGPU/A100 arithmetic
  const spawnImpl = options.spawnImpl ?? spawn;

  // Orphan sweep from a previous crashed server instance
  if (pidFilePath) {
    const stalePids = readPidFileEntries(pidFilePath);
    for (const stalePgid of stalePids) {
      // Only kill processes that look like cf-af2 / cf-ef2 when /proc is readable
      let safeToKill = false;
      try {
        const cmdline = fs.readFileSync(`/proc/${stalePgid}/cmdline`, 'utf8');
        if (cmdline.includes('cf-af2') || cmdline.includes('cf-ef2')) {
          safeToKill = true;
        }
      } catch {
        safeToKill = false;
      }
      if (safeToKill) {
        killProcessGroup(stalePgid);
      }
    }
    try {
      fs.rmSync(pidFilePath, { force: true });
    } catch {
      /* ignore */
    }
  }

  const activePgids = new Set();

  function trackChild(pid) {
    if (!Number.isInteger(pid) || pid <= 1) return;
    activePgids.add(pid);
    writePidFileEntries(pidFilePath, activePgids);
  }

  function untrackChild(pid) {
    if (!Number.isInteger(pid) || pid <= 1) return;
    if (activePgids.delete(pid)) {
      writePidFileEntries(pidFilePath, activePgids);
    }
  }

  function killAll() {
    for (const pgid of [...activePgids]) {
      killProcessGroup(pgid);
      activePgids.delete(pgid);
    }
    writePidFileEntries(pidFilePath, activePgids);
  }

  async function runFold(body, { signal } = {}) {
    if (!probe.enabled) {
      throw new Error('Native CUDA folding is not enabled on this server.');
    }
    if (signal?.aborted) {
      throw new Error('Workflow run cancelled');
    }

    const req = validateCudaFoldRequest(body, probe.models, maxFoldResidues);
    const binPath = probe.binaries[req.spec.binary];
    if (!binPath) {
      throw new Error(`CUDA binary "${req.spec.binary}" is unavailable.`);
    }

    const startedAt = Date.now();
    const jobDir = fs.mkdtempSync(path.join(os.tmpdir(), 'denovo-cuda-'));
    try {
      fs.chmodSync(jobDir, 0o700);
      const jobJsonPath = path.join(jobDir, 'job.json');
      const outPdbPath = path.join(jobDir, 'out.pdb');
      const jobDoc = {
        name: 'denovo',
        modelSeeds: [req.seed],
        sequences: req.chainSeqs.map((sequence, idx) => ({
          protein: {
            id: req.chainIds[idx],
            sequence,
          },
        })),
      };
      fs.writeFileSync(jobJsonPath, JSON.stringify(jobDoc), { mode: 0o600 });

      const args = [
        `--job=${jobJsonPath}`,
        `--model=${req.spec.cfModel}`,
        `--weights-dir=${probe.weightsDir}`,
        `--out=${outPdbPath}`,
        `--seed=${req.seed}`,
      ];
      if (noFp8) {
        args.push('--no-fp8');
      }

      if (req.spec.family === 'af2') {
        args.push(
          `--recycles=${req.recycles}`,
          `--max-msa=${req.maxMsaSequences}`,
          `--max-extra=${req.maxExtraSequences}`,
          `--msa-mask=${req.maskFraction}`,
        );
        if (req.tolerance > 0) {
          args.push(`--tolerance=${req.tolerance}`);
        }
        if (req.a3m) {
          const a3mPath = path.join(jobDir, 'input.a3m');
          fs.writeFileSync(a3mPath, req.a3m, { mode: 0o600 });
          args.push(`--a3m=${a3mPath}`);
        }
      } else {
        args.push(`--steps=${req.steps}`);
      }

      const { stdout, stderr, exitCode, exitSignal, aborted } = await new Promise((resolve, reject) => {
        const child = spawnImpl(binPath, args, {
          cwd: jobDir,
          detached: true,
          stdio: ['ignore', 'pipe', 'pipe'],
          env: buildMinimalCudaEnv(),
        });

        const pid = child.pid;
        trackChild(pid);

        let stdoutBuf = '';
        let stderrBuf = '';
        let settled = false;
        let wasAborted = false;

        const appendBounded = (prev, chunk) => {
          const next = prev + chunk.toString('utf8');
          return next.length > MAX_OUTPUT_LOG_BYTES
            ? next.slice(next.length - MAX_OUTPUT_LOG_BYTES)
            : next;
        };

        child.stdout?.on('data', (chunk) => {
          stdoutBuf = appendBounded(stdoutBuf, chunk);
        });
        child.stderr?.on('data', (chunk) => {
          stderrBuf = appendBounded(stderrBuf, chunk);
        });

        const onAbort = () => {
          wasAborted = true;
          killProcessGroup(pid);
        };
        if (signal) {
          if (signal.aborted) {
            onAbort();
          } else {
            signal.addEventListener('abort', onAbort, { once: true });
          }
        }

        const finish = (err, res) => {
          if (settled) return;
          settled = true;
          signal?.removeEventListener('abort', onAbort);
          untrackChild(pid);
          if (err) reject(err);
          else resolve(res);
        };

        child.on('error', (err) => {
          killProcessGroup(pid);
          finish(err);
        });

        child.on('close', (code, sig) => {
          finish(null, {
            stdout: stdoutBuf,
            stderr: stderrBuf,
            exitCode: code,
            exitSignal: sig,
            aborted: wasAborted,
          });
        });
      });

      if (aborted || signal?.aborted) {
        throw new Error('Workflow run cancelled');
      }
      if (exitCode !== 0) {
        const detail = (stderr || stdout || `exit ${exitCode ?? exitSignal ?? 'unknown'}`).trim();
        const firstLine = detail.split(/\r?\n/).filter(Boolean).slice(-3).join(' | ');
        throw new Error(`CUDA ${req.spec.binary} (${req.modelKey}) failed: ${firstLine}`);
      }

      const pdbText = fs.readFileSync(outPdbPath, 'utf8');
      const confPath = path.join(jobDir, 'out_confidences.json');
      const summaryPath = path.join(jobDir, 'out_summary_confidences.json');
      const conf = JSON.parse(fs.readFileSync(confPath, 'utf8'));
      const summary = JSON.parse(fs.readFileSync(summaryPath, 'utf8'));

      let plddt;
      if (req.spec.family === 'ef2') {
        if (!Array.isArray(conf.token_plddts) || conf.token_plddts.length !== req.totalResidues) {
          throw new Error(
            `CUDA cf-ef2 returned ${Array.isArray(conf.token_plddts) ? conf.token_plddts.length : 0} token_plddts for ${req.totalResidues} residues.`,
          );
        }
        plddt = conf.token_plddts.map((v) => {
          const n = Number(v);
          if (!Number.isFinite(n)) throw new Error('Nonfinite token_plddts from CUDA cf-ef2.');
          return n;
        });
      } else {
        plddt = extractCaPlddtFromPdb(pdbText);
        if (plddt.length !== req.totalResidues) {
          throw new Error(
            `CUDA cf-af2 PDB has ${plddt.length} CA atoms for ${req.totalResidues} input residues.`,
          );
        }
      }

      const paeBase64 = encodePaeMatrixBase64(conf.pae, req.totalResidues);
      const ptm = typeof summary.ptm === 'number' && Number.isFinite(summary.ptm) ? summary.ptm : null;
      const iptm =
        typeof summary.iptm === 'number' && Number.isFinite(summary.iptm) ? summary.iptm : null;
      const chainPtm = Array.isArray(summary.chain_ptm) ? summary.chain_ptm : undefined;
      const chainIptm = Array.isArray(summary.chain_iptm) ? summary.chain_iptm : undefined;
      const chainPairIptm = Array.isArray(summary.chain_pair_iptm)
        ? summary.chain_pair_iptm
        : undefined;

      let recyclesRun;
      let earlyStopped;
      let diffusionStepsRun;
      if (req.spec.family === 'af2') {
        const passes = parseAf2PassesRun(stdout);
        recyclesRun = passes !== null ? Math.max(0, passes - 1) : req.recycles;
        earlyStopped = recyclesRun < req.recycles;
      } else {
        const stepsRun = parseEf2StepsRun(stdout);
        if (stepsRun !== null) {
          diffusionStepsRun = stepsRun;
        }
      }

      return {
        ok: true,
        modelKey: req.modelKey,
        binary: req.spec.binary,
        pdbText,
        plddt,
        ...(paeBase64 ? { paeBase64, paeSize: req.totalResidues } : {}),
        ptm,
        iptm,
        ...(chainPtm ? { chainPtm } : {}),
        ...(chainIptm ? { chainIptm } : {}),
        ...(chainPairIptm ? { chainPairIptm } : {}),
        ...(recyclesRun !== undefined ? { recyclesRun } : {}),
        ...(earlyStopped !== undefined ? { earlyStopped } : {}),
        ...(diffusionStepsRun !== undefined ? { diffusionStepsRun } : {}),
        elapsedMs: Date.now() - startedAt,
      };
    } finally {
      try {
        fs.rmSync(jobDir, { recursive: true, force: true });
      } catch {
        /* ignore cleanup errors */
      }
    }
  }

  return {
    ...probe,
    runFold,
    killAll,
    getActiveCount: () => activePgids.size,
  };
}
