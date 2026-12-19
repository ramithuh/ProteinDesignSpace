/// <reference lib="webworker" />
// Layer 3 Plugin Worker — aimnet2 (AIMNet2 wB97M-D3 MLIP, MIT · ramithuh/denovo-webgpu-models)
// Wrapped in Layer 1 `createWorkerHarness()` for standardized lifecycle, progress, and disposal.

import { evictCachedUrls, fetchCachedBytes } from '$lib/engine/opfs-cache';
import { createWorkerHarness, fnv1a, type WorkerRunContext } from '$lib/kernel';
import type {
  PropertyTableArtifact,
  PropertyTableColumn,
  PropertyTableRow,
  SmallMoleculeArtifact,
  StructureArtifact,
} from '$lib/engine/types';
import {
  computeCenteredRmsd,
  computeDipoleDebye,
  computeMaxForce,
  computeMoleculeGeometry,
  formatMolecularFormula,
  parseChargeOverride,
  splitXyzFrames,
} from './helpers';
import { AIMNET2_WEIGHTS_BASE_URL } from './manifest';
import {
  isRcsbCcdCode,
  protonateHeavyLigand,
  selectPrimaryPdbLigand,
  type AimnetMolLike,
} from './protonate';

declare const self: DedicatedWorkerGlobalScope;

const VENDOR_VERSION = 1;
const MAX_MOLECULES_PER_RUN = 64;
const MAX_ATOMS_PER_MOLECULE = 512;

type TaskMode = 'relax' | 'evaluate';
type EnsembleMode = 'ensemble' | 'single';
type OptimizerKind = 'lbfgs' | 'fire';
type Backend = 'webgpu' | 'cpu';

/* eslint-disable @typescript-eslint/no-explicit-any */
let aimnetMod: any = null;
let engine: any = null;
let loadedKey: string | null = null;
let activeBackend: Backend = 'webgpu';
let fallbackNote: string | undefined;

function vendorUrl(rel: string): string {
  return new URL(`/vendor/aimnet2/${rel}?v=${VENDOR_VERSION}`, self.location.origin).href;
}

function resolveBaseUrl(params: Record<string, unknown>): string {
  const override = String(params.weightsBaseUrl ?? '').trim();
  const envUrl = (import.meta.env.VITE_AIMNET2_WEIGHTS_URL as string | undefined)?.trim();
  return (override || envUrl || AIMNET2_WEIGHTS_BASE_URL).replace(/\/+$/, '');
}

function webGpuAvailable(): boolean {
  return typeof navigator !== 'undefined' && 'gpu' in navigator && Boolean(navigator.gpu);
}

function releaseEngine(): void {
  try {
    engine?.destroy?.();
  } catch {
    /* ignore */
  }
  engine = null;
  loadedKey = null;
}

async function evictOpfsKey(cacheKey: string): Promise<void> {
  if (typeof navigator === 'undefined' || !navigator.storage?.getDirectory) return;
  try {
    const root = await navigator.storage.getDirectory();
    const dir = await root.getDirectoryHandle('denovo-weights', { create: false });
    await dir.removeEntry(cacheKey).catch(() => {});
  } catch {
    /* ignore */
  }
}

function makeShardFetcher(
  ctx: WorkerRunContext,
  baseUrl: string,
  tag: string,
  onFile: (url: string, cacheKey: string) => void,
  bypassCache = false,
): (filename: string, shardMeta?: { bytes?: number }) => Promise<Uint8Array> {
  return async (filename: string, shardMeta?: { bytes?: number }): Promise<Uint8Array> => {
    ctx.signal.throwIfAborted();
    const url = `${baseUrl}/${filename}`;
    const cacheKey = `aimnet2_${fnv1a(url)}_${filename}`.replace(/[^a-zA-Z0-9._-]/g, '_');
    const expectedBytes = Number(shardMeta?.bytes ?? 0);
    onFile(url, cacheKey);

    if (!bypassCache) {
      const bytes = await fetchCachedBytes(
        cacheKey,
        url,
        (p) => {
          if (p.total > 256 * 1024) {
            ctx.progress(
              'weights',
              Math.min(0.55, 0.06 + (p.loaded / p.total) * 0.45),
              `AIMNet2 weights (${tag} · ${filename}): ${(p.loaded / 2 ** 20).toFixed(1)} / ${(p.total / 2 ** 20).toFixed(1)} MiB`,
            );
          }
        },
        ctx.signal,
      );
      if (expectedBytes <= 0 || bytes.byteLength === expectedBytes) {
        return bytes;
      }
      await evictOpfsKey(cacheKey);
      await evictCachedUrls([url]);
    }

    let lastErr: unknown = null;
    for (let attempt = 0; attempt < 5; attempt++) {
      ctx.signal.throwIfAborted();
      if (attempt > 0) {
        await new Promise((r) => setTimeout(r, 250 * attempt));
      }
      try {
        const resp = await fetch(url, { signal: ctx.signal, cache: 'no-store' });
        if (!resp.ok) {
          lastErr = new Error(`HTTP ${resp.status}: ${url}`);
          continue;
        }
        const ab = await resp.arrayBuffer();
        const u8 = new Uint8Array(ab);
        if (expectedBytes <= 0 || u8.byteLength === expectedBytes) return u8;
        lastErr = new Error(
          `Truncated download for ${url} (${u8.byteLength}/${expectedBytes} bytes)`,
        );
      } catch (err) {
        if (ctx.signal.aborted) throw err;
        lastErr = err;
      }
    }
    throw (
      lastErr instanceof Error
        ? lastErr
        : new Error(`Truncated download for ${url} after 5 attempts`)
    );
  };
}

async function ensureEngine(
  ctx: WorkerRunContext,
  baseUrl: string,
  ensembleMode: EnsembleMode,
): Promise<any> {
  const members = ensembleMode === 'ensemble' ? [0, 1, 2, 3] : [0];
  const wantGpu = webGpuAvailable();
  const key = `${baseUrl}|${members.join(',')}|${wantGpu ? 'gpu' : 'cpu'}`;
  if (engine && loadedKey === key) return engine;
  releaseEngine();

  if (!aimnetMod) {
    ctx.progress('init', 0.03, 'Loading AIMNet2 WebGPU runtime...');
    aimnetMod = await import(/* @vite-ignore */ vendorUrl('index.js'));
  }

  const tag = ensembleMode === 'ensemble' ? '4× ens' : 'm0';

  const loadOnce = async (attempt: number): Promise<any> => {
    const fetchedUrls: string[] = [];
    const fetchedKeys: string[] = [];
    const fetchShard = makeShardFetcher(
      ctx,
      baseUrl,
      tag,
      (url, cacheKey) => {
        fetchedUrls.push(url);
        fetchedKeys.push(cacheKey);
      },
      attempt > 0,
    );

    try {
      const weights = await aimnetMod.loadWeights({
        baseUrl,
        members,
        fetchShard,
        verifyHash: true,
        onProgress: (ev: any) => {
          if (ev?.total > 0) {
            const frac = Math.min(1, ev.loaded / ev.total);
            ctx.progress(
              'weights',
              0.06 + frac * 0.48,
              `AIMNet2 weights (${tag}): ${Math.round(frac * 100)}%`,
            );
          }
        },
      });

      ctx.signal.throwIfAborted();
      fallbackNote = undefined;
      if (wantGpu) {
        try {
          ctx.progress('init', 0.56, 'Compiling AIMNet2 WGSL compute shaders...');
          const gpuEngine = await aimnetMod.createAimnet2WebGPU(weights, { requireHardware: true });
          activeBackend = 'webgpu';
          return gpuEngine;
        } catch (gpuErr) {
          const msg = gpuErr instanceof Error ? gpuErr.message : String(gpuErr);
          fallbackNote = `CPU float64 fallback (${msg})`;
          ctx.progress('init', 0.56, 'Hardware WebGPU unavailable — falling back to AIMNet2 CPU engine...');
          activeBackend = 'cpu';
          return aimnetMod.createAimnet2CPU(weights);
        }
      }
      fallbackNote = 'CPU float64 fallback (WebGPU unavailable)';
      activeBackend = 'cpu';
      return aimnetMod.createAimnet2CPU(weights);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      if (
        attempt < 2 &&
        !ctx.signal.aborted &&
        (err instanceof SyntaxError ||
          /sha-?256|checksum|truncated|manifest|mismatch|json|unexpected token|byte/i.test(msg))
      ) {
        await Promise.all(fetchedKeys.map((k) => evictOpfsKey(k)));
        await evictCachedUrls(fetchedUrls);
        return await loadOnce(attempt + 1);
      }
      throw err;
    }
  };

  engine = await loadOnce(0);
  loadedKey = key;
  return engine;
}

const ccdSdfCache = new Map<string, string>();

async function fetchRcsbCcdTemplate(
  mod: any,
  resName: string,
  signal: AbortSignal,
): Promise<AimnetMolLike | null> {
  const ccd = resName.trim().toUpperCase();
  if (!isRcsbCcdCode(ccd)) return null;
  let sdf = ccdSdfCache.get(ccd);
  if (!sdf) {
    try {
      const url = `https://files.rcsb.org/ligands/download/${encodeURIComponent(ccd)}_ideal.sdf`;
      const resp = await fetch(url, { signal });
      if (!resp.ok) return null;
      const text = await resp.text();
      if (!text.includes('V2000')) return null;
      sdf = text;
      ccdSdfCache.set(ccd, sdf);
    } catch {
      return null;
    }
  }
  try {
    return mod.parseSDF(sdf) as AimnetMolLike;
  } catch {
    return null;
  }
}

async function parseInputMolecules(
  ctx: WorkerRunContext,
  mod: any,
  inputs: Record<string, any>,
  params: Record<string, unknown>,
  chargeOverride: number | null,
  addHydrogens: 'auto' | 'never',
): Promise<any[]> {
  const upstreamLigands = inputs.ligands as SmallMoleculeArtifact | undefined;
  const upstreamStruct = inputs.structure as StructureArtifact | undefined;
  const ligandResName = String(params.ligandResName ?? '').trim().toUpperCase() || undefined;
  const mols: any[] = [];

  if (upstreamLigands && upstreamLigands.kind === 'SmallMoleculeArtifact') {
    if (!upstreamLigands.items || upstreamLigands.items.length === 0) {
      throw new Error('Upstream SmallMoleculeArtifact contains zero molecules.');
    }
    for (let idx = 0; idx < upstreamLigands.items.length; idx++) {
      const item = upstreamLigands.items[idx];
      let parsedList: any[] = [];
      if (item.sdfText && item.sdfText.trim()) {
        parsedList = mod.parseSDFAll(item.sdfText);
      } else if (item.xyzText && item.xyzText.trim()) {
        parsedList = splitXyzFrames(item.xyzText).map((f) => mod.parseXYZ(f));
      } else {
        throw new Error(
          `AIMNet2 requires 3D coordinates (SDF/XYZ or RCSB CCD), but "${item.name}" has only SMILES without 3D coordinates. Switch Molecule Input to RCSB CCD or 3D SDF/XYZ.`,
        );
      }
      for (let m of parsedList) {
        if (!m.title || m.title.startsWith('mol_')) {
          m.title = item.name || item.ccdCode || `mol_${idx + 1}`;
        }
        if (item.ccdCode) m.resName = item.ccdCode.slice(0, 3).toUpperCase();
        if (typeof item.netCharge === 'number' && Number.isFinite(item.netCharge) && m.charge === 0) {
          m.charge = item.netCharge;
        }
        const preCheck = mod.validateExplicitHydrogens(m);
        if (!preCheck.ok && addHydrogens === 'auto') {
          const ccdTpl = item.ccdCode
            ? await fetchRcsbCcdTemplate(mod, item.ccdCode, ctx.signal)
            : null;
          const prot = protonateHeavyLigand(m, ccdTpl, mod.zToSymbol);
          m = prot.mol;
          m._needsHydrogenPreRelax = prot.addedHydrogens > 0;
          m._protonationMethod = prot.method;
          m.title = `${item.name || item.ccdCode || 'Ligand'} (${prot.method === 'rcsb-ccd' ? 'CCD+H' : '+H'})`;
        }
        if (item.smiles) m._sourceSmiles = item.smiles;
        if (item.ccdCode) m._sourceCcdCode = item.ccdCode;
        if (chargeOverride !== null) m.charge = chargeOverride;
        mols.push(m);
      }
    }
  } else if (upstreamStruct && upstreamStruct.kind === 'StructureArtifact') {
    const pdbText = upstreamStruct.pdbText ?? '';
    if (!pdbText.trim()) {
      throw new Error('Upstream StructureArtifact has no PDB coordinate text for AIMNet2.');
    }
    const picked = selectPrimaryPdbLigand(pdbText, ligandResName);
    if (!picked) {
      throw new Error(
        `No organic HETATM ligand found in upstream StructureArtifact${ligandResName ? ` matching "${ligandResName}"` : ''}.`,
      );
    }
    let mol: any = mod.parsePDBLigand(pdbText, {
      resName: picked.resName,
      chainId: picked.chainId,
      resSeq: picked.resSeq,
    });
    if (!mol.title) {
      mol.title = picked.resName || upstreamStruct.label || 'Ligand';
    }

    // Upstream PDBs / GNINA docked poses usually omit explicit hydrogens.
    // Auto-protonate using exact RCSB CCD bond orders/charges (or geometric fallback)
    // and flag for frozen-heavy-atom H-pre-relaxation before strain measurement.
    const preCheck = mod.validateExplicitHydrogens(mol);
    if (!preCheck.ok && addHydrogens === 'auto') {
      ctx.progress(
        'init',
        0.57,
        `Adding explicit hydrogens to ${picked.resName} (${picked.heavyCount} heavy atoms)...`,
      );
      const ccdTpl = await fetchRcsbCcdTemplate(mod, picked.resName, ctx.signal);
      const prot = protonateHeavyLigand(mol, ccdTpl, mod.zToSymbol);
      mol = prot.mol;
      mol._needsHydrogenPreRelax = prot.addedHydrogens > 0;
      mol._protonationMethod = prot.method;
      mol.title = `${picked.resName} (${prot.method === 'rcsb-ccd' ? 'CCD+H' : '+H'})`;
    }
    if (chargeOverride !== null) {
      mol.charge = chargeOverride;
    }
    mols.push(mol);
  } else {
    const rawText = String(params.molText ?? '').trim();
    if (!rawText) {
      throw new Error('AIMNet2 requires either a connected StructureArtifact or SDF/XYZ input text.');
    }
    if (rawText.includes('M  END') || rawText.includes('V2000')) {
      const parsed = mod.parseSDFAll(rawText);
      for (const m of parsed) mols.push(m);
    } else {
      const frames = splitXyzFrames(rawText);
      for (const frame of frames) {
        mols.push(mod.parseXYZ(frame));
      }
    }
    if (chargeOverride !== null) {
      for (const m of mols) {
        m.charge = chargeOverride;
      }
    }
  }

  if (mols.length === 0) {
    throw new Error('No molecules could be parsed from input.');
  }
  if (mols.length > MAX_MOLECULES_PER_RUN) {
    throw new Error(
      `AIMNet2 received ${mols.length} molecules, exceeding the single-run cap of ${MAX_MOLECULES_PER_RUN}.`,
    );
  }

  for (let i = 0; i < mols.length; i++) {
    const m = mols[i];
    const name = (m.title && String(m.title).trim()) || `mol_${i + 1}`;
    m.title = name;
    if (m.numbers.length > MAX_ATOMS_PER_MOLECULE) {
      throw new Error(
        `Molecule "${name}" has ${m.numbers.length} atoms, exceeding the ${MAX_ATOMS_PER_MOLECULE}-atom cap.`,
      );
    }
    const hCheck = mod.validateExplicitHydrogens(m);
    if (!hCheck.ok) {
      throw new Error(`Molecule "${name}": ${hCheck.warnings[0]}`);
    }
  }

  return mols;
}

/**
 * Relax ONLY explicit hydrogens (Z === 1) with heavy atoms strictly frozen (gradient masked to 0),
 * establishing a physically clean bound-pose baseline before measuring heavy-atom conformational strain.
 */
async function preRelaxHydrogensFrozenHeavy(
  mod: any,
  model: any,
  mol: any,
  opts: { ensemble: boolean; withD3: boolean; signal: AbortSignal },
): Promise<Float64Array> {
  const nums: number[] = mol.numbers;
  const frozenEngine = {
    async evaluate(input: any) {
      const res = await model.evaluate(input);
      const maskedForces = Float64Array.from(res.forces);
      for (let i = 0; i < nums.length; i++) {
        if (nums[i] !== 1) {
          maskedForces[3 * i] = 0;
          maskedForces[3 * i + 1] = 0;
          maskedForces[3 * i + 2] = 0;
        }
      }
      return { ...res, forces: maskedForces };
    },
  };
  const hRes = await mod.minimize(frozenEngine, mol, {
    method: 'lbfgs',
    maxSteps: 60,
    maxForceTol: 0.02,
    maxStep: 0.15,
    ensemble: opts.ensemble,
    withD3: opts.withD3,
    onStep: () => (opts.signal.aborted ? false : undefined),
  });
  return Float64Array.from(hRes.coords);
}

createWorkerHarness({
  async run(ctx) {
    const taskModeRaw = String(ctx.params.taskMode ?? 'relax').trim().toLowerCase();
    const taskMode: TaskMode = taskModeRaw === 'evaluate' ? 'evaluate' : 'relax';
    const ensembleModeRaw = String(ctx.params.ensembleMode ?? 'ensemble').trim().toLowerCase();
    const ensembleMode: EnsembleMode = ensembleModeRaw === 'single' ? 'single' : 'ensemble';
    const optimizerRaw = String(ctx.params.optimizer ?? 'lbfgs').trim().toLowerCase();
    const optimizer: OptimizerKind = optimizerRaw === 'fire' ? 'fire' : 'lbfgs';
    const maxSteps = Math.max(1, Math.min(500, Math.round(Number(ctx.params.maxSteps ?? 200) || 200)));
    const maxForceTol = Math.max(
      0.0005,
      Math.min(0.5, Number(ctx.params.maxForceTol ?? 0.01) || 0.01),
    );
    const withD3 = ctx.params.withD3 !== false;
    const addHydrogensRaw = String(ctx.params.addHydrogens ?? 'auto').trim().toLowerCase();
    const addHydrogens: 'auto' | 'never' = addHydrogensRaw === 'never' ? 'never' : 'auto';
    const chargeOverride = parseChargeOverride(ctx.params.charge);
    const baseUrl = resolveBaseUrl(ctx.params);

    const onAbort = () => releaseEngine();
    ctx.signal.addEventListener('abort', onAbort, { once: true });

    try {
      const model = await ensureEngine(ctx, baseUrl, ensembleMode);
      ctx.signal.throwIfAborted();

      const mols = await parseInputMolecules(
        ctx,
        aimnetMod,
        ctx.inputs ?? {},
        ctx.params,
        chargeOverride,
        addHydrogens,
      );
      const useEnsemble = ensembleMode === 'ensemble';
      const EV_TO_KCAL = aimnetMod.EV_TO_KCAL_MOL as number;

      interface EvaluatedMol {
        mol: any;
        id: string;
        label: string;
        formula: string;
        finalCoords: Float64Array;
        charges: Float64Array;
        energyEv: number;
        energyNoSaeEv: number;
        energyStdKcal: number | null;
        strainKcal: number | null;
        fmax: number;
        rmsdA: number | null;
        dipoleD: number;
        charge: number;
        steps: number | null;
        converged: number | null;
      }

      const evaluated: EvaluatedMol[] = [];

      for (let i = 0; i < mols.length; i++) {
        ctx.signal.throwIfAborted();
        const mol = mols[i];
        const fracBase = 0.58 + (i / mols.length) * 0.38;
        const fracSpan = 0.38 / mols.length;

        if (mol._needsHydrogenPreRelax) {
          ctx.progress(
            'predict',
            fracBase,
            `Pre-relaxing added hydrogens on ${mol.title} (heavy atoms frozen)...`,
          );
          mol.coords = await preRelaxHydrogensFrozenHeavy(aimnetMod, model, mol, {
            ensemble: useEnsemble,
            withD3,
            signal: ctx.signal,
          });
          ctx.signal.throwIfAborted();
        }

        if (taskMode === 'relax') {
          ctx.progress(
            'predict',
            fracBase,
            `Relaxing ${mol.title} (${i + 1}/${mols.length}, ${mol.numbers.length} atoms, ${optimizer.toUpperCase()})...`,
          );

          // Record initial ensemble/member-0 energy for exact strain ΔE = E_init - E_relaxed
          const initEval = await model.evaluate({
            numbers: mol.numbers,
            coords: mol.coords,
            charge: mol.charge,
            forces: false,
            ensemble: useEnsemble,
            withD3,
          });
          ctx.signal.throwIfAborted();

          const optRes = await aimnetMod.minimize(model, mol, {
            method: optimizer,
            maxSteps,
            maxForceTol,
            ensemble: useEnsemble,
            withD3,
            onStep: (frame: any) => {
              if (ctx.signal.aborted) return false;
              if (frame.step % 15 === 0) {
                const sub = Math.min(0.9, frame.step / Math.max(1, maxSteps));
                ctx.progress(
                  'predict',
                  fracBase + fracSpan * sub,
                  `Relaxing ${mol.title}: step ${frame.step}/${maxSteps} · fmax ${frame.fmax.toFixed(4)} eV/Å`,
                );
              }
              return undefined;
            },
          });
          ctx.signal.throwIfAborted();

          const finalEval = useEnsemble
            ? await model.evaluate({
                numbers: mol.numbers,
                coords: optRes.coords,
                charge: mol.charge,
                forces: true,
                ensemble: true,
                withD3,
              })
            : {
                energy: optRes.energy,
                energyNoSae: optRes.energyNoSae,
                energyStd: null,
                forces: optRes.forces,
                charges: optRes.charges,
              };

          const strainKcal = (initEval.energy - finalEval.energy) * EV_TO_KCAL;
          const rmsdA = computeCenteredRmsd(mol.coords, optRes.coords, mol.numbers, true);
          const fmax = computeMaxForce(finalEval.forces);
          const dipoleD = computeDipoleDebye(mol.numbers, optRes.coords, finalEval.charges);

          evaluated.push({
            mol,
            id: `mol-${i + 1}`,
            label: mol.title,
            formula: formatMolecularFormula(mol.symbols, mol.charge),
            finalCoords: optRes.coords,
            charges: finalEval.charges,
            energyEv: finalEval.energy,
            energyNoSaeEv: finalEval.energyNoSae,
            energyStdKcal:
              typeof finalEval.energyStd === 'number' && Number.isFinite(finalEval.energyStd)
                ? finalEval.energyStd * EV_TO_KCAL
                : null,
            strainKcal: Number.isFinite(strainKcal) ? strainKcal : null,
            fmax,
            rmsdA,
            dipoleD,
            charge: mol.charge,
            steps: optRes.steps,
            converged: optRes.converged ? 1 : 0,
          });
        } else {
          ctx.progress(
            'predict',
            fracBase,
            `Evaluating ${mol.title} (${i + 1}/${mols.length}, ${mol.numbers.length} atoms)...`,
          );
          const res = await model.evaluate({
            numbers: mol.numbers,
            coords: mol.coords,
            charge: mol.charge,
            forces: true,
            ensemble: useEnsemble,
            withD3,
          });
          const fmax = computeMaxForce(res.forces);
          const dipoleD = computeDipoleDebye(mol.numbers, mol.coords, res.charges);
          evaluated.push({
            mol,
            id: `mol-${i + 1}`,
            label: mol.title,
            formula: formatMolecularFormula(mol.symbols, mol.charge),
            finalCoords: Float64Array.from(mol.coords),
            charges: res.charges,
            energyEv: res.energy,
            energyNoSaeEv: res.energyNoSae,
            energyStdKcal:
              typeof res.energyStd === 'number' && Number.isFinite(res.energyStd)
                ? res.energyStd * EV_TO_KCAL
                : null,
            strainKcal: null,
            fmax,
            rmsdA: null,
            dipoleD,
            charge: mol.charge,
            steps: null,
            converged: null,
          });
        }
      }

      // Compute relative energies within identical-formula groups (or overall minimum when conformers share stoichiometry)
      const sameStoich = evaluated.every((e) => e.formula === evaluated[0].formula);
      const minEnergyEv = sameStoich
        ? Math.min(...evaluated.map((e) => e.energyEv))
        : Number.NaN;

      const columns: PropertyTableColumn[] = [
        { key: 'energy_ev', label: 'Energy', category: 'Energy', type: 'regression', units: 'eV' },
        ...(sameStoich && evaluated.length > 1
          ? [
              {
                key: 'rel_energy_kcal',
                label: 'ΔE_rel',
                category: 'Energy',
                type: 'regression' as const,
                units: 'kcal/mol',
              },
            ]
          : []),
        ...(taskMode === 'relax'
          ? [
              {
                key: 'strain_kcal',
                label: 'ΔE_strain',
                category: 'Relaxation',
                type: 'regression' as const,
                units: 'kcal/mol',
              },
            ]
          : []),
        ...(useEnsemble
          ? [
              {
                key: 'energy_std_kcal',
                label: 'σ_E (4× ens)',
                category: 'Uncertainty',
                type: 'regression' as const,
                units: 'kcal/mol',
              },
            ]
          : []),
        { key: 'fmax_ev_a', label: 'Max Force', category: 'Geometry', type: 'regression', units: 'eV/Å' },
        ...(taskMode === 'relax'
          ? [
              {
                key: 'rmsd_a',
                label: 'Heavy RMSD',
                category: 'Relaxation',
                type: 'regression' as const,
                units: 'Å',
              },
              {
                key: 'steps',
                label: 'Opt Steps',
                category: 'Relaxation',
                type: 'metric' as const,
              },
              {
                key: 'converged',
                label: 'Converged',
                category: 'Relaxation',
                type: 'metric' as const,
              },
            ]
          : []),
        { key: 'dipole_d', label: 'Dipole', category: 'Electrostatics', type: 'regression', units: 'D' },
        { key: 'charge_e', label: 'Charge', category: 'Electrostatics', type: 'metric', units: 'e' },
      ];

      const rows: PropertyTableRow[] = evaluated.map((ev) => {
        const values: Record<string, number | null> = {
          energy_ev: Number.isFinite(ev.energyEv) ? ev.energyEv : null,
          fmax_ev_a: Number.isFinite(ev.fmax) ? ev.fmax : null,
          dipole_d: Number.isFinite(ev.dipoleD) ? ev.dipoleD : null,
          charge_e: ev.charge,
        };
        if (sameStoich && evaluated.length > 1) {
          values.rel_energy_kcal = Number.isFinite(minEnergyEv)
            ? (ev.energyEv - minEnergyEv) * EV_TO_KCAL
            : null;
        }
        if (taskMode === 'relax') {
          values.strain_kcal = ev.strainKcal;
          values.rmsd_a = ev.rmsdA;
          values.steps = ev.steps;
          values.converged = ev.converged;
        }
        if (useEnsemble) {
          values.energy_std_kcal = ev.energyStdKcal;
        }
        return {
          id: ev.id,
          label: ev.label,
          input: ev.formula,
          values,
        };
      });

      // Emit all evaluated molecules as 3D StructureArtifacts with partial charges in B-factors
      const bestMol =
        sameStoich && evaluated.length > 1
          ? evaluated.reduce((best, cur) => (cur.energyEv < best.energyEv ? cur : best), evaluated[0])
          : evaluated[0];
      const runHash = fnv1a(
        JSON.stringify({
          taskMode,
          ensembleMode,
          optimizer,
          maxSteps,
          maxForceTol,
          withD3,
          ids: evaluated.map((e) => `${e.label}:${e.formula}:${e.energyEv.toFixed(4)}`),
        }),
      );

      const provenance = {
        quantization: 'fp32' as const,
        ...(activeBackend === 'cpu' && fallbackNote ? { degradedFallback: fallbackNote } : {}),
      };

      const buildMolStructure = (
        ev: (typeof evaluated)[number],
        idx: number,
      ): StructureArtifact => {
        const clampedBfactors = Array.from(ev.charges, (q) =>
          Math.max(-99.9, Math.min(999.9, Number.isFinite(q) ? q : 0)),
        );
        const evPdbText = aimnetMod.writePDB(
          { ...ev.mol, coords: ev.finalCoords },
          {
            resName: (ev.mol.resName || 'LIG').slice(0, 3).toUpperCase(),
            chainId: 'L',
            resSeq: 1,
            bfactors: clampedBfactors,
            title: `AIMNet2 wB97M-D3 ${taskMode} ${ev.label} E=${ev.energyEv.toFixed(6)} eV`,
          },
        );
        const evGeom = computeMoleculeGeometry(ev.finalCoords);
        return {
          kind: 'StructureArtifact',
          id: evaluated.length === 1 ? `aimnet2-struct-${runHash}` : `aimnet2-struct-${runHash}-${idx + 1}`,
          label: `${ev.label} (AIMNet2 ${taskMode === 'relax' ? 'relaxed' : 'scored'})`,
          sequence: '',
          length: 0,
          caCoords: new Float32Array(0),
          backbone4Coords: new Float32Array(0),
          pdbText: evPdbText,
          geometry: {
            length: 0,
            rg: evGeom.rg,
            meanCaDist: 0,
            chainBreaks: 0,
            clashes: 0,
            helixPct: 0,
            sheetPct: 0,
            coilPct: 0,
          },
          diagnostics: {
            chainCount: 1,
            chainLengths: [],
            hasLigands: true,
            ligandNames: [ev.label],
            hasNucleicAcids: false,
            nucleicAcidChains: [],
          },
          sourceModelId: 'aimnet2',
          provenance,
        };
      };

      const table: PropertyTableArtifact = {
        kind: 'PropertyTable',
        id: `aimnet2-${taskMode}-${runHash}`,
        label: `AIMNet2 wB97M-D3 (${taskMode === 'relax' ? 'Relax' : 'Eval'} · ${rows.length} mol)`,
        sourceModelId: 'aimnet2',
        entityKind: 'small-molecule',
        columns,
        rows,
        provenance,
      };

      const allStructures = evaluated.map((ev, idx) => buildMolStructure(ev, idx));
      const bestIdx = Math.max(0, evaluated.indexOf(bestMol));
      const primaryStruct = allStructures[bestIdx] ?? allStructures[0];
      const structure: StructureArtifact =
        allStructures.length > 1
          ? {
              ...primaryStruct,
              id: `aimnet2-struct-${runHash}`,
              collection: {
                kind: 'Collection',
                schema: 'denovo.collection/v1',
                id: `aimnet2-col-${runHash}`,
                familyKey: `aimnet2-${runHash}`,
                collectionKind: 'independent-candidates',
                requestedCount: allStructures.length,
                complete: true,
                items: allStructures,
                keys: evaluated.map((ev) => ev.id),
                representativeSelection: {
                  selectedKey: evaluated[bestIdx]?.id ?? evaluated[0].id,
                  criterion: sameStoich ? 'lowest-energy' : 'first-molecule',
                  totalMembers: allStructures.length,
                  selectedIndex: bestIdx,
                  scoreValue: bestMol.energyEv,
                },
              },
            }
          : primaryStruct;

      const ligands: SmallMoleculeArtifact = {
        kind: 'SmallMoleculeArtifact',
        id: `aimnet2-ligands-${runHash}`,
        label: `AIMNet2 ${taskMode === 'relax' ? 'relaxed' : 'scored'} (${evaluated.length} mol)`,
        sourceModelId: 'aimnet2',
        sourceFormat: 'sdf',
        items: evaluated.map((ev) => ({
          id: ev.id,
          name: ev.label,
          ...(ev.mol._sourceSmiles ? { smiles: String(ev.mol._sourceSmiles) } : {}),
          ...(ev.mol._sourceCcdCode ? { ccdCode: String(ev.mol._sourceCcdCode) } : {}),
          sdfText: aimnetMod.writeSDF(
            { ...ev.mol, coords: ev.finalCoords },
            {
              title: ev.label,
              properties: {
                AIMNET2_ENERGY_EV: ev.energyEv.toFixed(6),
                ...(ev.strainKcal !== null ? { AIMNET2_STRAIN_KCAL: ev.strainKcal.toFixed(4) } : {}),
              },
            },
          ),
          netCharge: ev.charge,
          hasExplicitH: true,
          sourceRole: taskMode === 'relax' ? 'relaxed-pose' : 'input',
          affinityMeta: {
            energyEv: ev.energyEv,
            ...(ev.strainKcal !== null ? { strainKcalMol: ev.strainKcal } : {}),
          },
        })),
        provenance,
      };

      ctx.progress(
        'done',
        1,
        `AIMNet2 complete (${rows.length} mol · ${activeBackend.toUpperCase()}).`,
      );
      return {
        outputs: { table, structure, ligands },
        transferables: [],
      };
    } finally {
      ctx.signal.removeEventListener('abort', onAbort);
    }
  },
  dispose() {
    releaseEngine();
  },
});
