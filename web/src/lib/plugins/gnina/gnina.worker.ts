/// <reference lib="webworker" />
// Layer 3 Plugin Worker — gnina (ramithuh/gnina-webgpu, Apache-2.0 / GPLv2 · GNINA 1.3 default 3-model 3D CNN ensemble)
// Scores protein–ligand poses (CNNscore, CNNaffinity pK, CNN_VS, Vina kcal/mol),
// runs pocket residue CNN ablation scans (ΔCNN_VS -> ResidueTrack + B-factor painting),
// performs flexible-ligand docking, and performs rigid-body pose minimization under Vina - cnnWeight * log(CNNscore).
// Wrapped in Layer 1 `createWorkerHarness()` for standardized lifecycle, progress, and disposal.

import { evictCachedUrls, isWeightIntegrityError, makeCachedFetch } from '$lib/engine/opfs-cache';
import { requestResilientWebGpuDevice } from '$lib/engine/webgpu-device';
import {
  collectOwnedTransferables,
  createWorkerHarness,
  fnv1a,
  type WorkerRunContext,
} from '$lib/kernel';
import { paintStructureBfactors } from '$lib/protein-ops/bfactor-paint';
import {
  appendExternalLigandToReceptorPdb,
  applyMinimizedHoloLigandCoords,
  buildMultiPoseDockedPdb,
  computePoseHeavyRmsd,
  detectExternalLigandFormat,
  evaluateScorePoseContacts,
  extractHoloReceptorAndLigands,
  findPocketResidues,
  formatPoseToTopologySdf,
  parsePocketResidueTokensStrict,
  parseSdfTopologyRecords,
  resolveGninaLigandSource,
  type GninaPoseForSdf,
  type SdfTopologyRecord,
} from '$lib/protein-ops/gnina-prep';
import { parseStructureText } from '$lib/protein-ops/pdb';
import {
  dockPoseWithWorkerFallback,
  resolveGninaDockWorkers,
} from './dock-workers';
import {
  extractStructureCollectionItems,
  wrapGninaCollection,
} from './collection';
import type {
  DockingScoreSummary,
  GninaPoseScoreRow,
  ResidueTrackArtifact,
  SmallMoleculeArtifact,
  SmallMoleculeItem,
  StructureArtifact,
} from '$lib/engine/types';

declare const self: DedicatedWorkerGlobalScope;

const DEFAULT_BASE_URL = 'https://huggingface.co/ramithuh/gnina-webgpu/resolve/main/default';

type Precision = 'int8' | 'fp16' | 'fp32';
function normalizePrecision(raw: unknown): Precision {
  if (raw == null || String(raw).trim() === '') return 'fp16';
  const val = String(raw).trim().toLowerCase();
  if (val === 'int8' || val === 'fp16' || val === 'fp32') return val;
  throw new Error(`Unsupported GNINA precision "${String(raw)}" (supported: int8, fp16, fp32).`);
}

async function fetchRcsbCcdIdealSdf(ccdRaw: string, signal?: AbortSignal): Promise<string> {
  const ccd = ccdRaw.trim().toUpperCase();
  if (!/^[A-Z0-9]{1,5}$/.test(ccd)) {
    throw new Error(`Invalid RCSB CCD ligand code "${ccdRaw}" (expected 1–5 alphanumeric characters, e.g. BTN, ATP, I4B).`);
  }
  const url = `https://files.rcsb.org/ligands/download/${encodeURIComponent(ccd)}_ideal.sdf`;
  const resp = await fetch(url, { signal });
  if (!resp.ok) {
    throw new Error(`Could not fetch ideal 3D SDF for CCD "${ccd}" from RCSB (HTTP ${resp.status}).`);
  }
  const text = await resp.text();
  if (!text.includes('V2000') && !text.includes('V3000')) {
    throw new Error(`RCSB response for CCD "${ccd}" was not a valid SDF conformer.`);
  }
  return text;
}

// eslint-disable-next-line @typescript-eslint/no-explicit-any
let gninaMod: any = null;
// eslint-disable-next-line @typescript-eslint/no-explicit-any
let engine: any = null;
let ownedDevice: GPUDevice | null = null;
let loadedPrecision: Precision | null = null;

async function acquireWebGpuDevice(): Promise<GPUDevice> {
  const { device } = await requestResilientWebGpuDevice({
    useF16: true,
    allowSoftwareFallback: true,
    retries: 3,
    retryDelayMs: 250,
  });
  return device;
}

async function ensureEngine(ctx: WorkerRunContext, precision: Precision) {
  if (engine && loadedPrecision === precision) return engine;

  if (engine) {
    try {
      engine.destroy();
    } catch {
      /* ignore */
    }
    engine = null;
    loadedPrecision = null;
  }
  if (ownedDevice) {
    try {
      ownedDevice.destroy();
    } catch {
      /* ignore */
    }
    ownedDevice = null;
  }

  if (!gninaMod) {
    ctx.progress('init', 0.02, 'Loading GNINA 1.3 WebGPU modules...');
    const moduleUrl = new URL('/vendor/gnina/webgpu/index.js?v=2', self.location.origin).href;
    gninaMod = await import(/* @vite-ignore */ moduleUrl);
  }

  const device = await acquireWebGpuDevice();
  ownedDevice = device;
  void device.lost.then(() => {
    if (ownedDevice === device) {
      engine = null;
      ownedDevice = null;
      loadedPrecision = null;
    }
  });

  const envBaseUrl = (import.meta.env.VITE_GNINA_WEIGHTS_URL as string | undefined)?.trim();
  const baseUrl = envBaseUrl || DEFAULT_BASE_URL;

  const loadOnce = async (retried: boolean) => {
    const fetchedUrls: string[] = [];
    const cachedFetch = makeCachedFetch((u) => {
      fetchedUrls.push(u);
    });

    ctx.progress('weights', 0.06, `Fetching GNINA 1.3 (${precision.toUpperCase()}) 3-model ensemble...`);

    try {
      return await gninaMod.createGninaEngine({
        baseUrl,
        precision,
        device,
        cache: 'none',
        read: async (url: string): Promise<ArrayBuffer> => {
          const resp = await cachedFetch(url);
          if (!resp.ok) throw new Error(`HTTP ${resp.status}: ${url}`);
          return await resp.arrayBuffer();
        },
        onProgress: (prog: { phase?: string; loaded?: number; total?: number }) => {
          if (prog.phase !== 'weights') return;
          const loaded = prog.loaded ?? 0;
          const total = prog.total ?? 0;
          const frac = total > 0 ? loaded / total : 0.5;
          const mb = (loaded / 1024 / 1024).toFixed(2);
          const totMb = total > 0 ? (total / 1024 / 1024).toFixed(2) : '?';
          ctx.progress(
            'weights',
            Math.min(0.45, 0.08 + frac * 0.37),
            `GNINA 1.3 weights (${precision.toUpperCase()}): ${mb} / ${totMb} MB`,
          );
        },
      });
    } catch (err) {
      if (!retried && fetchedUrls.length > 0 && isWeightIntegrityError(err)) {
        await evictCachedUrls(fetchedUrls);
        return await loadOnce(true);
      }
      throw err;
    }
  };

  try {
    engine = await loadOnce(false);
    loadedPrecision = precision;
    return engine;
  } catch (err) {
    if (ownedDevice) {
      try {
        ownedDevice.destroy();
      } catch {
        /* ignore */
      }
      ownedDevice = null;
    }
    throw err;
  }
}

function formatVinaTerms(
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  contributions: any,
  rotors: number,
): GninaPoseScoreRow['vinaTerms'] | undefined {
  const t = contributions?.terms;
  if (!t || typeof t !== 'object') return undefined;
  return {
    gauss1: Number(t.gauss1 ?? 0),
    gauss2: Number(t.gauss2 ?? 0),
    repulsion: Number(t.repulsion ?? 0),
    hydrophobic: Number(t.hydrophobic ?? 0),
    hydrogen: Number(t.hbond ?? 0),
    rotors,
  };
}

function formatPerModel(
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  modelsObj: any,
): Record<string, { cnnScore: number; cnnAffinity: number }> {
  const out: Record<string, { cnnScore: number; cnnAffinity: number }> = {};
  if (!modelsObj || typeof modelsObj !== 'object') return out;
  for (const [k, v] of Object.entries(modelsObj as Record<string, { cnnScore?: number; cnnAffinity?: number }>)) {
    out[k] = {
      cnnScore: Number(v?.cnnScore ?? 0),
      cnnAffinity: Number(v?.cnnAffinity ?? 0),
    };
  }
  return out;
}

createWorkerHarness({
  async run(ctx) {
    const p = ctx.params ?? {};
    const precision = normalizePrecision(p.precision);
    const upstreamLigands = ctx.inputs?.ligands as SmallMoleculeArtifact | undefined;
    let effectiveLigandSdf = p.ligandSdf;
    let effectiveDockCcd = p.dockLigandCcd;
    let upstreamLigandMeta: { smiles?: string; ccdCode?: string; name?: string } | null = null;
    if (upstreamLigands && upstreamLigands.kind === 'SmallMoleculeArtifact') {
      const items = upstreamLigands.items ?? [];
      if (items.length === 0) {
        throw new Error('Upstream SmallMoleculeArtifact wired to GNINA 1.3 contains zero ligands.');
      }
      const sdfBlocks = items
        .map((it) => it.sdfText?.trim() ?? '')
        .filter((s) => s.length > 0);
      const firstItem = items[0];
      upstreamLigandMeta = {
        ...(firstItem.smiles ? { smiles: firstItem.smiles } : {}),
        ...(firstItem.ccdCode ? { ccdCode: firstItem.ccdCode } : {}),
        ...(firstItem.name ? { name: firstItem.name } : {}),
      };
      if (sdfBlocks.length > 0) {
        effectiveLigandSdf = sdfBlocks.join('\n');
        effectiveDockCcd = '';
      } else if (firstItem.ccdCode) {
        effectiveLigandSdf = '';
        effectiveDockCcd = firstItem.ccdCode;
      } else {
        throw new Error(
          `GNINA 1.3 requires 3D ligand coordinates (SDF/MOL2 or RCSB CCD), but "${firstItem.name}" has only SMILES. Switch Molecule Input to RCSB CCD or 3D SDF/XYZ.`,
        );
      }
    }
    const { taskMode, ligandCode, ligandSdf, dockLigandCcd, source: ligandSource } =
      resolveGninaLigandSource({
        taskMode: p.taskMode,
        ligandCode: p.ligandCode,
        ligandSdf: effectiveLigandSdf,
        dockLigandCcd: effectiveDockCcd,
      });
    const pocketResiduesSpec = String(p.pocketResidues ?? '').trim();
    const autoboxAdd = Math.max(2.0, Math.min(12.0, Number(p.autoboxAdd ?? 4.0)));
    const exhaustiveness = Math.max(1, Math.min(16, Math.round(Number(p.exhaustiveness ?? 8))));
    const numModes = Math.max(1, Math.min(9, Math.round(Number(p.numModes ?? 5))));
    const sortByRaw = String(p.sortBy ?? 'cnnScore').trim();
    const sortBy = (['cnnScore', 'cnnVS', 'cnnAffinity', 'vina'].includes(sortByRaw)
      ? sortByRaw
      : 'cnnScore') as 'cnnScore' | 'cnnVS' | 'cnnAffinity' | 'vina';
    const seed = Math.max(0, Math.min(999999, Math.round(Number(p.seed ?? 42))));
    const dockWorkers = resolveGninaDockWorkers(p.workers, exhaustiveness);
    const includeMetals = p.includeMetals !== false;
    const pocketRadius = Math.max(3.0, Math.min(8.0, Number(p.pocketRadius ?? 5.0)));
    const maxPocketResidues = Math.max(4, Math.min(48, Math.round(Number(p.maxPocketResidues ?? 24))));
    const minimizeIterations = Math.max(1, Math.min(12, Math.round(Number(p.minimizeIterations ?? 4))));
    const cnnWeight = Math.max(0, Math.min(5, Number(p.cnnWeight ?? 1.0)));

    const rootStruct = ctx.inputs?.structure as StructureArtifact | undefined;
    if (!rootStruct || (!rootStruct.pdbText && !rootStruct.cifText)) {
      throw new Error('GNINA 1.3 requires an upstream all-atom StructureArtifact (holo protein–ligand complex or receptor + ligand SDF).');
    }
    const structItems = extractStructureCollectionItems(rootStruct);
    for (const item of structItems) {
      if (!item.pdbText && !item.cifText) {
        throw new Error(`GNINA 1.3 requires PDB or mmCIF coordinates on "${item.label}".`);
      }
      if (item.atomGranularity === 'ca-only' || item.atomGranularity === 'backbone4') {
        throw new Error(
          `GNINA 1.3 requires all-atom receptor coordinates (including side chains), but "${item.label}" is ${item.atomGranularity}.`,
        );
      }
    }

    const useExternal = ligandSource === 'external';
    const useRcsbCcd = ligandSource === 'rcsb-ccd';
    let rcsbCcdSdf: string | null = null;
    if (useRcsbCcd) {
      ctx.progress('init', 0.04, `Fetching 3D ideal SDF for CCD "${dockLigandCcd}" from RCSB...`);
      rcsbCcdSdf = await fetchRcsbCcdIdealSdf(dockLigandCcd, ctx.signal);
    }

    const preparedItems = structItems.map((item) => {
      const rawStructText = item.pdbText?.trim() ? item.pdbText : item.cifText ?? '';
      const prep = extractHoloReceptorAndLigands(rawStructText, {
        ligandCode: ligandCode || undefined,
        includeMetals,
        cifText: item.cifText,
      });
      if (!prep.receptorPdb.trim()) {
        throw new Error(`GNINA 1.3 found no protein receptor atoms in "${item.label}".`);
      }
      if (!useExternal && !useRcsbCcd && !prep.selectedLigandSdf) {
        if (ligandCode && prep.detectedLigandCodes.length > 0) {
          throw new Error(
            `Ligand "${ligandCode}" not found in "${item.label}". Detected organic ligands: ${prep.detectedLigandCodes.join(', ')}.`,
          );
        }
        throw new Error(
          taskMode === 'dock'
            ? `No ligand specified for docking into "${item.label}". Provide a CCD code (e.g. BTN, ATP, I4B), paste a ligand SDF/MOL2, or connect a holo complex.`
            : `No organic small-molecule ligand found in "${item.label}". Wire a holo protein–ligand structure (e.g. 1STP, 1CTT, 184L) or paste a ligand SDF/MOL2 in Advanced parameters.`,
        );
      }
      return { item, prep };
    });

    const activeEngine = await ensureEngine(ctx, precision);
    const totalItems = preparedItems.length;
    const scoredItems: StructureArtifact[] = [];
    const perItemTracks: Array<ResidueTrackArtifact | undefined> = [];
    const perItemLigands: SmallMoleculeItem[][] = [];
    const transferViews: Array<ArrayBufferView | undefined> = [];
    const rootCtx = ctx;

    for (let itemIdx = 0; itemIdx < totalItems; itemIdx++) {
      if (rootCtx.signal.aborted) {
        throw new Error('Run aborted');
      }
      const { item: struct, prep } = preparedItems[itemIdx];
      const itemBase = 0.45 + (itemIdx / totalItems) * 0.52;
      const itemSpan = 0.52 / totalItems;
      const itemPrefix = totalItems > 1 ? `[${itemIdx + 1}/${totalItems}] ` : '';
      const ctx: WorkerRunContext = {
        ...rootCtx,
        progress: (phase: string, rawFrac: number, detail: string) => {
          const localFrac = Math.max(0, Math.min(1, (rawFrac - 0.45) / 0.55));
          rootCtx.progress(
            phase,
            itemBase + localFrac * itemSpan,
            detail ? `${itemPrefix}${detail}` : detail,
          );
        },
      };

    const typedReceptor = gninaMod.parseReceptor(prep.receptorPdb, 'pdb');
    const externalFmt = useExternal ? detectExternalLigandFormat(ligandSdf) : 'sdf';
    const typedPoses = useExternal
      ? gninaMod.parseLigands(ligandSdf, externalFmt)
      : useRcsbCcd
        ? gninaMod.parseLigands(rcsbCcdSdf!, 'sdf')
        : gninaMod.parseLigands(prep.selectedLigandSdf!, 'sdf');

    if (!typedPoses || typedPoses.length === 0) {
      throw new Error('No valid ligand poses could be parsed for GNINA 1.3.');
    }

    const selectedLigandName = useExternal
      ? externalFmt === 'mol2'
        ? 'External MOL2'
        : 'External SDF'
      : useRcsbCcd
        ? dockLigandCcd
        : prep.selectedLigand!.compId;

    const sourceSdfForTopology =
      useExternal && externalFmt === 'sdf'
        ? ligandSdf
        : useRcsbCcd
          ? rcsbCcdSdf!
          : !useExternal
            ? (prep.selectedLigandSdf ?? '')
            : '';
    const sourceSdfRecords: SdfTopologyRecord[] = sourceSdfForTopology
      ? parseSdfTopologyRecords(sourceSdfForTopology)
      : [];

    const rows: GninaPoseScoreRow[] = [];
    const emittedPoseEntries: Array<{
      pose: GninaPoseForSdf;
      row: GninaPoseScoreRow;
      templateIdx: number;
      poseNum: number;
    }> = [];
    const dockWarnings: string[] = [];
    let anyOffFrame = false;
    let outputPdbText = prep.normalizedPdb;
    let outputCifText: string | undefined = struct.cifText;
    let outputTrajectoryPdb: string | undefined;
    let outputTrajectoryCount: number | undefined;
    let outputBfactorSemantics = struct.bfactorSemantics;
    let trackArtifact: ResidueTrackArtifact | undefined;
    let pocketResiduesScanned: number | undefined;
    let dockBox: DockingScoreSummary['box'] | undefined;
    let dockStats: DockingScoreSummary['dockStats'] | undefined;

    if (taskMode === 'score') {
      const contactEval = evaluateScorePoseContacts(
        typedReceptor.atoms,
        typedPoses,
        selectedLigandName,
      );
      if (contactEval.allFarOffFrame && contactEval.errorMessage) {
        throw new Error(contactEval.errorMessage);
      }
      if (contactEval.anyOffFrame) {
        anyOffFrame = true;
        dockWarnings.push(...contactEval.warnings);
      }
      for (let i = 0; i < typedPoses.length; i++) {
        const pose = typedPoses[i];
        const contact = contactEval.perPose[i];
        ctx.progress(
          'score',
          Math.min(0.95, 0.5 + (i / typedPoses.length) * 0.45),
          `Scoring ${selectedLigandName}${typedPoses.length > 1 ? ` pose ${i + 1}/${typedPoses.length}` : ''} with GNINA 1.3...`,
        );
        const res = await activeEngine.scorePose(typedReceptor, pose, {
          contributions: true,
          signal: ctx.signal,
        });
        const row: GninaPoseScoreRow = {
          poseId: typedPoses.length > 1 ? `${selectedLigandName}#${i + 1}` : selectedLigandName,
          ligandCode: selectedLigandName,
          ligandSource: useExternal
            ? externalFmt === 'mol2'
              ? 'external-mol2'
              : 'external-sdf'
            : 'holo-hetatm',
          heavyAtoms: pose.atoms.length,
          rotors: pose.rotors ?? 0,
          cnnScore: Number(res.cnnScore),
          cnnAffinity: Number(res.cnnAffinity),
          cnnVS: Number(res.cnnVS),
          vinaScore: Number(res.vinaScore),
          minReceptorDistanceA: Number.isFinite(contact.minDistanceA) ? contact.minDistanceA : undefined,
          contactsWithin6A: contact.contactsWithin6A,
          ...(contact.offFrame ? { offFrame: true } : {}),
          models: formatPerModel(res.models),
          vinaTerms: formatVinaTerms(res.contributions, pose.rotors ?? 0),
        };
        rows.push(row);
        emittedPoseEntries.push({ pose, row, templateIdx: i, poseNum: i + 1 });
      }
      if (useExternal) {
        outputPdbText = appendExternalLigandToReceptorPdb(prep.receptorPdb, typedPoses[0].atoms);
        outputCifText = undefined;
      }
    } else if (taskMode === 'minimize') {
      const primaryPose = typedPoses[0];
      const contactEval = evaluateScorePoseContacts(
        typedReceptor.atoms,
        [primaryPose],
        selectedLigandName,
      );
      if (contactEval.allFarOffFrame && contactEval.errorMessage) {
        throw new Error(contactEval.errorMessage);
      }
      const contact = contactEval.perPose[0];
      if (contactEval.anyOffFrame) {
        anyOffFrame = true;
        dockWarnings.push(...contactEval.warnings);
      }
      ctx.progress(
        'minimize',
        0.52,
        `Scoring initial ${selectedLigandName} pose before rigid-body minimization...`,
      );
      const initial = await activeEngine.scorePose(typedReceptor, primaryPose, {
        contributions: true,
        signal: ctx.signal,
      });
      ctx.progress(
        'minimize',
        0.65,
        `Minimizing ${selectedLigandName} (${minimizeIterations} rigid-body iterations, w=${cnnWeight})...`,
      );
      const minRes = await activeEngine.minimizePose(typedReceptor, primaryPose, {
        iterations: minimizeIterations,
        cnnWeight,
        signal: ctx.signal,
      });
      const finalScored = await activeEngine.scorePose(typedReceptor, minRes.pose, {
        contributions: true,
        signal: ctx.signal,
      });
      const poseRmsd = computePoseHeavyRmsd(primaryPose.atoms, minRes.pose.atoms);

      const minRow: GninaPoseScoreRow = {
        poseId: `${selectedLigandName} (min)`,
        ligandCode: selectedLigandName,
        ligandSource: useExternal
          ? externalFmt === 'mol2'
            ? 'external-mol2'
            : 'external-sdf'
          : 'holo-hetatm',
        heavyAtoms: minRes.pose.atoms.length,
        rotors: minRes.pose.rotors ?? primaryPose.rotors ?? 0,
        cnnScore: Number(finalScored.cnnScore),
        cnnAffinity: Number(finalScored.cnnAffinity),
        cnnVS: Number(finalScored.cnnVS),
        vinaScore: Number(finalScored.vinaScore),
        initialCnnScore: Number(initial.cnnScore),
        initialCnnAffinity: Number(initial.cnnAffinity),
        initialCnnVS: Number(initial.cnnVS),
        initialVinaScore: Number(initial.vinaScore),
        poseRmsd,
        minReceptorDistanceA: Number.isFinite(contact.minDistanceA) ? contact.minDistanceA : undefined,
        contactsWithin6A: contact.contactsWithin6A,
        ...(contact.offFrame ? { offFrame: true } : {}),
        models: formatPerModel(finalScored.models),
        vinaTerms: formatVinaTerms(finalScored.contributions, minRes.pose.rotors ?? 0),
      };
      rows.push(minRow);
      emittedPoseEntries.push({ pose: minRes.pose, row: minRow, templateIdx: 0, poseNum: 1 });

      if (!useExternal && prep.selectedLigand) {
        outputPdbText = applyMinimizedHoloLigandCoords(
          prep.normalizedPdb,
          prep.selectedLigand,
          minRes.pose.atoms,
        );
        outputCifText = undefined;
      } else {
        outputPdbText = appendExternalLigandToReceptorPdb(prep.receptorPdb, minRes.pose.atoms);
        outputCifText = undefined;
      }
    } else if (taskMode === 'dock') {
      const dockLigand = typedPoses[0];
      const parsedPocket = pocketResiduesSpec
        ? parsePocketResidueTokensStrict(pocketResiduesSpec, prep.receptorPdb)
        : { keys: [], unmatched: [] };
      const explicitPocketKeys = parsedPocket.keys;
      if (parsedPocket.unmatched.length > 0) {
        throw new Error(
          `Pocket residue selector(s) [${parsedPocket.unmatched.join(', ')}] did not match any residues in "${struct.label}".`,
        );
      }
      if (pocketResiduesSpec && explicitPocketKeys.length === 0) {
        throw new Error(
          `Pocket residues "${pocketResiduesSpec}" did not match any residues in "${struct.label}". Use format like "A45, A79, A90".`,
        );
      }
      const autoboxLig =
        explicitPocketKeys.length === 0 && prep.selectedLigandSdf
          ? gninaMod.parseLigands(prep.selectedLigandSdf, 'sdf')[0]
          : undefined;
      if (explicitPocketKeys.length === 0 && !autoboxLig) {
        throw new Error(
          `Docking into apo receptor "${struct.label}" requires Pocket Residues (e.g. "A45, A79, A90") to define the binding box.`,
        );
      }

      ctx.progress(
        'dock',
        0.48,
        `Building Vina pocket grid & docking ${selectedLigandName} (exhaustiveness=${exhaustiveness}, workers=${dockWorkers})...`,
      );

      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      const { result: dockRes } = await dockPoseWithWorkerFallback<any>(
        (workersCount, onDockProgress) =>
          activeEngine.dockPose(typedReceptor, dockLigand, {
            ...(explicitPocketKeys.length > 0
              ? { pocketResidues: explicitPocketKeys }
              : { autoboxLigand: autoboxLig }),
            autoboxAdd,
            seed,
            exhaustiveness,
            numModes,
            minRmsd: 1.0,
            cnnScoring: 'rescore',
            sortBy,
            workers: workersCount,
            signal: ctx.signal,
            onProgress: onDockProgress,
          }),
        {
          workers: dockWorkers,
          signal: ctx.signal,
          onFallback: () => {
            ctx.progress(
              'dock',
              0.48,
              'Nested MC workers unavailable; retrying docking single-threaded (workers=1)...',
            );
          },
          onProgress: (ev) => {
            const frac = ev.total > 0 ? ev.completed / ev.total : 0;
            if (ev.phase === 'grid') {
              ctx.progress(
                'dock',
                0.48 + frac * 0.1,
                `Building Vina affinity grids (${ev.completed}/${ev.total})...`,
              );
            } else if (ev.phase === 'search') {
              ctx.progress(
                'dock',
                0.58 + frac * 0.22,
                `MC + BFGS flexible search (${ev.completed}/${ev.total} chains)...`,
              );
            } else if (ev.phase === 'rescore') {
              ctx.progress(
                'score',
                0.8 + frac * 0.18,
                `GNINA 1.3 CNN rescoring (${ev.completed}/${ev.total} poses)...`,
              );
            }
          },
        },
      );

      if (!dockRes.poses || dockRes.poses.length === 0) {
        throw new Error(`GNINA 1.3 docking produced 0 valid poses for ${selectedLigandName}.`);
      }

      dockBox = {
        center: [
          Number(dockRes.box.center[0]),
          Number(dockRes.box.center[1]),
          Number(dockRes.box.center[2]),
        ],
        size: [
          Number(dockRes.box.size[0]),
          Number(dockRes.box.size[1]),
          Number(dockRes.box.size[2]),
        ],
      };
      dockStats = {
        gridMs: Number(dockRes.stats.gridMs),
        searchMs: Number(dockRes.stats.searchMs),
        rescoreMs: Number(dockRes.stats.rescoreMs),
        evaluatedCandidates: Number(dockRes.stats.evaluatedCandidates),
        rotors: Number(dockRes.stats.rotors),
      };

      const ligSource: GninaPoseScoreRow['ligandSource'] = useExternal
        ? externalFmt === 'mol2'
          ? 'external-mol2'
          : 'external-sdf'
        : useRcsbCcd
          ? 'rcsb-ccd'
          : 'holo-hetatm';

      for (const dp of dockRes.poses) {
        const dockRow: GninaPoseScoreRow = {
          poseId: `${selectedLigandName} #${dp.rank}`,
          rank: Number(dp.rank),
          ligandCode: selectedLigandName,
          ligandSource: ligSource,
          heavyAtoms: dp.pose.atoms.length,
          rotors: dp.pose.rotors ?? dockStats.rotors,
          cnnScore: Number(dp.cnnScore),
          cnnAffinity: Number(dp.cnnAffinity),
          cnnVS: Number(dp.cnnVS),
          vinaScore: Number(dp.vinaScore),
          rmsdToBest: Number(dp.rmsdToBest ?? 0),
          models: formatPerModel(dp.models),
          vinaTerms: formatVinaTerms(dp.contributions, dp.pose.rotors ?? dockStats.rotors),
        };
        rows.push(dockRow);
        emittedPoseEntries.push({
          pose: dp.pose,
          row: dockRow,
          templateIdx: 0,
          poseNum: Number(dp.rank),
        });
      }

      const topPose = dockRes.poses[0].pose;
      const resCode3 = (useRcsbCcd ? dockLigandCcd : !useExternal && prep.selectedLigand ? prep.selectedLigand.compId : 'LIG').slice(0, 3);
      outputPdbText = appendExternalLigandToReceptorPdb(prep.receptorPdb, topPose.atoms, resCode3, 'L');
      outputCifText = undefined;
      if (dockRes.poses.length > 1) {
        outputTrajectoryPdb = buildMultiPoseDockedPdb(
          prep.receptorPdb,
          // eslint-disable-next-line @typescript-eslint/no-explicit-any
          dockRes.poses.map((dp: any) => dp.pose.atoms),
          resCode3,
          'L',
        );
        outputTrajectoryCount = dockRes.poses.length;
      }
    } else {
      // pocket-scan: baseline score + per-residue CNN ablation over pocket residues within pocketRadius Å
      const primaryPose = typedPoses[0];
      const contactEval = evaluateScorePoseContacts(
        typedReceptor.atoms,
        [primaryPose],
        selectedLigandName,
      );
      if (contactEval.allFarOffFrame && contactEval.errorMessage) {
        throw new Error(contactEval.errorMessage);
      }
      const contact = contactEval.perPose[0];
      if (contactEval.anyOffFrame) {
        anyOffFrame = true;
        dockWarnings.push(...contactEval.warnings);
      }
      const pocketResidues = findPocketResidues(
        prep.receptorPdb,
        primaryPose.atoms,
        pocketRadius,
        maxPocketResidues,
      );
      // Only keep keys actually present in GNINA's typed receptor
      const validReceptorKeys = new Set<string>(
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        typedReceptor.atoms.map((a: any) => String(a.residue)),
      );
      const scanEntries = pocketResidues.filter((r) => validReceptorKeys.has(r.gninaKey));
      pocketResiduesScanned = scanEntries.length;

      ctx.progress(
        'score',
        0.5,
        `Running GNINA 1.3 pocket scan (${scanEntries.length} residues within ${pocketRadius.toFixed(1)} Å)...`,
      );

      const baseline = await activeEngine.scorePose(typedReceptor, primaryPose, {
        contributions: true,
        signal: ctx.signal,
      });
      const maskRes =
        scanEntries.length > 0
          ? await activeEngine.maskContributions(typedReceptor, primaryPose, {
              residues: scanEntries.map((r) => r.gninaKey),
              signal: ctx.signal,
            })
          : { baseline, atoms: [], residues: [] };

      const scanRow: GninaPoseScoreRow = {
        poseId: selectedLigandName,
        ligandCode: selectedLigandName,
        ligandSource: useExternal
          ? externalFmt === 'mol2'
            ? 'external-mol2'
            : 'external-sdf'
          : 'holo-hetatm',
        heavyAtoms: primaryPose.atoms.length,
        rotors: primaryPose.rotors ?? 0,
        cnnScore: Number(baseline.cnnScore),
        cnnAffinity: Number(baseline.cnnAffinity),
        cnnVS: Number(baseline.cnnVS),
        vinaScore: Number(baseline.vinaScore),
        minReceptorDistanceA: Number.isFinite(contact.minDistanceA) ? contact.minDistanceA : undefined,
        contactsWithin6A: contact.contactsWithin6A,
        ...(contact.offFrame ? { offFrame: true } : {}),
        models: formatPerModel(baseline.models),
        vinaTerms: formatVinaTerms(baseline.contributions, primaryPose.rotors ?? 0),
      };
      rows.push(scanRow);
      emittedPoseEntries.push({ pose: primaryPose, row: scanRow, templateIdx: 0, poseNum: 1 });

      // Map residue ablation ΔCNN_VS onto receptor polymer sequence + B-factors
      const deltaByResId = new Map<string, number>();
      const deltaByKey = new Map<string, number>();
      for (const item of maskRes.residues ?? []) {
        const key = String(item.residue);
        const dv = Number(item.cnnVS ?? 0);
        deltaByKey.set(key, dv);
      }
      for (const entry of scanEntries) {
        const dv = deltaByKey.get(entry.gninaKey);
        if (dv !== undefined && Number.isFinite(dv)) {
          deltaByResId.set(entry.residueId, dv);
        }
      }

      const sourceResidues =
        struct.sourceResidues && struct.sourceResidues.length > 0
          ? struct.sourceResidues
          : parseStructureText(prep.normalizedPdb).sourceResidues;
      const L = sourceResidues.length || struct.length;
      const trackValues = new Float32Array(L);
      const residueIds: string[] = new Array(L);

      let sum = 0;
      let minV = Infinity;
      let maxV = -Infinity;
      let posCount = 0;
      let scannedCount = 0;

      for (let i = 0; i < L; i++) {
        const sr = sourceResidues[i];
        const authRid = sr ? `${sr.authChainId}${sr.resNum}${sr.insCode ?? ''}` : `A${i + 1}`;
        const projRid = sr ? `${sr.projectedChainId}${sr.resNum}${sr.insCode ?? ''}` : authRid;
        residueIds[i] = authRid;
        const matchedKey = deltaByResId.has(authRid)
          ? authRid
          : deltaByResId.has(projRid)
            ? projRid
            : null;
        const dv = matchedKey ? deltaByResId.get(matchedKey)! : 0;
        trackValues[i] = dv;
        if (matchedKey) {
          scannedCount++;
          sum += dv;
          if (dv < minV) minV = dv;
          if (dv > maxV) maxV = dv;
          if (dv >= 0.05) posCount++;
        }
      }

      const baseForPaint = useExternal
        ? appendExternalLigandToReceptorPdb(prep.receptorPdb, primaryPose.atoms)
        : prep.normalizedPdb;
      outputPdbText = paintStructureBfactors(baseForPaint, trackValues);
      outputCifText = undefined;
      outputBfactorSemantics = 'gnina-contrib';

      const runHashTrack = fnv1a(
        JSON.stringify({
          structId: struct.id,
          lig: selectedLigandName,
          pocketRadius,
          maxPocketResidues,
          precision,
        }),
      );
      const effMin = Number.isFinite(minV) ? Math.min(minV, 0) : 0;
      const effMax = Number.isFinite(maxV) ? Math.max(maxV, 0.1) : 0.1;
      trackArtifact = {
        kind: 'ResidueTrack',
        id: `gnina-pocket-${precision}-${runHashTrack}`,
        label: `GNINA 1.3 Pocket ΔCNN_VS (${selectedLigandName} · ${scannedCount} pocket res · max +${(Number.isFinite(maxV) ? maxV : 0).toFixed(2)})`,
        sourceModelId: 'gnina',
        parentStructureId: struct.id,
        quantity: 'gnina-contrib',
        unit: 'ΔCNN_VS',
        range: [effMin, effMax],
        threshold: 0.05,
        residues: struct.sequence.length === L ? struct.sequence : struct.sequence.slice(0, L).padEnd(L, 'X'),
        residueIds,
        values: trackValues,
        summary: {
          mean: scannedCount > 0 ? sum / scannedCount : 0,
          min: Number.isFinite(minV) ? minV : 0,
          max: Number.isFinite(maxV) ? maxV : 0,
          fractionAboveThreshold: L > 0 ? posCount / L : 0,
        },
      };
    }

    const primaryRow = rows[0];
    const dockingMetrics: DockingScoreSummary = {
      engine: 'gnina-1.3',
      taskMode,
      precision,
      ensemble: Array.isArray(activeEngine.ensemble)
        ? [...activeEngine.ensemble]
        : ['dense_1.3', 'dense_1.3_PT_KD_3', 'crossdock_default2018_KD_4'],
      receptorName: struct.label,
      includeMetals,
      detectedLigands: prep.detectedLigandCodes,
      selectedLigand: selectedLigandName,
      ...(pocketResiduesScanned !== undefined ? { pocketResiduesScanned, pocketRadius } : {}),
      ...(dockBox ? { box: dockBox } : {}),
      ...(dockStats ? { dockStats } : {}),
      ...(anyOffFrame ? { offFrame: true } : {}),
      ...(dockWarnings.length > 0 ? { warnings: dockWarnings } : {}),
      rows,
    };

    const externalLigandHash = useExternal ? fnv1a(ligandSdf) : '';
    const runHash = fnv1a(
      JSON.stringify({
        structId: struct.id,
        taskMode,
        precision,
        selectedLigandName,
        selectedLigandBondSource: prep.selectedLigandBondSource ?? '',
        externalLigandHash,
        includeMetals,
        minimizeIterations: taskMode === 'minimize' ? minimizeIterations : 0,
        cnnWeight: taskMode === 'minimize' ? cnnWeight : 0,
        pocketRadius: taskMode === 'pocket-scan' ? pocketRadius : 0,
        maxPocketResidues: taskMode === 'pocket-scan' ? maxPocketResidues : 0,
        dockKey: taskMode === 'dock' ? `${pocketResiduesSpec}|${exhaustiveness}|${numModes}|${sortBy}|${seed}|${autoboxAdd}` : '',
      }),
    );

    const caCopy = new Float32Array(struct.caCoords);
    const bbCopy = new Float32Array(struct.backbone4Coords);
    const obsCopy = struct.observedBackboneMask
      ? new Uint8Array(struct.observedBackboneMask)
      : undefined;

    const modeTag =
      taskMode === 'dock'
        ? 'dock'
        : taskMode === 'minimize'
          ? 'min'
          : taskMode === 'pocket-scan'
            ? 'pocket'
            : 'score';

    const emittedDiagnostics =
      useExternal || taskMode === 'dock' || taskMode === 'minimize'
        ? parseStructureText(outputPdbText).diagnostics
        : struct.diagnostics;

    const memberBase = { ...struct };
    delete memberBase.collection;

    const memberStructure: StructureArtifact = {
      ...memberBase,
      id: `gnina-${modeTag}-${struct.id}-${precision}-${runHash}`,
      label: `${struct.label} · GNINA ${selectedLigandName} (CNN ${primaryRow.cnnScore.toFixed(2)} · pK ${primaryRow.cnnAffinity.toFixed(2)})`,
      sourceModelId: 'gnina',
      parentStructureId: struct.id,
      designKey: struct.designKey ?? struct.id,
      designIndex: struct.designIndex ?? itemIdx,
      caCoords: caCopy,
      backbone4Coords: bbCopy,
      ...(obsCopy ? { observedBackboneMask: obsCopy } : {}),
      pdbText: outputPdbText,
      cifText: outputCifText,
      trajectoryPdb: outputTrajectoryPdb,
      trajectoryFrameCount: outputTrajectoryCount,
      diagnostics: emittedDiagnostics,
      bfactorSemantics: outputBfactorSemantics,
      dockingMetrics,
      provenance: {
        ...struct.provenance,
        quantization: precision,
        ...(dockWarnings.length > 0
          ? { warnings: [...(struct.provenance?.warnings ?? []), ...dockWarnings] }
          : {}),
      },
    };

    scoredItems.push(memberStructure);
    perItemTracks.push(trackArtifact);
    // Emit ALL docked/minimized/scored poses as SmallMoleculeItems preserving original bond table,
    // explicit hydrogens (transformed into each pose's local rigid frame), and M  CHG formal charges.
    const emittedCcd =
      upstreamLigandMeta?.ccdCode ||
      (useRcsbCcd ? dockLigandCcd : !useExternal && prep.selectedLigand ? prep.selectedLigand.compId : undefined);
    const ligBaseName = upstreamLigandMeta?.name || emittedCcd || selectedLigandName || 'LIG';
    const itemLigands: SmallMoleculeItem[] = [];
    for (const entry of emittedPoseEntries) {
      const template = sourceSdfRecords[entry.templateIdx] ?? sourceSdfRecords[0] ?? null;
      const poseTitle = `${ligBaseName} #${entry.poseNum}`;
      const formatted = formatPoseToTopologySdf(entry.pose, template, poseTitle);
      itemLigands.push({
        id: totalItems > 1 ? `gnina-lig-${itemIdx + 1}-p${entry.poseNum}` : `gnina-lig-${entry.poseNum}`,
        name: `${ligBaseName} (GNINA #${entry.poseNum})`,
        ...(upstreamLigandMeta?.smiles ? { smiles: upstreamLigandMeta.smiles } : {}),
        ...(emittedCcd ? { ccdCode: emittedCcd } : {}),
        sdfText: formatted.sdfText,
        ...(formatted.chargeKnown ? { netCharge: formatted.netCharge } : {}),
        hasExplicitH: formatted.hasExplicitH,
        sourceRole: taskMode === 'dock' ? 'docked-pose' : 'extracted-hetatm',
        affinityMeta: {
          cnnScore: entry.row.cnnScore,
          cnnAffinity: entry.row.cnnAffinity,
          minimizedAffinity: entry.row.vinaScore,
        },
      });
    }
    perItemLigands.push(itemLigands);
    transferViews.push(caCopy, bbCopy, obsCopy);
    }

    const { structure: outStructure, representativeIndex } = wrapGninaCollection(scoredItems, {
      taskMode,
      sortBy,
      collectionKind: rootStruct.collection?.collectionKind,
    });

    const outputs: Record<string, unknown> = { structure: outStructure };
    const repTrack = perItemTracks[representativeIndex] ?? perItemTracks.find(Boolean);
    if (repTrack) {
      outputs.track = repTrack;
      transferViews.push(repTrack.values);
    }
    const emittedLigItems = perItemLigands.flat();
    if (emittedLigItems.length > 0) {
      const repLig = perItemLigands[representativeIndex]?.[0] ?? emittedLigItems[0];
      const ligArt: SmallMoleculeArtifact = {
        kind: 'SmallMoleculeArtifact',
        id: `gnina-ligands-${outStructure.id}`,
        label:
          emittedLigItems.length > 1
            ? `GNINA ${repLig.ccdCode ?? repLig.name.replace(/\s*\(GNINA #\d+\)$/, '')} (${emittedLigItems.length} poses)`
            : `GNINA ${repLig.name}`,
        sourceModelId: 'gnina',
        sourceFormat: 'sdf',
        items: emittedLigItems,
        provenance: outStructure.provenance,
      };
      outputs.ligands = ligArt;
    }

    return {
      outputs,
      transferables: collectOwnedTransferables(transferViews),
    };
  },

  async dispose() {
    try {
      engine?.destroy();
    } catch {
      /* ignore */
    }
    try {
      ownedDevice?.destroy();
    } catch {
      /* ignore */
    }
    engine = null;
    ownedDevice = null;
    loadedPrecision = null;
  },
});

export {};
