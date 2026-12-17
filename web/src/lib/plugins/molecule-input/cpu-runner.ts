// Layer 3 CPU Runner — molecule-input (RCSB CCD dual SMILES+SDF, SMILES list, 3D SDF/XYZ)

import { fnv1a } from '$lib/kernel';
import type { SmallMoleculeArtifact, SmallMoleculeItem, WorkflowNode } from '$lib/engine/types';
import { parseSmilesInput } from '$lib/plugins/admet-ai/helpers';
import { splitXyzFrames } from '$lib/plugins/aimnet2/helpers';

interface CachedCcdPayload {
  ccd: string;
  name: string;
  smiles?: string;
  sdfText: string;
  netCharge: number;
  hasExplicitH: boolean;
}

const ccdCache = new Map<string, CachedCcdPayload>();

function inspectSdfRecord(sdfBlock: string, idx: number): SmallMoleculeItem {
  const lines = sdfBlock.split(/\r?\n/);
  const title = lines[0]?.trim() || `mol_${idx + 1}`;
  const countsLine = lines[3] ?? '';
  const nAtoms = parseInt(countsLine.slice(0, 3).trim(), 10);
  let hasH = false;
  let chargeSum = 0;
  let hasMChg = false;

  if (Number.isFinite(nAtoms) && nAtoms > 0) {
    for (let i = 0; i < nAtoms && 4 + i < lines.length; i++) {
      const sym = lines[4 + i].slice(31, 34).trim().toUpperCase();
      if (sym === 'H') hasH = true;
    }
  }
  for (const l of lines) {
    if (l.startsWith('M  CHG')) {
      hasMChg = true;
      const toks = l.slice(6).trim().split(/\s+/).map(Number);
      const count = toks[0] ?? 0;
      for (let k = 0; k < count; k++) {
        const chg = toks[1 + 2 * k + 1];
        if (Number.isFinite(chg)) chargeSum += chg;
      }
    }
  }

  // Extract optional <SMILES> data item if user SDF includes one
  let smiles: string | undefined;
  for (let i = 0; i < lines.length - 1; i++) {
    if (/^>\s*<(?:SMILES|CANONICAL_SMILES|ISOMERIC_SMILES)>/i.test(lines[i])) {
      const val = lines[i + 1]?.trim();
      if (val) smiles = val;
    }
  }

  return {
    id: `mol-${idx + 1}`,
    name: title,
    ...(smiles ? { smiles } : {}),
    sdfText: sdfBlock.endsWith('\n') ? sdfBlock : `${sdfBlock}\n`,
    netCharge: hasMChg ? chargeSum : 0,
    hasExplicitH: hasH,
    sourceRole: 'input',
  };
}

function inspectXyzFrame(frame: string, idx: number): SmallMoleculeItem {
  const lines = frame.split(/\r?\n/);
  const comment = lines[1]?.trim() || `mol_${idx + 1}`;
  const chgMatch = /\bcharge\s*=\s*([+-]?\d+)/i.exec(comment);
  const netCharge = chgMatch ? parseInt(chgMatch[1], 10) : 0;
  let hasH = false;
  for (let i = 2; i < lines.length; i++) {
    const tok = lines[i].trim().split(/\s+/)[0]?.toUpperCase();
    if (tok === 'H' || tok === '1') {
      hasH = true;
      break;
    }
  }
  return {
    id: `mol-${idx + 1}`,
    name: comment.split(/\s+/)[0] || `mol_${idx + 1}`,
    xyzText: frame.endsWith('\n') ? frame : `${frame}\n`,
    netCharge,
    hasExplicitH: hasH,
    sourceRole: 'input',
  };
}

export async function fetchRcsbCcdMolecule(
  ccdRaw: string,
  signal?: AbortSignal,
): Promise<CachedCcdPayload> {
  const ccd = ccdRaw.trim().toUpperCase();
  if (!/^[A-Z0-9]{1,5}$/.test(ccd)) {
    throw new Error(`Invalid RCSB CCD code "${ccdRaw}" (expected 1–5 alphanumeric characters).`);
  }
  const hit = ccdCache.get(ccd);
  if (hit) return hit;

  const sdfUrl = `https://files.rcsb.org/ligands/download/${encodeURIComponent(ccd)}_ideal.sdf`;
  const metaUrl = `https://data.rcsb.org/rest/v1/core/chemcomp/${encodeURIComponent(ccd)}`;

  const [sdfResp, metaResp] = await Promise.all([
    fetch(sdfUrl, { signal }),
    fetch(metaUrl, { signal }).catch(() => null),
  ]);

  if (!sdfResp.ok) {
    throw new Error(`Could not fetch RCSB CCD "${ccd}" ideal 3D SDF (HTTP ${sdfResp.status}).`);
  }
  const sdfText = await sdfResp.text();
  if (!sdfText.includes('V2000') && !sdfText.includes('M  END')) {
    throw new Error(`RCSB CCD "${ccd}" returned an unrecognized SDF payload.`);
  }

  let name = ccd;
  let smiles: string | undefined;
  let metaCharge: number | undefined;
  if (metaResp && metaResp.ok) {
    try {
      const json = (await metaResp.json()) as {
        chem_comp?: { name?: string; pdbx_formal_charge?: number };
        rcsb_chem_comp_descriptor?: { smilesstereo?: string; smiles?: string };
        pdbx_chem_comp_descriptor?: Array<{
          type?: string;
          program?: string;
          descriptor?: string;
        }>;
      };
      if (json.chem_comp?.name) {
        name = `${ccd} (${json.chem_comp.name.slice(0, 40)})`;
      }
      const descList = Array.isArray(json.pdbx_chem_comp_descriptor)
        ? json.pdbx_chem_comp_descriptor
        : [];
      const pickDesc =
        descList.find((d) => d.type === 'SMILES_CANONICAL' && /OpenEye/i.test(d.program ?? '') && d.descriptor) ??
        descList.find((d) => d.type === 'SMILES_CANONICAL' && d.descriptor) ??
        descList.find((d) => d.type === 'SMILES' && d.descriptor);
      const sm =
        json.rcsb_chem_comp_descriptor?.smilesstereo ||
        json.rcsb_chem_comp_descriptor?.smiles ||
        pickDesc?.descriptor;
      if (sm && sm.trim()) smiles = sm.trim();
      if (typeof json.chem_comp?.pdbx_formal_charge === 'number') {
        metaCharge = json.chem_comp.pdbx_formal_charge;
      }
    } catch {
      /* metadata fetch is best-effort enrichment */
    }
  }

  const inspected = inspectSdfRecord(sdfText, 0);
  const payload: CachedCcdPayload = {
    ccd,
    name,
    ...(smiles ? { smiles } : {}),
    sdfText: inspected.sdfText!,
    netCharge: metaCharge ?? inspected.netCharge ?? 0,
    hasExplicitH: Boolean(inspected.hasExplicitH),
  };
  ccdCache.set(ccd, payload);
  return payload;
}

export async function materializeMoleculeInputNode(
  node: WorkflowNode,
  signal?: AbortSignal,
): Promise<SmallMoleculeArtifact> {
  const mode = String(node.params.mode ?? 'ccd').trim().toLowerCase();

  if (mode === 'ccd') {
    const ccd = String(node.params.ccdCode ?? '').trim().toUpperCase();
    const data = await fetchRcsbCcdMolecule(ccd, signal);
    const hash = fnv1a(`ccd:${data.ccd}:${data.smiles ?? ''}`);
    return {
      kind: 'SmallMoleculeArtifact',
      id: `mol-ccd-${data.ccd.toLowerCase()}-${hash}`,
      label: `RCSB ${data.ccd}${data.smiles ? ' (SMILES + 3D)' : ' (3D SDF)'}`,
      sourceModelId: 'molecule-input',
      sourceFormat: 'ccd',
      items: [
        {
          id: `ccd-${data.ccd}`,
          name: data.name,
          ccdCode: data.ccd,
          ...(data.smiles ? { smiles: data.smiles } : {}),
          sdfText: data.sdfText,
          netCharge: data.netCharge,
          hasExplicitH: data.hasExplicitH,
          sourceRole: 'input',
        },
      ],
    };
  }

  if (mode === 'smiles') {
    const raw = String(node.params.smiles ?? '');
    const entries = parseSmilesInput(raw);
    const hash = fnv1a(`smiles:${raw}`);
    return {
      kind: 'SmallMoleculeArtifact',
      id: `mol-smiles-${hash}`,
      label:
        entries.length === 1
          ? entries[0].label
          : `${entries.length} SMILES molecules`,
      sourceModelId: 'molecule-input',
      sourceFormat: 'smiles',
      items: entries.map((e, idx) => ({
        id: e.id || `smi-${idx + 1}`,
        name: e.label,
        smiles: e.smiles,
        sourceRole: 'input',
      })),
    };
  }

  // mode === 'sdf-xyz'
  const rawText = String(node.params.molText ?? '').trim();
  if (!rawText) {
    throw new Error('Molecule Input (3D SDF / XYZ) has no coordinate text.');
  }
  const hash = fnv1a(`3d:${rawText}`);
  if (rawText.includes('M  END') || rawText.includes('V2000')) {
    const records = rawText
      .split(/\$\$\$\$/)
      .map((s) => s.trim())
      .filter((s) => s.length > 0 && (s.includes('M  END') || s.includes('V2000')));
    if (records.length === 0) {
      throw new Error('Molecule Input could not parse any V2000 SDF/MOL record.');
    }
    const items = records.map((rec, idx) => inspectSdfRecord(`${rec}\n$$$$\n`, idx));
    return {
      kind: 'SmallMoleculeArtifact',
      id: `mol-sdf-${hash}`,
      label: items.length === 1 ? items[0].name : `${items.length} SDF molecules`,
      sourceModelId: 'molecule-input',
      sourceFormat: 'sdf',
      items,
    };
  }

  const frames = splitXyzFrames(rawText);
  if (frames.length === 0) {
    throw new Error('Molecule Input could not parse any SDF or XYZ molecules.');
  }
  const items = frames.map((frame, idx) => inspectXyzFrame(frame, idx));
  return {
    kind: 'SmallMoleculeArtifact',
    id: `mol-xyz-${hash}`,
    label: items.length === 1 ? items[0].name : `${items.length} XYZ molecules`,
    sourceModelId: 'molecule-input',
    sourceFormat: 'xyz',
    items,
  };
}
