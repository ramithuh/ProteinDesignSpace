// Layer 3 Native ModelPlugin — molecule-input (Small Molecule Input)

import { ADAPTER_REGISTRY } from '$lib/engine/registry';
import { PROTEIN_DOMAIN_ID } from '$lib/domains/protein-biopolymer';
import type { ArtifactEnvelope, KernelAdapterManifest, ModelPlugin } from '$lib/kernel';
import type { WorkflowNode } from '$lib/engine/types';
import { estimateMoleculeCount } from '$lib/plugins/aimnet2/helpers';
import { materializeMoleculeInputNode } from './cpu-runner';
import { MOLECULE_INPUT_DEFAULT_CCD, MOLECULE_INPUT_MANIFEST } from './manifest';

export { MOLECULE_INPUT_DEFAULT_CCD, MOLECULE_INPUT_MANIFEST } from './manifest';
export {
  fetchRcsbCcdMolecule,
  materializeMoleculeInputNode,
  smallMoleculeItemToPdbText,
} from './cpu-runner';

const manifest = ((ADAPTER_REGISTRY as Record<string, unknown>)['molecule-input'] ??
  MOLECULE_INPUT_MANIFEST) as unknown as KernelAdapterManifest;

export const moleculeInputPlugin: ModelPlugin = {
  id: 'molecule-input',
  domainId: PROTEIN_DOMAIN_ID,
  manifest,
  execution: {
    runtime: 'cpu-ts',
    fallback: { kind: 'none', reason: 'Pure TypeScript CPU adapter' },
    vramLeaseMode: 'exclusive',
    executeCpu: async (ctx) => {
      const node = ctx.node as unknown as WorkflowNode;
      const ligands = await materializeMoleculeInputNode(node);
      return { ligands } as unknown as Record<string, ArtifactEnvelope>;
    },
  },
  cachePolicy: {},
  share: {
    shortCode: 'mi',
  },
  catalog: {
    categoryId: 'source',
    conciseRole: 'Supply small-molecule ligands from RCSB CCD (SMILES + 3D), SMILES list, or 3D SDF/XYZ',
    searchKeywords: [
      'molecule',
      'ligand',
      'small molecule',
      'smiles',
      'sdf',
      'xyz',
      'ccd',
      'rcsb',
      'drug',
      'compound',
      'input',
    ],
  },
  display: {
    formatCanvasSummary: (params) => {
      const mode = String(params.mode ?? 'ccd').trim().toLowerCase();
      if (mode === 'ccd') {
        const ccd = String(params.ccdCode ?? MOLECULE_INPUT_DEFAULT_CCD).trim().toUpperCase();
        return ccd ? `CCD ${ccd} (SMILES + 3D)` : 'RCSB CCD';
      }
      if (mode === 'smiles') {
        const lines = String(params.smiles ?? '')
          .split(/\r?\n/)
          .map((l) => l.trim())
          .filter((l) => l.length > 0 && !l.startsWith('#'));
        return lines.length > 0 ? `${lines.length} SMILES` : 'SMILES Input';
      }
      const count = estimateMoleculeCount(String(params.molText ?? ''));
      return count > 0 ? `${count} 3D mol` : '3D SDF / XYZ';
    },
  },
  preflight: (ctx) => {
    const mode = String(ctx.params.mode ?? 'ccd').trim().toLowerCase();
    let count = 1;
    if (mode === 'smiles') {
      count = Math.max(
        1,
        String(ctx.params.smiles ?? '')
          .split(/\r?\n/)
          .map((l) => l.trim())
          .filter((l) => l.length > 0 && !l.startsWith('#')).length,
      );
    } else if (mode === 'sdf-xyz') {
      count = Math.max(1, estimateMoleculeCount(String(ctx.params.molText ?? '')));
    }
    return {
      estimatedVramMB: 0,
      estimatedDownloadMB: 0,
      workItems: 0,
      outputCardinality: { ligands: count },
      stageBreakdown: { source: count },
    };
  },
};
