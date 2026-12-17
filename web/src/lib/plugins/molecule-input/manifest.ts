// Layer 3 Plugin manifest — molecule-input (Small Molecule Input: RCSB CCD, SMILES, 3D SDF/XYZ)

import type { AdapterManifest } from '../../engine/types';
import { ADMET_AI_DEFAULT_SMILES } from '../admet-ai/manifest';
import { AIMNET2_DEFAULT_SDF } from '../aimnet2/helpers';

export const MOLECULE_INPUT_DEFAULT_CCD = 'STI';

export const MOLECULE_INPUT_MANIFEST: AdapterManifest = {
  id: 'molecule-input',
  displayName: 'Molecule Input',
  shortName: 'Molecule',
  stage: 'source',
  runtime: 'cpu-ts',
  estimatedVramMB: 0,
  approxWeightsMB: 0,
  licenseNote: 'Built-in (RCSB CCD / SMILES / SDF / XYZ small-molecule source)',
  description:
    'Supplies small-molecule ligands as a typed SmallMoleculeArtifact (`ligands` port) from an RCSB CCD code (fetches both canonical SMILES and explicit-H 3D SDF), a SMILES list, or 3D SDF/XYZ coordinates.',
  inputs: {},
  outputs: {
    ligands: { type: 'SmallMoleculeArtifact' },
  },
  modeParamKey: 'mode',
  modes: [
    {
      id: 'ccd',
      label: 'RCSB CCD Code (SMILES + 3D SDF)',
      description:
        'Fetch an official RCSB Chemical Component Dictionary ligand with both canonical SMILES (for ADMET-AI) and 3D explicit-H ideal coordinates (for GNINA & AIMNet2).',
      requiredInputs: [],
    },
    {
      id: 'smiles',
      label: 'SMILES List',
      description: 'Supply one or more small molecules as SMILES strings (feeds ADMET-AI directly).',
      requiredInputs: [],
    },
    {
      id: 'sdf-xyz',
      label: '3D SDF / XYZ Coordinates',
      description:
        'Supply 3D molecular coordinates in V2000 SDF/MOL or XYZ format (feeds GNINA & AIMNet2 directly).',
      requiredInputs: [],
    },
  ],
  paramSchema: [
    {
      key: 'mode',
      label: 'Input Format',
      kind: 'select',
      tier: 'primary',
      defaultValue: 'ccd',
      options: [
        { value: 'ccd', label: 'RCSB CCD Code (SMILES + 3D SDF)' },
        { value: 'smiles', label: 'SMILES List (2D · ADMET-AI)' },
        { value: 'sdf-xyz', label: '3D SDF / XYZ (GNINA · AIMNet2)' },
      ],
      description:
        'RCSB CCD provides both SMILES and 3D coordinates so one node can feed docking, QM relaxation, and ADMET profiling together.',
    },
    {
      key: 'ccdCode',
      label: 'RCSB CCD Code',
      kind: 'text',
      tier: 'primary',
      modes: ['ccd'],
      defaultValue: MOLECULE_INPUT_DEFAULT_CCD,
      placeholder: 'e.g. STI (Imatinib), ATP, BTN (Biotin), SAM, MK1',
      description:
        '1–5 character RCSB Chemical Component Dictionary ligand code (e.g. STI, ATP, BTN, SAM). Fetches both canonical SMILES and 3D ideal SDF from files.rcsb.org / data.rcsb.org.',
    },
    {
      key: 'smiles',
      label: 'SMILES List',
      kind: 'textarea',
      tier: 'primary',
      role: 'inputFallback',
      modes: ['smiles'],
      defaultValue: '',
      samplePreset: {
        label: 'Load sample (Aspirin & Caffeine)',
        value: ADMET_AI_DEFAULT_SMILES,
      },
      placeholder: 'One SMILES per line (SMILES, name\\tSMILES, or SMILES name), or click Load sample',
      description:
        'Small-molecule SMILES strings, one per line. Supports bare SMILES, tab-separated "name\\tSMILES", or space-separated "SMILES name".',
    },
    {
      key: 'molText',
      label: '3D SDF / XYZ',
      kind: 'textarea',
      tier: 'primary',
      role: 'inputFallback',
      modes: ['sdf-xyz'],
      defaultValue: '',
      samplePreset: {
        label: 'Load 3-mol sample (Aspirin, Acetate⁻, Pyridinium⁺)',
        value: AIMNET2_DEFAULT_SDF,
      },
      placeholder: 'Paste V2000 SDF/MOL (single or $$$$-delimited) or XYZ, or click Load sample',
      description:
        '3D molecular structures in V2000 SDF/MOL or XYZ format. Include explicit hydrogens for AIMNet2.',
    },
  ],
  crossValidate: (p) => {
    const mode = String(p.mode ?? 'ccd').trim().toLowerCase();
    if (mode === 'ccd') {
      const ccd = String(p.ccdCode ?? '').trim().toUpperCase();
      if (!/^[A-Z0-9]{1,5}$/.test(ccd)) {
        return ['Molecule Input (CCD) requires a 1–5 character alphanumeric CCD code (e.g. STI, ATP, BTN).'];
      }
      return [];
    }
    if (mode === 'smiles') {
      const lines = String(p.smiles ?? '')
        .split(/\r?\n/)
        .map((l) => l.trim())
        .filter((l) => l.length > 0 && !l.startsWith('#'));
      if (lines.length === 0) {
        return ['Molecule Input (SMILES) requires at least one SMILES line.'];
      }
      return [];
    }
    if (!String(p.molText ?? '').trim()) {
      return ['Molecule Input (3D SDF / XYZ) requires SDF/MOL or XYZ coordinate text.'];
    }
    return [];
  },
};
