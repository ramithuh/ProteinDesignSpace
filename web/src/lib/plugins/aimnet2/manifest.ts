// Layer 3 Plugin manifest — aimnet2 (AIMNet2 wB97M-D3 MLIP 4-member ensemble)

import type { AdapterManifest } from '$lib/engine/types';
import { AIMNET2_DEFAULT_SDF, parseChargeOverride } from './helpers';

export const AIMNET2_HF_COMMIT = 'b94a6f0bb7c1cd6662c2a55e275d2e52ebd45ed9';

export const AIMNET2_WEIGHTS_BASE_URL = `https://huggingface.co/ramithuh/aimnet2-webgpu/resolve/${AIMNET2_HF_COMMIT}/wb97m-d3`;

export const AIMNET2_WEIGHTS_MB = {
  single: 8.9,
  ensemble: 35.4,
} as const;

export const AIMNET2_MANIFEST: AdapterManifest = {
  id: 'aimnet2',
  displayName: 'AIMNet2 (wB97M-D3 MLIP)',
  shortName: 'AIMNet2',
  stage: 'score',
  runtime: 'wgsl-custom',
  estimatedVramMB: 96,
  approxWeightsMB: AIMNET2_WEIGHTS_MB.ensemble,
  licenseNote:
    'MIT (isayevlab/aimnetcentral · WebGPU port ramithuh/denovo-webgpu-models)',
  description:
    'DFT-accurate (ωB97M-D3) neural network potential for neutral & charged organic and elemental-organic molecules (14 elements: H, B, C, N, O, F, Si, P, S, Cl, As, Se, Br, I). Computes WebGPU energies, analytic forces, partial charges, 4-member ensemble uncertainty (σ_E), ligand strain, and L-BFGS/FIRE geometry optimization.',
  inputs: {
    ligands: { type: 'SmallMoleculeArtifact', required: false },
    structure: { type: 'StructureArtifact', required: false },
  },
  outputs: {
    table: { type: 'PropertyTable' },
    structure: { type: 'StructureArtifact' },
    ligands: { type: 'SmallMoleculeArtifact' },
  },
  paramSchema: [
    {
      key: 'taskMode',
      label: 'Task Mode',
      kind: 'select',
      tier: 'primary',
      defaultValue: 'relax',
      options: [
        { value: 'relax', label: 'Geometry Optimization & Strain (L-BFGS / FIRE)' },
        { value: 'evaluate', label: 'Single-Point / Conformer Ranking' },
      ],
      description:
        'Relax optimizes 3D coordinates to a local minimum and reports conformational strain ΔE_strain (kcal/mol) + RMSD; Evaluate scores single-point energies and ranks multi-conformer SDF/XYZ inputs.',
    },
    {
      key: 'ensembleMode',
      label: 'Model Ensemble',
      kind: 'select',
      tier: 'primary',
      defaultValue: 'ensemble',
      options: [
        { value: 'ensemble', label: '4-Member Ensemble (~35.4 MB · with σ_E uncertainty)' },
        { value: 'single', label: 'Single Member 0 (~8.9 MB · fastest)' },
      ],
      description:
        'Use all 4 AIMNet2 wB97M-D3 ensemble members for mean energy/forces/charges and epistemic uncertainty σ_E, or member 0 only for the lightest download.',
    },
    {
      key: 'molText',
      label: 'Molecules (SDF / MOL V2000 or XYZ, explicit H)',
      kind: 'textarea',
      tier: 'primary',
      role: 'inputFallback',
      boundByPort: ['ligands', 'structure'],
      defaultValue: '',
      samplePreset: {
        label: 'Load 3-mol sample (Aspirin, Acetate⁻, Pyridinium⁺)',
        value: AIMNET2_DEFAULT_SDF,
      },
      placeholder:
        'Paste V2000 SDF/MOL or XYZ with explicit H, wire PDB Input / GNINA, or click Load sample',
      description:
        'Optional standalone input when no upstream StructureArtifact is wired. Supports neutral and charged molecules (SDF M  CHG or XYZ charge=...); explicit hydrogens are required.',
    },
    {
      key: 'charge',
      label: 'Net Charge Override',
      kind: 'text',
      tier: 'advanced',
      defaultValue: 'auto',
      placeholder: 'auto (or integer e.g. -1, 0, +1)',
      description:
        'Leave as "auto" to read formal charge from SDF M  CHG or XYZ comment, or specify an integer net charge to override all molecules.',
    },
    {
      key: 'optimizer',
      label: 'Optimizer',
      kind: 'select',
      tier: 'advanced',
      defaultValue: 'lbfgs',
      options: [
        { value: 'lbfgs', label: 'L-BFGS (fast quasi-Newton · default)' },
        { value: 'fire', label: 'FIRE (robust damped MD)' },
      ],
      description: 'Geometry optimization algorithm used in Relax mode.',
    },
    {
      key: 'maxSteps',
      label: 'Max Optimization Steps',
      kind: 'integer',
      tier: 'advanced',
      defaultValue: 200,
      min: 1,
      max: 500,
      step: 10,
      description: 'Maximum L-BFGS / FIRE steps per molecule in Relax mode.',
    },
    {
      key: 'maxForceTol',
      label: 'Force Tolerance (eV/Å)',
      kind: 'number',
      tier: 'advanced',
      defaultValue: 0.01,
      min: 0.0005,
      max: 0.5,
      step: 0.001,
      description:
        'Convergence threshold on maximum atomic force (0.01 eV/Å standard; 0.001 eV/Å tight minimum).',
    },
    {
      key: 'ligandResName',
      label: 'Upstream Ligand ResName',
      kind: 'text',
      tier: 'advanced',
      role: 'portExtractor',
      boundByPort: 'structure',
      defaultValue: '',
      placeholder: 'Auto (largest HETATM ligand)',
      description:
        'Optional 3-letter HETATM residue name when extracting a ligand from an upstream StructureArtifact (e.g., PDB or GNINA pose).',
    },
    {
      key: 'addHydrogens',
      label: 'Add Hydrogens (Upstream PDB/GNINA/Ligands)',
      kind: 'select',
      tier: 'advanced',
      role: 'portExtractor',
      boundByPort: ['structure', 'ligands'],
      defaultValue: 'auto',
      options: [
        { value: 'auto', label: 'Auto (RCSB CCD + frozen-heavy H-relax · default)' },
        { value: 'never', label: 'Never (require pre-protonated input)' },
      ],
      description:
        'When an upstream PDB or GNINA StructureArtifact lacks explicit hydrogens, fetch exact RCSB CCD bond orders/charges (or geometric fallback), place H atoms, and relax H-only with heavy atoms frozen before measuring strain.',
    },
    {
      key: 'withD3',
      label: 'DFT-D3(BJ) Dispersion',
      kind: 'boolean',
      tier: 'advanced',
      defaultValue: true,
      description: 'Include analytic DFT-D3(BJ) long-range dispersion (exact ωB97M-D3 potential).',
    },
  ],
  crossValidate: (p, ctx) => {
    const errs: string[] = [];
    const hasUpstream = Boolean(
      ctx?.connectedInputs?.has('structure') || ctx?.connectedInputs?.has('ligands'),
    );
    const molText = String(p.molText ?? '').trim();
    if (ctx?.connectedInputs !== undefined && !hasUpstream && !molText) {
      errs.push(
        'AIMNet2 requires a wired structure/ligands input, SDF/XYZ text in "molText", or click "Load sample".',
      );
    }
    try {
      parseChargeOverride(p.charge);
    } catch (err) {
      errs.push(err instanceof Error ? err.message : String(err));
    }
    return errs;
  },
};
