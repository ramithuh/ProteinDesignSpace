// Layer 3 Model Plugins Barrel — Single Registration Entrypoint (ALL 37 ADAPTERS NATIVE!).
// Adding model #38 = 1 cohesive folder under `src/lib/plugins/<id>/` + 1 entry in `NATIVE_PLUGINS`.

import { PluginRegistry, setActivePluginRegistry, type DomainPack, type ModelPlugin } from '$lib/kernel';
import { proteinBiopolymerDomainPack } from '$lib/domains/protein-biopolymer';

// Batch 3A: cpu-ts utilities (8)
import { pdbInputPlugin } from './pdb-input';
import { sequenceInputPlugin } from './sequence-input';
import { moleculeInputPlugin } from './molecule-input';
import { topKFilterPlugin } from './top-k-filter';
import { codeTransformPlugin } from './code-transform';
import { structureComparePlugin } from './structure-compare';
import { designabilityScorerPlugin } from './designability-scorer';
import { pulchraPlugin } from './pulchra';

// Batch 3B: ort-webgpu (1)
import { webProteinMpnnPlugin } from './web-protein-mpnn';

// Batch 3C: standard wgsl-custom generators & inverse-folders (16)
import { evodiffPlugin } from './evodiff';
import { laProteinaPlugin } from './la-proteina';
import { proteinaPlugin } from './proteina';
import { sidProteinPlugin } from './sid-protein';
import { genie2Plugin } from './genie2';
import { frameflowPlugin } from './frameflow';
import { foldflow2Plugin } from './foldflow2';
import { protpardellePlugin } from './protpardelle';
import { rfdiffusionPlugin } from './rfdiffusion';
import { rfd3Plugin } from './rfd3';
import { boltzgenPlugin } from './boltzgen';
import { artiosBackbonePlugin } from './artios-backbone';
import { ligandmpnnPlugin } from './ligandmpnn';
import { lasermpnnPlugin } from './lasermpnn';
import { artiosPottsPlugin } from './artios-potts';
import { protonPottsMpnnPlugin } from './proton-pottsmpnn';
import { antifoldEsmif1Plugin } from './antifold-esmif1';

// Batch 3D: scorers & dynamics (8)
import { thermompnnPlugin } from './thermompnn';
import { esmcPlugin } from './esmc';
import { dyna1Plugin } from './dyna1';
import { admetAiPlugin } from './admet-ai';
import { aimnet2Plugin } from './aimnet2';
import { stabDdgPlugin } from './stab-ddg';
import { palmPlugin } from './palm';
import { ablang2Plugin } from './ablang2';

// Batch 3E: docking & scoring (1)
import { gninaPlugin } from './gnina';

// Batch 3G: structure reconstruction (1)
import { cg2allPlugin } from './cg2all';

// Batch 3F: conditioned generators & multi-checkpoint folder (4)
import { rfd4ProteinaPlugin } from './rfd4-proteina';
import { genie3Plugin } from './genie3';
import { localfoldAf2Plugin } from './localfold-af2';
import { idpfold2Plugin } from './idpfold2';

/**
 * All 40 native Layer 3 ModelPlugins (zero legacy-bridged adapters remain!).
 */
export const NATIVE_PLUGINS: readonly ModelPlugin[] = [
  // 8 cpu-ts utilities
  pdbInputPlugin,
  sequenceInputPlugin,
  moleculeInputPlugin,
  topKFilterPlugin,
  codeTransformPlugin,
  structureComparePlugin,
  designabilityScorerPlugin,
  pulchraPlugin,
  // 1 ort-webgpu
  webProteinMpnnPlugin,
  // 17 wgsl-custom generators & inverse-folders
  protpardellePlugin,
  rfdiffusionPlugin,
  rfd3Plugin,
  boltzgenPlugin,
  artiosBackbonePlugin,
  laProteinaPlugin,
  proteinaPlugin,
  sidProteinPlugin,
  genie2Plugin,
  frameflowPlugin,
  foldflow2Plugin,
  evodiffPlugin,
  ligandmpnnPlugin,
  lasermpnnPlugin,
  artiosPottsPlugin,
  protonPottsMpnnPlugin,
  antifoldEsmif1Plugin,
  // 8 scorers & dynamics
  thermompnnPlugin,
  esmcPlugin,
  dyna1Plugin,
  admetAiPlugin,
  aimnet2Plugin,
  stabDdgPlugin,
  palmPlugin,
  ablang2Plugin,
  // 1 docking
  gninaPlugin,
  // 1 Cα → all-atom backmapping
  cg2allPlugin,
  // 4 complex conditioned generators & structure/ensemble folders
  rfd4ProteinaPlugin,
  genie3Plugin,
  localfoldAf2Plugin,
  idpfold2Plugin,
];

/**
 * Build a fresh PluginRegistry booted with `@domain/protein-biopolymer`, all native plugins,
 * and any optional extra DomainPacks / ModelPlugins (e.g., future small-molecule or
 * property-prediction packs, or test fixtures).
 */
export function createDefaultPluginRegistry(opts?: {
  extraDomainPacks?: readonly DomainPack[];
  extraPlugins?: readonly ModelPlugin[];
  freeze?: boolean;
}): PluginRegistry {
  const registry = new PluginRegistry();
  registry.registerDomainPack(proteinBiopolymerDomainPack);
  for (const pack of opts?.extraDomainPacks ?? []) {
    registry.registerDomainPack(pack);
  }

  for (const plugin of NATIVE_PLUGINS) {
    registry.registerPlugin(plugin);
  }

  for (const extra of opts?.extraPlugins ?? []) {
    registry.registerPlugin(extra);
  }

  if (opts?.freeze !== false) {
    registry.freeze();
  }
  return registry;
}

/** Frozen singleton PluginRegistry for production runtime boot. */
export const defaultPluginRegistry: PluginRegistry = createDefaultPluginRegistry({ freeze: true });
setActivePluginRegistry(defaultPluginRegistry);
