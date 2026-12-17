// Typed DAG validation, port colors, default node factories, and auto-layout
// for the model-agnostic denovo.run node-graph canvas.

import { ADAPTER_REGISTRY, LOCALFOLD_MODEL_OPTIONS } from './registry';
import {
  BIOEMU2_DEFAULT_RECYCLES,
  BIOEMU2_DEFAULT_SAMPLES,
  BIOEMU2_DEFAULT_STEPS,
  BIOEMU2_DEFAULT_LAG_NS,
  BIOEMU2_DEFAULT_PROPAGATION_STEPS,
  BIOEMU2_DEFAULT_TRAJECTORIES,
  BIOEMU2_MAX_RECYCLES,
  BIOEMU2_MAX_TRAJECTORIES,
  type Bioemu2Mode,
} from './bioemu2-constants';
import { getDefaultParamsFromSchema } from './param-schema';
import { validateNodeParams } from './param-validation';
import { getActivePluginRegistry } from '$lib/kernel/active-registry';
import type { AdapterManifest, PortType, WorkflowEdge, WorkflowGraph, WorkflowNode } from './types';
import type { PortSpec } from '$lib/kernel/plugin-types';

function lookupManifest(adapterId: string): AdapterManifest | undefined {
  const plugin = getActivePluginRegistry()?.getPlugin(adapterId);
  if (plugin) return plugin.manifest as unknown as AdapterManifest;
  return Object.hasOwn(ADAPTER_REGISTRY, adapterId) ? ADAPTER_REGISTRY[adapterId] : undefined;
}

function lookupPortLabel(portType: string | readonly string[]): string {
  const primary = Array.isArray(portType) ? portType[0] : (portType as string);
  const fromReg = getActivePluginRegistry()?.portTypes.get(primary);
  if (fromReg) return fromReg.label;
  return PORT_COLORS[primary as PortType]?.label ?? primary;
}

function areSpecsCompatible(outSpec: PortSpec, inSpec: PortSpec): boolean {
  const reg = getActivePluginRegistry();
  if (reg) return reg.arePortsCompatible(outSpec, inSpec);
  const outTypes = Array.isArray(outSpec.type) ? outSpec.type : [outSpec.type];
  const inTypes = new Set(Array.isArray(inSpec.type) ? inSpec.type : [inSpec.type]);
  return outTypes.some((t) => inTypes.has(t));
}

export const PORT_COLORS: Record<PortType, { bg: string; label: string; short: string }> = {
  StructureArtifact: { bg: '#3b82f6', label: 'Structure (3D)', short: 'Structure' },
  TrajectoryFrames: { bg: '#06b6d4', label: 'Trajectory', short: 'Trajectory' },
  SequenceSet: { bg: '#a855f7', label: 'Sequences (AA)', short: 'Sequences' },
  FoldedStructure: { bg: '#10b981', label: 'Predicted Structure', short: 'Predicted' },
  DesignabilityMetrics: { bg: '#f59e0b', label: 'Designability Scores', short: 'Scores' },
  MutationMatrix: { bg: '#ec4899', label: 'Mutation Matrix (L×20)', short: 'Mutations' },
  ResidueTrack: { bg: '#14b8a6', label: 'Residue Profile', short: 'Profile' },
  SequenceEmbedding: { bg: '#6366f1', label: 'Embeddings', short: 'Embeddings' },
  ConditionSpec: { bg: '#f43f5e', label: 'Design Constraints', short: 'Constraints' },
  PropertyTable: { bg: '#22c55e', label: 'Property Table', short: 'Properties' },
  SmallMoleculeArtifact: { bg: '#0ea5e9', label: 'Small Molecules', short: 'Ligands' },
};

export const STAGE_COLORS: Record<string, string> = {
  source: '#64748b',
  condition: '#f43f5e',
  generate: '#3b82f6',
  'inverse-fold': '#a855f7',
  fold: '#10b981',
  score: '#f59e0b',
};

export const STAGE_LABELS: Record<string, string> = {
  source: 'Input',
  condition: 'Conditioning',
  generate: 'Generation',
  'inverse-fold': 'Sequence Design',
  fold: 'Prediction',
  score: 'Evaluation',
};

const LOCALFOLD_DEFAULT_BASELINE_KEYS = new Set([
  'model',
  'recycles',
  'diffusionSteps',
  'capMode',
  'maxSequences',
  'seed',
]);

/**
 * Synthesize default parameters for any registered adapter directly from
 * `ADAPTER_REGISTRY[adapterId].paramSchema` (single source of truth).
 */
export function defaultParamsForAdapter(adapterId: string): Record<string, unknown> {
  const manifest = lookupManifest(adapterId);
  if (!manifest?.paramSchema) return {};
  const full = getDefaultParamsFromSchema(manifest);
  // Keep LocalFold's baseline default keyset concise so AF2-Multimer retains dynamic
  // 0.5 Å early-stop tolerance resolution and compact #g= share payloads stay stable.
  if (adapterId === 'localfold-af2') {
    const trimmed: Record<string, unknown> = {};
    for (const key of LOCALFOLD_DEFAULT_BASELINE_KEYS) {
      if (key in full) trimmed[key] = full[key];
    }
    return trimmed;
  }
  return full;
}

/**
 * Pure param transition for the BioEmu2 mode selector. `numSamples` means conformers in the
 * ensemble modes but trajectories in MD propagation, so the untouched default of one meaning
 * is swapped for the default of the other (5 conformers ↔ 1 trajectory × 5 steps).
 */
export function switchBioemu2Mode(
  prev: Record<string, unknown>,
  nextMode: Bioemu2Mode,
): Record<string, unknown> {
  const next: Record<string, unknown> = { ...prev, bioemu2Mode: nextMode };
  const wasPropagation = prev.bioemu2Mode === 'propagation';
  const samples = Number(prev.numSamples);
  if (nextMode === 'propagation') {
    if (!wasPropagation) {
      if (prev.numSamples === undefined || !Number.isFinite(samples) || samples === BIOEMU2_DEFAULT_SAMPLES) {
        next.numSamples = BIOEMU2_DEFAULT_TRAJECTORIES;
      } else if (samples > BIOEMU2_MAX_TRAJECTORIES) {
        next.numSamples = BIOEMU2_MAX_TRAJECTORIES;
      }
    }
    next.propagationSteps = prev.propagationSteps ?? BIOEMU2_DEFAULT_PROPAGATION_STEPS;
    next.propagationLagNs = prev.propagationLagNs ?? BIOEMU2_DEFAULT_LAG_NS;
  } else if (wasPropagation) {
    if (prev.numSamples === undefined || samples === BIOEMU2_DEFAULT_TRAJECTORIES) {
      next.numSamples = BIOEMU2_DEFAULT_SAMPLES;
    }
    delete next.propagationSteps;
    delete next.propagationLagNs;
  }
  return next;
}

/**
 * Pure parameter sanitizer invoked when switching an adapter's active mode/model (`WF-07`, `WF-09`).
 * Resets mode-incompatible fields to schema defaults so stale constraints (e.g. RFD4 `hotspots`
 * in `motif` mode, or non-single `msaMode` on ESMFold2) never leak across mode transitions.
 */
export function sanitizeParamsOnModeSwitch(
  adapterId: string,
  prev: Record<string, unknown>,
  nextMode: string,
): Record<string, unknown> {
  const plugin = getActivePluginRegistry()?.getPlugin(adapterId);
  if (plugin?.display.onModeSwitch) {
    return plugin.display.onModeSwitch(prev, nextMode);
  }
  const manifest = lookupManifest(adapterId);
  const next: Record<string, unknown> = { ...prev };

  const cloneDefault = (val: unknown): unknown =>
    val !== null && typeof val === 'object' ? structuredClone(val) : val;

  if (adapterId === 'localfold-af2') {
    const prevModelId = String(prev.model ?? 'monomer').trim();
    const normalizedNextMode = nextMode.trim();
    const prevMeta = LOCALFOLD_MODEL_OPTIONS.find((m) => m.id === prevModelId);
    const nextMeta = LOCALFOLD_MODEL_OPTIONS.find((m) => m.id === normalizedNextMode);
    next.model = normalizedNextMode;

    if (prevModelId === 'nucleo1' && normalizedNextMode !== 'nucleo1') {
      delete next.secondaryStructure;
    }

    if (prevMeta?.family === 'bioemu2' && nextMeta?.family !== 'bioemu2') {
      // Leaving BioEmu2: drop its private params and its family defaults.
      delete next.bioemu2Mode;
      delete next.numSamples;
      delete next.propagationSteps;
      delete next.propagationLagNs;
      delete next.ligandSmiles;
      if (Number(next.diffusionSteps) === BIOEMU2_DEFAULT_STEPS) delete next.diffusionSteps;
      if (Number(next.recycles) === BIOEMU2_DEFAULT_RECYCLES) delete next.recycles;
    }

    if (nextMeta?.family === 'esmfold2') {
      next.msaMode = 'single';
      delete next.msaA3mText;
      delete next.tolerance;
      delete next.diffusionSteps;
      return next;
    }

    delete next.esmfold2Steps;

    if (nextMeta?.family === 'bioemu2') {
      delete next.tolerance;
      if (prevMeta?.family !== 'bioemu2') {
        // BioEmu2 has its own dials: 50 steps (upstream 200), 4 trunk passes, 5 conformers.
        next.diffusionSteps = BIOEMU2_DEFAULT_STEPS;
        next.recycles = BIOEMU2_DEFAULT_RECYCLES;
        next.numSamples = next.numSamples ?? BIOEMU2_DEFAULT_SAMPLES;
        next.bioemu2Mode = next.bioemu2Mode ?? 'equilibrium';
      }
      const bioRec = Number(next.recycles ?? BIOEMU2_DEFAULT_RECYCLES);
      if (Number.isFinite(bioRec) && bioRec > BIOEMU2_MAX_RECYCLES) {
        next.recycles = BIOEMU2_MAX_RECYCLES;
      }
      return next;
    }
    const nextMaxRec =
      nextMeta && (normalizedNextMode === 'mol1' || nextMeta.family === 'af2-multimer') ? 20 : 10;
    const curRec = Number(next.recycles ?? 1);
    if (Number.isFinite(curRec) && curRec > nextMaxRec) {
      next.recycles = nextMaxRec;
    }

    if (nextMeta?.family === 'af2' || nextMeta?.family === 'af2-multimer') {
      delete next.ligandCcdCodes;
      delete next.dnaSequences;
      delete next.rnaSequences;
      if (prevMeta && prevMeta.family !== nextMeta.family) {
        const prevDefaultTol = prevMeta.family === 'af2-multimer' ? 0.5 : 0;
        if (next.tolerance !== undefined && Number(next.tolerance) === prevDefaultTol) {
          delete next.tolerance;
        }
      }
    } else if (nextMeta?.family === 'af3') {
      delete next.tolerance;
    }
    return next;
  }

  if (!manifest) return next;

  const modeKey = manifest.modeParamKey;
  if (modeKey) {
    next[modeKey] = nextMode;
  }

  for (const field of manifest.paramSchema ?? []) {
    if (field.modes && field.modes.length > 0 && !field.modes.includes(nextMode)) {
      if (field.key in next) {
        next[field.key] = cloneDefault(field.defaultValue);
      }
    }
  }

  if (adapterId === 'rfd4-proteina') {
    const prevContig = String(prev.contig ?? '').trim();
    if (nextMode === 'unconditional' || nextMode === 'preset') {
      next.hbondMode = 'none';
      next.hbondSelection = '';
    }
    if (nextMode === 'inverse-folding') {
      next.earlyStop = false;
    }
    if (nextMode === 'motif' && (prevContig.includes('/0') || /^\d+(?:-\d+)?$/.test(prevContig))) {
      next.contig = '';
    }
    if (
      nextMode === 'binder' &&
      prevContig &&
      (/^\d+(?:-\d+)?$/.test(prevContig) || !prevContig.includes('/0'))
    ) {
      next.contig = '';
    }
  } else if (adapterId === 'genie3') {
    const prevContig = String(prev.contig ?? '').trim();
    if (nextMode === 'motif' && (prevContig.includes('/0') || /^\d+(?:-\d+)?$/.test(prevContig))) {
      next.contig = '';
    }
    if (
      nextMode === 'binder' &&
      prevContig &&
      (/^\d+(?:-\d+)?$/.test(prevContig) || !prevContig.includes('/0'))
    ) {
      next.contig = '';
    }
  }

  return next;
}

export interface ConnectionCheck {
  valid: boolean;
  reason?: string;
}

/** Check if adding edge (fromNode -> toNode) would create a cycle in the graph. */
export function wouldCreateCycle(
  nodes: WorkflowNode[],
  edges: WorkflowEdge[],
  fromNode: string,
  toNode: string,
): boolean {
  if (fromNode === toNode) return true;
  // BFS/DFS starting from `toNode` following existing edges; if we can reach `fromNode`, cycle!
  const adj = new Map<string, string[]>();
  for (const n of nodes) adj.set(n.id, []);
  for (const e of edges) adj.get(e.fromNode)?.push(e.toNode);

  const visited = new Set<string>([toNode]);
  const stack = [toNode];
  while (stack.length > 0) {
    const cur = stack.pop()!;
    if (cur === fromNode) return true;
    for (const nxt of adj.get(cur) ?? []) {
      if (!visited.has(nxt)) {
        visited.add(nxt);
        stack.push(nxt);
      }
    }
  }
  return false;
}

/**
 * Validate whether connecting (fromNode:fromPort) -> (toNode:toPort) is allowed:
 * 1. Both nodes & declared ports must exist in ADAPTER_REGISTRY.
 * 2. Output port type must exactly match Input port type.
 * 3. Edge must not introduce a cycle.
 */
export function validateConnection(
  graph: WorkflowGraph,
  fromNode: string,
  fromPort: string,
  toNode: string,
  toPort: string,
): ConnectionCheck {
  if (fromNode === toNode) return { valid: false, reason: 'Cannot connect a node to itself' };
  const src = graph.nodes.find((n) => n.id === fromNode);
  const dst = graph.nodes.find((n) => n.id === toNode);
  if (!src || !dst) return { valid: false, reason: 'Missing source or target node' };

  const srcManifest = lookupManifest(src.adapterId);
  const dstManifest = lookupManifest(dst.adapterId);
  if (!srcManifest || !dstManifest) return { valid: false, reason: 'Unknown adapter' };

  const outSpec = Object.hasOwn(srcManifest.outputs, fromPort) ? srcManifest.outputs[fromPort] : undefined;
  const inSpec = Object.hasOwn(dstManifest.inputs, toPort) ? dstManifest.inputs[toPort] : undefined;
  if (!outSpec) return { valid: false, reason: `Unknown output port "${fromPort}"` };
  if (!inSpec) return { valid: false, reason: `Unknown input port "${toPort}"` };

  if (!areSpecsCompatible(outSpec as PortSpec, inSpec as PortSpec)) {
    const outLabel = lookupPortLabel(outSpec.type);
    const inLabel = lookupPortLabel(inSpec.type);
    return {
      valid: false,
      reason: `Type mismatch: ${outLabel} cannot connect to ${inLabel}`,
    };
  }
  if (wouldCreateCycle(graph.nodes, graph.edges, fromNode, toNode)) {
    return { valid: false, reason: 'Connection would introduce a cycle' };
  }
  return { valid: true };
}

/** Validate the full graph before execution (unique IDs, valid typed edges, single edge per target port, required inputs, cycle-free). */
export function validateGraph(graph: WorkflowGraph, { requireRunnable = true } = {}): string[] {
  const errors: string[] = [];
  if (graph.nodes.length === 0) {
    if (requireRunnable) errors.push('Canvas is empty — click + Add Block to place a block.');
    return errors;
  }

  const byId = new Map<string, WorkflowNode>();
  for (const node of graph.nodes) {
    if (!node.id || ['__proto__', 'constructor', 'prototype'].includes(node.id)) {
      errors.push(`Invalid or reserved node ID "${node.id}".`);
    }
    if (byId.has(node.id)) {
      errors.push(`Duplicate node ID "${node.id}".`);
    } else {
      byId.set(node.id, node);
    }
    if (!lookupManifest(node.adapterId)) {
      errors.push(`Node "${node.id}" references unknown adapter "${node.adapterId}".`);
    }
  }

  // Validate edges: endpoints, ports, matching PortType, single edge per target port (unless port.multiple), self-loops
  const targetPortCounts = new Map<string, number>();
  const seenExactEdges = new Set<string>();
  const validConnectedTargets = new Set<string>();
  const indeg = new Map<string, number>();
  const adj = new Map<string, string[]>();
  for (const id of byId.keys()) {
    indeg.set(id, 0);
    adj.set(id, []);
  }

  for (const e of graph.edges) {
    const src = byId.get(e.fromNode);
    const dst = byId.get(e.toNode);
    if (!src) {
      errors.push(`Edge references missing source node "${e.fromNode}".`);
      continue;
    }
    if (!dst) {
      errors.push(`Edge references missing target node "${e.toNode}".`);
      continue;
    }
    if (e.fromNode === e.toNode) {
      errors.push(`Self-loop detected on node "${e.fromNode}".`);
    }

    const srcManifest = lookupManifest(src.adapterId);
    const dstManifest = lookupManifest(dst.adapterId);
    const inSpec =
      dstManifest && Object.hasOwn(dstManifest.inputs, e.toPort)
        ? dstManifest.inputs[e.toPort]
        : undefined;
    let edgePortsOk = Boolean(srcManifest && dstManifest);
    if (srcManifest && dstManifest) {
      const outSpec = Object.hasOwn(srcManifest.outputs, e.fromPort) ? srcManifest.outputs[e.fromPort] : undefined;
      if (!outSpec) {
        errors.push(`Node "${src.id}" has unknown output port "${e.fromPort}".`);
        edgePortsOk = false;
      }
      if (!inSpec) {
        errors.push(`Node "${dst.id}" has unknown input port "${e.toPort}".`);
        edgePortsOk = false;
      }
      if (outSpec && inSpec && !areSpecsCompatible(outSpec as PortSpec, inSpec as PortSpec)) {
        const outLabel = lookupPortLabel(outSpec.type);
        const inLabel = lookupPortLabel(inSpec.type);
        errors.push(
          `Type mismatch on connection ${src.label ?? src.id}.${e.fromPort} → ${dst.label ?? dst.id}.${e.toPort} (${outLabel} vs ${inLabel}).`,
        );
        edgePortsOk = false;
      }
      if (outSpec && srcManifest.modeParamKey && srcManifest.modes?.length) {
        const rawMode = src.params?.[srcManifest.modeParamKey];
        const schemaDefault = srcManifest.paramSchema?.find(
          (f) => f.key === srcManifest.modeParamKey,
        )?.defaultValue;
        const activeModeId =
          typeof rawMode === 'string' && rawMode.trim()
            ? rawMode.trim()
            : typeof schemaDefault === 'string'
              ? schemaDefault
              : srcManifest.modes[0]?.id;
        const modeSpec = srcManifest.modes.find((m) => m.id === activeModeId);
        if (modeSpec?.activeOutputs && !modeSpec.activeOutputs.includes(e.fromPort)) {
          errors.push(
            `Inactive output port on connection ${src.label ?? src.id}.${e.fromPort} → ${dst.label ?? dst.id}.${e.toPort}: mode "${modeSpec.id}" only emits ${modeSpec.activeOutputs.join(', ')}.`,
          );
          edgePortsOk = false;
        }
      }
    }

    const exactKey = `${e.fromNode}:${e.fromPort}->${e.toNode}:${e.toPort}`;
    if (seenExactEdges.has(exactKey)) {
      errors.push(`Duplicate edge "${e.fromNode}.${e.fromPort} → ${e.toNode}.${e.toPort}".`);
    } else {
      seenExactEdges.add(exactKey);
    }

    const targetKey = `${e.toNode}:${e.toPort}`;
    const prevCount = targetPortCounts.get(targetKey) ?? 0;
    if (inSpec?.multiple) {
      if (prevCount >= 6) {
        errors.push(`Multi-input port "${e.toNode}.${e.toPort}" exceeds maximum 6 incoming edges.`);
      }
      targetPortCounts.set(targetKey, prevCount + 1);
    } else if (prevCount >= 1) {
      errors.push(`Input port "${e.toNode}.${e.toPort}" has multiple incoming edges.`);
      targetPortCounts.set(targetKey, prevCount + 1);
    } else {
      targetPortCounts.set(targetKey, 1);
    }
    if (edgePortsOk) {
      validConnectedTargets.add(targetKey);
    }

    adj.get(e.fromNode)!.push(e.toNode);
    indeg.set(e.toNode, (indeg.get(e.toNode) ?? 0) + 1);
  }

  // Check required inputs and node parameter validity
  for (const node of byId.values()) {
    const manifest = lookupManifest(node.adapterId);
    if (!requireRunnable || !manifest) continue;
    for (const [portName, spec] of Object.entries(manifest.inputs)) {
      if (spec.required === false) continue;
      if (!validConnectedTargets.has(`${node.id}:${portName}`)) {
        const portLabel = lookupPortLabel(spec.type);
        errors.push(
          `"${node.label ?? manifest.shortName}" is missing required input "${portName}" (${portLabel}).`,
        );
      }
    }
    const connectedInputs = new Set<string>();
    for (const portName of Object.keys(manifest.inputs)) {
      if (validConnectedTargets.has(`${node.id}:${portName}`)) {
        connectedInputs.add(portName);
      }
    }
    errors.push(...validateNodeParams(node, { connectedInputs }));
  }

  // Cycle detection via Kahn's topological sort
  const queue: string[] = [];
  for (const [id, d] of indeg) {
    if (d === 0) queue.push(id);
  }
  let visited = 0;
  while (queue.length > 0) {
    const cur = queue.shift()!;
    visited++;
    for (const nxt of adj.get(cur) ?? []) {
      const nd = (indeg.get(nxt) ?? 1) - 1;
      indeg.set(nxt, nd);
      if (nd === 0) queue.push(nxt);
    }
  }
  if (visited !== byId.size) {
    errors.push('Workflow graph contains a cycle (must be a directed acyclic graph).');
  }

  return errors;
}

// Pixel geometry of ProteinNode.svelte (used for exact handle-to-handle alignment)
const PORT0_Y = 70; // vertical offset of 1st port handle center from node top
export const PORT_STEP = 26; // exact port-row pitch: height 20px + col gap 6px

function getPortIndexForAdapter(
  adapterId: string,
  dir: 'inputs' | 'outputs',
  portName: string,
): number {
  const keys = Object.keys(lookupManifest(adapterId)?.[dir] ?? {});
  const idx = keys.indexOf(portName);
  return idx >= 0 ? idx : 0;
}

/**
 * Magnetically snap a node's Y coordinate so its connected wire(s) become razor-straight
 * horizontal lines whenever `pos.y` is within `threshold` px of an exact port-row alignment.
 */
export function snapNodePositionToPorts(
  graph: WorkflowGraph,
  nodeId: string,
  pos: { x: number; y: number },
  threshold = 18,
  extraEdges: WorkflowEdge[] = [],
): { x: number; y: number } {
  const byId = new Map(graph.nodes.map((n) => [n.id, n]));
  const node = byId.get(nodeId);
  if (!node) return { x: Math.round(pos.x), y: Math.round(pos.y) };

  const allEdges = extraEdges.length > 0 ? [...graph.edges, ...extraEdges] : graph.edges;
  let bestY: number | null = null;
  let bestDist = threshold + 1;
  let bestHorizontalSpan = Infinity;

  for (const e of allEdges) {
    let peer: WorkflowNode | undefined;
    let peerPortIdx = 0;
    let myPortIdx = 0;

    if (e.toNode === nodeId) {
      peer = byId.get(e.fromNode);
      if (!peer?.position) continue;
      peerPortIdx = getPortIndexForAdapter(peer.adapterId, 'outputs', e.fromPort);
      myPortIdx = getPortIndexForAdapter(node.adapterId, 'inputs', e.toPort);
    } else if (e.fromNode === nodeId) {
      peer = byId.get(e.toNode);
      if (!peer?.position) continue;
      peerPortIdx = getPortIndexForAdapter(peer.adapterId, 'inputs', e.toPort);
      myPortIdx = getPortIndexForAdapter(node.adapterId, 'outputs', e.fromPort);
    } else {
      continue;
    }

    const idealY = peer.position.y + (peerPortIdx - myPortIdx) * PORT_STEP;
    const dist = Math.abs(pos.y - idealY);
    const span = Math.abs(pos.x - peer.position.x);
    if (dist <= threshold && (dist < bestDist - 1 || (Math.abs(dist - bestDist) <= 1 && span < bestHorizontalSpan))) {
      bestDist = dist;
      bestHorizontalSpan = span;
      bestY = idealY;
    }
  }

  return {
    x: Math.round(pos.x),
    y: Math.round(bestY !== null ? bestY : pos.y),
  };
}

/**
 * Estimate rendered pixel height of a `ProteinNode` card from its input/output port count
 * so multi-port cards (e.g. 4-output `ESM-C 300M`) receive generous vertical clearance in `autoLayoutGraph`.
 */
export function estimateNodeCardHeight(node: WorkflowNode): number {
  const manifest = lookupManifest(node.adapterId);
  const inputCount = manifest ? Object.keys(manifest.inputs).length : 1;
  const outputCount = manifest ? Object.keys(manifest.outputs).length : 1;
  const maxPorts = Math.max(1, inputCount, outputCount);
  return 132 + maxPorts * PORT_STEP;
}

/**
 * Compute clean, crossing-minimized, handle-aligned left-to-right layout:
 * 1. Longest-path column assignment.
 * 2. Barycenter + output-port-index ordering inside each column (no branch crossings).
 * 3. Clear corridor (`NODE_HEIGHT + 44px`) below long skip-edges (`colSpan >= 2`) so
 *    skip wires run as dead-straight horizontal tracks completely above intermediate cards.
 * 4. Exact port-Y alignment for 1-to-1 horizontal chains so wires stay perfectly straight.
 */
export function autoLayoutGraph(graph: WorkflowGraph): WorkflowGraph {
  if (graph.nodes.length === 0) return graph;

  const byId = new Map(graph.nodes.map((n) => [n.id, n]));
  const depth = new Map<string, number>();
  for (const n of graph.nodes) depth.set(n.id, 0);

  for (let iter = 0; iter < graph.nodes.length; iter++) {
    let changed = false;
    for (const e of graph.edges) {
      const dSrc = depth.get(e.fromNode) ?? 0;
      const dDst = depth.get(e.toNode) ?? 0;
      if (dSrc + 1 > dDst) {
        depth.set(e.toNode, dSrc + 1);
        changed = true;
      }
    }
    if (!changed) break;
  }

  const byCol = new Map<number, WorkflowNode[]>();
  let maxCol = 0;
  for (const n of graph.nodes) {
    const col = depth.get(n.id) ?? 0;
    if (col > maxCol) maxCol = col;
    const list = byCol.get(col) ?? [];
    list.push(n);
    byCol.set(col, list);
  }

  const portIdx = (nodeId: string, dir: 'inputs' | 'outputs', portName: string): number => {
    const node = byId.get(nodeId);
    if (!node) return 0;
    const keys = Object.keys(lookupManifest(node.adapterId)?.[dir] ?? {});
    const idx = keys.indexOf(portName);
    return idx >= 0 ? idx : 0;
  };

  // Columns bridged by a long skip-edge (colSpan >= 2) need clear top headroom for the arch
  const spannedCols = new Set<number>();
  for (const e of graph.edges) {
    const c1 = depth.get(e.fromNode) ?? 0;
    const c2 = depth.get(e.toNode) ?? 0;
    if (c2 - c1 >= 2) {
      for (let c = c1 + 1; c < c2; c++) spannedCols.add(c);
    }
  }

  const X_START = 40;
  const X_GAP = 300;
  const TOP_Y = 24;
  // Leave clean top headroom whenever any skip-edge arches over the main row
  const MAIN_Y = spannedCols.size > 0 ? 84 : TOP_Y + 36;
  const ROW_MARGIN = 24;

  const posMap = new Map<string, { x: number; y: number }>();

  for (let col = 0; col <= maxCol; col++) {
    const list = byCol.get(col);
    if (!list || list.length === 0) continue;

    // Sort multi-node columns by upstream handle Y so branches never cross
    if (col > 0 && list.length > 1) {
      const barycenter = (node: WorkflowNode): number => {
        const inc = graph.edges.filter((e) => e.toNode === node.id);
        if (inc.length === 0) return 0;
        let sum = 0;
        for (const e of inc) {
          const upY = posMap.get(e.fromNode)?.y ?? MAIN_Y;
          const outI = portIdx(e.fromNode, 'outputs', e.fromPort);
          sum += upY + PORT0_Y + outI * PORT_STEP;
        }
        return sum / inc.length;
      };
      list.sort((a, b) => barycenter(a) - barycenter(b));
    }

    const x = X_START + col * X_GAP;

    if (list.length === 1) {
      const n = list[0];
      const inc = graph.edges.filter((e) => e.toNode === n.id);
      let y = MAIN_Y;

      // Prefer aligning straight with the immediate upstream wire (col - 1) so the main
      // chain flows as a dead-straight horizontal line while skip-edges arch cleanly overhead.
      const adjacentEdge = inc.find((e) => (depth.get(e.fromNode) ?? 0) === col - 1);
      const primaryEdge = adjacentEdge ?? inc[0];
      if (primaryEdge) {
        const upY = posMap.get(primaryEdge.fromNode)?.y ?? MAIN_Y;
        const outI = portIdx(primaryEdge.fromNode, 'outputs', primaryEdge.fromPort);
        const inI = portIdx(n.id, 'inputs', primaryEdge.toPort);
        y = Math.max(TOP_Y, upY + (outI - inI) * PORT_STEP);
      }

      posMap.set(n.id, { x, y: Math.round(y) });
    } else {
      // Multi-row column (branched DAG): place rows with generous non-overlapping spacing
      let cursorY = MAIN_Y;
      for (const n of list) {
        const inc = graph.edges.filter((e) => e.toNode === n.id);
        let idealY = cursorY;
        const adjacentEdge = inc.find((e) => (depth.get(e.fromNode) ?? 0) === col - 1) ?? inc[0];
        if (adjacentEdge) {
          const upY = posMap.get(adjacentEdge.fromNode)?.y;
          if (upY !== undefined) {
            const outI = portIdx(adjacentEdge.fromNode, 'outputs', adjacentEdge.fromPort);
            const inI = portIdx(n.id, 'inputs', adjacentEdge.toPort);
            idealY = Math.max(cursorY, upY + (outI - inI) * PORT_STEP);
          }
        }
        posMap.set(n.id, { x, y: Math.round(idealY) });
        cursorY = idealY + estimateNodeCardHeight(n) + ROW_MARGIN;
      }
    }
  }

  return {
    ...graph,
    nodes: graph.nodes.map((n) => ({
      ...n,
      position: posMap.get(n.id) ?? { x: X_START, y: TOP_Y },
    })),
  };
}

export interface InsertBlockResult {
  graph: WorkflowGraph;
  nodeId: string;
  wiredEdge?: WorkflowEdge;
  proposedEdges: WorkflowEdge[];
}

export interface InsertBlockOptions {
  /** If true (default for backwards-compat), immediately commit proposed edges to graph.edges. Set false for ghost preview UX. */
  autoCommit?: boolean;
  /** Optional parameter overrides merged onto defaultParamsForAdapter(adapterId). */
  params?: Record<string, unknown>;
  /** Optional display label override (deduplicated with #2, #3, ... if already used). */
  label?: string;
}

/**
 * Compute up to N non-conflicting proposed wires for a newly inserted node:
 * - When inserted via + Add Block (no dropPos): anchors on `selectedNodeId`, and if the new node
 *   still has unconnected required inputs (e.g. scRMSD/scTM needs `structure` + `folds`), walks
 *   upstream from `selectedNodeId` to propose the nearest matching ancestor output too.
 * - When inserted via drag-and-drop (`dropPos` given): uses spatial proximity to nearby upstream
 *   nodes only; dropping into open space on a complex graph (>= 4 nodes) proposes 0 wires.
 */
export function proposeConnectionsForNode(
  graphWithNode: WorkflowGraph,
  newNodeId: string,
  selectedNodeId?: string | null,
  dropPos?: { x: number; y: number },
): WorkflowEdge[] {
  const newNode = graphWithNode.nodes.find((n) => n.id === newNodeId);
  if (!newNode) return [];
  const manifest = lookupManifest(newNode.adapterId);
  if (!manifest) return [];

  const occupiedTargets = new Set(graphWithNode.edges.map((e) => `${e.toNode}:${e.toPort}`));
  const proposed: WorkflowEdge[] = [];

  const tryAddEdge = (fromId: string, fromPort: string, toId: string, toPort: string): boolean => {
    const targetKey = `${toId}:${toPort}`;
    if (occupiedTargets.has(targetKey)) return false;
    const trialGraph: WorkflowGraph = {
      ...graphWithNode,
      edges: [...graphWithNode.edges, ...proposed],
    };
    if (!validateConnection(trialGraph, fromId, fromPort, toId, toPort).valid) return false;
    occupiedTargets.add(targetKey);
    proposed.push({ fromNode: fromId, fromPort, toNode: toId, toPort });
    return true;
  };

  const findFirstValidEdge = (fromId: string, toId: string, allowOptional = true): WorkflowEdge | undefined => {
    const fromNode = graphWithNode.nodes.find((n) => n.id === fromId);
    const toNode = graphWithNode.nodes.find((n) => n.id === toId);
    if (!fromNode || !toNode) return undefined;
    const fromManifest = lookupManifest(fromNode.adapterId);
    const toManifest = lookupManifest(toNode.adapterId);
    if (!fromManifest || !toManifest) return undefined;

    const passes = allowOptional ? [true, false] : [true];
    for (const requiredOnly of passes) {
      for (const fromPort of Object.keys(fromManifest.outputs)) {
        for (const [toPort, inSpec] of Object.entries(toManifest.inputs)) {
          if (requiredOnly && inSpec.required === false) continue;
          if (!allowOptional && inSpec.required === false) continue;
          if (occupiedTargets.has(`${toId}:${toPort}`)) continue;
          const trialGraph: WorkflowGraph = {
            ...graphWithNode,
            edges: [...graphWithNode.edges, ...proposed],
          };
          if (validateConnection(trialGraph, fromId, fromPort, toId, toPort).valid) {
            return { fromNode: fromId, fromPort, toNode: toId, toPort };
          }
        }
      }
    }
    return undefined;
  };

  // Determine anchor node
  let anchorNode: WorkflowNode | undefined;
  if (dropPos) {
    // Spatial proximity overrides stale selection when dragging onto canvas
    const existingCount = graphWithNode.nodes.length - 1;
    let bestDist = Infinity;
    for (const n of graphWithNode.nodes) {
      if (n.id === newNodeId || !n.position) continue;
      const dx = dropPos.x - n.position.x;
      const dy = Math.abs(dropPos.y - n.position.y);
      // Upstream neighbor sits to the left (dx > 0) within ~540px horizontally and 260px vertically
      const inUpstreamZone = dx >= -60 && dx <= 540 && dy <= 260;
      const inDownstreamZone =
        (manifest.stage === 'source' || manifest.stage === 'condition') &&
        dx <= 60 &&
        dx >= -540 &&
        dy <= 260;
      if (!inUpstreamZone && !inDownstreamZone) continue;
      const d = Math.hypot(dx, dy);
      if (d < bestDist) {
        bestDist = d;
        anchorNode = n;
      }
    }
    // On complex graphs (>= 4 existing nodes), dropping in open space proposes nothing
    if (!anchorNode && existingCount >= 4) {
      return [];
    }
  } else if (selectedNodeId) {
    anchorNode = graphWithNode.nodes.find((n) => n.id === selectedNodeId && n.id !== newNodeId);
  }

  // When inserted via catalog click without an active node selection (or into a small graph
  // where a terminal compatible producer is unambiguous), fall back to the rightmost compatible node.
  if (!anchorNode && !dropPos) {
    const others = graphWithNode.nodes.filter((n) => n.id !== newNodeId);
    const isUpstreamInsert = manifest.stage === 'source' || manifest.stage === 'condition';
    const compatible = others.filter((n) =>
      isUpstreamInsert
        ? Boolean(findFirstValidEdge(newNodeId, n.id, true))
        : Boolean(findFirstValidEdge(n.id, newNodeId, true)),
    );
    if (compatible.length > 0) {
      compatible.sort((a, b) => {
        const ax = a.position?.x ?? 0;
        const bx = b.position?.x ?? 0;
        return isUpstreamInsert ? ax - bx : bx - ax;
      });
      anchorNode = compatible[0];
    }
  }

  if (!anchorNode) return [];

  const anchorManifest = lookupManifest(anchorNode.adapterId);
  const insertUpstream =
    manifest.stage === 'source' ||
    (manifest.stage === 'condition' && anchorManifest?.stage !== 'source');

  if (insertUpstream) {
    const e = findFirstValidEdge(newNodeId, anchorNode.id, true);
    if (e) tryAddEdge(e.fromNode, e.fromPort, e.toNode, e.toPort);
    return proposed;
  }

  // Parallel sibling generator wiring (WF-08): when inserting a generator while a sibling
  // generator is selected and already wired to an upstream source/template, share that upstream
  // producer instead of chaining generators in series or leaving the sibling unwired.
  if (manifest.stage === 'generate' && anchorManifest?.stage === 'generate') {
    for (const upEdge of graphWithNode.edges) {
      if (upEdge.toNode !== anchorNode.id) continue;
      const sibEdge = findFirstValidEdge(upEdge.fromNode, newNodeId, true);
      if (sibEdge && tryAddEdge(sibEdge.fromNode, sibEdge.fromPort, sibEdge.toNode, sibEdge.toPort)) {
        return proposed;
      }
    }
  }

  // Match compatible output(s) from anchorNode into newNode
  const directEdge = findFirstValidEdge(anchorNode.id, newNodeId, true);
  if (directEdge) {
    tryAddEdge(directEdge.fromNode, directEdge.fromPort, directEdge.toNode, directEdge.toPort);
  }

  // Multi-port ancestor completion: if newNode still has unconnected REQUIRED inputs
  // (e.g., adding scRMSD/scTM while LocalFold is selected -> also propose ancestor StructureArtifact),
  // BFS upstream from anchorNode to find the nearest matching producer.
  const missingRequiredPorts = Object.entries(manifest.inputs)
    .filter(([port, spec]) => spec.required !== false && !occupiedTargets.has(`${newNodeId}:${port}`))
    .map(([port]) => port);

  if (missingRequiredPorts.length > 0) {
    const visited = new Set<string>([anchorNode.id, newNodeId]);
    const queue: string[] = [];
    for (const e of graphWithNode.edges) {
      if (e.toNode === anchorNode.id && !visited.has(e.fromNode)) {
        visited.add(e.fromNode);
        queue.push(e.fromNode);
      }
    }

    while (queue.length > 0 && proposed.length < 2) {
      const ancId = queue.shift()!;
      const ancNode = graphWithNode.nodes.find((n) => n.id === ancId);
      const ancManifest = ancNode ? lookupManifest(ancNode.adapterId) : undefined;
      if (ancNode && ancManifest) {
        for (const toPort of missingRequiredPorts) {
          if (occupiedTargets.has(`${newNodeId}:${toPort}`)) continue;
          const reqType = manifest.inputs[toPort]?.type;
          const matchingOut = Object.entries(ancManifest.outputs).find(([, s]) => s.type === reqType);
          if (matchingOut) {
            tryAddEdge(ancId, matchingOut[0], newNodeId, toPort);
          }
        }
      }
      for (const e of graphWithNode.edges) {
        if (e.toNode === ancId && !visited.has(e.fromNode)) {
          visited.add(e.fromNode);
          queue.push(e.fromNode);
        }
      }
    }
  }

  return proposed;
}

/**
 * Pure helper to insert a new block into a WorkflowGraph with:
 * - collision-free deterministic node ID + readable label + default params
 * - smart placement (dropPos if given, else 280px right of selectedNode with vertical nudge if occupied, else { x: 60, y: 60 })
 * - proposed compatible wire(s) (committed immediately if `options.autoCommit !== false`, or returned as `proposedEdges` only when `autoCommit: false`).
 */
export function insertBlockSmart(
  graph: WorkflowGraph,
  adapterId: string,
  selectedNodeId?: string | null,
  dropPos?: { x: number; y: number },
  options?: InsertBlockOptions,
): InsertBlockResult {
  const manifest = lookupManifest(adapterId);
  if (!manifest) {
    throw new Error(`Unknown adapter "${adapterId}"`);
  }

  // Collision-free ID
  const existingIds = new Set(graph.nodes.map((n) => n.id));
  const prefix = adapterId.replace(/[^a-z0-9]/gi, '_');
  let seq = 1;
  let nodeId = `${prefix}_${seq}`;
  while (existingIds.has(nodeId)) {
    seq++;
    nodeId = `${prefix}_${seq}`;
  }

  const customLabel = options?.label?.trim();
  const baseLabel = customLabel || manifest.shortName;
  let label: string;
  if (customLabel) {
    const existingLabels = new Set(graph.nodes.map((n) => n.label).filter(Boolean));
    if (!existingLabels.has(baseLabel)) {
      label = baseLabel;
    } else {
      let idx = 2;
      while (existingLabels.has(`${baseLabel} #${idx}`)) idx++;
      label = `${baseLabel} #${idx}`;
    }
  } else {
    const sameCount = graph.nodes.filter((n) => n.adapterId === adapterId).length;
    label = sameCount > 0 ? `${baseLabel} #${sameCount + 1}` : baseLabel;
  }

  const selectedNode = selectedNodeId
    ? graph.nodes.find((n) => n.id === selectedNodeId)
    : undefined;

  const isOccupied = (px: number, py: number): boolean =>
    graph.nodes.some((n) => {
      if (!n.position) return false;
      return Math.abs(n.position.x - px) < 220 && Math.abs(n.position.y - py) < 130;
    });

  let position: { x: number; y: number };
  if (dropPos) {
    position = { x: Math.round(dropPos.x), y: Math.round(dropPos.y) };
  } else if (selectedNode) {
    const selectedManifest = lookupManifest(selectedNode.adapterId);
    const insertUpstream =
      manifest.stage === 'source' ||
      (manifest.stage === 'condition' && selectedManifest?.stage !== 'source');
    const isParallelSiblingGen =
      manifest.stage === 'generate' &&
      selectedManifest?.stage === 'generate' &&
      graph.edges.some((e) => e.toNode === selectedNode.id);
    const px = insertUpstream
      ? Math.max(20, (selectedNode.position?.x ?? 300) - 280)
      : isParallelSiblingGen
        ? (selectedNode.position?.x ?? 60)
        : (selectedNode.position?.x ?? 60) + 280;
    let py = selectedNode.position?.y ?? 60;
    let guard = 0;
    while (isOccupied(px, py) && guard < 24) {
      py += 160;
      guard++;
    }
    position = { x: Math.round(px), y: Math.round(py) };
  } else {
    const px = 60;
    let py = 60;
    let guard = 0;
    while (isOccupied(px, py) && guard < 24) {
      py += 160;
      guard++;
    }
    position = { x: px, y: py };
  }

  const baseParams = defaultParamsForAdapter(adapterId);
  const mergedParams = options?.params ? { ...baseParams, ...options.params } : baseParams;

  const newNode: WorkflowNode = {
    id: nodeId,
    adapterId,
    label,
    params: mergedParams,
    position,
  };

  const graphWithNode: WorkflowGraph = {
    ...graph,
    nodes: [...graph.nodes, newNode],
    edges: [...graph.edges],
  };

  const proposedEdges = proposeConnectionsForNode(graphWithNode, nodeId, selectedNodeId, dropPos);

  // Align new node's Y to make its primary connecting wire dead-straight horizontal!
  if (proposedEdges.length > 0) {
    if (!dropPos) {
      const primary = proposedEdges[0];
      const peerId = primary.fromNode === nodeId ? primary.toNode : primary.fromNode;
      const peerNode = graph.nodes.find((n) => n.id === peerId);
      if (peerNode?.position) {
        const peerIdx =
          primary.fromNode === nodeId
            ? getPortIndexForAdapter(peerNode.adapterId, 'inputs', primary.toPort)
            : getPortIndexForAdapter(peerNode.adapterId, 'outputs', primary.fromPort);
        const myIdx =
          primary.fromNode === nodeId
            ? getPortIndexForAdapter(adapterId, 'outputs', primary.fromPort)
            : getPortIndexForAdapter(adapterId, 'inputs', primary.toPort);
        let alignedY = Math.max(24, Math.round(peerNode.position.y + (peerIdx - myIdx) * PORT_STEP));
        let guard = 0;
        while (isOccupied(newNode.position!.x, alignedY) && guard < 24) {
          alignedY += 160;
          guard++;
        }
        newNode.position = { x: newNode.position!.x, y: alignedY };
      }
    } else {
      newNode.position = snapNodePositionToPorts(
        graphWithNode,
        nodeId,
        newNode.position!,
        18,
        proposedEdges,
      );
    }
  }

  const autoCommit = options?.autoCommit !== false;
  const wiredEdge = autoCommit ? proposedEdges[0] : undefined;

  const nextGraph: WorkflowGraph =
    autoCommit && proposedEdges.length > 0
      ? { ...graphWithNode, edges: [...graphWithNode.edges, ...proposedEdges] }
      : graphWithNode;

  return {
    graph: nextGraph,
    nodeId,
    proposedEdges,
    ...(wiredEdge ? { wiredEdge } : {}),
  };
}
