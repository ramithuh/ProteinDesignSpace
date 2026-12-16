// Layer 3 Plugin CPU Runner — sequence-input
// Pure CPU materializer shared by ExecutionScheduler and instant live preview.

import { normalizeSequencePolymerMode, validateSequenceText } from '$lib/engine/param-validation';
import { splitMultiChainSequence } from '$lib/engine/bio-capabilities';
import { fnv1a } from '$lib/kernel/hash-utils';
import type { CanonicalArtifact, SequenceCandidate, SequenceSet, WorkflowNode } from '$lib/engine/types';

/**
 * Pure CPU materializer for a `sequence-input` node.
 * Shared by both ExecutionScheduler and instant live preview (no Run needed).
 */
export function materializeSequenceInputNode(node: WorkflowNode): SequenceSet {
  const raw = String(node.params.sequence ?? '').trim();
  if (!raw) throw new Error('Sequence Input is empty');
  const polymerMode = normalizeSequencePolymerMode(node.params.polymerType);
  const seqCheck = validateSequenceText(raw, polymerMode);
  if (seqCheck.status === 'error') {
    throw new Error(seqCheck.message);
  }
  const candidates: SequenceCandidate[] = [];
  const allKinds = new Set<'protein' | 'rna' | 'dna'>();
  if (raw.includes('>')) {
    const blocks = raw.split(/^\s*>/m).filter((b) => b.trim().length > 0);
    const seenIds = new Set<string>();
    blocks.forEach((b, idx) => {
      const lines = b.split('\n');
      const baseHeader = lines[0].trim().split(/\s+/)[0] || `seq-${idx + 1}`;
      const split = splitMultiChainSequence(lines.slice(1).join(''), polymerMode);
      if (split.concatenated.length >= 5) {
        let id = baseHeader;
        let suffix = 2;
        while (seenIds.has(id)) id = `${baseHeader}_${suffix++}`;
        seenIds.add(id);
        for (const k of split.chainKinds) allKinds.add(k);
        const hasNucleic = split.chainKinds.some((k) => k !== 'protein');
        candidates.push({
          id,
          key: id,
          sequence: split.concatenated,
          ...(split.chains.length > 1 ? { chainLengths: split.chainLengths } : {}),
          ...(hasNucleic ? { polymerType: split.polymerType, chainKinds: split.chainKinds } : {}),
          score: null,
          globalScore: null,
          sourceModelId: 'sequence-input',
          sourceStructureId: 'none',
        });
      }
    });
  } else {
    const split = splitMultiChainSequence(raw, polymerMode);
    if (split.concatenated.length >= 5) {
      const id = String(node.params.label || 'custom-seq-1');
      for (const k of split.chainKinds) allKinds.add(k);
      const hasNucleic = split.chainKinds.some((k) => k !== 'protein');
      candidates.push({
        id,
        key: id,
        sequence: split.concatenated,
        ...(split.chains.length > 1 ? { chainLengths: split.chainLengths } : {}),
        ...(hasNucleic ? { polymerType: split.polymerType, chainKinds: split.chainKinds } : {}),
        score: null,
        globalScore: null,
        sourceModelId: 'sequence-input',
        sourceStructureId: 'none',
      });
    }
  }
  if (candidates.length === 0) throw new Error('No valid biopolymer sequences (>= 5 residues) found');
  const setPolymerType: 'protein' | 'rna' | 'dna' | 'mixed' | undefined =
    allKinds.size > 1
      ? 'mixed'
      : allKinds.size === 1 && !allKinds.has('protein')
        ? [...allKinds][0]
        : undefined;
  return {
    kind: 'SequenceSet',
    id: `seqin-${fnv1a(JSON.stringify(candidates))}`,
    parentStructureId: 'none',
    sourceStructureId: 'none',
    sourceModelId: 'sequence-input',
    collectionKind: 'independent-candidates',
    ...(setPolymerType ? { polymerType: setPolymerType } : {}),
    candidates,
  };
}

export async function runSequenceInputCpu(
  node: WorkflowNode,
): Promise<Record<string, CanonicalArtifact>> {
  const seqSet = materializeSequenceInputNode(node);
  return { sequences: seqSet };
}
