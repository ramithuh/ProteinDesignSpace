// Pure, worker- and test-safe helpers for the admet-ai Layer 3 plugin.

export interface ParsedSmilesEntry {
  id: string;
  label: string;
  smiles: string;
}

const CONTROL_CHAR_RE = /[\x00-\x1f\x7f]/;

/**
 * Parse a multi-line SMILES input supporting:
 * - `SMILES`
 * - `name\tSMILES`
 * - `SMILES name`
 * Blank lines and `#` comment lines are ignored.
 */
export function parseSmilesInput(raw: string): ParsedSmilesEntry[] {
  const entries: ParsedSmilesEntry[] = [];
  const lines = String(raw ?? '').split(/\r?\n/);

  for (let i = 0; i < lines.length; i++) {
    const trimmed = lines[i].trim();
    if (!trimmed || trimmed.startsWith('#')) continue;

    let label: string;
    let smiles: string;

    if (trimmed.includes('\t')) {
      const parts = trimmed.split('\t').map((s) => s.trim()).filter(Boolean);
      if (parts.length >= 2) {
        label = parts[0];
        smiles = parts[1];
      } else {
        smiles = parts[0] ?? '';
        label = `mol_${entries.length + 1}`;
      }
    } else {
      const wsIdx = trimmed.search(/\s+/);
      if (wsIdx > 0) {
        smiles = trimmed.slice(0, wsIdx).trim();
        label = trimmed.slice(wsIdx).trim() || `mol_${entries.length + 1}`;
      } else {
        smiles = trimmed;
        label = `mol_${entries.length + 1}`;
      }
    }

    if (!smiles || CONTROL_CHAR_RE.test(smiles) || /\s/.test(smiles)) {
      throw new Error(`Invalid SMILES on line ${i + 1}: "${trimmed}".`);
    }

    entries.push({
      id: `mol-${entries.length + 1}`,
      label,
      smiles,
    });
  }

  if (entries.length === 0) {
    throw new Error(
      'ADMET-AI requires at least one SMILES string (one per line, e.g. "CC(=O)Oc1ccccc1C(=O)O").',
    );
  }
  return entries;
}

export function formatAdmetAiSummary(params: Record<string, unknown>): string {
  const raw = String(params.smiles ?? '');
  let count = 0;
  for (const line of raw.split(/\r?\n/)) {
    const t = line.trim();
    if (t && !t.startsWith('#')) count++;
  }
  const prec = String(params.precision ?? 'fp16').toUpperCase();
  const cat = String(params.categoryFilter ?? 'all');
  const catLabel = cat && cat !== 'all' ? cat : '41 endpoints';
  return count > 0
    ? `${count} mol${count === 1 ? '' : 's'} · ${catLabel} · ${prec}`
    : `${catLabel} · ${prec}`;
}
