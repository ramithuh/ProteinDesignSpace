// Pure, worker- and test-safe helpers for the admet-ai Layer 3 plugin.

export interface ParsedSmilesEntry {
  id: string;
  label: string;
  smiles: string;
}

const CONTROL_CHAR_RE = /[\x00-\x1f\x7f]/;

const IUPAC_ELEMENTS = new Set([
  'H', 'He', 'Li', 'Be', 'B', 'C', 'N', 'O', 'F', 'Ne',
  'Na', 'Mg', 'Al', 'Si', 'P', 'S', 'Cl', 'Ar', 'K', 'Ca',
  'Sc', 'Ti', 'V', 'Cr', 'Mn', 'Fe', 'Co', 'Ni', 'Cu', 'Zn',
  'Ga', 'Ge', 'As', 'Se', 'Br', 'Kr', 'Rb', 'Sr', 'Y', 'Zr',
  'Nb', 'Mo', 'Tc', 'Ru', 'Rh', 'Pd', 'Ag', 'Cd', 'In', 'Sn',
  'Sb', 'Te', 'I', 'Xe', 'Cs', 'Ba', 'La', 'Ce', 'Pr', 'Nd',
  'Pm', 'Sm', 'Eu', 'Gd', 'Tb', 'Dy', 'Ho', 'Er', 'Tm', 'Yb',
  'Lu', 'Hf', 'Ta', 'W', 'Re', 'Os', 'Ir', 'Pt', 'Au', 'Hg',
  'Tl', 'Pb', 'Bi', 'Po', 'At', 'Rn', 'Fr', 'Ra', 'Ac', 'Th',
  'Pa', 'U', 'Np', 'Pu', 'Am', 'Cm', 'Bk', 'Cf', 'Es', 'Fm',
  'Md', 'No', 'Lr', 'Rf', 'Db', 'Sg', 'Bh', 'Hs', 'Mt', 'Ds',
  'Rg', 'Cn', 'Nh', 'Fl', 'Mc', 'Lv', 'Ts', 'Og',
]);

const AROMATIC_BRACKET_ATOMS = new Set(['b', 'c', 'n', 'o', 'p', 's', 'se', 'as', 'te']);
const ORGANIC_SINGLE_ATOMS = new Set(['B', 'C', 'N', 'O', 'P', 'S', 'F', 'I', 'b', 'c', 'n', 'o', 'p', 's', '*']);
const BOND_CHARS = new Set(['-', '=', '#', '$', ':', '/', '\\']);

const BRACKET_ATOM_RE =
  /^(\d+)?([A-Z][a-z]?|se|as|te|[bcnops]|\*)(?:@{1,2}(?:(?:TH|AL|SP|TB|OH)\d{1,2})?)?(?:H\d*)?(?:[+-]\d*|[+-]+)?(?::\d+)?$/;

/**
 * Lightweight, zero-dependency static SMILES syntax validator.
 * Returns `null` when valid, or a concise human-readable error message.
 */
export function validateSmilesSyntax(raw: string): string | null {
  const s = String(raw ?? '');
  if (!s) return 'SMILES string is empty.';
  if (CONTROL_CHAR_RE.test(s) || /\s/.test(s)) {
    return `SMILES "${s}" contains whitespace or control characters.`;
  }

  let i = 0;
  let parenDepth = 0;
  let atomCount = 0;
  let prevToken: 'start' | 'atom' | 'bond' | 'dot' | 'openParen' | 'closeParen' | 'ring' = 'start';
  const ringParity = new Map<string, number>();

  while (i < s.length) {
    const ch = s[i];

    if (ch === '[') {
      const closeIdx = s.indexOf(']', i + 1);
      if (closeIdx === -1) {
        return `Unclosed bracket "[" in SMILES "${s}".`;
      }
      const inner = s.slice(i + 1, closeIdx);
      if (!inner || inner.includes('[')) {
        return `Malformed bracket atom "[${inner}]" in SMILES "${s}".`;
      }
      const m = BRACKET_ATOM_RE.exec(inner);
      if (!m) {
        return `Invalid bracket atom "[${inner}]" in SMILES "${s}".`;
      }
      const elem = m[2];
      if (elem !== '*' && !IUPAC_ELEMENTS.has(elem) && !AROMATIC_BRACKET_ATOMS.has(elem)) {
        return `Unknown element "${elem}" in bracket atom "[${inner}]" of SMILES "${s}".`;
      }
      atomCount++;
      prevToken = 'atom';
      i = closeIdx + 1;
      continue;
    }

    if (ch === ']') {
      return `Unmatched closing bracket "]" in SMILES "${s}".`;
    }

    if (ch === '(') {
      if (prevToken === 'start' || prevToken === 'openParen' || prevToken === 'dot' || prevToken === 'bond') {
        return `Unexpected branch "(" at position ${i + 1} in SMILES "${s}".`;
      }
      parenDepth++;
      prevToken = 'openParen';
      i++;
      continue;
    }

    if (ch === ')') {
      if (parenDepth === 0) {
        return `Unmatched closing parenthesis ")" in SMILES "${s}".`;
      }
      if (prevToken === 'openParen' || prevToken === 'bond' || prevToken === 'dot') {
        return `Empty or incomplete branch before ")" at position ${i + 1} in SMILES "${s}".`;
      }
      parenDepth--;
      prevToken = 'closeParen';
      i++;
      continue;
    }

    if (ch === '.') {
      if (prevToken === 'start' || prevToken === 'bond' || prevToken === 'dot' || prevToken === 'openParen') {
        return `Unexpected disconnection "." at position ${i + 1} in SMILES "${s}".`;
      }
      prevToken = 'dot';
      i++;
      continue;
    }

    if (BOND_CHARS.has(ch)) {
      if (prevToken === 'start' || prevToken === 'bond' || prevToken === 'dot') {
        return `Unexpected bond "${ch}" at position ${i + 1} in SMILES "${s}".`;
      }
      prevToken = 'bond';
      i++;
      continue;
    }

    if (ch === '%') {
      const digits = s.slice(i + 1, i + 3);
      if (!/^\d\d$/.test(digits)) {
        return `Invalid two-digit ring closure "${s.slice(i, i + 3)}" in SMILES "${s}".`;
      }
      if (prevToken === 'start' || prevToken === 'openParen' || prevToken === 'dot') {
        return `Ring closure "%${digits}" has no preceding atom in SMILES "${s}".`;
      }
      ringParity.set(digits, (ringParity.get(digits) ?? 0) + 1);
      prevToken = 'ring';
      i += 3;
      continue;
    }

    if (ch >= '0' && ch <= '9') {
      if (prevToken === 'start' || prevToken === 'openParen' || prevToken === 'dot') {
        return `Ring closure "${ch}" has no preceding atom in SMILES "${s}".`;
      }
      ringParity.set(ch, (ringParity.get(ch) ?? 0) + 1);
      prevToken = 'ring';
      i++;
      continue;
    }

    // Two-letter organic subset halogens (Cl, Br)
    const two = s.slice(i, i + 2);
    if (two === 'Cl' || two === 'Br') {
      atomCount++;
      prevToken = 'atom';
      i += 2;
      continue;
    }

    if (ORGANIC_SINGLE_ATOMS.has(ch)) {
      atomCount++;
      prevToken = 'atom';
      i++;
      continue;
    }

    return `Invalid SMILES token "${ch}" at position ${i + 1} in "${s}".`;
  }

  if (atomCount === 0) {
    return `SMILES "${s}" contains no atoms.`;
  }
  if (parenDepth !== 0) {
    return `Unclosed parenthesis "(" in SMILES "${s}".`;
  }
  if (prevToken === 'bond' || prevToken === 'dot') {
    return `SMILES "${s}" ends with a dangling bond or separator.`;
  }
  const unclosedRings: string[] = [];
  for (const [ringId, count] of ringParity.entries()) {
    if (count % 2 !== 0) {
      unclosedRings.push(ringId.length === 2 ? `%${ringId}` : ringId);
    }
  }
  if (unclosedRings.length > 0) {
    return `Unclosed ring closure (${unclosedRings.join(', ')}) in SMILES "${s}".`;
  }
  return null;
}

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

    const syntaxErr = validateSmilesSyntax(smiles);
    if (syntaxErr) {
      throw new Error(`Invalid SMILES on line ${i + 1}: ${syntaxErr}`);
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
