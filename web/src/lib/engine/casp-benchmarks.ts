// Verified CASP benchmark targets fetched from https://predictioncenter.org/casp17/.
// Data-driven by edition ('CASP17', ...) and track ('RNA', 'Protein', 'Hybrid') for future expansion.

import type { CatalogInsertRequest } from './catalog';

export type CaspEditionId = 'CASP17' | 'CASP16';
export type CaspTrackId = 'RNA' | 'Protein' | 'Hybrid';
export type CaspTargetCategory = 'RNA' | 'RNA dimer' | 'RNA + ligand';

export interface CaspTargetMeta {
  id: string;
  edition: CaspEditionId;
  track: CaspTrackId;
  stoichiometry: 'A1' | 'A2' | string;
  /** Single-chain sequence length in nucleotides (or residues). */
  length: number;
  category: CaspTargetCategory;
  tier: 'fast' | 'standard';
  /** Verified single-chain sequence ([ACGU]+ for RNA) from predictioncenter.org. */
  sequence: string;
  description: string;
  sourceUrl: string;
}

export interface CaspTrackSpec {
  id: CaspTrackId;
  label: string;
  description: string;
  targets: readonly CaspTargetMeta[];
}

export interface CaspEditionSpec {
  id: CaspEditionId;
  label: string;
  subtitle: string;
  tracks: readonly CaspTrackSpec[];
}

export const CASP17_RNA_TARGETS: readonly CaspTargetMeta[] = [
  {
    id: "R2301",
    edition: 'CASP17',
    track: 'RNA',
    stoichiometry: "A1",
    length: 96,
    category: "RNA",
    tier: "standard",
    sequence: "GAGCCCGUUAGAUUUUAUGUGCGAGCUUUCUUGCCGCCUUCUUGCUCGUGUGGUAGGACCGUUUCUUUGGCGGCUUCUUCGGUCCUGUUCGGGCUC",
    description: "Eterna JR_UC2199_030",
    sourceUrl: "https://predictioncenter.org/casp17/target.cgi?target=R2301",
  },
  {
    id: "R2302",
    edition: 'CASP17',
    track: 'RNA',
    stoichiometry: "A1",
    length: 90,
    category: "RNA",
    tier: "standard",
    sequence: "GAGCGUAGCACACACUCAGACUAAGUCUGACACACACCUACGCUAAACAUCUUAGUGUGUGAUCGAGAUAUCGAUGUGUGUGUAAGAUGA",
    description: "Eterna PK90_14 f39",
    sourceUrl: "https://predictioncenter.org/casp17/target.cgi?target=R2302",
  },
  {
    id: "R2303",
    edition: 'CASP17',
    track: 'RNA',
    stoichiometry: "A2",
    length: 84,
    category: "RNA dimer",
    tier: "standard",
    sequence: "CUGCGACAGAAAGGAAACGAGCUACUUUAAGAAUCUCGGCAAAGCUACUCGUUUCCAUAUACCAGCAGCCGAGAACUGGCGCAG",
    description: "Eterna ZG_113_EliFisker_F_10",
    sourceUrl: "https://predictioncenter.org/casp17/target.cgi?target=R2303",
  },
  {
    id: "R2304",
    edition: 'CASP17',
    track: 'RNA',
    stoichiometry: "A1",
    length: 100,
    category: "RNA",
    tier: "standard",
    sequence: "CCCUCUCUACACCUAUCGGUGUACCCAUAAGGGUCGCCCCAGAGAGGGCCCACUCACCGGGGCCACAUGUUUGUGCCGCCCCAAAGGGCGGAGUGAGUGG",
    description: "Struct2SeQ SHAPE design PDB 11EH",
    sourceUrl: "https://predictioncenter.org/casp17/target.cgi?target=R2304",
  },
  {
    id: "R2305",
    edition: 'CASP17',
    track: 'RNA',
    stoichiometry: "A2",
    length: 105,
    category: "RNA dimer",
    tier: "standard",
    sequence: "GCGCCGGAGGCCCUAAAGGGCCAAGCGAAAGCUUAGGGGGACCGGCGCAGGGAUAGUACCCCCCACCUAAAGGUGCGGGCCUAUAGGCCCGAACUAUCCCGGAUC",
    description: "MPNN-RFdiff design PDB 11AG",
    sourceUrl: "https://predictioncenter.org/casp17/target.cgi?target=R2305",
  },
  {
    id: "R2306",
    edition: 'CASP17',
    track: 'RNA',
    stoichiometry: "A1",
    length: 100,
    category: "RNA",
    tier: "standard",
    sequence: "GGACGCCCGGCGCUGUAGCGCCGGCCGAAAGGCCACGCCCAGGCGUCCUGGCGGGCCAGGGCGGUCGUAAACGACGGGCCCGAAAGGGCCCAGGCCCGCC",
    description: "MPNN-fixbb design PDB 10ZU",
    sourceUrl: "https://predictioncenter.org/casp17/target.cgi?target=R2306",
  },
  {
    id: "R2307",
    edition: 'CASP17',
    track: 'RNA',
    stoichiometry: "A1",
    length: 100,
    category: "RNA",
    tier: "standard",
    sequence: "UGCCACGGGGAGCGAUAGCUCCGGGUGAAAACCCUGGGGGCCGUGGCUAGGCUGGAGGCCCCCGGCAGAAAUGCCGUACACGAAAGUGUACCCUCCAGCC",
    description: "gRNAde design PDB 10ZT",
    sourceUrl: "https://predictioncenter.org/casp17/target.cgi?target=R2307",
  },
  {
    id: "R2308",
    edition: 'CASP17',
    track: 'RNA',
    stoichiometry: "A1",
    length: 93,
    category: "RNA",
    tier: "standard",
    sequence: "GAGACCGAGAUGUUUUUCCCCCGAUUACAAGUGUGCCUAAAGGGCUACGGAGGGAGUAAAAACUCCCUUCGUUGGGUUUAUAAGCACACAUAA",
    description: "Triphosphorylation ribozyme",
    sourceUrl: "https://predictioncenter.org/casp17/target.cgi?target=R2308",
  },
  {
    id: "R2314",
    edition: 'CASP17',
    track: 'RNA',
    stoichiometry: "A1",
    length: 25,
    category: "RNA + ligand",
    tier: "fast",
    sequence: "CGAGGACCGGUACGGCCGCCACUCG",
    description: "Tryptophan binding aptamer holo",
    sourceUrl: "https://predictioncenter.org/casp17/target.cgi?target=R2314",
  },
  {
    id: "R2315",
    edition: 'CASP17',
    track: 'RNA',
    stoichiometry: "A1",
    length: 25,
    category: "RNA",
    tier: "fast",
    sequence: "CGAGGACCGGUACGGCCGCCACUCG",
    description: "Tryptophan binding aptamer apo",
    sourceUrl: "https://predictioncenter.org/casp17/target.cgi?target=R2315",
  },
  {
    id: "R2316",
    edition: 'CASP17',
    track: 'RNA',
    stoichiometry: "A1",
    length: 97,
    category: "RNA",
    tier: "standard",
    sequence: "GUUGAUAUGGAUAAUACGUCAAGCUUCACCGAAGAACAAAUCAGGGGAAACUUUGAUUUGGGAGGUGAAGAACUACUUGACGUUGUCCUAAGUCAAC",
    description: "miniTTR GNRA tetraloop/receptor",
    sourceUrl: "https://predictioncenter.org/casp17/target.cgi?target=R2316",
  },
  {
    id: "R2317",
    edition: 'CASP17',
    track: 'RNA',
    stoichiometry: "A1",
    length: 129,
    category: "RNA + ligand",
    tier: "standard",
    sequence: "GCGGGUGAAUGUAAGCAGAGAGACUGCGAAAAGCGGCGCCGACGGGGAAAGCAUGUAUUAUGUGAAACUCUCAGGCAAAAGGAUGUUUACGGGACGCAACUCUGGAGUCAUUUUUGUGUUACGACAGGG",
    description: "Lmo Glycine riboswitch holo",
    sourceUrl: "https://predictioncenter.org/casp17/target.cgi?target=R2317",
  },
  {
    id: "R2318",
    edition: 'CASP17',
    track: 'RNA',
    stoichiometry: "A1",
    length: 140,
    category: "RNA + ligand",
    tier: "standard",
    sequence: "CACUGGAUGAGGUUUUCAGGAGAACAGGGUAAGCUAACCAUGAUGAACUGAAAACGGACAGAACUCUGGAGAGUUCCGCAAGGACGCCGAAGGGGCAAGACAGCAAAGCUGUUCAAUCUCUCAGGCAAAAGGACAGAGCG",
    description: "Dha Glycine riboswitch holo",
    sourceUrl: "https://predictioncenter.org/casp17/target.cgi?target=R2318",
  },
  {
    id: "R2322",
    edition: 'CASP17',
    track: 'RNA',
    stoichiometry: "A1",
    length: 83,
    category: "RNA",
    tier: "standard",
    sequence: "GUUGAUAUGGACAUUCAAGUUGGGGAGCACACAUGGGGGAAACUUCAUGUAGUGCAUGGAACCAGAGAAUGUCCUAAGUCAAC",
    description: "miniTTR-11 monomer mutant",
    sourceUrl: "https://predictioncenter.org/casp17/target.cgi?target=R2322",
  },
  {
    id: "R2323",
    edition: 'CASP17',
    track: 'RNA',
    stoichiometry: "A2",
    length: 83,
    category: "RNA dimer",
    tier: "standard",
    sequence: "GUUGAUAUGGACAUUCAAGUUGUGGACGACACAUGGGGGAAACUUCAUGUAGUCGAUGGAAGCAGAGAAUGUCCUAAGUCAAC",
    description: "miniTTR-11 WT",
    sourceUrl: "https://predictioncenter.org/casp17/target.cgi?target=R2323",
  },
  {
    id: "R2326",
    edition: 'CASP17',
    track: 'RNA',
    stoichiometry: "A1",
    length: 37,
    category: "RNA + ligand",
    tier: "fast",
    sequence: "GCAGCCGCGCGUGGCCUUGAUGUUGUGCCCGGGCUGC",
    description: "Arginine binding aptamer",
    sourceUrl: "https://predictioncenter.org/casp17/target.cgi?target=R2326",
  },
  {
    id: "R2327",
    edition: 'CASP17',
    track: 'RNA',
    stoichiometry: "A1",
    length: 40,
    category: "RNA + ligand",
    tier: "fast",
    sequence: "GGCAUCGGAAAGUGGGUUGAUGUAAGUAACAGGCGAUGCC",
    description: "Histidine binding aptamer",
    sourceUrl: "https://predictioncenter.org/casp17/target.cgi?target=R2327",
  },
  {
    id: "R2328",
    edition: 'CASP17',
    track: 'RNA',
    stoichiometry: "A1",
    length: 32,
    category: "RNA + ligand",
    tier: "fast",
    sequence: "GGUCUUACGUCGUUCGCGACUAUUGGGAGACC",
    description: "Isoleucine binding aptamer",
    sourceUrl: "https://predictioncenter.org/casp17/target.cgi?target=R2328",
  },
  {
    id: "R2329",
    edition: 'CASP17',
    track: 'RNA',
    stoichiometry: "A1",
    length: 60,
    category: "RNA + ligand",
    tier: "fast",
    sequence: "CGGAGUCAUGGCUCAGGGCUGUUCGCAGCCGCUGCAGUCAGUCGAAAGACUGAGACUCCG",
    description: "SAMURI ribozyme holo",
    sourceUrl: "https://predictioncenter.org/casp17/target.cgi?target=R2329",
  },
  {
    id: "R2330",
    edition: 'CASP17',
    track: 'RNA',
    stoichiometry: "A1",
    length: 75,
    category: "RNA + ligand",
    tier: "fast",
    sequence: "ACUCGGGGUGCCCUUCAAAAGAAGGCUGAGAAAUACCCGUAUCACCUGAUCUGGAUAAUGCCAGCGUAGGGAAGU",
    description: "TPP riboswitch holo",
    sourceUrl: "https://predictioncenter.org/casp17/target.cgi?target=R2330",
  },
  {
    id: "R2341",
    edition: 'CASP17',
    track: 'RNA',
    stoichiometry: "A1",
    length: 186,
    category: "RNA",
    tier: "standard",
    sequence: "GCCCGGAUAGCUCAGUCGGUAGAGCAGCGGAGGAAGCACUAUCAAUGGAUAGUGCAACAGCAGAACAAUUUGCUGAGGGCUAUUGAGGCGCAACAACAUCUGUUGCAACUCACAGUCUGGGGCAUCAAGCAGCUCCAGGCAAGAAUCCUCCGCGGGUCCAGGGUUCAAGUCCCUGUUCGGGCGCCA",
    description: "RRE core",
    sourceUrl: "https://predictioncenter.org/casp17/target.cgi?target=R2341",
  },
  {
    id: "R2345",
    edition: 'CASP17',
    track: 'RNA',
    stoichiometry: "A1",
    length: 64,
    category: "RNA",
    tier: "fast",
    sequence: "GAGACCGACAUGUCUACCAGUAUGGGGAUCUCAUGACGGUUCGAAAGAACCUAGAGUUGACAUC",
    description: "R10C03",
    sourceUrl: "https://predictioncenter.org/casp17/target.cgi?target=R2345",
  },
  {
    id: "R2365",
    edition: 'CASP17',
    track: 'RNA',
    stoichiometry: "A1",
    length: 60,
    category: "RNA + ligand",
    tier: "fast",
    sequence: "GGGCGGCAGUAGCCAACACGAGUACUGCUUCGGCAGUGGAACCAACGUAGUAUGCCGCCC",
    description: "GTP complex",
    sourceUrl: "https://predictioncenter.org/casp17/target.cgi?target=R2365",
  },
  {
    id: "R2387",
    edition: 'CASP17',
    track: 'RNA',
    stoichiometry: "A1",
    length: 43,
    category: "RNA + ligand",
    tier: "fast",
    sequence: "GGUGCGUUGCUUCCGAUGACGGCACCUUAAAAACAAUAGGAGA",
    description: "NAD+ complex",
    sourceUrl: "https://predictioncenter.org/casp17/target.cgi?target=R2387",
  },
  {
    id: "R2390",
    edition: 'CASP17',
    track: 'RNA',
    stoichiometry: "A1",
    length: 34,
    category: "RNA + ligand",
    tier: "fast",
    sequence: "GGUGGGUUCUUCCUCGCCACGGUAAAAACAAGGA",
    description: "NMN complex",
    sourceUrl: "https://predictioncenter.org/casp17/target.cgi?target=R2390",
  },
  {
    id: "R2428",
    edition: 'CASP17',
    track: 'RNA',
    stoichiometry: "A1",
    length: 87,
    category: "RNA",
    tier: "standard",
    sequence: "GGUUCACCCUUGUAAUCCCAGCACUUUGGGAGGCAGAGGCUGGCGGAUCGCUUGAGUCCAGGAGUUCGAGACCAGCCUGGGUGAACU",
    description: "BISPR RNA motif",
    sourceUrl: "https://predictioncenter.org/casp17/target.cgi?target=R2428",
  },
  {
    id: "R2452",
    edition: 'CASP17',
    track: 'RNA',
    stoichiometry: "A1",
    length: 51,
    category: "RNA",
    tier: "fast",
    sequence: "GGUAGCACACCUAUGCGUUCCCGUCGCGCUACUGAUUUAGACUAAAUAGGU",
    description: "drz_Mtgn_1",
    sourceUrl: "https://predictioncenter.org/casp17/target.cgi?target=R2452",
  },
  {
    id: "R2454",
    edition: 'CASP17',
    track: 'RNA',
    stoichiometry: "A1",
    length: 22,
    category: "RNA",
    tier: "fast",
    sequence: "GGGCCAUGGGAUGGGAUCUGGG",
    description: "RNA_Bcl-2_6A11A17U",
    sourceUrl: "https://predictioncenter.org/casp17/target.cgi?target=R2454",
  },
  {
    id: "R2456",
    edition: 'CASP17',
    track: 'RNA',
    stoichiometry: "A1",
    length: 198,
    category: "RNA",
    tier: "standard",
    sequence: "GUCAUUGAAAAAAAAAGACAAAUCUGCCCUCAGAGCUUGAGAACAUCUUCGGAUGCAGAGGAGGCAGCCUUCGGUGGCGCGAUAGCGCCAACGUUCUCAACAGACACCCAAUACUCCCGCUUCGGCGGGUGGGGAUAACACCUGACGAAAAGGCGAUGUUAGACACGCCCAGGUCAUAAUCCCCGGAGCUUCGGCUCC",
    description: "tc19z PDB 37SO",
    sourceUrl: "https://predictioncenter.org/casp17/target.cgi?target=R2456",
  },
  {
    id: "R2457",
    edition: 'CASP17',
    track: 'RNA',
    stoichiometry: "A2",
    length: 25,
    category: "RNA dimer",
    tier: "fast",
    sequence: "CGAGGACCGGUACGGCCGCCACUCG",
    description: "Trp aptamer",
    sourceUrl: "https://predictioncenter.org/casp17/target.cgi?target=R2457",
  },
];

export const CASP_BENCHMARK_EDITIONS: readonly CaspEditionSpec[] = [
  {
    id: 'CASP17',
    label: 'CASP17',
    subtitle: '2026 blind structure prediction targets',
    tracks: [
      {
        id: 'RNA',
        label: 'RNA',
        description: 'Verified RNA monomers, homodimers & RNA-ligand targets (≤200 nt)',
        targets: CASP17_RNA_TARGETS,
      },
    ],
  },
];

/** Format the sequence string inserted into `sequence-input` (homodimers A2 expand to `seq:seq`). */
export function getCaspInsertedSequence(target: CaspTargetMeta): string {
  if (target.stoichiometry === 'A2') {
    return `${target.sequence}:${target.sequence}`;
  }
  return target.sequence;
}

/** Compact length + stoichiometry metadata string (e.g. `32 nt · A1` or `2×84 nt · A2`). */
export function formatCaspLengthMeta(target: CaspTargetMeta): string {
  if (target.stoichiometry === 'A2') {
    return `2×${target.length} nt · ${target.stoichiometry}`;
  }
  return `${target.length} nt · ${target.stoichiometry}`;
}

/** Node label assigned on canvas insertion (e.g. `CASP17 R2328 (32 nt)` or `CASP17 R2303 (2×84 nt)`). */
export function formatCaspNodeLabel(target: CaspTargetMeta): string {
  const lenTag = target.stoichiometry === 'A2' ? `2×${target.length} nt` : `${target.length} nt`;
  return `${target.edition} ${target.id} (${lenTag})`;
}

/** Build a `sequence-input` catalog insertion payload for a CASP target. */
export function buildCaspTargetInsertRequest(target: CaspTargetMeta): CatalogInsertRequest {
  return {
    adapterId: 'sequence-input',
    params: {
      polymerType: target.track === 'RNA' ? 'rna' : 'protein',
      sequence: getCaspInsertedSequence(target),
      label: `${target.edition}_${target.id}`,
    },
    label: formatCaspNodeLabel(target),
  };
}
