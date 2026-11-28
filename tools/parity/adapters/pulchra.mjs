// PULCHRA parity: the PDS TypeScript port (web/src/lib/plugins/pulchra/pulchra-core.ts + the packed
// tables in web/static/vendor/pulchra/pulchra-tables.bin) against frozen output of the native
// PULCHRA 3.06 C binary (`cc -O3 pulchra.c pulchra_data.c -lm`).
//
// There is no WebGPU path here, so this adapter only exports `node()`: no browser is launched.
// The C-reference goldens are the ones pinned in web/src/lib/__tests__/pulchra.test.ts (Cα traces of
// 1L2Y, 1UBQ, 4INS A/B, 7RSA 88-98, 2LZM 15-27; explicit coordinate blocks plus per-run digests that
// hash every printed coordinate at milli-Å). They are read out of that test file at run time so the
// fixtures keep a single source of truth; nothing is copied into this adapter.
//
//   (A) coordinate rows  — JS atoms vs the C binary's printed coordinates (Å): maxAbs / RMSD.
//   (B) digest rows      — JS PDB digest vs the digest pinned from the C binary for each CLI mode
//                          (exact match ⇒ every atom agrees to the last printed digit).
//
// Isomorphic contract: no Node imports at top level.

const TEST_FILE = 'web/src/lib/__tests__/pulchra.test.ts';
const CORE_FILE = 'web/src/lib/plugins/pulchra/pulchra-core.ts';
const HASH_FILE = 'web/src/lib/kernel/hash-utils.ts';
const TABLES_FILE = 'pulchra/pulchra-tables.bin';
const PRECISION = 'fp64';

// Bounds of pulchra.test.ts ("PULCHRA 3.06 parity with the native C reference"):
const MAX_ABS_ALL_ATOM = 0.0015; // trp-cage all atoms, per coordinate (3-decimal PDB rounding + float noise)
const RMSD_BACKBONE = 0.01; //      trp-cage N/CA/C/O and ubiquitin N/C/O/OXT

export function plan(env) {
  const hint = 'files are checked into ProteinDesignSpace; tables: node tools/pack-pulchra-tables.mjs <pulchra 3.06 src dir>; goldens: build pulchra 3.06 (cc -O3 pulchra.c pulchra_data.c -lm) and run it on the tracePdb() inputs of pulchra.test.ts';
  return {
    requires: [
      { path: env.join(env.repoRoot, TEST_FILE), hint },
      { path: env.join(env.repoRoot, CORE_FILE), hint },
      { path: env.join(env.vendorRoot, TABLES_FILE), hint },
    ],
  };
}

// ─── Fixture extraction from pulchra.test.ts ─────────────────────────────────

function templateConst(src, name) {
  const m = new RegExp(`const ${name} = \`([^\`]*)\`;`).exec(src);
  if (!m) throw new Error(`${TEST_FILE}: fixture constant ${name} not found`);
  return m[1];
}

function stringConst(src, name) {
  const m = new RegExp(`const ${name} = '([^']*)';`).exec(src);
  if (!m) throw new Error(`${TEST_FILE}: fixture constant ${name} not found`);
  return m[1];
}

function digestTable(src) {
  const m = /const DIGESTS = \{([\s\S]*?)\n\};/.exec(src);
  if (!m) throw new Error(`${TEST_FILE}: DIGESTS table not found`);
  const out = {};
  for (const e of m[1].matchAll(/^\s*'?([A-Za-z0-9]+)'?:\s*'(\d+:[0-9a-f]{8})'/gm)) out[e[1]] = e[2];
  return out;
}

// ─── Same helpers as the test file (input construction + printed-coordinate digest) ──

const rows = (block) => block.split(/[;\n]/).map((r) => r.trim()).filter(Boolean);

/** Cα (or Cα + CM pseudo-atom) trace PDB from "RES num [name] x y z" rows — byte-identical to the test's tracePdb(). */
function tracePdb(chains) {
  const out = [];
  let serial = 1;
  for (const [chainId, block] of chains) {
    for (const row of rows(block)) {
      const f = row.split(/\s+/);
      const [res, num] = f;
      const name = f.length === 6 ? f[2] : 'CA';
      const [x, y, z] = f.slice(-3).map(Number);
      out.push(
        `ATOM  ${String(serial++).padStart(5)}  ${name.padEnd(3)} ${res} ${chainId}${num.padStart(4)}    ` +
          `${x.toFixed(3).padStart(8)}${y.toFixed(3).padStart(8)}${z.toFixed(3).padStart(8)}  1.00  0.00           ${name[0]}`,
      );
    }
    out.push('TER');
  }
  out.push('END');
  return `${out.join('\n')}\n`;
}

function pdbAtoms(pdb) {
  return pdb
    .split('\n')
    .filter((l) => l.startsWith('ATOM'))
    .map((l) => ({
      chain: l[21],
      resSeq: Number.parseInt(l.substring(22, 26), 10),
      resName: l.substring(17, 20),
      name: l.substring(12, 16).trim(),
      xyz: [30, 38, 46].map((o) => Number.parseFloat(l.substring(o, o + 8))),
    }));
}

const atomMap = (pdb) => new Map(pdbAtoms(pdb).map((a) => [`${a.chain}${a.resSeq}:${a.name}`, a.xyz]));

function goldenMap(block, chain = 'A') {
  return new Map(
    rows(block).map((r) => {
      const [num, name, x, y, z] = r.split(/\s+/);
      return [`${chain}${num}:${name}`, [Number(x), Number(y), Number(z)]];
    }),
  );
}

/** Flat xyz of `keys` from an atom map; a missing atom becomes NaN so the row hard-fails. */
function coordsOf(map, keys) {
  const out = new Float64Array(keys.length * 3);
  keys.forEach((k, i) => out.set(map.get(k) ?? [NaN, NaN, NaN], i * 3));
  return out;
}

const symmetricDifference = (a, b) => {
  const sa = new Set(a);
  const sb = new Set(b);
  return [...sa].filter((k) => !sb.has(k)).length + [...sb].filter((k) => !sa.has(k)).length;
};

export async function node(kit, _args, env) {
  const { pathToFileURL } = await import('node:url');
  const core = await import(pathToFileURL(await env.bundle(env.join(env.repoRoot, CORE_FILE), { name: 'pulchra-core' })).href);
  const { fnv1a } = await import(pathToFileURL(await env.bundle(env.join(env.repoRoot, HASH_FILE), { name: 'pulchra-hash' })).href);
  const tables = core.decodePulchraTables(env.readBytes(env.join(env.vendorRoot, TABLES_FILE)));

  const src = env.readText(env.join(env.repoRoot, TEST_FILE));
  const F = Object.fromEntries(
    ['TRP_CAGE_CA', 'UBIQUITIN_CA', 'INSULIN_A_CA', 'INSULIN_B_CA', 'RNASE_CISPRO_CA', 'T4L_CHIRAL_CA', 'TRP_CAGE_SG', 'TRP_CAGE_ALLATOM_GOLDEN', 'UBIQUITIN_NCO_GOLDEN'].map((n) => [n, templateConst(src, n)]),
  );
  const THREAD_SEQ = stringConst(src, 'THREAD_SEQ');
  const DIGESTS = digestTable(src);

  /** Order-independent digest of printed coordinates (milli-Å), as pinned from the C binary. */
  const digest = (pdb) => {
    const lines = pdbAtoms(pdb)
      .map((a) => `${a.chain}|${a.resSeq}|${a.resName}|${a.name}|${a.xyz.map((v) => Math.round(v * 1000) + 0).join(' ')}`)
      .sort();
    return `${lines.length}:${fnv1a(lines.join('\n'))}`;
  };

  const TRP = tracePdb([['A', F.TRP_CAGE_CA]]);
  const UBQ = tracePdb([['A', F.UBIQUITIN_CA]]);
  const INSULIN = tracePdb([['A', F.INSULIN_A_CA], ['B', F.INSULIN_B_CA]]);
  const RNASE = tracePdb([['A', F.RNASE_CISPRO_CA]]);
  const T4L = tracePdb([['A', F.T4L_CHIRAL_CA]]);
  const TRP_SG = tracePdb([['A', F.TRP_CAGE_SG]]);
  const run = (pdb, opts) => kit.timed(() => core.reconstructPdb(pdb, tables, opts).pdbText);
  const base = { precision: PRECISION, backend: 'cpu-js', oracle: 'reference-c' };

  // ─── (A) coordinates vs the C binary ───────────────────────────────────────────────────────────
  // trp-cage (1L2Y), default options = full pipeline: every atom the C binary printed.
  if (kit.want('trp-cage 1L2Y · coordinates', PRECISION)) {
    const [out, ms] = await run(TRP, {});
    const got = atomMap(out);
    const want = goldenMap(F.TRP_CAGE_ALLATOM_GOLDEN);
    const all = [...want.keys()];
    const backbone = all.filter((k) => /:(N|CA|C|O)$/.test(k));
    const sidechain = all.filter((k) => !/:(N|CA|C|O|OXT)$/.test(k));
    const atomSetMismatch = symmetricDifference(got.keys(), want.keys());
    kit.record({ ...base, condition: `full pipeline · trp-cage 1L2Y · all ${all.length} atoms`, actual: coordsOf(got, all), expected: coordsOf(want, all), coords: true, metrics: { atomSetMismatch }, thresholds: { maxAbs: MAX_ABS_ALL_ATOM, atomSetMismatch: 0 }, ms });
    kit.record({ ...base, condition: `backbone reconstruction · trp-cage 1L2Y · N/CA/C/O (${backbone.length} atoms)`, actual: coordsOf(got, backbone), expected: coordsOf(want, backbone), coords: true, thresholds: { rmsd: RMSD_BACKBONE, maxAbs: MAX_ABS_ALL_ATOM }, ms });
    kit.record({ ...base, condition: `side-chain rebuild · trp-cage 1L2Y · side-chain heavy atoms (${sidechain.length})`, actual: coordsOf(got, sidechain), expected: coordsOf(want, sidechain), coords: true, thresholds: { maxAbs: MAX_ABS_ALL_ATOM }, ms });
  }

  // ubiquitin (1UBQ): backbone N/C/O/OXT placement; the input Cα must come back verbatim.
  if (kit.want('ubiquitin 1UBQ · coordinates', PRECISION)) {
    const [out, ms] = await run(UBQ, {});
    const got = atomMap(out);
    const want = goldenMap(F.UBIQUITIN_NCO_GOLDEN);
    const keys = [...want.keys()];
    const oxt = [...got.keys()].filter((k) => k.endsWith(':OXT'));
    kit.record({ ...base, condition: `backbone reconstruction · ubiquitin 1UBQ · N/C/O/OXT (${keys.length} atoms)`, actual: coordsOf(got, keys), expected: coordsOf(want, keys), coords: true, metrics: { oxtMismatch: oxt.length === 1 && oxt[0] === 'A76:OXT' ? 0 : 1 }, thresholds: { rmsd: RMSD_BACKBONE, oxtMismatch: 0 }, ms });
    const ca = new Map(rows(F.UBIQUITIN_CA).map((r) => { const [, num, x, y, z] = r.split(/\s+/); return [`A${num}:CA`, [Number(x), Number(y), Number(z)]]; }));
    const caKeys = [...ca.keys()];
    kit.record({ ...base, oracle: 'input-ca', condition: `backbone reconstruction · ubiquitin 1UBQ · input Cα kept verbatim (${caKeys.length})`, actual: coordsOf(got, caKeys), expected: coordsOf(ca, caKeys), coords: true, thresholds: { maxAbs: 0 }, ms });

    // Preserve mode + chirality: a displaced input CB (Gln2 at 99,99,99) makes the residue D-configured;
    // like pulchra.c's chirality_check() the mirror ignores preservation. C reference: 6.367 16.162 -132.345.
    const field = (l) => l.substring(12, 16);
    const far = out
      .split('\n')
      .filter((l) => l.startsWith('ATOM') && [' CA ', ' CB '].includes(field(l)))
      .map((l) => (field(l) === ' CB ' && l.substring(22, 26) === '   2' ? `${l.substring(0, 30)}  99.000  99.000  99.000${l.substring(54)}` : l))
      .join('\n');
    const [mirrored, ms2] = await run(far, {});
    kit.record({ ...base, condition: 'full pipeline · ubiquitin 1UBQ · preserved CB mirrored by chirality check (Gln2 CB)', actual: coordsOf(atomMap(mirrored), ['A2:CB']), expected: Float64Array.of(6.367, 16.162, -132.345), coords: true, thresholds: { maxAbs: 0 }, ms: ms2 });
  }

  // ─── (B) per-mode digests pinned from the C binary ─────────────────────────────────────────────
  // [digest key, manifest mode, label, input, options, pulchra CLI equivalent, oracle override]
  // `classic` = the same C source built with _PRESERVE = 0 (3.06 hard-codes 1, which disables its Cα optimiser).
  // The two `-q` digests were re-pinned after the port fixed an upstream 3.06 bug (optimize_backbone()
  // left fixClashes() a stale backbone-only grid): they are NOT stock-binary output, so they are
  // reported under their own oracle label as regression pins rather than C parity.
  const REPINNED = 'frozen-js-pin';
  const cases = [
    ['trpDefault', 'full pipeline', 'trp-cage 1L2Y default', TRP, {}, 'pulchra'],
    ['trpHbonds', 'full pipeline', 'trp-cage 1L2Y H-bond optimisation', TRP, { optimizeHbonds: true }, '-q', REPINNED],
    ['trpNoClashFix', 'full pipeline', 'trp-cage 1L2Y no clash fix', TRP, { fixClashes: false }, '-o'],
    ['trpBackboneOnly', 'backbone reconstruction', 'trp-cage 1L2Y backbone only', TRP, { reconstructSidechains: false }, '-s'],
    ['trpNoBackbone', 'side-chain rebuild', 'trp-cage 1L2Y side chains without backbone rebuild', TRP, { reconstructBackbone: false }, '-b'],
    ['trpCaOptimized', 'full pipeline', 'trp-cage 1L2Y Cα optimisation', TRP, { optimizeCa: true, maxCaShift: 0.5 }, 'classic -u 0.5'],
    ['trpThreaded', 'full pipeline', 'trp-cage 1L2Y threaded sequence', TRP, { sequence: THREAD_SEQ }, 'renamed input'],
    ['trpSidechainCenters', 'side-chain rebuild', 'trp-cage 1L2Y from Cα + side-chain centres', TRP_SG, { useSidechainCenters: true }, '-g'],
    ['ubqDefault', 'full pipeline', 'ubiquitin 1UBQ default', UBQ, {}, 'pulchra'],
    ['ubqHbonds', 'full pipeline', 'ubiquitin 1UBQ H-bond optimisation', UBQ, { optimizeHbonds: true }, '-q', REPINNED],
    ['insulinDefault', 'full pipeline', 'insulin 4INS chains A+B', INSULIN, {}, 'per chain'],
    ['rnaseCaOptimized', 'full pipeline', 'RNase A 7RSA 88-98 Cα optimisation', RNASE, { optimizeCa: true }, 'classic'],
    ['rnaseCisPro', 'full pipeline', 'RNase A 7RSA 88-98 cis-proline', RNASE, { optimizeCa: true, detectCisProline: true }, 'classic -p'],
    ['t4lDefault', 'full pipeline', 'T4 lysozyme 2LZM 15-27 chirality repair', T4L, {}, 'pulchra'],
    ['t4lNoChirality', 'full pipeline', 'T4 lysozyme 2LZM 15-27 no chirality check', T4L, { checkChirality: false }, '-z'],
  ];
  const known = new Set(cases.map((c) => c[0]));
  for (const key of Object.keys(DIGESTS)) {
    if (!known.has(key)) kit.fail({ ...base, condition: `digest · ${key}`, reason: `${TEST_FILE} pins a C-reference digest "${key}" that this adapter does not exercise — add it to the case table` });
  }
  for (const [key, mode, label, input, opts, cli, oracle] of cases) {
    const condition = `${mode} · ${label} · digest (${cli})`;
    if (!kit.want(condition, PRECISION)) continue;
    const want = DIGESTS[key];
    if (!want) {
      kit.skip({ condition, precision: PRECISION, reason: `no pinned digest "${key}" in ${TEST_FILE} — regenerate with the native pulchra 3.06 binary (${cli})` });
      continue;
    }
    const [out, ms] = await run(input, opts);
    const got = digest(out);
    kit.record({
      ...base,
      oracle: oracle ?? base.oracle,
      condition,
      metrics: { digestMismatch: got === want ? 0 : 1, atomCountDelta: Math.abs(Number(got.split(':')[0]) - Number(want.split(':')[0])) },
      thresholds: { digestMismatch: 0, atomCountDelta: 0 },
      note: got === want ? `${got} (milli-Å exact)` : `got ${got}, want ${want}`,
      ms,
    });
  }
}
