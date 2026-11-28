// La-Proteina parity: the vendored WebGPU engine (web/static/vendor/la-proteina) against the frozen
// PyTorch oracles of denovo-webgpu-models/models/la-proteina:
//   (A) unconditional LD1 + AE1 sampling (L32/L64 × 1/3 steps, L47 × 7 steps; sde and ode), driven by the
//       oracle's saved initial noise and per-step draws, every trajectory step compared;
//   (B) motif scaffolding with LD4 (indexed, all-atom), LD5 (indexed, tip atoms), LD6 (unindexed,
//       all-atom) and LD7 (unindexed, tip atoms) + AE3, the motif being extracted from the benchmark PDB
//       by the vendored `extractMotif` exactly as the plugin does (`motif: { pdb, contig, centerMotif }`);
//   (C) the AE3 encoder → decoder round trip.
// Every precision has its OWN PyTorch oracle (the reference ran with the same quantised weights), so the
// bound is relRMS < 1e-4 at fp32, fp16 and int8 alike (test/parity.js `compare()` default, used by
// test/gpu-suite.js and test/motif-gpu-suite.js); sequence argmax and the atom mask must match exactly.
// The engine is built as laproteina.worker.ts does: caller-supplied device + adapter + `read`, cache
// 'none', useF16 = device has shader-f16. `useF16` only switches F16 weights to the native-f16 shader
// path (webgpu/algebra.js), so the "shader-f16 off" device variant is run for fp16 only.
// The 400-step oracles (fixtures/long_oracles.json, motif_long*_oracles.json) are not run: minutes each.
//
// Isomorphic file: served to the page as /parity/adapters/la-proteina.mjs — no Node imports.

const PRECISIONS = ['fp32', 'fp16', 'int8'];
// test/parity.js: compare(actual, expected, label, tolerance = 1e-4).
const REL_RMS = 1e-4;
// test/motif-parity.js: |Kabsch motif RMSD − oracle| < 1e-3 Å, |motif seq recovery − oracle| < 1e-6,
// PDB-extracted x_motif maxAbs < 1e-6 with exact masks/sequence (verifyPdbMotifExtraction).
const MOTIF_RMSD_ABS = 1e-3;
const MOTIF_SEQ_ABS = 1e-6;
const MOTIF_EXTRACT_ABS = 1e-6;

const MOTIF_LABEL = {
  LD4: 'motif indexed all-atom (LD4)',
  LD5: 'motif indexed tip-atoms (LD5)',
  LD6: 'motif unindexed all-atom (LD6)',
  LD7: 'motif unindexed tip-atoms (LD7)',
};

export function plan(env) {
  const root = env.join(env.siblingsRoot, 'denovo-webgpu-models/models/la-proteina');
  const dump = `in ${root}: python tools/dump_oracle.py && python tools/dump_motif_oracle.py`;
  return {
    // `weights` inside this root is a symlink to the /home/ruh/flame SSHFS archive; the engine fetches
    // only the manifests + shards it names.
    mounts: { '/la-proteina/': root },
    requires: [
      { path: env.join(root, 'fixtures/oracles.json'), hint: dump },
      { path: env.join(root, 'fixtures/extended_oracles.json'), hint: dump },
    ],
    args: { root },
    timeoutMs: 45 * 60_000,
  };
}

function relRMS(a, b) {
  if (a.length !== b.length) return NaN;
  let num = 0;
  let den = 0;
  for (let i = 0; i < a.length; i++) {
    num += (a[i] - b[i]) ** 2;
    den += b[i] * b[i];
  }
  return Math.sqrt(num / Math.max(den, 1e-60));
}

function maxAbs(a, b) {
  if (a.length !== b.length) return NaN;
  let m = 0;
  for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i]));
  return m;
}

function mismatches(a, b) {
  if (a.length !== b.length) return NaN;
  let n = 0;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) n++;
  return n;
}

function concat(parts) {
  const out = new Float32Array(parts.reduce((n, p) => n + p.length, 0));
  let pos = 0;
  for (const p of parts) {
    out.set(p, pos);
    pos += p.length;
  }
  return out;
}

/** test/parity.js `fixture()`: one .bin per case, integrity-checked, float32 views by name. */
async function loadFixture(kit, sha256, c) {
  const bytes = await kit.fetchBuffer(`/la-proteina/${c.file}`);
  if (bytes.byteLength !== c.byteLength || (await sha256(bytes)) !== c.sha256) throw new Error(`fixture integrity failure: ${c.file}`);
  const out = {};
  for (const [name, t] of Object.entries(c.tensors)) out[name] = new Float32Array(bytes, t.offset, t.length);
  return out;
}

const draws = (ref) =>
  Object.keys(ref)
    .filter((k) => k.startsWith('draw.'))
    .sort((a, b) => +a.slice(5) - +b.slice(5))
    .map((k) => ref[k]);

/**
 * test/parity.js checkOutput(): final ca / z / coords / logits / maskedCoords plus every trajectory
 * step's state and velocity, each < 1e-4 relRMS on its own. Returns the row pieces: the concatenated
 * tensors (so the standard metrics are informative) and the worst individual tensor (the gated bound).
 */
function compareSample(out, ref, c) {
  const pairs = [
    ['ca', out.ca, ref.final_ca],
    ['z', out.z, ref.final_z],
    ['coords', out.coords, ref.coords],
    ['logits', out.logits, ref.logits],
    ['maskedCoords', out.maskedCoords, ref.masked_coords],
  ];
  if ((out.trajectory?.length ?? 0) !== c.steps) return { error: `trajectory has ${out.trajectory?.length} steps, oracle has ${c.steps}` };
  for (let i = 0; i < c.steps; i++) {
    const tr = out.trajectory[i];
    pairs.push([`step${i}.ca`, tr.ca, ref[`state.${i}.bb_ca`]]);
    pairs.push([`step${i}.z`, tr.z, ref[`state.${i}.local_latents`]]);
    pairs.push([`step${i}.velocityCa`, tr.velocityCa, ref[`velocity.${i}.bb_ca`]]);
    pairs.push([`step${i}.velocityZ`, tr.velocityZ, ref[`velocity.${i}.local_latents`]]);
  }
  return summarise(pairs, out, ref);
}

function summarise(pairs, out, ref) {
  let worst = 0;
  let worstName = '';
  for (const [name, a, b] of pairs) {
    if (!a || !b) return { error: `missing tensor ${name}` };
    const r = relRMS(a, b);
    if (!(r <= worst)) {
      worst = r;
      worstName = name;
    }
  }
  return {
    actual: concat(pairs.map((p) => p[1])),
    expected: concat(pairs.map((p) => p[2])),
    worstName,
    metrics: {
      maxTensorRelRMS: worst,
      residueTypeMismatch: mismatches(out.residueTypes, ref.residue_types),
      atomMaskMismatch: mismatches(out.atomMask, ref.atom_mask),
    },
    thresholds: { relRMS: REL_RMS, maxTensorRelRMS: REL_RMS, residueTypeMismatch: 0, atomMaskMismatch: 0 },
  };
}

const uncondName = (c) => `unconditional (LD1+AE1) · L${c.length} ${c.steps} step${c.steps > 1 ? 's' : ''} ${c.mode}`;
const motifName = (c) => `${MOTIF_LABEL[c.model]} · ${c.task} ${c.steps} step${c.steps > 1 ? 's' : ''} ${c.mode}`;
const ae3Name = (c) => `AE3 encode→decode · ${c.name.replace(/^motif_[a-z0-9]+_ae3_/, '')}`;

export async function page(kit, args) {
  const gpuMod = await import('/vendor/la-proteina/webgpu/index.js');
  const { sha256 } = await import('/vendor/la-proteina/shared/loader.js');
  const { extractMotif } = await import('/vendor/la-proteina/shared/motif.js');

  const uncond = [...(await kit.fetchJson('/la-proteina/fixtures/oracles.json')).cases, ...(await kit.fetchJson('/la-proteina/fixtures/extended_oracles.json')).cases];
  // The motif manifests live in the sibling's (untracked) .cache/fixtures next to the tensors.
  const motif = [];
  const ae3 = [];
  let motifMissing = null;
  for (const f of ['.cache/fixtures/motif_oracles.json', '.cache/fixtures/motif_extended_oracles.json']) {
    if (!(await kit.exists(`/la-proteina/${f}`))) {
      motifMissing ??= `${args.root}/${f}`;
      continue;
    }
    const m = await kit.fetchJson(`/la-proteina/${f}`);
    motif.push(...m.cases);
    ae3.push(...(m.ae3_cases ?? []));
  }
  if (motifMissing) kit.skip({ condition: 'motif (LD4–LD7) and AE3 cases', reason: `missing oracle: ${motifMissing} — in ${args.root}: python tools/dump_motif_oracle.py` });

  const pdbs = new Map();
  const pdb = async (rel) => {
    if (!pdbs.has(rel)) pdbs.set(rel, await kit.fetchText(`/la-proteina/.cache/upstream/${rel}`));
    return pdbs.get(rel);
  };

  // Adapter + devices as the plugin worker requests them (max buffer limits; shader-f16 when present).
  const adapter = (await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' })) ?? (await navigator.gpu.requestAdapter());
  const f16Device = kit.hasF16() ? await kit.requestDevice({ f16: true }) : null;
  const plainDevice = await kit.requestDevice({ f16: false });

  for (const precision of PRECISIONS) {
    // fp16 has two shader paths (native f16 reads vs. unpack-in-f32); the others have one.
    const variants = [];
    if (f16Device) variants.push({ label: 'shader-f16 on', device: f16Device });
    else if (precision === 'fp16') kit.skip({ condition: 'all cases · shader-f16 on', precision, reason: 'adapter lacks shader-f16' });
    if (!f16Device || precision === 'fp16') variants.push({ label: 'shader-f16 off', device: plainDevice });

    // Shards come over SSHFS: when two device variants need them (fp16), read each file once.
    const files = variants.length > 1 ? new Map() : null;
    const read = async (url) => {
      if (!files) return kit.fetchBuffer(url);
      if (!files.has(url)) files.set(url, await kit.fetchBuffer(url));
      return files.get(url);
    };

    const groups = [
      { bundles: ['ld1', 'ae1'], variantsOpt: ['ld1'], samples: uncond.filter((c) => c.precision === precision), ae3: [], name: uncondName },
      { bundles: ['ae3', 'ld4', 'ld5', 'ld6', 'ld7'], variantsOpt: ['ae3', 'ld4', 'ld5', 'ld6', 'ld7'], samples: motif.filter((c) => c.precision === precision), ae3: ae3.filter((c) => c.precision === precision), name: motifName },
    ];

    for (const group of groups) {
      for (const { label, device } of variants) {
        const wanted = (c, name) => kit.want(`${name(c)} · ${label}`, precision);
        const samples = group.samples.filter((c) => wanted(c, group.name));
        const ae3Cases = group.ae3.filter((c) => wanted(c, ae3Name));
        if (!samples.length && !ae3Cases.length) continue;

        const missing = [];
        for (const b of group.bundles) if (!(await kit.exists(`/la-proteina/weights/${b}/${precision}/manifest.json`))) missing.push(`${args.root}/weights/${b}/${precision}/manifest.json`);
        if (missing.length) {
          kit.skip({ condition: `${group.bundles.join('+')} cases · ${label}`, precision, reason: `missing weights: ${missing.join(', ')} — in ${args.root}: python tools/export_weights.py (weights/ is a symlink into the /home/ruh/flame SSHFS archive; check it is mounted)` });
          continue;
        }

        const [engine, loadMs] = await kit.timed(() =>
          gpuMod.createLaProteinaEngine({ baseUrl: '/la-proteina/weights', precision, variants: group.variantsOpt, device, adapter, useF16: device.features.has('shader-f16'), allowSoftwareFallback: true, cache: 'none', read }),
        );
        kit.log(`${precision} · ${group.bundles.join('+')} · ${label}: engine ready in ${(loadMs / 1000).toFixed(1)} s (native f16 shaders: ${engine.usesShaderF16})`);
        try {
          // --- (C) AE3 encoder → decoder round trip (test/motif-parity.js checkAe3Output) -----------
          for (const c of ae3Cases) {
            const condition = `${ae3Name(c)} · ${label}`;
            if (!(await kit.exists(`/la-proteina/${c.file}`))) {
              kit.skip({ condition, precision, reason: `missing oracle: ${args.root}/${c.file} — python tools/dump_motif_oracle.py` });
              continue;
            }
            const ref = await loadFixture(kit, sha256, c);
            const input = { length: c.length, coordsNm: ref.coords_nm, coordMask: ref.coord_mask, residueTypes: ref.residue_type, chainBreaks: ref.chain_breaks, ca: ref.ca_nm, eps: ref.eps, centerCa: false };
            const [out, ms] = await kit.timed(() => engine.encodeDecode(input));
            const s = summarise(
              [
                ['mean', out.mean, ref.mean],
                ['logScale', out.logScale, ref.log_scale],
                ['z', out.z, ref.z_latent],
                ['ca', out.ca, ref.ca_nm],
                ['coords', out.coords, ref.coords],
                ['logits', out.logits, ref.logits],
                ['maskedCoords', out.maskedCoords, ref.masked_coords],
              ],
              out,
              ref,
            );
            if (s.error) kit.fail({ condition, precision, backend: 'webgpu', oracle: 'pytorch', reason: s.error, ms });
            else kit.record({ condition, precision, backend: 'webgpu', oracle: 'pytorch', actual: s.actual, expected: s.expected, metrics: s.metrics, thresholds: s.thresholds, ms }).note = `worst tensor: ${s.worstName}`;
          }

          // --- (A)/(B) sampling with the oracle's initial noise and per-step draws -------------------
          for (const c of samples) {
            const condition = `${group.name(c)} · ${label}`;
            if (!(await kit.exists(`/la-proteina/${c.file}`))) {
              kit.skip({ condition, precision, reason: `missing oracle: ${args.root}/${c.file} — python tools/dump_oracle.py && python tools/dump_motif_oracle.py` });
              continue;
            }
            const ref = await loadFixture(kit, sha256, c);
            const opts = { length: c.length, steps: c.steps, mode: c.mode, initialCa: ref.initial_ca, initialZ: ref.initial_z, draws: draws(ref), returnTrajectory: true };
            const extra = {};
            const extraThresholds = {};
            if (c.model) {
              // Motif conditioning from the benchmark PDB text, as the plugin passes it; the extracted
              // conditioning tensors are checked against the ones PyTorch built (verifyPdbMotifExtraction).
              const motifOpt = { pdb: await pdb(c.pdb), contig: c.contig, motifOnly: c.motif_only, atomSelectionMode: c.motif_atom_mode, centerMotif: true };
              const cond = extractMotif(motifOpt);
              extra.motifExtractMaxAbs = maxAbs(cond.xMotif, ref.x_motif);
              extra.motifMaskMismatch = mismatches(cond.motifMask, ref.motif_mask) + mismatches(cond.seqMotif, ref.seq_motif) + mismatches(cond.seqMotifMask, ref.seq_motif_mask) + (cond.length === c.length && cond.resolvedContig === c.resolved_contig ? 0 : 1);
              extraThresholds.motifExtractMaxAbs = MOTIF_EXTRACT_ABS;
              extraThresholds.motifMaskMismatch = 0;
              opts.variant = c.model.toLowerCase();
              opts.motif = motifOpt;
            }
            const [out, ms] = await kit.timed(() => engine.sample(opts));
            const s = compareSample(out, ref, c);
            if (s.error) {
              kit.fail({ condition, precision, backend: 'webgpu', oracle: 'pytorch', reason: s.error, ms });
              continue;
            }
            if (c.model) {
              extra.motifRmsdAbsErr = Math.abs((out.motifMetrics?.motifRmsdAlignedAngstrom ?? NaN) - c.motif_rmsd_aligned_ang);
              extra.motifSeqRecoveryAbsErr = Math.abs((out.motifMetrics?.motifSeqRecovery ?? NaN) - c.motif_seq_recovery);
              extraThresholds.motifRmsdAbsErr = MOTIF_RMSD_ABS;
              extraThresholds.motifSeqRecoveryAbsErr = MOTIF_SEQ_ABS;
            }
            kit.record({ condition, precision, backend: 'webgpu', oracle: 'pytorch', actual: s.actual, expected: s.expected, metrics: { ...s.metrics, ...extra }, thresholds: { ...s.thresholds, ...extraThresholds }, ms }).note = `worst tensor: ${s.worstName}`;
          }
        } finally {
          engine.destroy();
        }
      }
    }
    files?.clear();
  }
  f16Device?.destroy();
  plainDevice.destroy();
}
