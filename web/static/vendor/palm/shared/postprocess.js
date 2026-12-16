/**
 * Ensemble aggregation, binary calls, summary statistics and the CSV/JSON output
 * shapes of upstream `src/cli/inference.py`.
 *
 * Ensembling is a plain arithmetic mean over folds of POST-sigmoid probabilities,
 * for both the per-residue track and the per-sequence score (`inference.py:466-492`).
 * `optimal_cutoff` is a per-fold threshold and is never averaged.
 */

function checkFoldScores(perFold, folds) {
  if (!perFold || typeof perFold !== "object")
    throw new TypeError("Expected per-fold scores keyed by fold name");
  const names = folds ?? Object.keys(perFold);
  if (!names.length) throw new RangeError("Expected at least one fold");
  for (const fold of names)
    if (perFold[fold] === undefined)
      throw new RangeError(`Missing scores for fold ${fold}`);
  return names;
}

/** Arithmetic mean over folds of one per-fold scalar score. */
export function meanSeqScore(perFold, folds) {
  const names = checkFoldScores(perFold, folds);
  let sum = 0;
  for (const fold of names) {
    const v = Number(perFold[fold]);
    if (!Number.isFinite(v)) throw new RangeError(`Fold ${fold} score is not finite`);
    sum += v;
  }
  return sum / names.length;
}

/** Arithmetic mean over folds of one per-residue probability track. */
export function meanResidueScores(perFold, folds) {
  const names = checkFoldScores(perFold, folds),
    length = perFold[names[0]].length;
  const out = new Float32Array(length);
  for (const fold of names) {
    const track = perFold[fold];
    if (track.length !== length)
      throw new RangeError(`Fold ${fold} residue track length mismatch`);
    for (let i = 0; i < length; i++) out[i] += track[i];
  }
  for (let i = 0; i < length; i++) out[i] /= names.length;
  return out;
}

/** Per-fold binary classification against that fold's `optimal_cutoff`. */
export function classifyFolds(perFoldSeqScore, optimalCutoff, folds) {
  const names = checkFoldScores(perFoldSeqScore, folds),
    calls = {};
  for (const fold of names) {
    const cutoff = optimalCutoff?.[fold];
    if (typeof cutoff !== "number" || !Number.isFinite(cutoff))
      throw new RangeError(`Missing optimal_cutoff for fold ${fold}`);
    calls[fold] = Number(perFoldSeqScore[fold]) >= cutoff;
  }
  return calls;
}

/** `inference.py` residue summary block: mean/max/min plus `score > 0.5` positions. */
export function summarizeResidueScores(scores) {
  if (!scores || !scores.length)
    throw new RangeError("Expected a non-empty residue score track");
  let sum = 0,
    max = -Infinity,
    min = Infinity;
  const highRiskPositions = [];
  for (let i = 0; i < scores.length; i++) {
    const v = scores[i];
    if (!Number.isFinite(v)) throw new RangeError(`Residue score ${i} is not finite`);
    sum += v;
    if (v > max) max = v;
    if (v < min) min = v;
    if (v > 0.5) highRiskPositions.push(i);
  }
  return {
    meanResidueScore: sum / scores.length,
    maxResidueScore: max,
    minResidueScore: min,
    highRiskPositions,
  };
}

/**
 * Aggregate one sequence's per-fold outputs into the reported result record.
 *
 * `perFoldSeqScore[fold]` is a scalar, `perFoldResidueScores[fold]` the fold's
 * length-L probability track (already trimmed to the reported `[:seq_len]` window).
 */
export function aggregateFolds({
  name,
  sequence,
  perFoldSeqScore,
  perFoldResidueScores,
  optimalCutoff,
  folds,
}) {
  const names = checkFoldScores(perFoldSeqScore, folds),
    seqScore = meanSeqScore(perFoldSeqScore, names),
    residueScores = meanResidueScores(perFoldResidueScores, names);
  return {
    name,
    sequence,
    length: sequence === undefined ? residueScores.length : [...sequence].length,
    folds: names,
    perFold: Object.fromEntries(
      names.map((fold) => [
        fold,
        {
          seqScore: Number(perFoldSeqScore[fold]),
          residueScores: perFoldResidueScores[fold],
        },
      ]),
    ),
    perFoldCall: optimalCutoff
      ? classifyFolds(perFoldSeqScore, optimalCutoff, names)
      : undefined,
    seqScore,
    residueScores,
    summary: summarizeResidueScores(residueScores),
  };
}

function csvCell(value) {
  const s = String(value);
  return /[",\n]/.test(s) ? `"${s.replaceAll('"', '""')}"` : s;
}

/**
 * `<prefix>__sequences.csv` layout: `name,sequence` then one `seq_score` column per
 * fold in fold order, then the ensemble column when more than one fold ran.
 */
export function formatSequencesCsv(results, { modelName = "PALM" } = {}) {
  if (!Array.isArray(results) || !results.length)
    throw new RangeError("Expected at least one result record");
  const folds = results[0].folds,
    header = [
      "name",
      "sequence",
      ...folds.map((f) => `${modelName}_${f}_seq_score`),
      ...(folds.length > 1 ? [`${modelName}_ensemble_seq_score`] : []),
    ];
  const rows = results.map((r) =>
    [
      r.name,
      r.sequence,
      ...folds.map((f) => r.perFold[f].seqScore),
      ...(folds.length > 1 ? [r.seqScore] : []),
    ].map(csvCell).join(","),
  );
  return [header.map(csvCell).join(","), ...rows].join("\n") + "\n";
}

/** `<prefix>__residues.json` layout, keyed by sequence name. */
export function formatResiduesJson(results, { modelName = "PALM" } = {}) {
  if (!Array.isArray(results) || !results.length)
    throw new RangeError("Expected at least one result record");
  const out = {};
  for (const r of results) {
    const entry = { sequence: r.sequence, length: r.length };
    for (const fold of r.folds)
      entry[`${modelName}_${fold}_residue_scores`] = Array.from(
        r.perFold[fold].residueScores,
      );
    if (r.folds.length > 1) {
      entry[`${modelName}_ensemble_residue_scores`] = Array.from(r.residueScores);
      entry.summary = {
        mean_residue_score: r.summary.meanResidueScore,
        max_residue_score: r.summary.maxResidueScore,
        min_residue_score: r.summary.minResidueScore,
        high_risk_positions: r.summary.highRiskPositions,
      };
    }
    out[r.name] = entry;
  }
  return out;
}
