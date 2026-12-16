/** Helpers for turning the flat `[B, 41]` prediction block into labelled results. */

/** Per-molecule `{ task: {value, type, units, ...} }` maps. */
export function structurePredictions(predictions, tasks, smiles) {
  const n = tasks.length;
  if (predictions.length % n !== 0) throw new RangeError("Predictions do not match task count");
  const rows = predictions.length / n;
  const out = [];
  for (let b = 0; b < rows; b += 1) {
    const endpoints = {};
    for (let j = 0; j < n; j += 1) {
      const task = tasks[j];
      endpoints[task.name] = {
        value: predictions[b * n + j],
        type: task.type,
        head: task.head,
        units: task.units ?? null,
        displayName: task.display_name ?? task.name,
        category: task.category ?? null,
      };
    }
    out.push({ smiles: smiles?.[b] ?? null, endpoints });
  }
  return out;
}

/** CSV with one row per molecule and one column per endpoint. */
export function predictionsToCsv(predictions, tasks, smiles) {
  const n = tasks.length;
  const rows = predictions.length / n;
  const escape = (v) => (/[",\n]/.test(v) ? `"${v.replace(/"/g, '""')}"` : v);
  const lines = [["smiles", ...tasks.map((t) => t.name)].map(escape).join(",")];
  for (let b = 0; b < rows; b += 1) {
    const cells = [escape(smiles?.[b] ?? "")];
    for (let j = 0; j < n; j += 1) cells.push(String(predictions[b * n + j]));
    lines.push(cells.join(","));
  }
  return `${lines.join("\n")}\n`;
}
