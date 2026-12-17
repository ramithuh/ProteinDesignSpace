/**
 * Geometry optimisation on top of any AIMNet2 engine (CPU or WebGPU).
 *
 * Coordinates are kept in float64; the engine is only asked for energies and forces.
 * Both optimisers only ever accept steps that do not raise the energy, so the returned
 * trajectory is monotonically non-increasing (up to `energyNoise`, see below).
 *
 *   lbfgs  two-loop L-BFGS (history 10) with Armijo backtracking on `energyNoSae`
 *   fire   FIRE (Bitzek et al. 2006) with the "downhill check": uphill steps are rejected
 *
 * `energyNoSae` is used for all comparisons because the self-atomic energies are a
 * geometry-independent constant of order 1e4-1e5 eV that only costs significant digits.
 */

const DEFAULTS = Object.freeze({
  method: "lbfgs",
  maxSteps: 200,
  maxForceTol: 0.01, // eV/angstrom on fmax = max_i |F_i|
  maxStep: 0.2, // angstrom, largest displacement of any atom per step
  historySize: 10,
  armijoC1: 1e-4,
  maxBacktracks: 12,
  /**
   * Energies are sums of float32 per-atom terms, so two nearby geometries can differ by
   * rounding noise of roughly 1e-7 eV per atom. A trial step is accepted when it satisfies
   * the Armijo condition to within `energyNoise` (eV); without this the line search stalls
   * close to the minimum, where true decreases are smaller than the noise.
   * Default: 2e-7 eV per atom.
   */
  energyNoise: null,
  initialInverseCurvature: 1 / 70, // angstrom^2/eV, first-step scaling (as in ASE)
  fire: Object.freeze({ dt: 0.1, dtMax: 1.0, nMin: 5, fInc: 1.1, fDec: 0.5, aStart: 0.1, fA: 0.99 }),
});

function fmaxOf(forces) {
  let m = 0.0;
  for (let i = 0; i < forces.length; i += 3) {
    m = Math.max(m, Math.hypot(forces[i], forces[i + 1], forces[i + 2]));
  }
  return m;
}

function dot(a, b) {
  let s = 0.0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

/** Largest per-atom displacement of a flat 3N step. */
function maxAtomNorm(step) {
  let m = 0.0;
  for (let i = 0; i < step.length; i += 3) m = Math.max(m, Math.hypot(step[i], step[i + 1], step[i + 2]));
  return m;
}

/**
 * Minimise the energy of a molecule.
 *
 * @param {object} engine AIMNet2 engine (`createAimnet2CPU`, `createAimnet2WebGPU`, ...)
 * @param {object} mol `{ numbers, coords, charge }` (coords flat 3N or N x 3, angstrom)
 * @param {object} [options]
 * @param {"lbfgs"|"fire"} [options.method="lbfgs"]
 * @param {number} [options.maxSteps=200] maximum number of accepted steps
 * @param {number} [options.maxForceTol=0.01] converged when max_i |F_i| < maxForceTol (eV/angstrom)
 * @param {number} [options.maxStep=0.2] cap on any atom's displacement per step (angstrom)
 * @param {number} [options.historySize=10] L-BFGS memory
 * @param {number} [options.energyNoise] accepted energy noise in eV (default 2e-7 per atom)
 * @param {boolean} [options.ensemble=false] optimise on the ensemble-mean surface
 * @param {number[]} [options.members] explicit ensemble members
 * @param {boolean} [options.withD3=true]
 * @param {(frame: object) => (void|boolean|Promise<void|boolean>)} [options.onStep]
 *   called after every accepted step; return `false` to stop early
 * @returns {Promise<object>} `{ coords, energy, energyNoSae, forces, charges, fmax, steps, converged,
 *   initialEnergy, deltaEnergy, trajectory, evaluations, method, message }`.
 *   `trajectory[k] = { step, energy, energyNoSae, fmax, coords }` starts with the input geometry.
 */
export async function minimize(engine, mol, options = {}) {
  const opt = { ...DEFAULTS, ...options, fire: { ...DEFAULTS.fire, ...(options.fire ?? {}) } };
  if (opt.method !== "lbfgs" && opt.method !== "fire") throw new Error(`minimize: unknown method "${opt.method}" (use "lbfgs" or "fire")`);
  for (const key of ["maxForceTol", "maxStep"]) {
    if (!(opt[key] > 0)) throw new Error(`minimize: ${key} must be positive`);
  }
  if (!Number.isInteger(opt.maxSteps) || opt.maxSteps < 0) throw new Error("minimize: maxSteps must be a non-negative integer");
  if (!Number.isInteger(opt.historySize) || opt.historySize < 1) throw new Error("minimize: historySize must be a positive integer");
  const numbers = Array.from(mol.numbers);
  const n = numbers.length;
  const c0 = mol.coords;
  const x = typeof c0[0] === "number" ? Float64Array.from(c0) : Float64Array.from(Array.from(c0).flatMap((r) => Array.from(r)));
  if (x.length !== 3 * n) throw new Error(`minimize: coords has ${x.length} values but ${n} atoms need ${3 * n}`);
  const noise = opt.energyNoise ?? 2e-7 * n;

  let evaluations = 0;
  const evaluate = async (coords) => {
    evaluations++;
    const r = await engine.evaluate({
      numbers,
      coords,
      charge: mol.charge ?? 0,
      forces: true,
      ensemble: opt.ensemble ?? false,
      members: opt.members ?? null,
      withD3: opt.withD3 ?? true,
    });
    if (!Number.isFinite(r.energyNoSae)) throw new Error("minimize: the engine returned a non-finite energy");
    return r;
  };

  let cur = await evaluate(x);
  let fmax = fmaxOf(cur.forces);
  const initialEnergy = cur.energy;
  const trajectory = [{ step: 0, energy: cur.energy, energyNoSae: cur.energyNoSae, fmax, coords: Float64Array.from(x) }];
  let steps = 0;
  let message = "";
  let stop = false;

  const accept = async (xNew, result) => {
    x.set(xNew);
    cur = result;
    fmax = fmaxOf(cur.forces);
    steps++;
    const frame = { step: steps, energy: cur.energy, energyNoSae: cur.energyNoSae, fmax, coords: Float64Array.from(x) };
    trajectory.push(frame);
    if (opt.onStep && (await opt.onStep(frame)) === false) {
      stop = true;
      message = "stopped by onStep";
    }
  };

  if (opt.method === "lbfgs") {
    const S = [];
    const Y = [];
    const RHO = [];
    while (fmax >= opt.maxForceTol && steps < opt.maxSteps && !stop) {
      const f = cur.forces;
      // Two-loop recursion for d = H * F (F = -gradient), so d is a descent direction.
      const d = Float64Array.from(f);
      const m = S.length;
      const alpha = new Float64Array(m);
      for (let k = m - 1; k >= 0; k--) {
        alpha[k] = RHO[k] * dot(S[k], d);
        for (let i = 0; i < d.length; i++) d[i] -= alpha[k] * Y[k][i];
      }
      const h0 = m > 0 ? dot(S[m - 1], Y[m - 1]) / dot(Y[m - 1], Y[m - 1]) : opt.initialInverseCurvature;
      for (let i = 0; i < d.length; i++) d[i] *= h0;
      for (let k = 0; k < m; k++) {
        const beta = RHO[k] * dot(Y[k], d);
        for (let i = 0; i < d.length; i++) d[i] += S[k][i] * (alpha[k] - beta);
      }
      let slope = -dot(f, d); // directional derivative of the energy
      if (!(slope < 0)) {
        // Not a descent direction (stale curvature): restart from steepest descent.
        S.length = Y.length = RHO.length = 0;
        for (let i = 0; i < d.length; i++) d[i] = f[i] * opt.initialInverseCurvature;
        slope = -dot(f, d);
      }
      const longest = maxAtomNorm(d);
      if (longest > opt.maxStep) {
        const s = opt.maxStep / longest;
        for (let i = 0; i < d.length; i++) d[i] *= s;
        slope *= s;
      }

      let t = 1.0;
      let trial = null;
      let xNew = null;
      for (let b = 0; b <= opt.maxBacktracks; b++, t *= 0.5) {
        xNew = new Float64Array(x.length);
        for (let i = 0; i < x.length; i++) xNew[i] = x[i] + t * d[i];
        const r = await evaluate(xNew);
        if (r.energyNoSae <= cur.energyNoSae + opt.armijoC1 * t * slope + noise) {
          trial = r;
          break;
        }
      }
      if (!trial) {
        if (S.length > 0) {
          S.length = Y.length = RHO.length = 0; // retry once along the plain force direction
          continue;
        }
        message = "line search failed: no energy decrease along the force direction";
        break;
      }
      const s = new Float64Array(x.length);
      const y = new Float64Array(x.length);
      for (let i = 0; i < x.length; i++) {
        s[i] = xNew[i] - x[i];
        y[i] = f[i] - trial.forces[i]; // gradient difference
      }
      const sy = dot(s, y);
      if (sy > 1e-10 * Math.sqrt(dot(s, s) * dot(y, y))) {
        S.push(s);
        Y.push(y);
        RHO.push(1.0 / sy);
        if (S.length > opt.historySize) {
          S.shift();
          Y.shift();
          RHO.shift();
        }
      }
      await accept(xNew, trial);
    }
  } else {
    const { dtMax, nMin, fInc, fDec, aStart, fA } = opt.fire;
    let dt = opt.fire.dt;
    let a = aStart;
    let nPositive = 0;
    let v = new Float64Array(x.length);
    let rejected = 0;
    while (fmax >= opt.maxForceTol && steps < opt.maxSteps && !stop) {
      const f = cur.forces;
      const vf = dot(v, f);
      if (vf > 0) {
        const scale = a * Math.sqrt(dot(v, v) / dot(f, f));
        for (let i = 0; i < v.length; i++) v[i] = (1.0 - a) * v[i] + scale * f[i];
        if (nPositive > nMin) {
          dt = Math.min(dt * fInc, dtMax);
          a *= fA;
        }
        nPositive++;
      } else {
        v.fill(0.0);
        a = aStart;
        dt *= fDec;
        nPositive = 0;
      }
      const vTrial = new Float64Array(v.length);
      const step = new Float64Array(v.length);
      for (let i = 0; i < v.length; i++) {
        vTrial[i] = v[i] + dt * f[i];
        step[i] = dt * vTrial[i];
      }
      const longest = maxAtomNorm(step);
      if (longest > opt.maxStep) {
        const s = opt.maxStep / longest;
        for (let i = 0; i < step.length; i++) step[i] *= s;
      }
      const xNew = new Float64Array(x.length);
      for (let i = 0; i < x.length; i++) xNew[i] = x[i] + step[i];
      const r = await evaluate(xNew);
      if (r.energyNoSae > cur.energyNoSae + noise) {
        // Downhill check: reject the uphill step, stop the motion and shorten the time step.
        v.fill(0.0);
        a = aStart;
        dt *= fDec;
        nPositive = 0;
        if (++rejected > 40) {
          message = "FIRE could not find a downhill step";
          break;
        }
        continue;
      }
      rejected = 0;
      v = vTrial;
      await accept(xNew, r);
    }
  }

  const converged = fmax < opt.maxForceTol;
  if (!message) message = converged ? "converged" : stop ? message : `reached maxSteps (${opt.maxSteps})`;
  return {
    coords: Float64Array.from(x),
    energy: cur.energy,
    energyNoSae: cur.energyNoSae,
    forces: cur.forces,
    charges: cur.charges,
    fmax,
    steps,
    converged,
    initialEnergy,
    deltaEnergy: cur.energy - initialEnergy,
    trajectory,
    evaluations,
    method: opt.method,
    message,
  };
}
