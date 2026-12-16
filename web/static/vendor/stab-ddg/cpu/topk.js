// PyTorch CPU topk(largest=False, sorted=True) as libstdc++ executes it. The tie
// permutation matters: masked residues share one padded distance, so their order
// in E_idx is whatever the selection algorithm leaves behind.
//   k*64 <= n : std::partial_sort
//   otherwise : std::nth_element (introselect), then std::sort (introsort) of [0,k-1)
export function topk(values, k) {
  const n = values.length;
  if (!Number.isInteger(k) || k < 1 || k > n)
    throw new Error("topk: k out of range");
  const q = new Int32Array(n);
  for (let i = 0; i < n; i++) q[i] = i;
  const less = (a, b) => values[a] < values[b];
  const swap = (a, b) => {
    const t = q[a];
    q[a] = q[b];
    q[b] = t;
  };
  function median(out, a, b, c) {
    if (less(q[a], q[b])) {
      if (less(q[b], q[c])) swap(out, b);
      else if (less(q[a], q[c])) swap(out, c);
      else swap(out, a);
    } else if (less(q[a], q[c])) swap(out, a);
    else if (less(q[b], q[c])) swap(out, c);
    else swap(out, b);
  }
  function partition(lo, hi) {
    median(lo, lo + 1, lo + Math.floor((hi - lo) / 2), hi - 1);
    const pivot = q[lo];
    let a = lo + 1,
      b = hi;
    while (true) {
      while (less(q[a], pivot)) a++;
      b--;
      while (less(pivot, q[b])) b--;
      if (a >= b) return a;
      swap(a++, b);
    }
  }
  function insertion(lo, hi) {
    for (let i = lo + 1; i < hi; i++) {
      const value = q[i];
      let j = i;
      while (j > lo && less(value, q[j - 1])) {
        q[j] = q[j - 1];
        j--;
      }
      q[j] = value;
    }
  }
  function adjust(lo, hole, len, value) {
    const top = hole;
    let child = hole;
    while (child < Math.floor((len - 1) / 2)) {
      child = 2 * (child + 1);
      if (less(q[lo + child], q[lo + child - 1])) child--;
      q[lo + hole] = q[lo + child];
      hole = child;
    }
    if (len % 2 === 0 && child === (len - 2) / 2) {
      child = 2 * (child + 1);
      q[lo + hole] = q[lo + child - 1];
      hole = child - 1;
    }
    let parent = (hole - 1) >> 1;
    while (hole > top && less(q[lo + parent], value)) {
      q[lo + hole] = q[lo + parent];
      hole = parent;
      parent = (hole - 1) >> 1;
    }
    q[lo + hole] = value;
  }
  function makeHeap(lo, hi) {
    const n = hi - lo;
    for (let p = (n - 2) >> 1; p >= 0; p--) adjust(lo, p, n, q[lo + p]);
  }
  function heapSelect(lo, mid, hi) {
    makeHeap(lo, mid);
    for (let i = mid; i < hi; i++)
      if (less(q[i], q[lo])) {
        const v = q[i];
        q[i] = q[lo];
        adjust(lo, 0, mid - lo, v);
      }
  }
  function sortHeap(a, b) {
    while (b - a > 1) {
      const v = q[b - 1];
      q[b - 1] = q[a];
      adjust(a, 0, --b - a, v);
    }
  }
  if (k * 64 <= n) {
    heapSelect(0, k, n);
    sortHeap(0, k);
    return q.slice(0, k);
  }
  let lo = 0,
    hi = n,
    depth = 2 * Math.floor(Math.log2(n));
  while (hi - lo > 3) {
    if (depth === 0) {
      heapSelect(lo, k, hi);
      swap(lo, k - 1);
      break;
    }
    depth--;
    const cut = partition(lo, hi);
    if (cut <= k - 1) lo = cut;
    else hi = cut;
  }
  if (hi - lo <= 3) insertion(lo, hi);
  function intro(a, b, d) {
    while (b - a > 16) {
      if (d === 0) {
        makeHeap(a, b);
        sortHeap(a, b);
        return;
      }
      const cut = partition(a, b);
      intro(cut, b, --d);
      b = cut;
    }
  }
  if (k > 1) {
    intro(0, k - 1, 2 * Math.floor(Math.log2(k - 1)));
    insertion(0, k - 1);
  }
  return q.slice(0, k);
}
