/**
 * Exact 2D Cubical Persistent Homology, Euclidean Distance Transform,
 * Symmetric H0 Component Isolation, and Max-Gaussian Representative Cycle Engine
 * in pure ES2022 Float64Array.
 *
 * Matches src/homology_cnn/features.py so live browser CNN vs. HomologyCNN
 * inference runs on identical multi-channel feature representations.
 */

const INF = 1e20;

export function otsuThreshold(grid) {
  let lo = Infinity;
  let hi = -Infinity;
  for (let i = 0; i < grid.length; i++) {
    const v = grid[i];
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  if (!(hi - lo > 1e-12)) return lo;

  const bins = 128;
  const hist = new Float64Array(bins);
  const scale = (bins - 1) / (hi - lo);
  for (let i = 0; i < grid.length; i++) {
    const b = Math.max(0, Math.min(bins - 1, Math.floor((grid[i] - lo) * scale)));
    hist[b] += 1;
  }

  const total = grid.length;
  let totalSum = 0;
  for (let b = 0; b < bins; b++) totalSum += b * hist[b];

  let wBg = 0;
  let sumBg = 0;
  let bestVar = -1;
  let bestBin = 0;
  for (let b = 0; b < bins; b++) {
    wBg += hist[b];
    if (wBg === 0) continue;
    const wFg = total - wBg;
    if (wFg === 0) break;
    sumBg += b * hist[b];
    const mBg = sumBg / wBg;
    const mFg = (totalSum - sumBg) / wFg;
    const between = wBg * wFg * (mBg - mFg) * (mBg - mFg);
    if (between > bestVar) {
      bestVar = between;
      bestBin = b;
    }
  }
  return lo + ((bestBin + 0.5) / bins) * (hi - lo);
}

function parabolic1D(f, n, a, out, outArg, v, z) {
  let k = 0;
  v[0] = 0;
  z[0] = -INF;
  z[1] = INF;
  for (let q = 1; q < n; q++) {
    const fq = f[q];
    if (fq >= 1e18) continue;
    while (true) {
      const vk = v[k];
      const fvk = f[vk];
      const s =
        fvk >= 1e18
          ? -INF
          : ((fq + a * q * q) - (fvk + a * vk * vk)) / (2.0 * a * (q - vk));
      if (s > z[k] || k === 0) {
        if (s <= z[k] && k === 0) {
          v[0] = q;
          z[1] = INF;
          break;
        }
        k++;
        v[k] = q;
        z[k] = s;
        z[k + 1] = INF;
        break;
      }
      k--;
    }
  }
  if (f[v[0]] >= 1e18) {
    for (let p = 0; p < n; p++) {
      out[p] = 1e20;
      if (outArg) outArg[p] = 0;
    }
    return;
  }
  let cur = 0;
  for (let p = 0; p < n; p++) {
    while (z[cur + 1] < p) cur++;
    const vp = v[cur];
    const d = p - vp;
    out[p] = f[vp] + a * d * d;
    if (outArg) outArg[p] = vp;
  }
}

/** Exact 2D Euclidean distance transform + optional nearest-zero linear index (Voronoi map). */
export function edt2dWithNearest(zeroSetMask, H, W) {
  const distSq = new Float64Array(H * W);
  const nearIdx = new Int32Array(H * W);
  for (let i = 0; i < H * W; i++) {
    distSq[i] = zeroSetMask[i] ? 0.0 : 1e20;
    nearIdx[i] = i;
  }
  const maxN = Math.max(H, W);
  const f = new Float64Array(maxN);
  const d = new Float64Array(maxN);
  const arg = new Int32Array(maxN);
  const colWinnerRow = new Int32Array(H * W);
  const v = new Int32Array(maxN);
  const z = new Float64Array(maxN + 1);

  for (let c = 0; c < W; c++) {
    for (let r = 0; r < H; r++) f[r] = distSq[r * W + c];
    parabolic1D(f, H, 1.0, d, arg, v, z);
    for (let r = 0; r < H; r++) {
      distSq[r * W + c] = d[r];
      colWinnerRow[r * W + c] = arg[r];
    }
  }
  for (let r = 0; r < H; r++) {
    const off = r * W;
    for (let c = 0; c < W; c++) f[c] = distSq[off + c];
    parabolic1D(f, W, 1.0, d, arg, v, z);
    for (let c = 0; c < W; c++) {
      distSq[off + c] = Math.sqrt(Math.max(0.0, d[c]));
      const winCol = arg[c];
      const winRow = colWinnerRow[off + winCol];
      nearIdx[off + c] = winRow * W + winCol;
    }
  }
  return { dist: distSq, nearest: nearIdx };
}

/** Exact max-Gaussian tubular envelope max_y field(y) exp(-||x-y||^2 / (2 sigma^2)). */
export function maxGaussianEnvelope2D(field, H, W, sigma) {
  if (sigma <= 0.05) return Float64Array.from(field);
  let hasPos = false;
  const cost = new Float64Array(H * W);
  for (let i = 0; i < H * W; i++) {
    const val = Math.min(1.0, Math.max(0.0, field[i]));
    if (val > 1e-7) {
      cost[i] = -Math.log(val);
      hasPos = true;
    } else {
      cost[i] = 1e20;
    }
  }
  if (!hasPos) return new Float64Array(H * W);

  const a = 0.5 / (sigma * sigma);
  const maxN = Math.max(H, W);
  const f = new Float64Array(maxN);
  const d = new Float64Array(maxN);
  const v = new Int32Array(maxN);
  const z = new Float64Array(maxN + 1);

  for (let c = 0; c < W; c++) {
    for (let r = 0; r < H; r++) f[r] = cost[r * W + c];
    parabolic1D(f, H, a, d, null, v, z);
    for (let r = 0; r < H; r++) cost[r * W + c] = d[r];
  }
  const out = new Float64Array(H * W);
  for (let r = 0; r < H; r++) {
    const off = r * W;
    for (let c = 0; c < W; c++) f[c] = cost[off + c];
    parabolic1D(f, W, a, d, null, v, z);
    for (let c = 0; c < W; c++) {
      out[off + c] = d[c] < 50.0 ? Math.min(1.0, Math.exp(-d[c])) : 0.0;
    }
  }
  return out;
}

export function foregroundSignedDistance2D(grid, H, W, threshold = null) {
  const thr = threshold === null ? otsuThreshold(grid) : threshold;
  const fg = new Uint8Array(H * W);
  const bg = new Uint8Array(H * W);
  let fgCount = 0;
  for (let i = 0; i < H * W; i++) {
    if (grid[i] >= thr) {
      fg[i] = 1;
      fgCount++;
    } else {
      bg[i] = 1;
    }
  }
  const phi = new Float64Array(H * W);
  if (fgCount === 0 || fgCount === H * W) {
    return { phi, fg, nearestFg: new Int32Array(H * W), threshold: thr };
  }
  const toFg = edt2dWithNearest(fg, H, W);
  const toBg = edt2dWithNearest(bg, H, W);
  for (let i = 0; i < H * W; i++) {
    phi[i] = toFg.dist[i] - toBg.dist[i];
  }
  return { phi, fg, nearestFg: toFg.nearest, threshold: thr };
}

function symmetricH0Isolation2D(phi, nearestFg, H, W, maxLife, minLife, sigma) {
  const N = H * W;
  const compLabels = new Int32Array(N);
  let nComp = 0;
  const queue = new Int32Array(N);
  const compMinPhi = [0.0];

  for (let i = 0; i < N; i++) {
    if (phi[i] <= 0.0 && compLabels[i] === 0) {
      nComp++;
      compLabels[i] = nComp;
      let minP = phi[i];
      let head = 0;
      let tail = 0;
      queue[tail++] = i;
      while (head < tail) {
        const u = queue[head++];
        if (phi[u] < minP) minP = phi[u];
        const ur = Math.floor(u / W);
        const uc = u % W;
        if (ur > 0 && phi[u - W] <= 0.0 && compLabels[u - W] === 0) {
          compLabels[u - W] = nComp;
          queue[tail++] = u - W;
        }
        if (ur + 1 < H && phi[u + W] <= 0.0 && compLabels[u + W] === 0) {
          compLabels[u + W] = nComp;
          queue[tail++] = u + W;
        }
        if (uc > 0 && phi[u - 1] <= 0.0 && compLabels[u - 1] === 0) {
          compLabels[u - 1] = nComp;
          queue[tail++] = u - 1;
        }
        if (uc + 1 < W && phi[u + 1] <= 0.0 && compLabels[u + 1] === 0) {
          compLabels[u + 1] = nComp;
          queue[tail++] = u + 1;
        }
      }
      compMinPhi.push(minP);
    }
  }

  if (nComp <= 1) return new Float64Array(N);

  const voronoi = new Int32Array(N);
  for (let i = 0; i < N; i++) voronoi[i] = compLabels[nearestFg[i]];

  const minSaddle = new Float64Array(nComp + 1).fill(Infinity);
  for (let r = 0; r < H; r++) {
    for (let c = 0; c < W; c++) {
      const idx = r * W + c;
      const la = voronoi[idx];
      if (r + 1 < H) {
        const lb = voronoi[idx + W];
        if (la !== lb) {
          const sv = 0.5 * (phi[idx] + phi[idx + W]);
          if (sv < minSaddle[la]) minSaddle[la] = sv;
          if (sv < minSaddle[lb]) minSaddle[lb] = sv;
        }
      }
      if (c + 1 < W) {
        const lb = voronoi[idx + 1];
        if (la !== lb) {
          const sv = 0.5 * (phi[idx] + phi[idx + 1]);
          if (sv < minSaddle[la]) minSaddle[la] = sv;
          if (sv < minSaddle[lb]) minSaddle[lb] = sv;
        }
      }
    }
  }

  const weights = new Float64Array(nComp + 1);
  let activeCount = 0;
  for (let cid = 1; cid <= nComp; cid++) {
    const dm = minSaddle[cid];
    if (!Number.isFinite(dm) || dm <= 0.35) continue;
    const pers = dm - compMinPhi[cid];
    if (pers >= minLife) {
      activeCount++;
      weights[cid] = Math.min(pers, maxLife) / maxLife;
    }
  }
  if (activeCount < 2) return new Float64Array(N);

  const raw = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    const cid = compLabels[i];
    if (cid > 0) raw[i] = weights[cid];
  }
  return maxGaussianEnvelope2D(raw, H, W, Math.max(0.5, 0.55 * sigma));
}

export function computeHomology2D(grid, H, W, opts = {}) {
  const filtrationMode = opts.filtration || "signed_distance";
  const sigma = opts.sigma ?? 1.05;
  const minLife = opts.minLife ?? (filtrationMode === "signed_distance" ? 0.75 : 0.08);
  const maxLife =
    opts.maxLife ??
    (filtrationMode === "signed_distance" ? Math.max(2.5, 0.22 * Math.min(H, W)) : 0.5);
  const signedDist = filtrationMode === "signed_distance";

  let phi;
  let nearestFg = null;
  let usedThreshold = 0.5;
  if (signedDist) {
    const res = foregroundSignedDistance2D(grid, H, W, opts.threshold ?? null);
    phi = res.phi;
    nearestFg = res.nearestFg;
    usedThreshold = res.threshold;
  } else {
    phi = new Float64Array(H * W);
    for (let i = 0; i < H * W; i++) phi[i] = 1.0 - grid[i];
  }

  const N = H * W;
  const pairs = [];

  // 1. Exact H0 persistence diagram via primal vertex Union-Find
  const order = Array.from({ length: N }, (_, i) => i);
  order.sort((a, b) => phi[a] - phi[b] || a - b);
  const rankPos = new Int32Array(N);
  for (let pos = 0; pos < N; pos++) rankPos[order[pos]] = pos;
  const parent0 = new Int32Array(N).fill(-1);

  function find0(x) {
    while (parent0[x] !== x) {
      parent0[x] = parent0[parent0[x]];
      x = parent0[x];
    }
    return x;
  }

  const dirs4 = [
    [-1, 0],
    [1, 0],
    [0, -1],
    [0, 1],
  ];

  for (let pos = 0; pos < N; pos++) {
    const u = order[pos];
    parent0[u] = u;
    const ur = Math.floor(u / W);
    const uc = u % W;
    const uVal = phi[u];

    for (const [dr, dc] of dirs4) {
      const vr = ur + dr;
      const vc = uc + dc;
      if (vr < 0 || vr >= H || vc < 0 || vc >= W) continue;
      const v = vr * W + vc;
      if (parent0[v] === -1 || rankPos[v] > pos) continue;

      const ru = find0(u);
      const rv = find0(v);
      if (ru === rv) continue;

      const older = rankPos[ru] < rankPos[rv] ? ru : rv;
      const younger = older === ru ? rv : ru;
      const bVal = phi[younger];
      const dVal = uVal;
      const life = dVal - bVal;

      let active = life >= minLife;
      if (signedDist && (bVal > 0.5 || dVal <= 0.35)) active = false;

      if (life > 1e-5) {
        const weight = active ? Math.min(life, maxLife) / maxLife : 0.0;
        pairs.push({
          dim: 0,
          birth: bVal,
          death: dVal,
          life,
          weight,
          active,
          bx: Math.floor(younger / W),
          by: younger % W,
          dx: ur,
          dy: uc,
          cycleEdges: [],
        });
      }
      parent0[younger] = older;
    }
  }

  // 2. Exact H1 persistence diagram & F2 representative cycles via dual Union-Find
  const FH = H - 1;
  const FW = W - 1;
  const nFaces = FH * FW;
  const OUTER = nFaces;

  const faceVal = new Float64Array(nFaces + 1);
  const faceMaxVertex = new Int32Array(nFaces + 1);
  faceVal[OUTER] = INF;

  for (let r = 0; r < FH; r++) {
    for (let c = 0; c < FW; c++) {
      const fid = r * FW + c;
      const corners = [r * W + c, (r + 1) * W + c, r * W + (c + 1), (r + 1) * W + (c + 1)];
      let bestV = corners[0];
      let bestPhi = phi[bestV];
      for (let k = 1; k < 4; k++) {
        if (phi[corners[k]] > bestPhi) {
          bestPhi = phi[corners[k]];
          bestV = corners[k];
        }
      }
      faceVal[fid] = bestPhi;
      faceMaxVertex[fid] = bestV;
    }
  }

  const dualEdges = [];
  for (let r = 0; r < H; r++) {
    for (let c = 0; c < W - 1; c++) {
      const val = Math.max(phi[r * W + c], phi[r * W + c + 1]);
      const fA = r > 0 ? (r - 1) * FW + c : OUTER;
      const fB = r < H - 1 ? r * FW + c : OUTER;
      dualEdges.push({ val, fA, fB, r1: r, c1: c });
    }
  }
  for (let r = 0; r < H - 1; r++) {
    for (let c = 0; c < W; c++) {
      const val = Math.max(phi[r * W + c], phi[(r + 1) * W + c]);
      const fA = c > 0 ? r * FW + (c - 1) : OUTER;
      const fB = c < W - 1 ? r * FW + c : OUTER;
      dualEdges.push({ val, fA, fB, r1: r, c1: c });
    }
  }
  dualEdges.sort((a, b) => b.val - a.val);

  const parentF = Int32Array.from({ length: nFaces + 1 }, (_, i) => i);
  const faceMembers = Array.from({ length: nFaces + 1 }, (_, i) => (i === OUTER ? [] : [i]));

  function findF(x) {
    while (parentF[x] !== x) {
      parentF[x] = parentF[parentF[x]];
      x = parentF[x];
    }
    return x;
  }

  function isOlderFace(f1, f2) {
    if (f1 === OUTER) return true;
    if (f2 === OUTER) return false;
    if (faceVal[f1] !== faceVal[f2]) return faceVal[f1] > faceVal[f2];
    return f1 < f2;
  }

  function extractBoundaryEdges(facesList) {
    const inSet = new Uint8Array(nFaces);
    for (const f of facesList) inSet[f] = 1;
    const edges = [];
    for (const f of facesList) {
      const fr = Math.floor(f / FW);
      const fc = f % FW;
      if (fr === 0 || !inSet[(fr - 1) * FW + fc]) edges.push([fr, fc, fr, fc + 1]);
      if (fr === FH - 1 || !inSet[(fr + 1) * FW + fc]) edges.push([fr + 1, fc, fr + 1, fc + 1]);
      if (fc === 0 || !inSet[fr * FW + (fc - 1)]) edges.push([fr, fc, fr + 1, fc]);
      if (fc === FW - 1 || !inSet[fr * FW + (fc + 1)]) edges.push([fr, fc + 1, fr + 1, fc + 1]);
    }
    return edges;
  }

  const h1Raw = new Float64Array(N);
  const intRaw = new Float64Array(N);
  const h0GrayRaw = new Float64Array(N);

  for (const de of dualEdges) {
    const rA = findF(de.fA);
    const rB = findF(de.fB);
    if (rA === rB) continue;

    const older = isOlderFace(rA, rB) ? rA : rB;
    const younger = older === rA ? rB : rA;

    const bVal = de.val;
    const dVal = faceVal[younger];
    const life = dVal - bVal;

    if (younger !== OUTER && life > 1e-5) {
      let active = life >= minLife;
      let gapFactor = 1.0;
      if (signedDist) {
        if (dVal <= 0.6 || bVal > 2.2) active = false;
        else if (bVal > 0.0) gapFactor = Math.exp(-0.5 * Math.pow(bVal / 0.85, 2));
      }
      const weight = active ? (Math.min(life, maxLife) / maxLife) * gapFactor : 0.0;
      const cycleEdges = active && weight > 1e-4 ? extractBoundaryEdges(faceMembers[younger]) : [];
      const dVert = faceMaxVertex[younger];

      if (active && weight > 1e-4) {
        for (const [r1, c1, r2, c2] of cycleEdges) {
          const i1 = r1 * W + c1;
          const i2 = r2 * W + c2;
          if (weight > h1Raw[i1]) h1Raw[i1] = weight;
          if (weight > h1Raw[i2]) h1Raw[i2] = weight;
        }
        let anyPosPx = false;
        for (const fid of faceMembers[younger]) {
          const fr = Math.floor(fid / FW);
          const fc = fid % FW;
          for (const pv of [fr * W + fc, (fr + 1) * W + fc, fr * W + fc + 1, (fr + 1) * W + fc + 1]) {
            if (!signedDist || phi[pv] > 0) {
              if (weight > intRaw[pv]) intRaw[pv] = weight;
              anyPosPx = true;
            }
          }
        }
        if (!anyPosPx && weight > intRaw[dVert]) intRaw[dVert] = weight;
      }

      pairs.push({
        dim: 1,
        birth: bVal,
        death: dVal,
        life,
        weight,
        active: active && weight > 1e-4,
        bx: de.r1,
        by: de.c1,
        dx: Math.floor(dVert / W),
        dy: dVert % W,
        cycleEdges,
      });
    }

    parentF[younger] = older;
    if (older !== OUTER) {
      for (const f of faceMembers[younger]) faceMembers[older].push(f);
    }
    faceMembers[younger] = [];
  }

  let h0Map;
  if (signedDist && nearestFg) {
    h0Map = symmetricH0Isolation2D(phi, nearestFg, H, W, maxLife, minLife, sigma);
  } else {
    for (const p of pairs) {
      if (p.dim === 0 && p.active && p.weight > 0) {
        const bi = p.bx * W + p.by;
        if (p.weight > h0GrayRaw[bi]) h0GrayRaw[bi] = p.weight;
      }
    }
    h0Map = maxGaussianEnvelope2D(h0GrayRaw, H, W, Math.max(0.8, 1.1 * sigma));
  }

  const h1Map = maxGaussianEnvelope2D(h1Raw, H, W, sigma);
  const interiorMap = maxGaussianEnvelope2D(intRaw, H, W, Math.max(0.7, 0.9 * sigma));

  pairs.sort((a, b) => Number(b.active) - Number(a.active) || b.life - a.life);

  return {
    phi,
    threshold: usedThreshold,
    maxLife,
    minLife,
    pairs,
    h0Map,
    h1Map,
    interiorMap,
  };
}
