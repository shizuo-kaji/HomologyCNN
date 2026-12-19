/**
 * Lightweight, exact ES2022 forward-pass inference engine for BatchNorm-folded
 * 2D HomologyConvNet (with Residual Topological Stem + Spatial Pyramid Pooling).
 *
 * Matches PyTorch `HomologyConvNet.eval()` to floating-point precision in < 2 ms
 * on 40x40 grids so visitors can paint/erase loops and watch CNN vs. HomologyCNN
 * class probabilities update in real time.
 */

function b64ToFloat32(b64) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Float32Array(bytes.buffer);
}

function gelu(x) {
  // Exact tanh approximation matching PyTorch/Hendrycks GELU
  const c = 0.7978845608028654; // sqrt(2 / pi)
  const inner = c * (x + 0.044715 * x * x * x);
  return 0.5 * x * (1.0 + Math.tanh(inner));
}

function conv3x3Gelu(inp, inCh, H, W, weight, bias, outCh) {
  const out = new Float32Array(outCh * H * W);
  const hw = H * W;

  for (let oc = 0; oc < outCh; oc++) {
    const bVal = bias[oc];
    const outOff = oc * hw;
    const wOcOff = oc * inCh * 9;

    // Initialize with bias
    out.fill(bVal, outOff, outOff + hw);

    for (let ic = 0; ic < inCh; ic++) {
      const inOff = ic * hw;
      const wOff = wOcOff + ic * 9;
      const w00 = weight[wOff + 0], w01 = weight[wOff + 1], w02 = weight[wOff + 2];
      const w10 = weight[wOff + 3], w11 = weight[wOff + 4], w12 = weight[wOff + 5];
      const w20 = weight[wOff + 6], w21 = weight[wOff + 7], w22 = weight[wOff + 8];

      for (let r = 0; r < H; r++) {
        const rOff = r * W;
        const rPrev = (r - 1) * W;
        const rNext = (r + 1) * W;
        for (let c = 0; c < W; c++) {
          let sum = w11 * inp[inOff + rOff + c];
          if (r > 0) {
            if (c > 0) sum += w00 * inp[inOff + rPrev + c - 1];
            sum += w01 * inp[inOff + rPrev + c];
            if (c + 1 < W) sum += w02 * inp[inOff + rPrev + c + 1];
          }
          if (c > 0) sum += w10 * inp[inOff + rOff + c - 1];
          if (c + 1 < W) sum += w12 * inp[inOff + rOff + c + 1];
          if (r + 1 < H) {
            if (c > 0) sum += w20 * inp[inOff + rNext + c - 1];
            sum += w21 * inp[inOff + rNext + c];
            if (c + 1 < W) sum += w22 * inp[inOff + rNext + c + 1];
          }
          out[outOff + rOff + c] += sum;
        }
      }
    }

    for (let i = 0; i < hw; i++) {
      out[outOff + i] = gelu(out[outOff + i]);
    }
  }
  return out;
}

function maxPool2x2(inp, ch, H, W) {
  const oH = Math.floor(H / 2);
  const oW = Math.floor(W / 2);
  const out = new Float32Array(ch * oH * oW);
  for (let c = 0; c < ch; c++) {
    const inOff = c * H * W;
    const outOff = c * oH * oW;
    for (let r = 0; r < oH; r++) {
      const r0 = (2 * r) * W;
      const r1 = (2 * r + 1) * W;
      for (let k = 0; k < oW; k++) {
        const c0 = 2 * k;
        const m = Math.max(
          inp[inOff + r0 + c0],
          inp[inOff + r0 + c0 + 1],
          inp[inOff + r1 + c0],
          inp[inOff + r1 + c0 + 1]
        );
        out[outOff + r * oW + k] = m;
      }
    }
  }
  return { data: out, H: oH, W: oW };
}

function sppPool2D(inp, ch, H, W, gridK = 3) {
  const featLen = ch * (2 + gridK * gridK);
  const feat = new Float32Array(featLen);
  const hw = H * W;

  // Global Average Pool (0..ch-1) & Global Max Pool (ch..2*ch-1)
  for (let c = 0; c < ch; c++) {
    const off = c * hw;
    let sum = 0;
    let mx = -1e30;
    for (let i = 0; i < hw; i++) {
      const v = inp[off + i];
      sum += v;
      if (v > mx) mx = v;
    }
    feat[c] = sum / hw;
    feat[ch + c] = mx;
  }

  // PyTorch AdaptiveMaxPool2d((gridK, gridK)) exact index formula:
  // start_i = floor(i * H / K), end_i = ceil((i + 1) * H / K)
  const baseOff = 2 * ch;
  for (let c = 0; c < ch; c++) {
    const inOff = c * hw;
    const outChOff = baseOff + c * gridK * gridK;
    for (let gr = 0; gr < gridK; gr++) {
      const rStart = Math.floor((gr * H) / gridK);
      const rEnd = Math.ceil(((gr + 1) * H) / gridK);
      for (let gc = 0; gc < gridK; gc++) {
        const cStart = Math.floor((gc * W) / gridK);
        const cEnd = Math.ceil(((gc + 1) * W) / gridK);
        let mx = -1e30;
        for (let r = rStart; r < rEnd; r++) {
          for (let k = cStart; k < cEnd; k++) {
            const v = inp[inOff + r * W + k];
            if (v > mx) mx = v;
          }
        }
        feat[outChOff + gr * gridK + gc] = mx;
      }
    }
  }
  return feat;
}

function linear(inp, weight, bias, outDim, applyGelu) {
  const inDim = inp.length;
  const out = new Float32Array(outDim);
  for (let o = 0; o < outDim; o++) {
    let acc = bias[o];
    const wOff = o * inDim;
    for (let i = 0; i < inDim; i++) acc += weight[wOff + i] * inp[i];
    out[o] = applyGelu ? gelu(acc) : acc;
  }
  return out;
}

function softmax(logits) {
  let mx = -1e30;
  for (let i = 0; i < logits.length; i++) if (logits[i] > mx) mx = logits[i];
  const probs = new Float32Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    const e = Math.exp(logits[i] - mx);
    probs[i] = e;
    sum += e;
  }
  for (let i = 0; i < probs.length; i++) probs[i] /= sum;
  return probs;
}

function computeSpatialTopoDescriptors2D(ch0, topoList, hw) {
  const nTopo = topoList.length;
  const out = [];
  // 1. mean
  for (let c = 0; c < nTopo; c++) {
    let s = 0;
    const arr = topoList[c];
    for (let i = 0; i < hw; i++) s += arr[i];
    out.push(s / hw);
  }
  // 2. max
  for (let c = 0; c < nTopo; c++) {
    let mx = -1e30;
    const arr = topoList[c];
    for (let i = 0; i < hw; i++) if (arr[i] > mx) mx = arr[i];
    out.push(mx);
  }
  // 3. ReLU excesses at 0.15, 0.35, 0.55
  for (const thr of [0.15, 0.35, 0.55]) {
    for (let c = 0; c < nTopo; c++) {
      let s = 0;
      const arr = topoList[c];
      for (let i = 0; i < hw; i++) if (arr[i] > thr) s += arr[i] - thr;
      out.push(s / hw);
    }
  }
  // 4. img * topo co-localization
  for (let c = 0; c < nTopo; c++) {
    let s = 0;
    const arr = topoList[c];
    for (let i = 0; i < hw; i++) s += ch0[i] * arr[i];
    out.push(s / hw);
  }
  // 5. pairwise topo_a * topo_b co-localization
  for (let a = 0; a < nTopo; a++) {
    for (let b = a + 1; b < nTopo; b++) {
      let s = 0;
      const arrA = topoList[a];
      const arrB = topoList[b];
      for (let i = 0; i < hw; i++) s += arrA[i] * arrB[i];
      out.push(s / hw);
    }
  }
  return Float32Array.from(out);
}

function layerNorm(inp, weight, bias, eps = 1e-5) {
  const n = inp.length;
  let mean = 0;
  for (let i = 0; i < n; i++) mean += inp[i];
  mean /= n;
  let varSum = 0;
  for (let i = 0; i < n; i++) {
    const d = inp[i] - mean;
    varSum += d * d;
  }
  const invStd = 1.0 / Math.sqrt(varSum / n + eps);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    out[i] = (inp[i] - mean) * invStd * weight[i] + bias[i];
  }
  return out;
}

export function decodeExportedModel(spec) {
  if (!spec) return null;
  const dec = (layer) => ({
    w: b64ToFloat32(layer.w),
    b: b64ToFloat32(layer.b),
    inCh: layer.in_ch,
    outCh: layer.out_ch,
  });
  return {
    inChannels: spec.in_channels,
    numClasses: spec.num_classes,
    sppGrid: spec.spp_grid || 3,
    stemImg: dec(spec.stem_img),
    stemTopo: spec.stem_topo ? dec(spec.stem_topo) : null,
    topoGate: spec.topo_gate ? b64ToFloat32(spec.topo_gate) : null,
    topoHeadLn: spec.topo_head_ln
      ? { w: b64ToFloat32(spec.topo_head_ln.w), b: b64ToFloat32(spec.topo_head_ln.b) }
      : null,
    topoHeadFc1: spec.topo_head_fc1 ? dec(spec.topo_head_fc1) : null,
    topoHeadFc2: spec.topo_head_fc2 ? dec(spec.topo_head_fc2) : null,
    block2: dec(spec.block2),
    block3: dec(spec.block3),
    block4: dec(spec.block4),
    fc1: dec(spec.fc1),
    fc2: dec(spec.fc2),
  };
}

export function predictConvNet2D(model, channelsList, H, W) {
  if (!model) return null;
  const hw = H * W;
  const ch0 = Float32Array.from(channelsList[0]);

  let h = conv3x3Gelu(ch0, 1, H, W, model.stemImg.w, model.stemImg.b, model.stemImg.outCh);

  if (model.stemTopo && model.topoGate && channelsList.length > 1) {
    const nTopo = model.stemTopo.inCh;
    const topoIn = new Float32Array(nTopo * hw);
    for (let c = 0; c < nTopo; c++) {
      const src = channelsList[1 + c];
      for (let i = 0; i < hw; i++) topoIn[c * hw + i] = src[i];
    }
    const hTopo = conv3x3Gelu(
      topoIn,
      nTopo,
      H,
      W,
      model.stemTopo.w,
      model.stemTopo.b,
      model.stemTopo.outCh
    );
    for (let oc = 0; oc < model.stemImg.outCh; oc++) {
      const g = model.topoGate[oc];
      const off = oc * hw;
      for (let i = 0; i < hw; i++) h[off + i] += g * hTopo[off + i];
    }
  }

  const b2 = conv3x3Gelu(h, model.block2.inCh, H, W, model.block2.w, model.block2.b, model.block2.outCh);
  const p1 = maxPool2x2(b2, model.block2.outCh, H, W);

  const b3 = conv3x3Gelu(
    p1.data,
    model.block3.inCh,
    p1.H,
    p1.W,
    model.block3.w,
    model.block3.b,
    model.block3.outCh
  );
  const p2 = maxPool2x2(b3, model.block3.outCh, p1.H, p1.W);

  const b4 = conv3x3Gelu(
    p2.data,
    model.block4.inCh,
    p2.H,
    p2.W,
    model.block4.w,
    model.block4.b,
    model.block4.outCh
  );

  const spp = sppPool2D(b4, model.block4.outCh, p2.H, p2.W, model.sppGrid);
  const hid = linear(spp, model.fc1.w, model.fc1.b, model.fc1.outCh, true);
  const logits = linear(hid, model.fc2.w, model.fc2.b, model.fc2.outCh, false);

  if (model.topoHeadLn && model.topoHeadFc1 && model.topoHeadFc2 && channelsList.length > 1) {
    const rawDesc = computeSpatialTopoDescriptors2D(ch0, channelsList.slice(1), hw);
    const normed = layerNorm(rawDesc, model.topoHeadLn.w, model.topoHeadLn.b);
    const th1 = linear(normed, model.topoHeadFc1.w, model.topoHeadFc1.b, model.topoHeadFc1.outCh, true);
    const tLogits = linear(th1, model.topoHeadFc2.w, model.topoHeadFc2.b, model.topoHeadFc2.outCh, false);
    for (let i = 0; i < logits.length; i++) logits[i] += tLogits[i];
  }
  return softmax(logits);
}
