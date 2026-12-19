import { computeHomology2D } from "./ph2d.js";
import { decodeExportedModel, predictConvNet2D } from "./cnn2d.js";
import { I18N } from "./i18n.js";
import {
  renderGridCanvas,
  renderGroupedBarChart,
  renderPersistenceDiagram,
  renderSampleEfficiencyChart,
} from "./charts.js";

const state = {
  lang: "ja",
  gridH: 40,
  gridW: 40,
  grid: new Float64Array(40 * 40),
  brushMode: "draw",
  isPainting: false,
  filtration: "signed_distance",
  sigma: 1.05,
  minLife: 0.75,
  maxLife: 8.8,
  selectedPairIdx: -1,
  phResult: null,
  presets2d: [],
  presets3d: [],
  selected3dIdx: 1,
  benchmarks: null,
  benchTask: "morphology2d",
  selectedNIdx: 1,
  synthCounter: 1,
  liveModels: null,
};

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function minDistToPolyline(px, py, pts) {
  let best = 1e9;
  for (let i = 0; i < pts.length - 1; i++) {
    const ax = pts[i][0];
    const ay = pts[i][1];
    const bx = pts[i + 1][0];
    const by = pts[i + 1][1];
    const dx = bx - ax;
    const dy = by - ay;
    const len2 = dx * dx + dy * dy + 1e-12;
    let t = ((px - ax) * dx + (py - ay) * dy) / len2;
    t = Math.max(0.0, Math.min(1.0, t));
    const cx = ax + t * dx;
    const cy = ay + t * dy;
    const d2 = (px - cx) * (px - cx) + (py - cy) * (py - cy);
    if (d2 < best) best = d2;
  }
  return Math.sqrt(best);
}

export function generateSynthetic2D(cls, size = 40, seed = 1) {
  const rng = mulberry32(seed);
  const out = new Float64Array(size * size);
  const theta = rng() * 2 * Math.PI;
  const tx = (rng() - 0.5) * 0.2;
  const ty = (rng() - 0.5) * 0.2;
  const a2 = (rng() - 0.5) * 0.14;
  const cosT = Math.cos(theta);
  const sinT = Math.sin(theta);

  const polylines = [];
  let coreCenter = null;

  if (cls === 0) {
    const pts = [];
    for (let i = 0; i <= 48; i++) {
      const t = 0.48 + (i / 48) * (2 * Math.PI - 0.96);
      const r = 0.54 * (1 + a2 * Math.cos(2 * t));
      pts.push([r * Math.cos(t), r * Math.sin(t)]);
    }
    polylines.push(pts);
  } else if (cls === 1) {
    const pts = [];
    for (let i = 0; i <= 56; i++) {
      const t = (i / 56) * 2 * Math.PI;
      const r = 0.42 * (1 + 0.5 * a2 * Math.cos(2 * t));
      pts.push([r * Math.cos(t), r * Math.sin(t)]);
    }
    polylines.push(pts);
  } else if (cls === 2) {
    // Loop + Stem
    const pts = [];
    for (let i = 0; i <= 56; i++) {
      const t = (i / 56) * 2 * Math.PI;
      const r = 0.42 * (1 + 0.5 * a2 * Math.cos(2 * t));
      pts.push([-0.14 + r * Math.cos(t), r * Math.sin(t)]);
    }
    polylines.push(pts);
    polylines.push([
      [0.28, 0.0],
      [0.76, 0.0],
    ]);
  } else if (cls === 3) {
    for (const sign of [-1, 1]) {
      const pts = [];
      for (let i = 0; i <= 44; i++) {
        const t = (i / 44) * 2 * Math.PI;
        const r = 0.32 * (1 + sign * a2 * Math.cos(2 * t));
        pts.push([sign * 0.3 + r * Math.cos(t), r * Math.sin(t)]);
      }
      polylines.push(pts);
    }
  } else if (cls === 4) {
    // Ring + Core
    const pts = [];
    for (let i = 0; i <= 56; i++) {
      const t = (i / 56) * 2 * Math.PI;
      const r = 0.54 * (1 + 0.6 * a2 * Math.cos(2 * t));
      pts.push([r * Math.cos(t), r * Math.sin(t)]);
    }
    polylines.push(pts);
    coreCenter = [0.0, 0.0];
  } else {
    // Three disconnected curved arcs
    for (let k = 0; k < 3; k++) {
      const pts = [];
      const base = k * ((2 * Math.PI) / 3);
      for (let i = 0; i <= 20; i++) {
        const t = base + 0.35 + (i / 20) * ((2 * Math.PI) / 3 - 0.7);
        const r = 0.54 * (1 + a2 * Math.cos(2 * t));
        pts.push([r * Math.cos(t), r * Math.sin(t)]);
      }
      polylines.push(pts);
    }
  }

  let hi = 1e-6;
  for (let r = 0; r < size; r++) {
    const gx = -1 + (2 * r) / (size - 1);
    for (let c = 0; c < size; c++) {
      const gy = -1 + (2 * c) / (size - 1);
      const x = (gx - tx) * cosT + (gy - ty) * sinT;
      const y = -(gx - tx) * sinT + (gy - ty) * cosT;
      let d = 1e9;
      for (const pts of polylines) {
        const dp = minDistToPolyline(x, y, pts);
        if (dp < d) d = dp;
      }
      if (coreCenter) {
        const dc = Math.max(0, Math.hypot(x - coreCenter[0], y - coreCenter[1]) - 0.085);
        if (dc < d) d = dc;
      }
      const noise = (rng() - 0.5) * 0.06;
      const v = Math.max(0, Math.exp(-0.5 * Math.pow(d / 0.082, 2)) + noise);
      out[r * size + c] = v;
      if (v > hi) hi = v;
    }
  }
  for (let i = 0; i < out.length; i++) out[i] = Math.min(1.0, out[i] / hi);
  return out;
}

function applyTranslations() {
  const dict = I18N[state.lang];
  document.querySelectorAll("[data-i18n]").forEach((el) => {
    const key = el.getAttribute("data-i18n");
    if (dict[key]) el.textContent = dict[key];
  });

  const selPreset = document.getElementById("presetSelect");
  if (selPreset && state.presets2d.length) {
    Array.from(selPreset.options).forEach((opt, idx) => {
      const item = state.presets2d[idx];
      if (item) opt.textContent = state.lang === "ja" ? item.title_ja : item.title_en;
    });
  }

  const selSynth = document.getElementById("synthClassSelect");
  if (selSynth && state.liveModels) {
    const names = state.lang === "ja" ? state.liveModels.classesJa : state.liveModels.classesEn;
    Array.from(selSynth.options).forEach((opt, idx) => {
      if (names[idx]) opt.textContent = names[idx];
    });
  }

  const sel3d = document.getElementById("vol3dSelect");
  if (sel3d && state.presets3d.length) {
    Array.from(sel3d.options).forEach((opt, idx) => {
      const item = state.presets3d[idx];
      if (item) opt.textContent = state.lang === "ja" ? item.title_ja : item.title_en;
    });
  }
}

function activePixelPercent(arr) {
  let cnt = 0;
  for (let i = 0; i < arr.length; i++) if (arr[i] > 0.08) cnt++;
  return `${((100 * cnt) / arr.length).toFixed(1)}% px`;
}

function resampleGridBilinear(grid, srcH, srcW, dstSize) {
  if (srcH === dstSize && srcW === dstSize) return grid;
  const out = new Float64Array(dstSize * dstSize);
  for (let r = 0; r < dstSize; r++) {
    const sr = (r * (srcH - 1)) / Math.max(1, dstSize - 1);
    const r0 = Math.floor(sr);
    const r1 = Math.min(srcH - 1, r0 + 1);
    const dr = sr - r0;
    for (let c = 0; c < dstSize; c++) {
      const sc = (c * (srcW - 1)) / Math.max(1, dstSize - 1);
      const c0 = Math.floor(sc);
      const c1 = Math.min(srcW - 1, c0 + 1);
      const dc = sc - c0;
      const v00 = grid[r0 * srcW + c0];
      const v01 = grid[r0 * srcW + c1];
      const v10 = grid[r1 * srcW + c0];
      const v11 = grid[r1 * srcW + c1];
      out[r * dstSize + c] =
        (1 - dr) * ((1 - dc) * v00 + dc * v01) + dr * ((1 - dc) * v10 + dc * v11);
    }
  }
  return out;
}

function renderPredictionBars(containerId, probs, classNames, accentColor) {
  const el = document.getElementById(containerId);
  if (!el || !probs) return;
  let bestIdx = 0;
  for (let i = 1; i < probs.length; i++) if (probs[i] > probs[bestIdx]) bestIdx = i;

  let html = "";
  for (let i = 0; i < probs.length; i++) {
    const pct = (100 * probs[i]).toFixed(1);
    const isTop = i === bestIdx;
    const barCol = isTop ? accentColor : "#94a3b8";
    const weightStyle = isTop ? "font-weight:700; color:#0f172a;" : "color:#475569;";
    const shortName = classNames[i].split("(")[0].trim();
    html += `
      <div class="pred-row" style="${weightStyle}">
        <span style="white-space:nowrap; overflow:hidden; text-overflow:ellipsis;">${shortName}</span>
        <div class="pred-bar-track">
          <div class="pred-bar-fill" style="width:${pct}%; background:${barCol};"></div>
        </div>
        <span style="text-align:right;">${pct}%</span>
      </div>
    `;
  }
  el.innerHTML = html;
}

function updateLivePredictions(res) {
  if (!state.liveModels) return;
  const S = state.liveModels.gridSize;
  let gIn = state.grid;
  let phForNet = res;
  if (state.gridH !== S || state.gridW !== S || state.filtration !== "signed_distance") {
    gIn = resampleGridBilinear(state.grid, state.gridH, state.gridW, S);
    phForNet = computeHomology2D(gIn, S, S, {
      filtration: "signed_distance",
      sigma: 1.05,
      minLife: 0.75,
      maxLife: Math.max(2.5, 0.22 * S),
    });
  }

  const probsCnn = predictConvNet2D(state.liveModels.cnn, [gIn], S, S);
  const probsHom = predictConvNet2D(
    state.liveModels.hom,
    [gIn, phForNet.h0Map, phForNet.h1Map, phForNet.interiorMap],
    S,
    S
  );
  const classNames = state.lang === "ja" ? state.liveModels.classesJa : state.liveModels.classesEn;
  renderPredictionBars("predBarsCnn", probsCnn, classNames, "#475569");
  renderPredictionBars("predBarsHom", probsHom, classNames, "#0284c7");
}

function recomputeAndRender2D() {
  const res = computeHomology2D(state.grid, state.gridH, state.gridW, {
    filtration: state.filtration,
    sigma: state.sigma,
    minLife: state.minLife,
    maxLife: state.maxLife,
  });
  state.phResult = res;

  renderGridCanvas(document.getElementById("canvasInput"), state.grid, state.gridH, state.gridW, "gray", {
    pairs: res.pairs,
    selectedIndex: state.selectedPairIdx,
  });
  renderGridCanvas(document.getElementById("canvasH0"), res.h0Map, state.gridH, state.gridW, "viridis");
  renderGridCanvas(document.getElementById("canvasH1"), res.h1Map, state.gridH, state.gridW, "plasma");
  renderGridCanvas(document.getElementById("canvasInt"), res.interiorMap, state.gridH, state.gridW, "inferno");

  const activeH1 = res.pairs.filter((p) => p.active && p.dim === 1).length;
  const activeH0 = res.pairs.filter((p) => p.active && p.dim === 0).length;
  document.getElementById("statInput").textContent = `H1:${activeH1} | H0:${activeH0}`;
  document.getElementById("statH0").textContent = activePixelPercent(res.h0Map);
  document.getElementById("statH1").textContent = activePixelPercent(res.h1Map);
  document.getElementById("statInt").textContent = activePixelPercent(res.interiorMap);

  updateLivePredictions(res);
  renderPersistenceDiagram(document.getElementById("canvasPD"), res, state.selectedPairIdx);
  renderPairsTable(res.pairs);
}

function renderPairsTable(pairs) {
  const tbody = document.getElementById("pairsTableBody");
  tbody.innerHTML = "";
  const activePairs = pairs
    .map((p, idx) => ({ p, idx }))
    .filter(({ p }) => p.active)
    .slice(0, 10);

  if (activePairs.length === 0) {
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 5;
    td.className = "muted";
    td.textContent =
      state.lang === "ja"
        ? "ゼロを跨ぐ持続区間はありません（単一の開いた曲線など）"
        : "No zero-straddling persistence intervals detected (e.g., single open curve)";
    tr.appendChild(td);
    tbody.appendChild(tr);
    return;
  }

  for (const { p, idx } of activePairs) {
    const tr = document.createElement("tr");
    tr.className = "clickable-row" + (idx === state.selectedPairIdx ? " selected" : "");
    tr.innerHTML = `
      <td><strong>H<sub>${p.dim}</sub></strong></td>
      <td>${p.birth.toFixed(2)}</td>
      <td>${p.death.toFixed(2)}</td>
      <td>${p.life.toFixed(2)}</td>
      <td>${p.weight.toFixed(2)}</td>
    `;
    tr.addEventListener("click", () => {
      state.selectedPairIdx = state.selectedPairIdx === idx ? -1 : idx;
      recomputeAndRender2D();
    });
    tbody.appendChild(tr);
  }
}

function load2DGridArray(mat2d) {
  const H = mat2d.length;
  const W = mat2d[0].length;
  state.gridH = H;
  state.gridW = W;
  state.grid = new Float64Array(H * W);
  let lo = Infinity;
  let hi = -Infinity;
  for (let r = 0; r < H; r++) {
    for (let c = 0; c < W; c++) {
      const v = Number(mat2d[r][c]) || 0;
      if (v < lo) lo = v;
      if (v > hi) hi = v;
      state.grid[r * W + c] = v;
    }
  }
  if (hi - lo > 1e-9) {
    for (let i = 0; i < state.grid.length; i++) {
      state.grid[i] = (state.grid[i] - lo) / (hi - lo);
    }
  }
  state.selectedPairIdx = -1;
  recomputeAndRender2D();
}

function paintAtPointer(ev) {
  const canvas = document.getElementById("canvasInput");
  const rect = canvas.getBoundingClientRect();
  const nx = Math.max(0, Math.min(0.999, (ev.clientX - rect.left) / rect.width));
  const ny = Math.max(0, Math.min(0.999, (ev.clientY - rect.top) / rect.height));
  const cc = nx * state.gridW;
  const cr = ny * state.gridH;
  const radius = Math.max(1.4, state.gridW * 0.048);

  for (let r = 0; r < state.gridH; r++) {
    for (let c = 0; c < state.gridW; c++) {
      const d = Math.hypot(r + 0.5 - cr, c + 0.5 - cc);
      if (d <= radius * 1.4) {
        const w = Math.exp(-0.5 * Math.pow(d / (radius * 0.65), 2));
        const idx = r * state.gridW + c;
        if (state.brushMode === "draw") {
          state.grid[idx] = Math.min(1.0, Math.max(state.grid[idx], w));
        } else {
          state.grid[idx] = Math.max(0.0, state.grid[idx] * (1.0 - w));
        }
      }
    }
  }
  recomputeAndRender2D();
}

function handleLocalFile(file) {
  if (!file) return;
  const name = file.name.toLowerCase();
  if (name.endsWith(".csv") || name.endsWith(".txt")) {
    const reader = new FileReader();
    reader.onload = () => {
      const lines = String(reader.result)
        .trim()
        .split(/\r?\n/)
        .filter((line) => line.trim() && !line.trim().startsWith("#"));
      const rows = lines.map((line) => line.trim().split(/[,\s;]+/).map(Number));
      if (rows.length >= 4 && rows[0].length >= 4) {
        load2DGridArray(rows.slice(0, 64).map((r) => r.slice(0, 64)));
      }
    };
    reader.readAsText(file);
    return;
  }

  const reader = new FileReader();
  reader.onload = () => {
    const img = new Image();
    img.onload = () => {
      const target = 40;
      const off = document.createElement("canvas");
      off.width = target;
      off.height = target;
      const ctx = off.getContext("2d");
      ctx.fillStyle = "#000000";
      ctx.fillRect(0, 0, target, target);
      ctx.drawImage(img, 0, 0, target, target);
      const data = ctx.getImageData(0, 0, target, target).data;
      const mat = [];
      let sumCorner = 0;
      for (let r = 0; r < target; r++) {
        const row = [];
        for (let c = 0; c < target; c++) {
          const k = (r * target + c) * 4;
          const lum = (0.299 * data[k] + 0.587 * data[k + 1] + 0.114 * data[k + 2]) / 255.0;
          row.push(lum);
          if ((r === 0 || r === target - 1) && (c === 0 || c === target - 1)) sumCorner += lum;
        }
        mat.push(row);
      }
      if (sumCorner / 4 > 0.65) {
        for (let r = 0; r < target; r++) {
          for (let c = 0; c < target; c++) mat[r][c] = 1.0 - mat[r][c];
        }
      }
      load2DGridArray(mat);
    };
    img.src = String(reader.result);
  };
  reader.readAsDataURL(file);
}

function renderBenchmarksTab() {
  const bm = state.benchmarks;
  if (!bm) return;

  let nValues;
  let methodsDict;
  let detailLabels = [];
  let detailSeries = null;
  let detailSubtitle = "";

  if (state.benchTask === "morphology2d") {
    nValues = bm.morphology2d.n_values;
    methodsDict = bm.morphology2d.methods;
    detailLabels = ["Arc", "Loop", "Loop+Stem", "2-Loop", "Ring+Core", "3-Arc"];
    detailSeries = bm.morphology2d.per_class_n5;
    detailSubtitle =
      state.lang === "ja"
        ? "代表スライス (n=5) クラス別テスト正解率 (%)"
        : "Representative Slice (n=5): Per-Class Accuracy (%)";
  } else if (state.benchTask === "mnist_ood") {
    nValues = bm.mnist2d.n_values;
    methodsDict = bm.mnist2d.perturbed_methods;
    detailLabels = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"];
    detailSeries = bm.mnist2d.per_digit_n5_perturbed;
    detailSubtitle =
      state.lang === "ja"
        ? "代表スライス (直立 n=5 学習 → 回転・移動テスト) 数字別正解率 (%)"
        : "Representative Slice (Upright n=5 -> Rotated/Shifted): Per-Digit Acc (%)";
  } else if (state.benchTask === "mnist_clean") {
    nValues = bm.mnist2d.n_values;
    methodsDict = bm.mnist2d.clean_methods;
    detailLabels = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"];
    detailSeries = bm.mnist2d.per_digit_n2_clean;
    detailSubtitle =
      state.lang === "ja"
        ? "代表スライス (標準テスト n=2) 数字別正解率 (%)"
        : "Representative Slice (Standard Test, n=2): Per-Digit Acc (%)";
  } else {
    nValues = bm.volumes3d.n_values;
    methodsDict = bm.volumes3d.methods;
    detailLabels = ["Ellipsoid", "Sph-Shell", "Box-Shell", "Torus", "2-Torus"];
    detailSeries = bm.volumes3d.per_class_n2;
    detailSubtitle =
      state.lang === "ja"
        ? "代表スライス (SO(3) 回転テスト n=2) 3D 立体クラス別正解率 (%)"
        : "Representative Slice (SO(3) Rotation, n=2): Per-Class 3D Solid Acc (%)";
  }

  const idx = Math.min(state.selectedNIdx, nValues.length - 1);
  state.selectedNIdx = idx;

  const btnWrap = document.getElementById("nScrubButtons");
  btnWrap.innerHTML = "";
  nValues.forEach((nv, i) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "btn" + (i === idx ? " active" : "");
    b.textContent = `n = ${nv}`;
    b.addEventListener("click", () => {
      state.selectedNIdx = i;
      renderBenchmarksTab();
    });
    btnWrap.appendChild(b);
  });

  const baseAcc = methodsDict.none.acc_mean[idx];
  const baseStd = methodsDict.none.acc_std[idx];
  const tdaAcc = methodsDict.tda_mlp.acc_mean[idx];
  const tdaStd = methodsDict.tda_mlp.acc_std[idx];
  const homAcc = methodsDict.signed_distance.acc_mean[idx];
  const homStd = methodsDict.signed_distance.acc_std[idx];
  const delta = homAcc - baseAcc;

  document.getElementById("kpiBaseVal").textContent = `${baseAcc.toFixed(1)}% ± ${baseStd.toFixed(1)}%`;
  document.getElementById("kpiTdaVal").textContent = `${tdaAcc.toFixed(1)}% ± ${tdaStd.toFixed(1)}%`;
  document.getElementById("kpiHomVal").textContent = `${homAcc.toFixed(1)}% ± ${homStd.toFixed(1)}%`;
  document.getElementById("kpiGainVal").textContent = `${delta >= 0 ? "+" : ""}${delta.toFixed(1)} pt`;

  renderSampleEfficiencyChart(document.getElementById("canvasBenchCurve"), nValues, methodsDict, idx);
  if (detailSeries) {
    renderGroupedBarChart(document.getElementById("canvasBenchDetail"), detailLabels, detailSeries, detailSubtitle);
  }
}

function render3DTab() {
  if (!state.presets3d.length) return;
  const item = state.presets3d[state.selected3dIdx] || state.presets3d[0];
  const S = item.size;
  const flat = (mat) => Float64Array.from(mat.flat());

  renderGridCanvas(document.getElementById("canvas3dSlice"), flat(item.mid_input), S, S, "gray");
  renderGridCanvas(document.getElementById("canvas3dH1"), flat(item.mip_h1), S, S, "plasma");
  renderGridCanvas(document.getElementById("canvas3dH2"), flat(item.mip_h2), S, S, "inferno");
  renderGridCanvas(document.getElementById("canvas3dInt"), flat(item.mip_interior), S, S, "viridis");
}

async function initData() {
  try {
    const resM = await fetch("./data/live_models_2d.json");
    if (resM.ok) {
      const mjson = await resM.json();
      state.liveModels = {
        gridSize: mjson.grid_size || 40,
        classesEn: mjson.classes_en,
        classesJa: mjson.classes_ja,
        cnn: decodeExportedModel(mjson.cnn),
        hom: decodeExportedModel(mjson.homology_cnn),
      };
    }
  } catch (_e) {
    // Optional live weights
  }

  try {
    const resP = await fetch("./data/demo_presets.json");
    if (resP.ok) {
      const data = await resP.json();
      state.presets2d = data.presets_2d || [];
      state.presets3d = data.presets_3d || [];
    }
  } catch (_e) {
    // Procedural fallback
  }

  applyTranslations();

  const selPreset = document.getElementById("presetSelect");
  selPreset.innerHTML = "";
  if (state.presets2d.length > 0) {
    state.presets2d.forEach((p, idx) => {
      const opt = document.createElement("option");
      opt.value = String(idx);
      opt.textContent = state.lang === "ja" ? p.title_ja : p.title_en;
      selPreset.appendChild(opt);
    });
    // Start with Nested Island (morph_3) or Open Arc (morph_0) so live CNN vs HomologyCNN is immediately clear
    const initIdx = 0;
    selPreset.value = String(initIdx);
    load2DGridArray(state.presets2d[initIdx].grid);
  } else {
    state.grid = generateSynthetic2D(0, 40, 7);
    recomputeAndRender2D();
  }

  const sel3d = document.getElementById("vol3dSelect");
  sel3d.innerHTML = "";
  state.presets3d.forEach((p, idx) => {
    const opt = document.createElement("option");
    opt.value = String(idx);
    opt.textContent = state.lang === "ja" ? p.title_ja : p.title_en;
    sel3d.appendChild(opt);
  });
  if (state.presets3d.length > 1) {
    sel3d.value = "1";
    state.selected3dIdx = 1;
  }
  render3DTab();

  try {
    const resB = await fetch("./data/benchmark_results.json");
    if (resB.ok) {
      state.benchmarks = await resB.json();
      renderBenchmarksTab();
    }
  } catch (_e) {
    // Handled gracefully
  }
}

function bindEvents() {
  document.getElementById("langToggleBtn").addEventListener("click", () => {
    state.lang = state.lang === "ja" ? "en" : "ja";
    applyTranslations();
    recomputeAndRender2D();
    renderBenchmarksTab();
  });

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      const target = document.getElementById(btn.getAttribute("data-tab"));
      if (target) target.classList.add("active");
      if (btn.getAttribute("data-tab") === "panelBench") renderBenchmarksTab();
      if (btn.getAttribute("data-tab") === "panel3d") render3DTab();
    });
  });

  document.getElementById("presetSelect").addEventListener("change", (ev) => {
    const idx = Number(ev.target.value);
    if (state.presets2d[idx]) load2DGridArray(state.presets2d[idx].grid);
  });

  document.getElementById("btnGenerateSynth").addEventListener("click", () => {
    const cls = Number(document.getElementById("synthClassSelect").value);
    state.synthCounter += 17;
    state.gridH = 40;
    state.gridW = 40;
    state.grid = generateSynthetic2D(cls, 40, state.synthCounter);
    state.selectedPairIdx = -1;
    recomputeAndRender2D();
  });

  const btnDraw = document.getElementById("btnBrushDraw");
  const btnErase = document.getElementById("btnBrushErase");
  btnDraw.addEventListener("click", () => {
    state.brushMode = "draw";
    btnDraw.classList.add("active");
    btnErase.classList.remove("active");
  });
  btnErase.addEventListener("click", () => {
    state.brushMode = "erase";
    btnErase.classList.add("active");
    btnDraw.classList.remove("active");
  });
  document.getElementById("btnBrushClear").addEventListener("click", () => {
    state.grid.fill(0);
    state.selectedPairIdx = -1;
    recomputeAndRender2D();
  });

  const cIn = document.getElementById("canvasInput");
  cIn.addEventListener("pointerdown", (ev) => {
    state.isPainting = true;
    cIn.setPointerCapture(ev.pointerId);
    paintAtPointer(ev);
  });
  cIn.addEventListener("pointermove", (ev) => {
    if (state.isPainting) paintAtPointer(ev);
  });
  cIn.addEventListener("pointerup", () => {
    state.isPainting = false;
  });

  document.getElementById("filtrationSelect").addEventListener("change", (ev) => {
    state.filtration = ev.target.value;
    if (state.filtration === "grayscale") {
      state.minLife = 0.08;
      state.maxLife = 0.55;
    } else {
      state.minLife = 0.75;
      state.maxLife = 8.8;
    }
    document.getElementById("sliderMinLife").value = String(state.minLife);
    document.getElementById("valMinLife").textContent = state.minLife.toFixed(2);
    document.getElementById("sliderMaxLife").value = String(state.maxLife);
    document.getElementById("valMaxLife").textContent = state.maxLife.toFixed(1);
    recomputeAndRender2D();
  });

  document.getElementById("sliderSigma").addEventListener("input", (ev) => {
    state.sigma = Number(ev.target.value);
    document.getElementById("valSigma").textContent = state.sigma.toFixed(2);
    recomputeAndRender2D();
  });

  document.getElementById("sliderMinLife").addEventListener("input", (ev) => {
    state.minLife = Number(ev.target.value);
    document.getElementById("valMinLife").textContent = state.minLife.toFixed(2);
    recomputeAndRender2D();
  });

  document.getElementById("sliderMaxLife").addEventListener("input", (ev) => {
    state.maxLife = Number(ev.target.value);
    document.getElementById("valMaxLife").textContent = state.maxLife.toFixed(1);
    recomputeAndRender2D();
  });

  const pdCanvas = document.getElementById("canvasPD");
  pdCanvas.addEventListener("click", (ev) => {
    const rect = pdCanvas.getBoundingClientRect();
    const x = ev.clientX - rect.left;
    const y = ev.clientY - rect.top;
    const pts = pdCanvas._hitPoints || [];
    let bestIdx = -1;
    let bestD = 14;
    for (const pt of pts) {
      const d = Math.hypot(pt.x - x, pt.y - y);
      if (d < bestD) {
        bestD = d;
        bestIdx = pt.index;
      }
    }
    state.selectedPairIdx = bestIdx === state.selectedPairIdx ? -1 : bestIdx;
    recomputeAndRender2D();
  });

  const dz = document.getElementById("fileDropzone");
  const fileIn = document.getElementById("localFileInput");
  dz.addEventListener("click", () => fileIn.click());
  fileIn.addEventListener("change", (ev) => {
    if (ev.target.files?.[0]) handleLocalFile(ev.target.files[0]);
  });
  dz.addEventListener("dragover", (ev) => {
    ev.preventDefault();
    dz.classList.add("dragover");
  });
  dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
  dz.addEventListener("drop", (ev) => {
    ev.preventDefault();
    dz.classList.remove("dragover");
    if (ev.dataTransfer?.files?.[0]) handleLocalFile(ev.dataTransfer.files[0]);
  });

  document.getElementById("benchTaskSelect").addEventListener("change", (ev) => {
    state.benchTask = ev.target.value;
    state.selectedNIdx = 1;
    renderBenchmarksTab();
  });

  const curveCanvas = document.getElementById("canvasBenchCurve");
  curveCanvas.addEventListener("click", (ev) => {
    const xs = curveCanvas._hitXs || [];
    if (!xs.length) return;
    const rect = curveCanvas.getBoundingClientRect();
    const x = ev.clientX - rect.left;
    let bestI = 0;
    let bestD = Infinity;
    xs.forEach((px, i) => {
      const d = Math.abs(px - x);
      if (d < bestD) {
        bestD = d;
        bestI = i;
      }
    });
    state.selectedNIdx = bestI;
    renderBenchmarksTab();
  });

  document.getElementById("vol3dSelect").addEventListener("change", (ev) => {
    state.selected3dIdx = Number(ev.target.value);
    render3DTab();
  });

  window.addEventListener("resize", () => {
    if (state.phResult) renderPersistenceDiagram(document.getElementById("canvasPD"), state.phResult, state.selectedPairIdx);
    if (state.benchmarks) renderBenchmarksTab();
  });
}

window.addEventListener("DOMContentLoaded", async () => {
  bindEvents();
  await initData();
  if (window.renderMathInElement) {
    window.renderMathInElement(document.body, {
      delimiters: [
        { left: "$$", right: "$$", display: true },
        { left: "\\(", right: "\\)", display: false },
      ],
      throwOnError: false,
    });
  }
});
