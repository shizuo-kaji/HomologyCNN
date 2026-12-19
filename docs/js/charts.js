/**
 * High-DPI HTML5 Canvas renderers for 2D/3D feature maps, Persistence Diagrams,
 * Sample-Efficiency Curves, and Per-Class Grouped Bar Charts.
 */

function setupHiDPICanvas(canvas, cssWidth, cssHeight) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
  canvas.width = Math.round(cssWidth * dpr);
  canvas.height = Math.round(cssHeight * dpr);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return ctx;
}

function colormapRGB(t, palette) {
  const x = Math.max(0.0, Math.min(1.0, t));
  if (palette === "gray") {
    const v = Math.round(x * 255);
    return [v, v, v];
  }
  if (palette === "viridis") {
    const r = Math.round(15 + 215 * Math.pow(x, 1.8));
    const g = Math.round(23 + 215 * Math.pow(x, 0.85));
    const b = Math.round(42 + 120 * Math.sin(Math.PI * Math.min(0.85, x)));
    return [r, g, b];
  }
  if (palette === "plasma") {
    const r = Math.round(15 + 240 * Math.pow(x, 1.35));
    const g = Math.round(23 + 210 * Math.pow(x, 0.95));
    const b = Math.round(42 + 213 * Math.sin(Math.PI * Math.min(0.75, 0.15 + 0.85 * x)));
    return [r, g, b];
  }
  const r = Math.round(15 + 240 * Math.min(1.0, x * 1.45));
  const g = Math.round(23 + 195 * Math.pow(x, 1.25));
  const b = Math.round(42 + 140 * Math.pow(x, 2.6));
  return [r, g, b];
}

export function renderGridCanvas(canvas, grid, H, W, palette = "gray", overlay = null) {
  const size = 210;
  const ctx = setupHiDPICanvas(canvas, size, size);
  const cellW = size / W;
  const cellH = size / H;

  for (let r = 0; r < H; r++) {
    for (let c = 0; c < W; c++) {
      const val = grid[r * W + c];
      const [cr, cg, cb] = colormapRGB(val, palette);
      ctx.fillStyle = `rgb(${cr},${cg},${cb})`;
      ctx.fillRect(c * cellW, r * cellH, Math.ceil(cellW + 0.35), Math.ceil(cellH + 0.35));
    }
  }

  if (overlay && overlay.pairs) {
    for (let idx = 0; idx < overlay.pairs.length; idx++) {
      const p = overlay.pairs[idx];
      if (!p.active || p.dim !== 1 || !p.cycleEdges.length) continue;
      const isSel = overlay.selectedIndex === idx;
      ctx.strokeStyle = isSel ? "#facc15" : "#38bdf8";
      ctx.lineWidth = isSel ? 2.8 : 1.55;
      ctx.beginPath();
      for (const [r1, c1, r2, c2] of p.cycleEdges) {
        ctx.moveTo((c1 + 0.5) * cellW, (r1 + 0.5) * cellH);
        ctx.lineTo((c2 + 0.5) * cellW, (r2 + 0.5) * cellH);
      }
      ctx.stroke();

      if (isSel) {
        ctx.fillStyle = "#f97316";
        ctx.beginPath();
        ctx.arc((p.dy + 0.5) * cellW, (p.dx + 0.5) * cellH, 4.2, 0, 2 * Math.PI);
        ctx.fill();
      }
    }
  }
}

export function renderPersistenceDiagram(canvas, phResult, selectedIndex = -1) {
  const W = Math.max(280, Math.round(canvas.clientWidth || 320));
  const H = 280;
  const ctx = setupHiDPICanvas(canvas, W, H);

  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, W, H);

  const pad = { l: 46, r: 18, t: 18, b: 38 };
  const pw = W - pad.l - pad.r;
  const ph = H - pad.t - pad.b;

  const pairs = phResult.pairs.slice(0, 60);
  let minV = -3.0;
  let maxV = 8.0;
  if (pairs.length > 0) {
    minV = Math.min(-0.5, ...pairs.map((p) => p.birth));
    maxV = Math.max(1.0, ...pairs.map((p) => p.death));
  }
  const span = Math.max(1e-3, maxV - minV);
  const lo = minV - 0.08 * span;
  const hi = maxV + 0.1 * span;

  const toX = (v) => pad.l + ((v - lo) / (hi - lo)) * pw;
  const toY = (v) => pad.t + ph - ((v - lo) / (hi - lo)) * ph;

  if (lo < 0 && hi > 0) {
    const x0 = toX(0);
    const y0 = toY(0);
    ctx.fillStyle = "rgba(224, 242, 254, 0.65)";
    ctx.fillRect(pad.l, pad.t, Math.max(0, x0 - pad.l), Math.max(0, y0 - pad.t));
    ctx.strokeStyle = "#cbd5e1";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x0, pad.t);
    ctx.lineTo(x0, pad.t + ph);
    ctx.moveTo(pad.l, y0);
    ctx.lineTo(pad.l + pw, y0);
    ctx.stroke();
  }

  ctx.strokeStyle = "#94a3b8";
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(toX(lo), toY(lo));
  ctx.lineTo(toX(hi), toY(hi));
  ctx.stroke();
  ctx.setLineDash([]);

  ctx.strokeStyle = "#475569";
  ctx.lineWidth = 1.1;
  ctx.strokeRect(pad.l, pad.t, pw, ph);

  ctx.fillStyle = "#475569";
  ctx.font = "11px 'Segoe UI', sans-serif";
  const nTicks = 4;
  for (let i = 0; i <= nTicks; i++) {
    const val = lo + (i / nTicks) * (hi - lo);
    const tx = toX(val);
    const ty = toY(val);
    const lbl = Math.abs(hi - lo) >= 4 ? val.toFixed(1) : val.toFixed(2);
    ctx.textAlign = "center";
    ctx.fillText(lbl, tx, pad.t + ph + 15);
    ctx.textAlign = "right";
    ctx.fillText(lbl, pad.l - 6, ty + 4);
  }

  ctx.textAlign = "center";
  ctx.font = "600 11.5px 'Segoe UI', sans-serif";
  ctx.fillText("Birth (b)", pad.l + pw / 2, H - 6);
  ctx.save();
  ctx.translate(14, pad.t + ph / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText("Death (d)", 0, 0);
  ctx.restore();

  const hitPoints = [];
  for (let i = pairs.length - 1; i >= 0; i--) {
    const p = pairs[i];
    const px = toX(p.birth);
    const py = toY(p.death);
    const isSel = i === selectedIndex;
    const radius = isSel ? 6.5 : p.active ? 4.8 : 3.0;

    ctx.beginPath();
    ctx.arc(px, py, radius, 0, 2 * Math.PI);
    if (!p.active) {
      ctx.fillStyle = "rgba(148, 163, 184, 0.45)";
    } else if (p.dim === 1) {
      ctx.fillStyle = "#0284c7";
    } else {
      ctx.fillStyle = "#16a34a";
    }
    ctx.fill();
    if (isSel || p.active) {
      ctx.strokeStyle = isSel ? "#0f172a" : "#ffffff";
      ctx.lineWidth = isSel ? 2.0 : 1.0;
      ctx.stroke();
    }
    hitPoints.push({ index: i, x: px, y: py });
  }

  ctx.font = "11px 'Segoe UI', sans-serif";
  ctx.textAlign = "left";
  ctx.fillStyle = "#0284c7";
  ctx.fillText("● H1 (Loops)", pad.l + pw - 86, pad.t + ph - 24);
  ctx.fillStyle = "#16a34a";
  ctx.fillText("● H0 (Components)", pad.l + pw - 114, pad.t + ph - 9);

  canvas._hitPoints = hitPoints;
}

export function renderSampleEfficiencyChart(canvas, nValues, methodsDict, selectedNIndex = 0) {
  const W = Math.max(360, Math.round(canvas.clientWidth || 540));
  const H = 300;
  const ctx = setupHiDPICanvas(canvas, W, H);
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, W, H);

  const pad = { l: 50, r: 22, t: 22, b: 42 };
  const pw = W - pad.l - pad.r;
  const ph = H - pad.t - pad.b;

  const specs = [
    ["none", "CNN (Image Only)", "#64748b", [5, 4]],
    ["tda_mlp", "Global PH + MLP", "#d97706", [7, 3, 2, 3]],
    ["signed_distance", "HomologyCNN", "#0284c7", []],
  ];

  let minY = 100;
  for (const [key] of specs) {
    if (!methodsDict[key]) continue;
    for (let i = 0; i < nValues.length; i++) {
      minY = Math.min(minY, methodsDict[key].acc_mean[i] - methodsDict[key].acc_std[i]);
    }
  }
  const yLo = Math.max(0, Math.floor((minY - 6) / 10) * 10);
  const yHi = 102;

  const xAt = (idx) =>
    pad.l + (nValues.length === 1 ? pw / 2 : (idx / (nValues.length - 1)) * pw);
  const yAt = (val) => pad.t + ph - ((val - yLo) / (yHi - yLo)) * ph;

  ctx.font = "11px 'Segoe UI', sans-serif";
  const stepY = yHi - yLo > 60 ? 20 : 10;
  for (let yv = yLo; yv <= 100; yv += stepY) {
    const py = yAt(yv);
    ctx.strokeStyle = "#e2e8f0";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(pad.l, py);
    ctx.lineTo(pad.l + pw, py);
    ctx.stroke();
    ctx.fillStyle = "#475569";
    ctx.textAlign = "right";
    ctx.fillText(`${Math.round(yv)}%`, pad.l - 7, py + 4);
  }

  const selX = xAt(selectedNIndex);
  ctx.strokeStyle = "rgba(2, 132, 199, 0.35)";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(selX, pad.t);
  ctx.lineTo(selX, pad.t + ph);
  ctx.stroke();

  const hitXs = [];
  for (let i = 0; i < nValues.length; i++) {
    const px = xAt(i);
    hitXs.push(px);
    ctx.fillStyle = i === selectedNIndex ? "#0369a1" : "#475569";
    ctx.font = i === selectedNIndex ? "700 11.5px 'Segoe UI', sans-serif" : "11px 'Segoe UI', sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(`n=${nValues[i]}`, px, pad.t + ph + 18);
  }
  ctx.fillStyle = "#334155";
  ctx.font = "600 11.5px 'Segoe UI', sans-serif";
  ctx.fillText("Training samples per class (n)", pad.l + pw / 2, H - 6);

  for (const [key, , color, dash] of specs) {
    const m = methodsDict[key];
    if (!m) continue;
    ctx.fillStyle = color + "20";
    ctx.beginPath();
    for (let i = 0; i < nValues.length; i++) {
      const px = xAt(i);
      const py = yAt(Math.min(100, m.acc_mean[i] + m.acc_std[i]));
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    for (let i = nValues.length - 1; i >= 0; i--) {
      const px = xAt(i);
      const py = yAt(Math.max(yLo, m.acc_mean[i] - m.acc_std[i]));
      ctx.lineTo(px, py);
    }
    ctx.closePath();
    ctx.fill();

    ctx.strokeStyle = color;
    ctx.lineWidth = 2.3;
    ctx.setLineDash(dash);
    ctx.beginPath();
    for (let i = 0; i < nValues.length; i++) {
      const px = xAt(i);
      const py = yAt(m.acc_mean[i]);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.setLineDash([]);

    for (let i = 0; i < nValues.length; i++) {
      const px = xAt(i);
      const py = yAt(m.acc_mean[i]);
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(px, py, i === selectedNIndex ? 5.2 : 3.8, 0, 2 * Math.PI);
      ctx.fill();
    }
  }

  let lx = pad.l + 10;
  const ly = pad.t + ph - 14;
  ctx.font = "600 10.5px 'Segoe UI', sans-serif";
  ctx.textAlign = "left";
  for (const [, label, color] of specs) {
    ctx.fillStyle = color;
    ctx.fillRect(lx, ly - 8, 12, 3);
    ctx.fillStyle = "#1e293b";
    ctx.fillText(label, lx + 16, ly - 3);
    lx += ctx.measureText(label).width + 28;
  }

  canvas._hitXs = hitXs;
}

export function renderGroupedBarChart(canvas, labels, seriesDict, subtitle = "") {
  const W = Math.max(360, Math.round(canvas.clientWidth || 540));
  const H = 300;
  const ctx = setupHiDPICanvas(canvas, W, H);
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, W, H);

  const pad = { l: 46, r: 16, t: 28, b: 48 };
  const pw = W - pad.l - pad.r;
  const ph = H - pad.t - pad.b;

  if (subtitle) {
    ctx.fillStyle = "#334155";
    ctx.font = "600 11.5px 'Segoe UI', sans-serif";
    ctx.textAlign = "left";
    ctx.fillText(subtitle, pad.l, 17);
  }

  for (let yv = 0; yv <= 100; yv += 25) {
    const py = pad.t + ph - (yv / 100) * ph;
    ctx.strokeStyle = "#e2e8f0";
    ctx.beginPath();
    ctx.moveTo(pad.l, py);
    ctx.lineTo(pad.l + pw, py);
    ctx.stroke();
    ctx.fillStyle = "#475569";
    ctx.font = "10.5px 'Segoe UI', sans-serif";
    ctx.textAlign = "right";
    ctx.fillText(`${yv}%`, pad.l - 6, py + 3);
  }

  const specs = [
    ["none", "#94a3b8"],
    ["tda_mlp", "#f59e0b"],
    ["signed_distance", "#0284c7"],
  ];

  const groupW = pw / labels.length;
  const barW = Math.min(18, (groupW * 0.74) / 3);

  for (let i = 0; i < labels.length; i++) {
    const cx = pad.l + (i + 0.5) * groupW;
    for (let s = 0; s < specs.length; s++) {
      const [key, color] = specs[s];
      const val = (seriesDict[key] && seriesDict[key][i]) || 0;
      const bh = (Math.max(0, Math.min(100, val)) / 100) * ph;
      const bx = cx + (s - 1.5) * barW;
      ctx.fillStyle = color;
      ctx.fillRect(bx, pad.t + ph - bh, barW - 1, bh);
    }

    ctx.fillStyle = "#334155";
    ctx.font = "10.5px 'Segoe UI', sans-serif";
    ctx.textAlign = "center";
    const shortLbl = labels[i].split("(")[0].trim();
    ctx.fillText(shortLbl, cx, pad.t + ph + 16);
  }
}
