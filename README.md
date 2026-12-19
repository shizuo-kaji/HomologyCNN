# HomologyCNN: Homology-Assisted Convolutional Neural Networks for 2D & 3D Image Classification

> **Interactive Web Demo (GitHub Pages):** [**https://shizuo-kaji.github.io/HomologyCNN/**](https://shizuo-kaji.github.io/HomologyCNN/)
>
> Try 2D cubical persistent homology, $\mathbb{F}_2$ representative cycles, and live in-browser `CNN` vs. `HomologyCNN` classification directly in your browser (with interactive canvas drawing, local image/CSV upload, 3D volumetric tunnel/cavity views, and English / Japanese toggle).

---

## Motivation: Why Combine CNNs with Spatial Persistent Homology?

Convolutional Neural Networks (CNNs) build representations from small local receptive fields ($3 \times 3$ or $3 \times 3 \times 3$ kernels). While effective at capturing local edges, corners, and textures, purely local convolutions struggle—especially from few training examples or under rotations and shifts—to recognize **non-local topological structure**, such as:

- whether a curved contour closes into a loop ($\beta_1 = 1$) or leaves a small gap ($\beta_1 = 0$),
- whether strokes form one connected object ($\beta_0 = 1$) or separate islands ($\beta_0 > 1$),
- whether a 3D volume is solid ($\beta_2 = 0$), contains a through-tunnel ($\beta_1 \ge 1$), or encloses an internal hollow cavity invisible from its outer surface ($\beta_2 \ge 1$).

Conversely, standard **Topological Data Analysis (TDA)** summaries—such as persistence diagrams, barcodes, or global Betti vectors—discard spatial coordinates and local geometry. A global persistence diagram alone cannot distinguish handwritten digits `'0'`, `'6'`, and `'9'` (all of which have $\beta_0 = 1, \beta_1 = 1$), nor can it separate a smooth ring from a ring with an attached stem.

**HomologyCNN** bridges both worlds by transforming persistent homology into **Homology Images**: multi-channel spatial feature maps of the exact same grid dimensions as the input 2D image or 3D volume, where persistent components, representative cycles, and enclosed interiors are painted back onto the pixel/voxel lattice and processed jointly with the input image by a 2D or 3D ConvNet.

![HomologyCNN Architecture Overview](docs/assets/scheme.svg)

---

## How Homology Images Are Constructed

Given a 2D grayscale image $I \in [0, 1]^{H \times W}$ or 3D volume $V \in [0, 1]^{D \times H \times W}$, HomologyCNN constructs aligned topological channels in three steps:

1. **Filtration Construction:**
   - *Signed-Distance Filtration (shapes & volumes):* Using an automatic Otsu threshold $\tau$ to define the foreground $F = \{x \in \Omega : I(x) \ge \tau\}$, we compute the outward signed Euclidean distance
     $$\phi(x) = \mathrm{EDT}(\Omega \setminus F)(x) - \mathrm{EDT}(F)(x), \qquad F = \{x \in \Omega : \phi(x) \le 0\}.$$
     Under sublevel filtration $\{\phi \le t\}$, topological features of the foreground $F$ correspond to persistence intervals $(b_i, d_i)$ that straddle zero ($b_i \le \tau_{\mathrm{gap}},\, d_i > 0$), naturally measuring stroke thickness, inter-component gaps, hole radii, and 3D cavity radii.
   - *Direct Grayscale Filtration (textures & porous media):* Sublevel ($I$) and superlevel ($1 - I$) filtrations operate directly on pixel intensities without thresholding, capturing multi-contrast pores and ridges.

2. **Cubical Persistent Homology & $\mathbb{F}_2$ Representative Cycles:**
   Using [Cubical Ripser (`cripser`)](https://github.com/shizuo-kaji/CubicalRipser_3dim), we extract persistence intervals $(b_i, d_i)$ together with $\mathbb{F}_2$ cubical representative cycles (`representatives=True`):
   - **$H_0$ (Connected Components):** Symmetric Voronoi isolation basins highlighting separated foreground components by the gap distance at which they merge (zero everywhere when the object is connected).
   - **$H_1$ (1-Cycles — Loops & 3D Tunnels):** Representative 1-cycle edge loops weighted by normalized persistence $w_i = \min(d_i - b_i, L_{\max}) / L_{\max}$.
   - **$H_2$ (2-Cycles — 3D Enclosed Cavities):** Representative 2-cycle surface shells wrapping internal 3D voids.
   - **Enclosed Interiors:** Bounded hole and cavity basins matched via death locations, enabling every convolutional patch inside or along a hole/void to read its global topological scale.

3. **Max-Gaussian Tubular Envelope & Residual ConvNet Fusion:**
   Each sparse cubical cycle map $f$ is smoothed into a bounded tubular neighborhood via the separable parabolic max-Gaussian envelope
   $$E_\sigma(f)(x) = \max_{y \in \Omega}\, f(y)\exp\!\Bigl(-\frac{\|x - y\|^2}{2\sigma^2}\Bigr) \in [0, 1],$$
   which preserves exact peak persistence weights without additive oversaturation in 2D or 3D. Inside `HomologyConvNet`, a residual topological stem fuses image and homology streams ($\mathbf{h}_1 = \Phi_{\mathrm{img}}(I) + \boldsymbol{\alpha} \odot \Phi_{\mathrm{topo}}(T)$), paired with Spatial Pyramid Pooling and $SE(d)$-invariant spatial co-localization descriptors.

![Multi-Channel Spatial Homology Representation](docs/assets/fig_homology_channels.png)

---

## Experiments: Image-Only CNN vs. Non-Spatial PH vs. HomologyCNN

To illustrate why **both** local convolutional geometry and **spatially localized** persistent homology are needed, we compare three models sharing identical training splits, optimizers (`AdamW` + cosine annealing), and random seeds (8 independent trials per point):

- **CNN (Image Only):** Standard 2D/3D ConvNet operating only on raw pixel/voxel intensities (`1` channel).
- **Global PH + MLP (Non-Spatial):** Classifier operating purely on coordinate-free persistence statistics and lifespan histograms without spatial feature maps.
- **HomologyCNN:** 2D/3D ConvNet operating on the input stacked with spatial homology maps (`4` channels in 2D, `5` channels in 3D).

![Sample-Efficiency Comparison Across 2D and 3D Tasks](docs/assets/fig_benchmark_overview.png)

### 1. 2D Spatial-Topological Patterns (6 Classes, $48 \times 48$)

Six randomly rotated, shifted, harmonically deformed noisy shape classes with matched local stroke width: *Open Arc* ($\beta_0=1,\beta_1=0$), *Circular Loop* ($\beta_0=1,\beta_1=1$), *Loop + Stem* ($\beta_0=1,\beta_1=1$), *Double Loop* ($\beta_0=1,\beta_1=2$), *Ring + Core* ($\beta_0=2,\beta_1=1$), and *Broken 3-Arc* ($\beta_0=3,\beta_1=0$).

- Because *Circular Loop* and *Loop + Stem* are topologically homeomorphic with matching hole radius, **Global PH + MLP** hits an asymptotic ceiling near $\sim 82\%$ regardless of sample size.
- Because *Open Arc*, *Circular Loop*, and *Broken 3-Arc* share identical local curved patches, **CNN (Image Only)** requires many more examples to learn global closure.
- **HomologyCNN** combines global loop/component detection with local stem detection, surpassing both baselines.

| Training Samples / Class ($n$) | CNN (`Image Only`) | Global PH + MLP (`Non-Spatial`) | **HomologyCNN (`Spatial Maps`)** |
| :---: | :---: | :---: | :---: |
| **$n = 2$** | $51.31 \pm 6.86\%$ | $80.88 \pm 1.26\%$ | **$75.31 \pm 5.00\%$** ($+24.00\text{ pt}$ vs. CNN) |
| **$n = 5$** | $68.12 \pm 2.84\%$ | $81.77 \pm 0.62\%$ | **$82.02 \pm 4.24\%$** ($+13.90\text{ pt}$ vs. CNN) |
| **$n = 10$** | $82.77 \pm 4.22\%$ | $81.79 \pm 1.14\%$ | **$95.19 \pm 1.73\%$** ($+12.42\text{ pt}$ vs. CNN) |
| **$n = 20$** | $93.19 \pm 2.13\%$ | $82.10 \pm 0.56\%$ | **$97.79 \pm 0.73\%$** ($+15.69\text{ pt}$ vs. Global PH) |

### 2. Few-Shot & Geometrically Perturbed 2D MNIST (10 Classes, $36 \times 36$)

Models are trained on $n \in \{1, 2, 5, 10\}$ upright handwritten digits per class and evaluated on both the standard MNIST test set and an out-of-distribution rotated ($\pm 26^\circ$) and shifted ($\pm 2.5\text{ px}$) test set. Non-spatial PH alone reaches only $\sim 31\%$ because multiple digits share the same Betti numbers (`0, 6, 9` have $\beta_1=1$; `1, 2, 3, 5, 7` have $\beta_1=0$), whereas Spatial Pyramid Pooling over Homology Images distinguishes upper loops (`9`), central loops (`0`), lower loops (`6`), and double loops (`8`).

![2D MNIST Few-Shot and Per-Digit Analysis](docs/assets/fig_mnist_analysis.png)

| Samples / Class ($n$) | Evaluation Test Set | CNN (`Image Only`) | Global PH + MLP | **HomologyCNN** | Gain vs. CNN |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **$n = 1$** (10 imgs) | Standard Test | $47.60 \pm 7.08\%$ | $24.86 \pm 3.56\%$ | **$54.99 \pm 5.07\%$** | **$+7.39\text{ pt}$** |
| **$n = 1$** (10 imgs) | Rotated + Shifted | $40.61 \pm 5.99\%$ | $24.84 \pm 3.31\%$ | **$48.02 \pm 4.74\%$** | **$+7.41\text{ pt}$** |
| **$n = 2$** (20 imgs) | Standard Test | $63.82 \pm 5.84\%$ | $27.53 \pm 1.48\%$ | **$70.08 \pm 5.67\%$** | **$+6.26\text{ pt}$** |
| **$n = 2$** (20 imgs) | Rotated + Shifted | $54.67 \pm 4.92\%$ | $27.76 \pm 1.54\%$ | **$61.77 \pm 5.30\%$** | **$+7.10\text{ pt}$** |
| **$n = 5$** (50 imgs) | Rotated + Shifted | $72.59 \pm 2.73\%$ | $30.20 \pm 3.10\%$ | **$76.99 \pm 3.29\%$** | **$+4.40\text{ pt}$** |
| **$n = 10$** (100 imgs) | Rotated + Shifted | $78.11 \pm 2.72\%$ | $31.24 \pm 1.47\%$ | **$82.24 \pm 1.69\%$** | **$+4.13\text{ pt}$** |

### 3. 3D Volumetric Solids under Arbitrary $SO(3)$ Rotations (5 Classes, $24^3$, `Conv3d`)

Five noisy 3D volumetric classes under uniform random 3D rotations in $SO(3)$ and scale jitter: *Solid Ellipsoid* ($\beta_1=0,\beta_2=0$), *Spherical Shell* ($\beta_1=0,\beta_2=1$), *Cubic Box Shell* ($\beta_1=0,\beta_2=1$), *Solid Torus* ($\beta_1=1,\beta_2=0$), and *Double Torus* ($\beta_1=2,\beta_2=0$). In 3D, $H_1$ representative cycles trace through-tunnels while $H_2$ representative shells detect enclosed cavities invisible from exterior silhouettes, and 3D convolutional filters distinguish curved spherical shells from flat-faced cubic shells.

![3D Volumetric Homology Projections and 2D Confusion Matrices](docs/assets/fig_3d_and_confusion.png)

| Training Volumes / Class ($n$) | 3D CNN (`Image Only`) | Global PH + MLP | **3D HomologyCNN** |
| :---: | :---: | :---: | :---: |
| **$n = 1$** | $58.04 \pm 6.67\%$ | $70.83 \pm 8.03\%$ | **$63.08 \pm 3.38\%$** ($+5.04\text{ pt}$ vs. 3D CNN) |
| **$n = 2$** | $67.62 \pm 3.03\%$ | $78.33 \pm 3.70\%$ | **$71.62 \pm 2.41\%$** ($+4.00\text{ pt}$ vs. 3D CNN) |
| **$n = 4$** | $75.21 \pm 2.09\%$ | $79.83 \pm 2.51\%$ | **$77.71 \pm 2.88\%$** ($+2.50\text{ pt}$ vs. 3D CNN) |
| **$n = 8$** | $82.37 \pm 2.15\%$ | $80.75 \pm 1.88\%$ | **$81.83 \pm 2.52\%$** (exceeds Global PH ceiling) |

---

## Installation & Quickstart

Requires **Python >= 3.10**. Core topological feature extraction uses `numpy`, `scipy`, `cripser >= 0.0.39`, and `matplotlib`; model training uses `torch` and `torchvision`.

```bash
pip install -e ".[all]"
```

### Command-Line Interface (`homology-cnn`)

```bash
# 1. Compute stacked spatial homology channels for a 2D image or 2D/3D .npy array
homology-cnn extract input_image.png -o homology_stacked.npy --mode signed_distance --sigma 1.05

# 2. Run 2D or 3D classification benchmarks from the command line
homology-cnn benchmark --task morphology2d -n 5 --trials 5
homology-cnn benchmark --task mnist2d -n 2 --size 36 --trials 5
homology-cnn benchmark --task volumes3d -n 4 --trials 5

# 3. Serve the interactive web demo locally at http://127.0.0.1:8765/
homology-cnn serve --port 8765
```

### Python API

```python
import numpy as np
import torch
from homology_cnn import HomologyFeatureConfig, compute_homology_channels
from homology_cnn.models import HomologyConvNet, differentiable_total_persistence

# 1. Build spatial homology maps: (H, W) -> (4, H, W) in 2D, or (D, H, W) -> (5, D, H, W) in 3D
volume = np.random.rand(24, 24, 24).astype(np.float32)
cfg = HomologyFeatureConfig(mode="signed_distance", sigma=1.05)
features = compute_homology_channels(volume, cfg)  # shape: (5, 24, 24, 24)

# 2. Forward pass through unified 2D/3D HomologyConvNet
net = HomologyConvNet(in_channels=features.shape[0], num_classes=5, dim=3, spatial_size=24)
logits = net(torch.from_numpy(features).unsqueeze(0))

# 3. Differentiable persistent-homology regularization via cripser.compute_ph_torch
x = torch.tensor(volume, requires_grad=True)
topo_loss = differentiable_total_persistence(x, dim=1)
topo_loss.backward()
```

### Reproducing Tests, Experiments, and Figures

```bash
PYTHONPATH=src python -X utf8 -m pytest
PYTHONPATH=src python -u -X utf8 scripts/run_experiments.py
```

---

## Repository Structure & Open Data Statement

```text
HomologyCNN/
├── README.md
├── LICENSE
├── CITATION.cff
├── pyproject.toml
├── .github/workflows/          # Automated pytest CI (ci.yml) and GitHub Pages deployment (pages.yml)
├── docs/                       # Zero-build ES2022 interactive GitHub Pages web demo
│   ├── index.html
│   ├── assets/                 # Pipeline diagram (scheme.svg) and experiment figures
│   ├── css/style.css
│   ├── js/                     # Browser 2D cubical PH engine (ph2d.js), live ConvNet (cnn2d.js), charts
│   └── data/                   # Benchmark summaries, live ConvNet weights, and 2D/3D presets
├── scripts/run_experiments.py  # Reproducible 2D & 3D benchmark runner and figure generator
├── src/homology_cnn/           # Filtrations, homology vectorizers, 2D/3D PyTorch models, CLI
└── tests/test_homology_cnn.py  # Mathematical invariant, equivariance, gradient, and hygiene tests
```

**Open Data Statement:** All experiments in this repository use deterministic synthetic shape generators (`generate_2d_morphology_dataset`, `generate_3d_topological_volumes`) and the public MNIST handwritten digit benchmark (LeCun, Cortes & Burges). No proprietary or unpublished datasets are used.

---

## Citation

If you use **HomologyCNN** or **Cubical Ripser** in academic work, please cite:

```bibtex
@article{kaji2020cubical,
  title   = {Cubical Ripser: Software for computing persistent homology of image and volume data},
  author  = {Kaji, Shizuo and Sudo, Takeki and Ahara, Kazushi},
  journal = {arXiv preprint arXiv:2005.12692},
  year    = {2020},
  doi     = {10.48550/arXiv.2005.12692},
  url     = {https://arxiv.org/abs/2005.12692}
}

```

---

## License & Acknowledgments

Released under the [MIT License](LICENSE).

Codebase organization, unified 2D/3D package implementation, documentation, and interactive GitHub Pages visualization were prepared with the assistance of Google Gemini.
