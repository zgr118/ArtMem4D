<div align="center">

# ArtMem4D: Trailer-Masked Spatiotemporal Memory and Motion-Decoupled 4D Occupancy Forecasting for Onboard Automotive Perception Systems

[![Paper](https://img.shields.io/badge/Paper-IEEE%20TCE%20(Submitted)-3C5488.svg)](#citation)
[![Python](https://img.shields.io/badge/Python-3.10+-00A087.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-E64B35.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-7876B1.svg)](LICENSE)

**Guirong Zhang**<sup>1</sup>, **Yingfeng Cai**<sup>2,*</sup> (*Senior Member, IEEE*), **Hai Wang**<sup>1,*</sup> (*Senior Member, IEEE*), **Ze Liu**<sup>2</sup>,  
**Qingchao Liu**<sup>2</sup> (*Senior Member, IEEE*), **Tong Luo**<sup>3</sup>, **Xuanyu Shi**<sup>4</sup>, and **Long Chen**<sup>2</sup> (*Senior Member, IEEE*)

<sup>1</sup>School of Automotive and Traffic Engineering, Jiangsu University, Zhenjiang 212013, China  
<sup>2</sup>Automotive Engineering Research Institute, Jiangsu University, Zhenjiang 212013, China  
<sup>3</sup>School of Automobile and Traffic Engineering, Jiangsu University of Technology, Changzhou 213001, China  
<sup>4</sup>College of Automobile and Traffic Engineering, Nanjing Forestry University, Nanjing 210037, China  
<sup>*</sup>Corresponding authors: `caicaixiao0304@126.com`, `wanghai1019@163.com`

</div>

---

## Release Roadmap

- [x] Full PyTorch implementation of **ArtMem4D** (`TSM-Bank`, `R-DFlow`, `Sparse-C2F`, `Art-Forecaster`) and all 4D baselines (`B1`–`B5`).
- [x] Zero-duplication **HaulRig3D-4D** incremental 4D supervision builder, 7-check physical audit probe, and unified 4D evaluation suite.
- [x] Rigid-vehicle generalization pipeline (**ArtMem4D-Gen**) and evaluation scripts for official 850-scene **Occ3D-nuScenes**.
- [ ] Pretrained model checkpoints and full HaulRig3D-4D dataset download links (to be released upon paper acceptance).

---

## Overview & Motivation

Unlike rigid passenger cars, an articulated heavy-duty tractor–semitrailer pulls a **13.6 m semitrailer** pivoting up to **±49°** around the fifth-wheel hitch. Under commercial cab-only sensing (8 cameras, 3 LiDARs, 5 radars), the swinging trailer sweeps dynamic blind cones across cab fields of view and violates rigid ego-motion assumptions. Consequently, generic 4D occupancy baselines suffer from three coupled failure modes:

1. **Articulated Trailer Ghosting vs. Swept-Shadow Erasure**: Rigid ego-warping smears historical trailer-skin features across vacated lanes as false-positive *"trailer ghosts"*, while naively erasing the swept trailer box destroys pre-trailer road cues observed 1.0–2.5 s earlier.
2. **Static–Dynamic Entanglement**: Fusing stationary road structures and independently moving agents in a single rigid temporal stream blurs thin moving vulnerable road users (VRUs), causing 100% dense 0.2 m baseline `B5` to collapse to **8.68%** VRU IoU.
3. **High 0.2 m Computation & Unobserved-`IGNORE` Bias**: Standard occupancy/entropy sparse selectors degrade on partially labeled grids because unobserved underground and sky `IGNORE` cells occupy **93%** of the selected budget, reducing real surface recall to **6.96%**.

<p align="center">
  <img src="assets/fig1_teaser_motivation.png" width="560" alt="ArtMem4D Motivation and Peak-Turn Findings"/>
  <br/>
  <em><b>Fig. 1.</b> (a) Articulated self-occlusion on unseen test scene <code>HR-R08-07</code> (γ = −22°): 34.98%–41.56% of currently cab-hidden 0.2 m surfaces were historically observable 1.5–2.5 s earlier. (b) Real peak-turn 0.2 m BEV zoom-ins showing <b>ArtMem4D</b> (8% sparse voxels) outperforming rigid warping (<code>B1</code>) and 100% dense fusion (<code>B5</code>) with 10×–13× lower ghosting.</em>
</p>

---

## Method Architecture

**ArtMem4D** comprises four modules across memory, motion, resolution, and forecasting stages:

- **TSM-Bank** (*Trailer-Masked Static Memory*): Excludes the trailer hull (+0.4 m skin margin) and its shadow cone at memory **write** time ($w_k=0 \Rightarrow \alpha_k=0$) while retaining pre-trailer road features across trailer sweeps.
- **R-DFlow** (*Radar-Guided Dynamic Voxel Flow*): Uses ego-velocity-compensated 5-Radar Doppler measurements (`0.055 m/s` static MAE, $r=0.9997$) to predict unbounded 3D velocity, backward-align moving foregrounds, and softly blend static and dynamic representations.
- **Sparse-C2F** (*Observable-Surface-Guided 0.2 m Refinement*): Removes unobserved-`IGNORE` dominance via a full-grid binary surface selector (increasing top-8% surface recall from `6.96%` to `>98%`), paired with 64-bit hash-matched native 0.2 m sparse LiDAR fusion and stop-gradient coarse residual logits.
- **Art-Forecaster** (*Causal Kinematic Rollout*): Integrates a causal nonholonomic fifth-wheel ODE (`0.053°` MAE over 2.0 s, without future trailer GT) with single-interpolation SE(3)+flow advection over 0.5–2.0 s horizons.

<p align="center">
  <img src="assets/fig3_architecture.png" width="100%" alt="ArtMem4D Overall Architecture"/>
  <br/>
  <em><b>Fig. 2.</b> Overall streaming multimodal 4D architecture of <b>ArtMem4D</b>.</em>
</p>

<p align="center">
  <img src="assets/fig4_tsm_rdflow.png" width="100%" alt="TSM-Bank and R-DFlow Module Architecture"/>
  <br/>
  <em><b>Fig. 3.</b> Static–dynamic decoupling modules: (a) <b>TSM-Bank</b> write-time trailer exclusion and sweep preservation; (b) <b>R-DFlow</b> ego-compensated 5-Radar Doppler alignment and static–dynamic soft blending.</em>
</p>

---

## HaulRig3D-4D Benchmark & Physical Audit

We organize **HaulRig3D-4D** across **188 map-disjoint scenes** (5 towns, 7 weather/lighting profiles, 14.9% long-tail freight hazards, **7,520** 2 Hz anchors) via a zero-duplication **453.2 MB** (`61.7 KB/anchor`) incremental 4D supervision index.

### Table 1: Comparison with Public 3D/4D Occupancy and Autonomous Trucking Benchmarks

| Benchmark | Vehicle Body | Articulation γ | Sensors | Fine Res. | 3D Scene Flow | Radar Doppler | 4D Panoptic | 4D Forecast | Blind-Zone Audit |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| SemanticKITTI | Rigid Car | N/A | 1L + 2C | 0.2 m | — | — | ✓ (LiDAR) | — | — |
| Occ3D-nuScenes | Rigid Car | N/A | 6C + 1L + 5R | 0.4 m | — | Raw $v_r$ | — | — | — |
| OpenOccupancy | Rigid Car | N/A | 6C + 1L | 0.2 m | — | — | — | — | — |
| Cam4DOcc | Rigid Car | N/A | 6C | 0.4 m | Inst. Flow | — | ✓ | ✓ (1–2 s) | — |
| MAN TruckScenes | Artic. Truck | Real Hitch | 4C + 6L + 6R | 3D Boxes | — | ✓ | — | — | — |
| **HaulRig3D-4D (Ours)** | **Artic. Truck** | **[-52.5°, +50.2°]** | **8C + 3L + 5R** | **0.2 m (4D)** | **SE(3) + 10 Hz** | **Ego-Comp. $v_{r,\mathrm{dyn}}$** | **0.2 m VPQ₄** | **0.5–2.0 s** | **Hist. K = 1–6** |

<p align="center">
  <img src="assets/fig2_dataset_haulrig3d_4d.png" width="100%" alt="HaulRig3D-4D Benchmark and Physical Audit"/>
  <br/>
  <em><b>Fig. 4.</b> HaulRig3D-4D cab-only 8C+3L+5R rig, 4D incremental annotation pipeline, multi-weather/articulation breakdown, 7-check physical audit (4.8×–8.1× SE(3) flow alignment gain; 0.055 m/s static Doppler MAE), and exact dataset-wide historical blind-zone recoverability curve across 306.6M hidden 0.2 m voxels (18.18% at K=1 to 43.49% at K=6).</em>
</p>

---

## Quantitative Benchmark Results

All HaulRig3D-4D models are evaluated on the exact locked anchor slice `pos ∈ [5, 35]` across unseen map-disjoint Held-Out Test scenes (**1,147 frames**). Best and second-best results are highlighted in **bold** and <u>underlined</u>, respectively.

### Table 2: Main 4D Benchmark on HaulRig3D-4D Held-Out Test (1,147 Frames)

| Method | Win | Head | 0.4m Geo | 0.4m mIoU | 0.4m FG | 0.2m Geo | 0.2m mIoU | 0.2m FG | MovEPE ↓ | mAVE ↓ | FutAvg | Fut2.0s | 0.2m PQ | 0.2m VPQ₄ | ms/f |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| B0: SF-ArtOcc (1f) | 1f | 0.4m→0.2m | 75.25 | **45.14** | <u>38.61</u> | 53.93 | 30.02 | 25.43 | 6.329 | 4.420 | 18.80 | 12.76 | 9.83 | 8.14 | **19.3** |
| B1: Naive Warp-4f | 4f | 0.4m→0.2m | 76.58 | 43.32 | 36.10 | 55.38 | 29.81 | 25.76 | 1.455 | 1.499 | 28.84 | 23.98 | 8.55 | 7.57 | 51.9 |
| B2: Vision-4D | 4f | 0.4m→0.2m | 49.51 | 15.67 | 12.72 | 34.48 | 11.13 | 8.50 | 2.893 | 2.521 | 11.40 | 8.92 | 2.18 | 1.71 | 38.9 |
| B3: LiDAR-4D | 4f | 0.4m→0.2m | 71.91 | 35.94 | 28.60 | 51.78 | 24.52 | 19.93 | 1.923 | 1.815 | 25.55 | 21.30 | 7.12 | 5.89 | <u>34.7</u> |
| B4: MM-RecMem-4D | 4f | 0.4m→0.2m | 75.47 | 39.33 | 27.58 | 53.43 | 26.25 | 18.23 | 2.063 | 1.935 | 28.87 | 24.84 | 6.08 | 5.11 | 95.1 |
| B5: Dense-0.2m-4D | 4f | Dense 0.2m | <u>76.59</u> | 42.82 | 32.50 | 69.16 | 39.24 | 28.86 | 1.982 | 1.837 | 30.30 | 24.79 | **26.64** | <u>25.20</u> | 72.9 |
| ArtMem4D (K=3, M4) | 4f | Sparse 8% | 76.19 | 43.21 | 38.01 | 69.53 | 38.52 | 32.84 | <u>1.364</u> | <u>1.326</u> | 31.53 | 26.82 | 25.29 | 23.65 | 99.7 |
| ArtMem4D (K=5) | 6f | Sparse 8% | 76.55 | 43.76 | 37.93 | <u>69.59</u> | <u>39.40</u> | <u>33.08</u> | 1.428 | 1.371 | <u>31.92</u> | <u>27.55</u> | 26.40 | 24.65 | 98.7 |
| **ArtMem4D (K=1)** | **2f** | **Sparse 8%** | **76.73** | <u>44.61</u> | **40.25** | **70.24** | **40.30** | **35.11** | **1.231** | **1.219** | **33.28** | **28.84** | <u>26.55</u> | **25.44** | 74.7 |

### Table 3: Progressive Architectural Ablation Study (Fixed 4-Frame Window K = 3)

| Stage | TSM | RDF | C2F | ArtF | 0.4m mIoU | 0.4m FG | 0.2m Geo | 0.2m mIoU | 0.2m FG | 0.2m VRU | 0.2m Ghost% ↓ | MovEPE ↓ | mAVE ↓ | FutAvg | Fut2.0s | ms/f |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| M0: 4f Base + Geo-FiLM | — | — | — | — | 43.46 | 35.15 | 54.62 | 29.17 | 23.99 | 14.19 | 0.878 | 1.847 | 1.720 | 29.18 | 24.88 | 62.3 |
| M1: + TSM-Bank | ✓ | — | — | — | 42.36 | 34.99 | 54.46 | 28.63 | 24.10 | 12.97 | 0.869 | 1.800 | 1.718 | 30.18 | 25.31 | 67.2 |
| M2: + R-DFlow | ✓ | ✓ | — | — | 43.10 | **40.10** | 54.24 | 28.89 | 27.22 | 22.48 | 0.838 | 1.442 | 1.409 | 27.91 | 21.56 | 69.4 |
| M3: + Sparse-C2F | ✓ | ✓ | ✓ | — | **44.10** | 38.75 | **69.94** | **39.61** | **33.78** | **28.22** | **0.091** | 1.460 | 1.393 | 30.82 | **26.87** | 79.4 |
| M4: + Art-Forecaster | ✓ | ✓ | ✓ | ✓ | 43.21 | 38.01 | 69.53 | 38.52 | 32.84 | 27.46 | 0.095 | **1.364** | **1.326** | **31.53** | 26.82 | 99.7 |

### Table 4: Zero-Retrain `Sparse-C2F` Sparsity Ratio (ρ) Compute–Accuracy Pareto (Single `M4` Checkpoint)

| Sparsity ρ | 0.2m Geo | 0.2m mIoU | 0.2m FG | 0.2m VRU | 0.2m VPQ₄ | Latency (ms/f) | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ρ = 0.04 (4%) | 67.96 | 37.27 | 31.46 | 24.81 | 22.35 | 75.3 | 5.40 GB |
| ρ = 0.06 (6%) | 69.25 | 38.33 | 32.58 | 26.93 | 23.47 | 81.5 | 5.42 GB |
| **ρ = 0.08 (8%, default)** | **69.53** | **38.52** | **32.84** | **27.46** | **23.65** | 99.7 | 5.66 GB |
| ρ = 0.12 (12%) | 69.52 | 38.20 | 31.99 | 27.45 | 23.05 | 106.9 | 5.49 GB |
| ρ = 0.20 (20%) | 68.78 | 35.42 | 24.95 | 23.65 | 20.49 | 124.9 | 6.72 GB |
| *B5 Dense (100% ref.)* | *69.16* | *39.24* | *28.86* | *8.68* | *25.20* | *72.9* | *5.31 GB* |

<p align="center">
  <img src="assets/fig5_ablation_pareto.png" width="100%" alt="Progressive Module Ablation, Sparsity Pareto, and Window K Sensitivity"/>
  <br/>
  <em><b>Fig. 5.</b> (a) Progressive module ablation compared with dense <code>B5</code>; (b) zero-retrain <code>Sparse-C2F</code> sparsity Pareto peaking at 6%–8%; (c) temporal window K ∈ {0, 1, 3, 5} sensitivity.</em>
</p>

### Table 5: External Generalization on Official Occ3D-nuScenes Validation Set (850 Scenes, 4,969 Val Windows)

| Method | Venue | Modality | Paradigm | Geo IoU | Official mIoU | MovEPE ↓ | mAVE ↓ | Fut0.5s | Fut1.0s | Fut1.5s | Fut2.0s | FutAvg |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| MonoScene | CVPR'22 | C | 1f Monocular | — | 6.06 | — | — | — | — | — | — | — |
| BEVDet4D | arXiv'22 | C | Temporal BEV | — | 19.38 | — | — | — | — | — | — | — |
| BEVFormer | ECCV'22 | C | Temporal BEV | — | 26.88 | — | — | — | — | — | — | — |
| TPVFormer | CVPR'23 | C | Tri-Perspective | — | 27.83 | — | — | — | — | — | — | — |
| CTF-Occ | NeurIPS'23 | C | Coarse-to-Fine | — | 28.53 | — | — | — | — | — | — | — |
| SparseOcc | ECCV'24 | C | Fully Sparse 4D | — | 36.10 | — | — | — | — | — | — | — |
| FlashOcc | arXiv'23 | C | Channel-to-Height | — | 37.84 | — | — | — | — | — | — | — |
| FB-OCC | CVPR'23W | C | Fwd–Bwd Temporal | — | 42.06 | — | — | — | — | — | — | — |
| STCOcc | CVPR'25 | C | Sparse Cascade 4D | — | 44.60 | — | — | — | — | — | — | — |
| HyDRa | ECCV'24 | C+R | Depth–Radar Fusion | — | 44.40 | — | — | — | — | — | — | — |
| OccFusion (C+L+R / C+L) | T-IV'24 | C+L(+R) | Multi-Sensor Occ | — | 46.67 / 46.79 | — | — | — | — | — | — | — |
| DAOcc<sup>†</sup> | AAAI'25 | C+L | 3D-Det Assisted | — | **54.20** | — | — | — | — | — | — | — |
| OccWorld-D / OccWorld-O<sup>‡</sup> | ECCV'24 | C / Oracle | Autoregressive WM | — | — | — | — | — | 11.55 / 25.78 | — | 8.10 / 15.14 | — |
| DOME-O<sup>‡</sup> | arXiv'24 | Oracle | Diffusion WM | — | — | — | — | — | 35.11 | — | 25.89 | — |
| N1: Naive Warp-4D (Ours, 6 ep) | Controlled | C+L+R | Joint 4D (43.6 ms) | **84.60** | 48.11 | <u>1.382</u> | <u>0.755</u> | <u>39.84</u> | <u>37.16</u> | <u>34.75</u> | <u>32.88</u> | <u>36.16</u> |
| **N2: ArtMem4D-Gen (Ours, 6 ep)** | **Controlled** | **C+L+R** | **Joint 4D (61.7 ms)** | <u>84.52</u> | <u>48.18</u> | **1.255** | **0.702** | **41.73** | **39.61** | **37.50** | **35.19** | **38.51** |

<sup>†</sup>DAOcc uses auxiliary 3D object detection supervision; ours trains for 6 epochs with a compact ResNet-34 backbone purely on occupancy and flow supervision.  
<sup>‡</sup>OccWorld-O and DOME-O take ground-truth historical occupancy grids as input, whereas `N1`/`N2` forecast end-to-end directly from raw 6-camera + `LIDAR_TOP` + 5 ego-compensated Radar observations.

---

## Qualitative Visualizations

<p align="center">
  <img src="assets/fig6_turn_diagnostics.png" width="100%" alt="Temporal Articulated-Turn Diagnostics"/>
  <br/>
  <em><b>Fig. 6.</b> Per-frame 0.2 m Geo IoU (with hitch yaw |γ(t)|) and trailer ghosting FP% across unseen overcast (<code>HR-R07-06</code>), dawn/dusk (<code>HR-R08-07</code>), and wet-rain (<code>HR-R04-09</code>) articulated turns.</em>
</p>

<p align="center">
  <img src="assets/fig7_qualitative_02m.png" width="100%" alt="Qualitative 0.2m BEV and Ghosting Comparison"/>
  <br/>
  <em><b>Fig. 7.</b> Peak-articulation 0.2 m BEV semantic occupancy and trailer-ghosting comparison (8×–81× lower ghosting than <code>B1</code> with clear roads, curbs, and surrounding vehicles).</em>
</p>

<p align="center">
  <img src="assets/fig8_future_rollout.png" width="100%" alt="4D Future Occupancy Rollout Strip"/>
  <br/>
  <em><b>Fig. 8.</b> 4D future occupancy rollout from t = 0.0 s to t + 2.0 s on unseen sharp turn <code>HR-R07-06</code>.</em>
</p>

---

## Repository Structure

```text
ArtMem4D/
├── assets/                          # Paper figures (Figs. 1–8)
├── src/artmem4d/
│   ├── taxonomy.py                  # 14-class taxonomy, 0.4m/0.2m grid specs & constants
│   ├── dataset_4d.py                # Zero-duplication HaulRig3D-4D streaming dataset loader
│   ├── losses_4d.py                 # Multi-task occupancy, surface-selector, flow & forecast losses
│   ├── evaluator_4d.py              # Locked 4D evaluator (0.4m/0.2m Occ, GhostFP, Flow, Fut, VPQ4)
│   ├── panoptic_tracker.py          # 3D/4D Panoptic Quality (PQ & VPQ4) evaluation tracker
│   ├── models/
│   │   ├── artmem4d.py              # ArtMem4D (TSM-Bank, R-DFlow, Sparse-C2F, Art-Forecaster)
│   │   ├── baselines_4d.py          # Controlled 4D baselines (B1–B5)
│   │   └── common.py                # Contiguous-grad 3D ops, ego-warp & trailer geometry priors
│   └── nuscenes/
│       ├── dataset_nusc_4d.py       # Official 850-scene Occ3D-nuScenes 4D + 5-Radar loader
│       ├── model_nusc_4d.py         # Rigid-vehicle ArtMem4D-Gen & Naive Warp-4D models
│       └── evaluator_nusc_4d.py     # Official mIoU, MovEPE, Fut0.5–2.0s & blackout evaluator
├── scripts/
│   ├── phase0_probe_scene.py        # 7-check single-scene physical audit (SE(3) flow, Doppler, recovery)
│   ├── build_cache_4d.py            # Build 453.2 MB incremental 4D supervision index (188 scenes)
│   ├── train_eval_4d.py             # Unified training & locked Held-Out Test evaluation on HaulRig3D-4D
│   ├── eval_rho_pareto.py           # Zero-retrain Sparse-C2F sparsity ratio Pareto sweep
│   ├── build_nusc_radar_index.py    # Build Occ3D-nuScenes 4D radar/flow index
│   ├── train_eval_nusc_4d.py        # Train & evaluate ArtMem4D-Gen on official Occ3D-nuScenes
│   └── run_phase{1,2,2b,3}_*.sh     # Reproducible experiment queue scripts
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Quick Start

### 1. Environment Setup

```bash
conda create -n artmem4d python=3.10 -y
conda activate artmem4d
pip install -r requirements.txt
```

### 2. Build Incremental 4D Supervision Index & Run 7-Check Physical Audit

```bash
# Single-scene 7-check physical audit (SE(3) flow, 5-Radar Doppler, blind-zone recoverability)
python scripts/phase0_probe_scene.py --scene HR-R08-05

# Build compact 453.2 MB incremental 4D supervision index across all 188 scenes
python scripts/build_cache_4d.py
```

### 3. Train & Evaluate ArtMem4D on HaulRig3D-4D (Single RTX 4090, 24 GB)

```bash
# Train ArtMem4D (K=1, 8% sparse 0.2 m, best overall accuracy at 13.4 FPS)
python scripts/train_eval_4d.py \
    --run-name artmem4d_k1 \
    --variant m4_artmem4d_full \
    --num-history 1 \
    --num-future 4 \
    --bptt-steps 2 \
    --c2f-rho 0.08 \
    --epochs 8 \
    --batch-size 4

# Train ArtMem4D (K=3 full ablation stage M4)
python scripts/train_eval_4d.py \
    --run-name artmem4d_k3_m4 \
    --variant m4_artmem4d_full \
    --num-history 3 \
    --num-future 4 \
    --c2f-rho 0.08 \
    --epochs 8

# Zero-retrain Sparse-C2F sparsity Pareto sweep (rho in {0.04, 0.06, 0.12, 0.20})
python scripts/eval_rho_pareto.py \
    --ckpt runs/artmem4d_k3_m4/best.pt \
    --rhos 0.04 0.06 0.12 0.20
```

### 4. External Generalization on Official Occ3D-nuScenes

```bash
# Build 4D radar & flow index on official 850-scene Occ3D-nuScenes
python scripts/build_nusc_radar_index.py

# Train & evaluate ArtMem4D-Gen (6 epochs, ResNet-34 + LIDAR_TOP + 5 ego-compensated Radars)
python scripts/train_eval_nusc_4d.py \
    --run-name nusc_artmem4d_gen \
    --variant artmem4d_gen \
    --epochs 6 \
    --batch-size 4
```

---

## Citation

If you find **ArtMem4D** or **HaulRig3D-4D** useful in your research, please consider citing:

```bibtex
@article{zhang2026artmem4d,
  title   = {{ArtMem4D}: Trailer-Masked Spatiotemporal Memory and Motion-Decoupled 4D Occupancy Forecasting for Onboard Automotive Perception Systems},
  author  = {Zhang, Guirong and Cai, Yingfeng and Wang, Hai and Liu, Ze and Liu, Qingchao and Luo, Tong and Shi, Xuanyu and Chen, Long},
  journal = {IEEE Transactions on Consumer Electronics},
  year    = {2026},
  note    = {Submitted}
}
```

## Acknowledgments

This work was supported in part by the National Natural Science Foundation of China under Grant `52472433`, in part by the Jiangsu Province Frontier Technology Research and Development Plan under Grant `BF2025082`, and in part by the Jiangsu Provincial Natural Science Foundation under Grant `BK20260750`.
