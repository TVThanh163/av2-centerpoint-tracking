# Zero-Shot Cross-Dataset 3D Multi-Object Tracking on Argoverse 2 with CenterPoint-PointPillar

**Course:** ROB 535 / NAVARCH 565 — Self-Driving Cars: Perception and Control (University of Michigan, Fall 2026)  
**Team:** Group 7 (`thanhvtr`)  
**Compute Environment:** University of Michigan Great Lakes HPC (`standard` CPU & `spgpu` NVIDIA A40 GPU)

---

## 1. Overview

This repository evaluates the zero-shot cross-dataset generalization of a nuScenes-pretrained **CenterPoint-PointPillar** 3D detector paired with a greedy velocity-aided multi-object tracker on the **Argoverse 2 (AV2) Sensor Validation Split** (150 sequences, 23,547 frames at 10 Hz) within a 50 m evaluation radius.

Key experimental deliverables included in this repository:
1. **Cross-Dataset Tracking Benchmark (`<= 50 m`):** Per-class and mean `AMOTA`, `AMOTP`, `MOTA@0.3`, `IDS`, `FN`, and `FP` across six mapped road-user categories (`car`, `truck`, `bus`, `pedestrian`, `bicycle`, `motorcycle`).
2. **Spatial Range & LiDAR Point-Density Error Diagnostics:** Recall sensitivity across radial distance bins (`0–15 m`, `15–30 m`, `30–50 m`) and LiDAR point-count bins (`1–5 pts`, `6–20 pts`, `>20 pts`), alongside a breakdown of post-occlusion (`>3 frames`) versus short-gap (`<=3 frames`) ID switches.
3. **Qualitative Bird's-Eye-View (BEV) Failure Analysis:** Rendered BEV plots isolating missed detections (`fn_*.png`) and track fragmentation / ID switches (`ids_*.png`).
4. **Tracker Persistence Ablation (`max_age` Sweep):** CPU evaluation comparing track lifetimes of `3` frames (`0.3 s`), `5` frames (`0.5 s`), and `10` frames (`1.0 s`) on cached predictions without re-running GPU inference.

---

## 2. Repository Structure

```text
av2-centerpoint-tracking/
├── configs/
│   └── centerpoint_nuscenes_pillar_zeroshot.yaml   # OpenPCDet config adapting nuScenes PointPillars to AV2
├── scripts/
│   ├── prep_av2_tracking.py                        # Converts AV2 feather annotations & sweeps to OpenPCDet PKL/BIN
│   ├── eval_av2_tracking.py                        # Velocity-aided 3D MOT, AMOTA/AMOTP metrics, & range/density diagnostics
│   ├── viz_av2_tracking_failures.py                # Renders BEV plots of ID switches and missed detections
│   └── ablate_tracker_max_age.py                   # Sweeps tracker max_age (3, 5, 10 frames) on saved result.pkl
├── slurm/
│   ├── run_av2_val_prep.sbat                       # Stage 1 Slurm batch script (standard CPU partition)
│   ├── run_av2_pillar_pipeline.sbat                # Stage 2 Slurm batch script (spgpu A40 GPU partition)
│   └── run_max_age_ablation.sbat                   # CPU ablation batch script for max_age sweep
├── patches/
│   └── argo2_dataset.py                            # Patched OpenPCDet Argoverse 2 dataset loader
└── results/
    ├── tracking_eval_report.txt                    # Full baseline tracking & error diagnostic output
    ├── max_age_ablation_summary.txt                # Formatted max_age = [3, 5, 10] ablation table
    ├── max_age_ablation_summary.csv                # Machine-readable ablation metrics
    └── failure_plots/                              # Rendered BEV PNGs (ids_*.png, fn_*.png)
```

---

## 3. Great Lakes HPC Setup & Compatibility Patches

### Software & Module Stack
* **Slurm Account:** `rob535_navarch565_f26_class`
* **Partitions:** `standard` (CPU preprocessing & tracking evaluation) and `spgpu` (NVIDIA A40 GPU inference)
* **Modules:** `cuda/11.8.0` and `python/3.10.4`
* **Framework:** `OpenPCDet` with `av2` Python SDK

### Environment & Codebase Fixes Required on Great Lakes
1. **NumPy ABI & Deprecated Alias Compatibility:**
   * Downgraded NumPy to `numpy==1.26.4` to resolve PyTorch `_ARRAY_API` C-extension errors caused by NumPy 2.x.
   * Replaced deprecated `np.int`, `np.float`, and `np.bool` aliases across `OpenPCDet/pcdet/` (e.g., `base_bev_backbone.py`) with Python built-in `int`, `float`, and `bool`.
2. **Vector Map Bypass for Pure LiDAR Evaluation:**
   * Official `av2` detection evaluation requires HD vector map JSONs (`log_map_archive_*.json`) inside each sequence directory. Because `test.py` exports `result.pkl` prior to calling `dataset.evaluation()`, downstream tracking (`eval_av2_tracking.py`) and visualization (`viz_av2_tracking_failures.py`) consume `result.pkl` and `av2_tracking_gt_val.pkl` directly without requiring map files.
3. **Frame UUID Parsing:**
   * Patched `eval_av2_tracking.py` and `viz_av2_tracking_failures.py` to parse `info["uuid"]` formatted as `log_id/timestamp_ns` (supporting `/`, `_`, or `lidar_path` fallbacks).

---

## 4. Model & Dataset Configuration

| Parameter | Source Domain (nuScenes Pretrained) | Target Domain (Argoverse 2 Zero-Shot) |
| :--- | :--- | :--- |
| **Detector Architecture** | `CenterPoint-PointPillar` (`458/458` weights loaded) | Identical checkpoint (`centerpoint_nuscenes_pillar.pth`) |
| **LiDAR Sensor Rig** | Single roof-mounted 32-beam HDL-32E | Dual stacked roof-mounted 32-beam VLP-32C (64 beams total) |
| **Temporal Sweeps** | 10 accumulated sweeps (`0.5 s` history + `dt` channel) | Single sweep (`10 Hz`, `timestamp = 0` channel) |
| **Point Cloud Range** | `[-51.2, -51.2, -5.0, 51.2, 51.2, 3.0]` m | Evaluated within `<= 50.0 m` radial distance |
| **Validation Scale** | — | 150 logs, 23,547 frames, 2,299,183 GT boxes (`<= 50 m`) |
| **GPU Inference Speed** | — | `93.24 ms` / batch of 4 (`23.3 ms/frame`, **42.9 FPS** on A40) |

### Class Mapping (nuScenes $\rightarrow$ Argoverse 2)
* `car` $\leftarrow$ `REGULAR_VEHICLE`
* `truck` $\leftarrow$ `LARGE_VEHICLE`, `BOX_TRUCK`, `TRUCK`, `TRUCK_CAB`
* `bus` $\leftarrow$ `BUS`, `SCHOOL_BUS`, `ARTICULATED_BUS`
* `pedestrian` $\leftarrow$ `PEDESTRIAN`
* `bicycle` $\leftarrow$ `BICYCLE`, `BICYCLIST`
* `motorcycle` $\leftarrow$ `MOTORCYCLE`, `MOTORCYCLIST`

---

## 5. End-to-End Execution Pipeline

1. **Stage 1 — Argoverse 2 Validation Preprocessing (CPU, ~24 min):**
   ```bash
   sbatch slurm/run_av2_val_prep.sbat
   ```
   Generates `argo2_infos_val.pkl`, `av2_tracking_gt_val.pkl`, and `.bin` LiDAR point clouds under `data/argo2/`.

2. **Stage 2 — Zero-Shot GPU Inference (A40 GPU, ~11 min):**
   ```bash
   sbatch slurm/run_av2_pillar_pipeline.sbat
   ```
   Runs `tools/test.py --cfg_file cfgs/argo2_models/centerpoint_nuscenes_pillar_zeroshot.yaml --batch_size 4 --save_to_file --infer_time` to produce `result.pkl` (`138.105` raw detections/frame before score filtering).

3. **Stage 3 — Multi-Object Tracking & BEV Failure Rendering (CPU, ~2 min):**
   ```bash
   python tools/eval_av2_tracking.py \
       --result_pkl "$RESULT_PKL" \
       --infos_pkl data/argo2/argo2_infos_val.pkl \
       --tracking_gt_pkl data/argo2/av2_tracking_gt_val.pkl \
       --sensor_val_dir data/argo2/sensor/val \
       --eval_range 50.0

   python tools/viz_av2_tracking_failures.py \
       --result_pkl "$RESULT_PKL" \
       --infos_pkl data/argo2/argo2_infos_val.pkl \
       --tracking_gt_pkl data/argo2/av2_tracking_gt_val.pkl \
       --sensor_val_dir data/argo2/sensor/val \
       --output_dir results/failure_plots
   ```

4. **Stage 4 — Tracker Persistence Ablation (CPU, ~6 min):**
   ```bash
   sbatch slurm/run_max_age_ablation.sbat
   ```

---

## 6. Baseline Zero-Shot Tracking Results (`<= 50 m`, `max_age = 3`)

| Class | AMOTA (%) | AMOTP (m) | MOTA@0.3 (%) | IDS | FN | FP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **car** | **6.05** | **0.36** | **13.64** | 2,494 | 324,458 | 16,166 |
| **truck** | 0.00 | 0.59 | 0.00 | 55 | 18,937 | 22,019 |
| **bus** | 0.00 | 0.68 | 0.00 | 78 | 5,966 | 3,928 |
| **pedestrian** | 0.00 | 0.52 | 0.00 | 1,217 | 166,566 | 105,655 |
| **bicycle** | 0.00 | 0.52 | 0.00 | 25 | 18,523 | 12,509 |
| **motorcycle** | 0.00 | 0.35 | 0.00 | 75 | 6,313 | 54,529 |
| **MEAN** | **1.01** | **0.50** | **2.27** | **657.33** | **90,127.17** | **35,801.00** |

### Key Baseline Observations
* **Precision vs. Recall on Cars:** `car` achieves `6.05%` AMOTA and `0.36 m` AMOTP with high precision (`16,166` FP vs. `324,458` FN), indicating that planar vehicle geometry still activates pillar features in single sweeps, though confidence scores remain conservative without 10-sweep accumulation.
* **AMOTA Clamping on Vulnerable Road Users & Heavy Vehicles:** Non-car classes exhibit valid localizations (`AMOTP` of `0.35–0.68 m`) and active tracks (`1,217` pedestrian IDS), but high false-positive counts (`105,655` pedestrian FP; `54,529` motorcycle FP) drive $\text{FN}_r + \text{FP}_r + \text{IDS}_r \ge \text{GT}$, clamping $\text{MOTA}_r = \max(0, \cdot)$ to `0.00%`.

---

## 7. Range, Point-Density & ID-Switch Error Diagnostics (`Threshold ~0.3`)

Overall recall across all `2,299,183` ground-truth objects within `50 m` is **19.7%** (`452,322` TP):

| Diagnostic Slice | Bin | True Positives (TP) | Ground Truth (GT) | Recall (%) |
| :--- | :--- | :---: | :---: | :---: |
| **Radial Distance** | `0–15 m` | 92,975 | 424,951 | **21.9%** |
| **Radial Distance** | `15–30 m` | 243,598 | 795,152 | **30.6%** |
| **Radial Distance** | `30–50 m` | 115,749 | 1,079,080 | **10.7%** |
| **LiDAR Point Count** | `1–5 pts` | 9,892 | 260,435 | **3.8%** |
| **LiDAR Point Count** | `6–20 pts` | 21,928 | 253,486 | **8.7%** |
| **LiDAR Point Count** | `>20 pts` | 420,502 | 1,785,262 | **23.6%** |

* **Non-Monotonic Range Curve:** Recall peaks at `15–30 m` (`30.6%`) rather than `0–15 m` (`21.9%`) due to steep near-field sensor incidence angles and dense sidewalk pedestrian crowds, then drops by 65% in `30–50 m` (`10.7%`), where `46.9%` of all ground-truth objects reside.
* **Sparsity Bottleneck:** Targets with `<= 20` LiDAR points account for `22.4%` (`513,921`) of all instances but achieve only `6.2%` combined recall.
* **Lost-Target Fragmentation (`28,392` Total IDS):**
  * **Post-Occlusion Re-ID Switches (`>3 frames` / `>0.3 s`):** `16,987` (`59.8%`)
  * **Short-Gap Association ID Switches (`<=3 frames` / `<=0.3 s`):** `11,405` (`40.2%`)

---

## 8. Tracker Persistence Ablation (`max_age = 3, 5, 10` Frames)

Sweeping track retention lifetime (`max_age`) on cached `result.pkl` predictions quantifies the trade-off between bridging multi-frame confidence dropouts and dead-reckoning drift:

| `max_age` | Persistence Window | Mean AMOTA | Car AMOTA | Car MOTA@0.3 | Car IDS | Post-Occlusion IDS (`>3f`) | Post-Occ Change | Short-Gap IDS (`<=3f`) | Total IDS |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **3** *(baseline)* | `0.3 s` | 1.01% | 6.05% | 13.64% | 2,494 | 16,987 | `0.00%` | 11,405 | 28,392 |
| **5** | `0.5 s` | 1.02% | 6.13% | 13.72% | 2,182 | 14,056 | **-17.25%** | 11,751 | 25,807 |
| **10** | `1.0 s` | **1.03%** | **6.18%** | **13.76%** | **2,034** | **11,756** | **-30.79%** | 12,650 | **24,406** |

### Ablation Takeaways
1. **Substantial Occlusion Recovery (`-30.79%` Post-Occlusion IDS):** Increasing `max_age` from `3` to `10` frames recovers `5,231` post-occlusion re-ID switches and lowers `Car IDS` by `18.4%` (`2,494` $\rightarrow$ `2,034`).
2. **Velocity Drift Penalty (`+10.92%` Short-Gap IDS):** Because single-sweep evaluation (`timestamp = 0`) degrades CenterPoint's predicted velocities (`vx, vy`), holding unmatched tracklets for up to `1.0 s` introduces linear dead-reckoning drift during turns and dense crowds, adding `1,245` short-gap association switches.
3. **Detection-Limited Ceiling:** Improving tracker persistence reduces total ID switches by `14.04%` (`28,392` $\rightarrow$ `24,406`), while `Mean AMOTA` shifts by `+0.02%` (`1.01%` $\rightarrow$ `1.03%`), confirming that cross-dataset multi-sweep mismatch—rather than tracker lifetime—is the primary performance bottleneck.
