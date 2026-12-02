# ARM64 Embedded Multi-Modal ONNX Runtime Inference

A **zero-Python, C11-based edge-AI inference system** built from source for **64-bit ARM (`AArch64`)** running on a custom **Linux 6.6.0** environment inside QEMU.

By leveraging the Linux *"Everything is a File"* philosophy, the architecture separates raw sensor ingestion from neural network execution through two custom kernel character devices:
* **`/dev/tile`** — Multispectral satellite tiles (`64 × 64 × 6`, `uint16`)
* **`/dev/frame`** — Aerial RGB video frames (`320 × 320 × 3`, `uint8`)

A single userspace C11 binary (`/usr/bin/infer`, `72 KB`) reads these devices and runs statically quantized **INT8** models using the native **ONNX Runtime C API (`v1.29.0`)**.

---

## Key Highlights at a Glance

* **Zero Python Overhead:** Pure C11 userspace executable (`72 KB`) dynamically linked to `libonnxruntime.so.1.29.0` (`25 MB`, `ORT_API_VERSION 29`).
* **Compact Root Filesystem:** Custom `rootfs.img` (`268 MB` / `256 MiB` image capacity) with only **`91.35 MiB` (`35.68%`)** actual used space.
* **Low Memory Footprint:** `36 MB` idle RAM; peak resident memory (`VmHWM`) of **`170.9 MB`** for classification and **`188.6 MB`** for object detection (leaving `> 718 MB` free).
* **Verified INT8 Fidelity:**
  * **EuroSAT Classifier:** **`96.74%`** Top-1 accuracy (`3.57 MiB` INT8 vs. `97.74%` FP32 across `2,700` unseen tiles).
  * **VisDrone Detector:** **`94.20%`** Agreement F1 and **`95.69%`** mean matched IoU (`5.32 MiB` INT8 vs. `12 MB` FP32 @ `320×320`).

---

## System Architecture

```text
  [Multispectral Tile]                     [Aerial RGB Frame]
   data/highway.raw                       objectdetection/test_det.raw
          │                                           │
          ▼                                           ▼
      /dev/tile                                   /dev/frame
   (49,152 bytes)                              (307,200 bytes)
          │                                           │
          ▼                                           ▼
     tile_drv.ko                                 frame_drv.ko
          └─────────────────────┬─────────────────────┘
                                │
                                ▼
                   infer [classify | detect]
                 (Userspace C11 Binary, 72 KB)
                                │
          ┌─────────────────────┴─────────────────────┐
          │                                           │
          ▼                                           ▼
 HWC uint16 → NCHW float32                  HWC uint8 → NCHW float32
   Normalize (/ 10000.0f)                      Normalize (/ 255.0f)
          │                                           │
          ▼                                           ▼
 model_int8_static.onnx            yolov8n_visdrone_320_static_int8.onnx
    [1, 6, 64, 64]                             [1, 3, 320, 320]
          │                                           │
          ▼                                           ▼
  Softmax (10 Classes)                 Box Decode + Confidence + NMS
          │                                           │
          ▼                                           ▼
 Land-Use Classification               Bounding Boxes, Classes & Scores
```

---

## Repository Structure

### Kernel Drivers & Core Application
* **`driver/tile/`** — Out-of-tree character driver (`tile_drv.ko`, `7.3 KB`) exposing `/dev/tile` (`49,152`-byte mutex-guarded buffer).
* **`driver/frame/`** — Out-of-tree character driver (`frame_drv.ko`, `40.1 KB`) exposing `/dev/frame` (`307,200`-byte `vmalloc` mutex-guarded buffer).
* **`infer.c`** — Unified C11 inference binary (`72 KB`) supporting `classify` and `detect` modes, HWC-to-NCHW layout conversion, normalization, ONNX Runtime execution, Softmax, and Greedy NMS.

### Models, Data & Build Scripts
* **`objectdetection/`** — YOLOv8n VisDrone ONNX models (`FP32` `12 MB`, `INT8` `5.32 MiB`), quantization scripts (`export_static_int8.py`), and sample input (`test_det.raw`).
* **`data/highway.raw`** — Sample multispectral test tile (`64 × 64 × 6`, `uint16`, `49,152 bytes`).
* **`ai/`** — Model inspection, calibration, and preprocessing validation utilities.
* **`mkimg.sh` & `run.sh`** — Host scripts to pack `rootfs.img` and boot the ARM64 kernel inside QEMU.
* **`preprocess_test.c` & `tile_read_test.c`** — Standalone C test utilities for device I/O and tensor preprocessing.

---

## Model & Pipeline Specifications

### 1. Multispectral Land-Cover Classification (`infer classify`)

* **Backbone & Dataset:** Modified `MobileNetV3-Large` trained on **EuroSAT** (`27,000` Sentinel-2 patches across `6` spectral bands: `B2, B3, B4, B8, B11, B12`).
* **Model Artifact:** `/models/model_int8_static.onnx` — **`3.57 MiB`** (`3,739,189 bytes`, `3.47×` smaller than `12.40 MB` FP32).
* **Holdout Accuracy:** **`96.74%`** Top-1 (`INT8`) vs. **`97.74%`** (`FP32`) on `2,700` unseen test tiles (`-1.00%` delta).

| Pipeline Stage | Details |
| :--- | :--- |
| **Input Device** | `/dev/tile` (`49,152 bytes`, `64 × 64 × 6`, `HWC`, `uint16`) |
| **Test File SHA-256** | `1ff270e57b3e40c6fcd75b1ec48a22a161315fc97f393b085165e953e476325d` |
| **Tensor & Normalization** | `[1, 6, 64, 64]` (`NCHW`, `float32`), scaled via `raw_value / 10000.0f` |
| **Output Classes (10)** | `AnnualCrop`, `Forest`, `HerbaceousVegetation`, `Highway`, `Industrial`, `Pasture`, `PermanentCrop`, `Residential`, `River`, `SeaLake` |

---

### 2. Aerial Object Detection (`infer detect`)

* **Backbone & Dataset:** `YOLOv8n` exported at `320×320` resolution (`2,100` spatial anchors, `75%` fewer than `640×640`) trained on **VisDrone2019-DET**.
* **Model Artifact:** `/models/yolov8n_visdrone_320_static_int8.onnx` — **`5.32 MiB`** (`5,581,675 bytes`, `2.26×` smaller than `12 MB` FP32).
* **Quantization Agreement:** **`94.20%`** Agreement F1 (`95.67%` Precision, `92.77%` Recall) and **`95.69%`** mean matched box IoU vs. FP32 @ `320×320` (`conf >= 0.25`, `100` MD5-unseen images).

| Pipeline Stage | Details |
| :--- | :--- |
| **Input Device** | `/dev/frame` (`307,200 bytes`, `320 × 320 × 3`, `HWC`, `uint8`) |
| **Tensor & Normalization** | `[1, 3, 320, 320]` (`NCHW`, `float32`), scaled via `raw_value / 255.0f` |
| **Output & Post-Processing** | `[1, 14, 2100]` decoded with production threshold `conf >= 0.45` + class-aware Greedy NMS (`IoU > 0.45`) |
| **Output Classes (10)** | `pedestrian`, `people`, `bicycle`, `car`, `van`, `truck`, `tricycle`, `awning-tricycle`, `bus`, `motor` |

---

## Quick Start: Build & Run

### 1. Cross-Compile `infer` for AArch64

```bash
aarch64-linux-gnu-gcc -std=c11 -O2 -Wall -Wextra infer.c \
  -Ionnxruntime-arm64/include \
  -Lonnxruntime-arm64/lib \
  -lonnxruntime -lm \
  -Wl,-rpath,/usr/lib \
  -o infer
```

Verify the compiled binary (`72 KB` AArch64 ELF):

```bash
file infer && ls -lh infer
```

### 2. Boot QEMU and Run Inference

Start the virtual machine from the host:

```bash
./run.sh
```

Inside the QEMU guest shell:

```sh
export ORT_DISABLE_TELEMETRY=1

# Load kernel character drivers (if not auto-loaded at boot)
insmod /lib/modules/tile_drv.ko
insmod /lib/modules/frame_drv.ko

# Run aerial object detection
cat /data/test_det.raw > /dev/frame
infer detect

# Run multispectral land-cover classification
cat /data/highway.raw > /dev/tile
infer classify
```

### 3. Live Deployment & Streaming over SSH (Dropbear)

With QEMU port forwarding enabled (`hostfwd=tcp::2222-:22`):

```bash
# Push a newly compiled binary without rebuilding rootfs.img
cat infer | ssh -p 2222 root@localhost "cat > /usr/bin/infer && chmod +x /usr/bin/infer"

# Stream a raw frame directly into /dev/frame and run detection
cat objectdetection/test_det.raw | ssh -p 2222 root@localhost "cat > /dev/frame && infer detect"
```

---

## Sample Verified Outputs

### Object Detection (`infer detect` on `test_det.raw`)

```text
Detections (conf >= 0.45, after NMS): 6
- car             | conf=0.75 | box=(144.1, 208.6, 157.5, 240.7)
- car             | conf=0.74 | box=(158.0, 176.6, 169.0, 203.2)
- car             | conf=0.71 | box=(144.1, 170.1, 154.1, 197.0)
- car             | conf=0.55 | box=(101.2, 109.3, 118.3, 122.2)
- motor           | conf=0.48 | box=(162.1, 235.7, 166.9, 249.7)
- car             | conf=0.48 | box=(103.4, 91.6, 125.4, 104.3)
```

### Multispectral Classification (`infer classify` sample)

```text
Prediction: SeaLake (91.41%)
All probabilities:
  AnnualCrop               0.84%
  Forest                   0.89%
  HerbaceousVegetation     0.91%
  Highway                  0.97%
  Industrial               1.02%
  Pasture                  0.94%
  PermanentCrop            0.84%
  Residential              0.91%
  River                    1.29%
  SeaLake                  91.41%
```

*(Note: Feeding `data/highway.raw` independently predicts `Highway` as the Top-1 class. Setting `ORT_DISABLE_TELEMETRY=1` suppresses harmless ONNX Runtime HTTPS CA certificate warnings during offline execution.)*

---

## Why QEMU Instead of Simulation or Renode?

| Approach | Mechanism | Suitability for This Stack |
| :--- | :--- | :--- |
| **RTL / Cycle Simulation** | Gate-level hardware modeling (`10 Hz – 10 kHz`). | Too slow for practical Linux 6.6 boot and neural network iteration. |
| **Renode** | Functional SoC framework tailored to Cortex-M / RISC-V bare-metal & RTOS. | Lacks mature 64-bit ARMv8-A MMU + GICv3 + Linux 6.6 + heavy `ASIMD` throughput for ONNX Runtime. |
| **QEMU (`qemu-system-aarch64`)** | Dynamic Binary Translation (TCG) emulating full ARMv8-A CPU, MMU, GICv3, and VirtIO. | **Selected** — runs unmodified Linux 6.6.0 modules and ARM64 NEON ONNX Runtime kernels in seconds. |

---

## Benchmarks & Engineering Validity

All measurements were collected inside `qemu-system-aarch64` (`Linux 6.6.0 #1 SMP PREEMPT aarch64`, `1 vCPU`, `BogoMIPS: 125.00`, `1,024 MB` configured RAM / `907 MB` visible).

> **How to Interpret These Metrics:**
> * **Hardware-Invariant (Decision-Grade):** Model accuracy/agreement, storage sizes, peak resident memory (`VmHWM`), and page-fault behavior transfer directly to physical ARM64 hardware.
> * **Emulated Baseline Only:** Wall-clock latency and `FPS` reflect single-vCPU QEMU TCG translation (including process startup and `CreateSession()`), useful for relative comparison (`classify` vs. `detect`) rather than physical hardware SLAs.

### 1. Storage & Memory Footprint

| Component / Resource | Verified Measurement | Notes |
| :--- | :--- | :--- |
| **`rootfs.img` Total Capacity** | **`268 MB`** (`256 MiB`) | `262,144` 1K-blocks (`dumpe2fs` verified) |
| **Actual Used Filesystem Space** | **`91.35 MiB`** (**`35.68%`**) | `164.65 MiB` (`64.32%`) free; zero Python runtime |
| **`libonnxruntime.so.1.29.0`** | **`25 MB`** | Native AArch64 shared library (`ORT_API_VERSION 29`) |
| **EuroSAT INT8 Model** | **`3.57 MiB`** (`3,739,189 B`) | `3.47×` smaller than `12.40 MB` FP32 |
| **YOLOv8n INT8 Model** | **`5.32 MiB`** (`5,581,675 B`) | `2.26×` smaller than `12 MB` FP32 |
| **Kernel Drivers (`/lib/modules`)** | **`47.4 KB`** | `frame_drv.ko` (`40.1 KB`) + `tile_drv.ko` (`7.3 KB`) |
| **Unified Binary (`/usr/bin/infer`)** | **`72 KB`** | Single C11 ELF executable |
| **Idle Guest RAM** | **`36 MB`** used / `907 MB` visible | `0` swap |
| **Peak RSS (`VmHWM`) — Classify** | **`170.9 MB`** (`175,024 KB`) | `8` major ELF faults; `> 718 MB` free RAM |
| **Peak RSS (`VmHWM`) — Detect** | **`188.6 MB`** (`193,152 KB`) | `8` major ELF faults; `+17.7 MB` over classify |

### 2. Emulated Execution Timing (`QEMU Single-vCPU`)

| Metric | Classification (`infer classify`) | Object Detection (`infer detect`) | Notes |
| :--- | :--- | :--- | :--- |
| **Cold / Warm Run (`time`)** | `0.90 s` / `0.88 s` | `3.81 s` / `3.79 s` | Page cache removes disk jitter |
| **CPU Split (`busybox time -v`)** | `89.3%` user / `10.7%` sys | `96.6%` user / `3.4%` sys | Compute-bound `ASIMD` execution |
| **10-Run Mean Latency** | **`866 ms`** (`1.15 FPS`) | **`3,847 ms`** (`0.26 FPS`) | Includes `CreateSession()` per CLI call |

---

## Security Posture & Roadmap

* **Current Setup:** Device nodes `/dev/tile` and `/dev/frame` use `0666` (`rw-rw-rw-`) permissions to simplify userspace testing inside QEMU, and `infer` runs as a one-shot CLI process.
* **Next Engineering Steps:**
  1. Restrict device permissions to `0660` (`rw-rw----`) for `root` and an authorized sensor group, enforce key-only SSH, and verify model artifacts via `SHA-256`.
  2. Evaluate ground-truth `mAP@0.5` and lower-tail IoU percentiles (`Min IoU` / `p5`) across the full 548-image VisDrone validation set.
  3. Refactor `infer.c` into a persistent daemon separating one-time `CreateSession()` initialization from sequential `Run()` inference loops on physical AArch64 hardware.

---

## Dependencies & Disclosures

* **Core Stack:** Linux Kernel `6.6.0` (`AArch64`), BusyBox `1.36.1`, Dropbear `2024.85`, ONNX Runtime `1.29.0` (`ORT_API_VERSION 29`), QEMU (`qemu-system-aarch64`).
* **Excluded Build Artifacts:** `rootfs.img`, compiled kernel images, `*.ko`, `*.o`, `*.cmd`, and extracted upstream source trees are excluded from Git and regenerated via build scripts.
* **Third-Party & AI Assistance Disclosure:** Upstream dependencies, model weights, and datasets remain under their respective licenses. Portions of the C11 code, quantization workflows, and documentation were refined with an AI coding collaborator and verified empirically by the author.