# ARM64 Embedded Multi-Modal ONNX Runtime Inference

This project implements a zero-Python, C-based ARM64/AArch64 embedded edge-AI inference system running on a custom Linux 6.6 environment inside QEMU.

The system exposes two custom Linux kernel character devices—`/dev/tile` for multispectral satellite imagery and `/dev/frame` for aerial RGB frames—allowing a unified userspace C application (`infer`) to execute quantized INT8 models via the ONNX Runtime C API.

---

## System Architecture & Pipelines

```text
  [Multispectral Tile]                     [Aerial RGB Frame]
   data/highway.raw                       objectdetection/test_det.raw
          |                                           |
          v                                           v
      /dev/tile                                   /dev/frame
   (49,152 bytes)                              (307,200 bytes)
          |                                           |
          v                                           v
     tile_drv.ko                                 frame_drv.ko
          \                                           /
           +--------------------+--------------------+
                                |
                                v
                   infer [classify | detect]
                    (Userspace C11 Binary)
                                |
          +---------------------+---------------------+
          |                                           |
          v                                           v
 HWC uint16 -> NCHW float32                  HWC uint8 -> NCHW float32
   Normalize (/ 10000.0)                       Normalize (/ 255.0)
          |                                           |
          v                                           v
 model_int8_static.onnx            yolov8n_visdrone_320_static_int8.onnx
    [1, 6, 64, 64]                             [1, 3, 320, 320]
          |                                           |
          v                                           v
  Softmax (10 Classes)                 Box Decode + Confidence + NMS
          |                                           |
          v                                           v
 Land-Use Classification               Bounding Boxes, Classes & Scores
```

---

## Project Components

* `driver/tile/tile_drv.c` & `driver/tile/Kbuild` — Out-of-tree Linux kernel character driver exposing `/dev/tile` (49,152-byte kernel buffer).
* `driver/frame/frame_drv.c` & `driver/frame/Kbuild` — Out-of-tree Linux kernel character driver exposing `/dev/frame` (307,200-byte `vmalloc` kernel buffer).
* `infer.c` — Unified userspace inference engine supporting dual execution modes (`infer classify` and `infer detect`), HWC-to-NCHW tensor transposition, normalization, ONNX Runtime C API execution, Softmax, and Non-Maximum Suppression (NMS).
* `data/highway.raw` — Multispectral test tile (`64 × 64 × 6`, `uint16`).
* `objectdetection/` — YOLOv8n VisDrone ONNX models (`FP32` and static `INT8`), static quantization scripts (`export_static_int8.py`), raw frame generator (`make_test_raw.py`), and test input (`test_det.raw`).
* `mkimg.sh` — Script used to populate and pack the ext4 `rootfs.img`.
* `run.sh` — Script used to boot the ARM64 Linux kernel and root filesystem in QEMU.
* `ai/` — Helper scripts for model inspection, quantization, and preprocessing validation.
* `preprocess_test.c` & `tile_read_test.c` — Standalone validation utilities for preprocessing and device I/O.

---

## Input & Model Specifications

### 1. Multispectral Land-Use Classification (`infer classify`)

| Parameter | Specification |
| :--- | :--- |
| **Device Node** | `/dev/tile` (`tile_drv.ko`) |
| **Raw Input Layout** | `64 × 64 × 6` (`HWC`, `uint16`, `49,152 bytes`) |
| **Test File SHA-256** | `1ff270e57b3e40c6fcd75b1ec48a22a161315fc97f393b085165e953e476325d` |
| **Model File** | `model_int8_static.onnx` (`3.6 MB`, Static INT8) |
| **Input Tensor Shape** | `[1, 6, 64, 64]` (`NCHW`, `float32`) |
| **Normalization** | `raw_value / 10000.0` |
| **Output Classes (10)** | `AnnualCrop`, `Forest`, `HerbaceousVegetation`, `Highway`, `Industrial`, `Pasture`, `PermanentCrop`, `Residential`, `River`, `SeaLake` |

### 2. Aerial Object Detection (`infer detect`)

| Parameter | Specification |
| :--- | :--- |
| **Device Node** | `/dev/frame` (`frame_drv.ko`) |
| **Raw Input Layout** | `320 × 320 × 3` (`HWC`, `uint8`, `307,200 bytes`) |
| **Model File** | `yolov8n_visdrone_320_static_int8.onnx` (`5.3 MB`, quantized from `12 MB` FP32) |
| **Input Tensor Shape** | `[1, 3, 320, 320]` (`NCHW`, `float32`) |
| **Normalization** | `raw_value / 255.0` |
| **Output Tensor Shape** | `[1, 14, 2100]` (`4` box coordinates + `10` class scores across `2,100` anchors) |
| **Post-Processing** | Confidence threshold (`>= 0.45`) + Greedy Non-Maximum Suppression (`IoU > 0.45`) |
| **Output Classes (10)** | `pedestrian`, `people`, `bicycle`, `car`, `van`, `truck`, `tricycle`, `awning-tricycle`, `bus`, `motor` |

---

## Building the Kernel Modules & Userspace Application

### Kernel Drivers (`Linux 6.6` AArch64)

Both `tile_drv.ko` and `frame_drv.ko` are built out-of-tree against the target ARM64 Linux 6.6 kernel source tree (`ARCH=arm64 CROSS_COMPILE=aarch64-linux-gnu-`). Compiled artifacts (`*.ko`, `*.o`, `*.cmd`, `Module.symvers`, `modules.order`) are excluded from Git.

### Userspace Inference Binary (`infer`)

Cross-compile `infer.c` against the AArch64 ONNX Runtime 1.29.0 headers and shared library:

```bash
aarch64-linux-gnu-gcc -O2 -Wall -Wextra infer.c \
  -Ionnxruntime-arm64/include \
  -Lonnxruntime-arm64/lib \
  -lonnxruntime -lm \
  -Wl,-rpath,/usr/lib \
  -o infer
```

Verify the target binary architecture:

```bash
file infer
# Expected: ELF 64-bit LSB pie executable, ARM aarch64, version 1 (SYSV), dynamically linked
```

---

## Running Inside QEMU

Start the emulated ARM64 target from the host:

```bash
./run.sh
```

Inside the QEMU guest shell, load the drivers, feed the raw sensor buffers, and execute inference:

```sh
export ORT_DISABLE_TELEMETRY=1

# 1. Load kernel modules (if not auto-loaded in /etc/init.d/rcS)
insmod /lib/modules/tile_drv.ko
insmod /lib/modules/frame_drv.ko

# 2. Run Object Detection (YOLOv8n INT8)
cat /data/test_det.raw > /dev/frame
infer detect

# 3. Run Multispectral Classification (INT8)
cat /data/highway.raw > /dev/tile
infer classify
```

### Verified Execution Output

**Object Detection (`infer detect`):**

```text
Detections (conf >= 0.45, after NMS): 6
- car             | conf=0.75 | box=(144.1, 208.6, 157.5, 240.7)
- car             | conf=0.74 | box=(158.0, 176.6, 169.0, 203.2)
- car             | conf=0.71 | box=(144.1, 170.1, 154.1, 197.0)
- car             | conf=0.55 | box=(101.2, 109.3, 118.3, 122.2)
- motor           | conf=0.48 | box=(162.1, 235.7, 166.9, 249.7)
- car             | conf=0.48 | box=(103.4, 91.6, 125.4, 104.3)
```

**Multispectral Classification (`infer classify`):**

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

*(Note: Without `ORT_DISABLE_TELEMETRY=1`, ONNX Runtime prints a benign warning regarding missing CA certificates for HTTPS telemetry; this does not affect local inference.)*

---

## SSH Access & Live Streaming with Dropbear

The root filesystem includes **Dropbear 2024.85** (`dropbear` server and `dbclient` client). Once `dropbear` is running inside QEMU with host port forwarding configured in `run.sh` (`hostfwd=tcp::2222-:22`):

```bash
# Interactive SSH session from host
ssh -p 2222 root@localhost

# Deploy updated binary without rebuilding rootfs.img
cat infer | ssh -p 2222 root@localhost "cat > /usr/bin/infer && chmod +x /usr/bin/infer"

# Stream a raw frame directly into /dev/frame and trigger inference remotely
cat objectdetection/test_det.raw | ssh -p 2222 root@localhost "cat > /dev/frame && infer detect"
```

---

## Emulation Architecture: Why QEMU Over Simulation or Renode

| Approach / Tool | Execution Mechanism | Role in This Project |
| :--- | :--- | :--- |
| **Simulation** | High-level mathematical/behavioral modeling of hardware without running real target OS binaries. | Not used for target runtime; unsuitable for validating real Linux kernel drivers or AArch64 ELF binaries. |
| **Renode** | Functional peripheral and multi-node SoC framework (strongest on bare-metal/RTOS Cortex-M/RISC-V). | Not selected; lacks the mature SMP AArch64 + MMU + Linux 6.6 + heavy SIMD (`asimd`/NEON) throughput needed for ONNX Runtime. |
| **QEMU (`qemu-system-aarch64`)** | Dynamic Binary Translation (TCG) emulating full ARMv8-A CPU, MMU, GIC, and VirtIO peripherals. | **Selected**; executes unmodified Linux 6.6 kernel modules, glibc/BusyBox userspace, and ONNX Runtime ARM64 NEON kernels. |

---

## Measured Benchmarks & Engineering Validity (QEMU AArch64)

Measurements were collected on **2026-12-01** inside `qemu-system-aarch64` (`Linux 6.6.0 #1 SMP PREEMPT aarch64`, single vCPU `BogoMIPS: 125.00`, features: `fp asimd evtstrm aes pmull sha1 sha2 crc32 cpuid`, `1024 MB` configured guest RAM).

### Methodological Validity Classification

Because QEMU uses host-dependent dynamic binary translation rather than cycle-accurate silicon modeling, every metric is categorized into one of three engineering tiers:

1. **Adoptable / Decision-Grade:** Deterministic model outputs, storage footprints, peak physical RAM (`Maximum RSS`), and kernel driver behavior. Valid for deployment sizing and functional sign-off.
2. **Indicative Average Only:** Emulated wall-clock latency, CPU utilization, and throughput (`FPS`). Valid for relative comparisons (`classify` vs. `detect`) under identical QEMU conditions, **not** as real-time hardware guarantees.
3. **Requires Physical Hardware:** True wall-clock latency, DMA/sensor bus timing, power draw (mW), and thermal throttling—must be measured on physical ARM64 silicon (e.g., Raspberry Pi, NVIDIA Jetson, or NXP i.MX8).

### 1. Storage & Memory Footprint (Adoptable / Decision-Grade)

| Resource Metric | Measured Value | Notes / Headroom |
| :--- | :--- | :--- |
| **Root Filesystem (`/` on `/dev/root`)** | `65.3 MB` used / `229.9 MB` total | **`147.8 MB` (`69%`) free space**; Python-free image |
| **`/usr/lib` (ONNX Runtime + glibc)** | `46.0 MB` | `70.4%` of total used disk footprint |
| **`/models` (Both INT8 ONNX Models)** | `8.9 MB` (`3.6 MB` + `5.3 MB`) | `13.6%` of total used disk footprint |
| **`/data` (Test Input Buffers)** | `349.0 KB` | `highway.raw` (`48 KB`) + `test_det.raw` (`300 KB`) |
| **`/lib/modules` (Kernel Drivers)** | `50.0 KB` | `frame_drv.ko` (`40.1 KB`) + `tile_drv.ko` (`7.3 KB`) |
| **`/usr/bin/infer` (Unified Binary)** | `23.0 KB` (disk) / `70.1 KB` (apparent) | Single C executable handling both pipelines |
| **Guest RAM at Idle (`free -m`)** | `36 MB` used / `907 MB` visible | **`818 MB` available** (`0` swap) |
| **Peak RSS — Classification (`busybox time -v`)** | `175,024 KB` (`170.9 MB`) | Leaves **`> 645 MB` free RAM** during execution |
| **Peak RSS — Object Detection (`busybox time -v`)** | `193,152 KB` (`188.6 MB`) | Only **`+10.4%` (`+17.7 MB`)** overhead over classification |

### 2. Execution Latency & Throughput Comparison (Indicative Average Only)

*Note: All timings below represent **cold-process end-to-end execution** (process spawn + `libonnxruntime.so` dynamic linking + model graph initialization + driver `read()` + HWC-to-NCHW preprocessing + `Run()` + post-processing).*

| Metric | Classification (`infer classify`) | Object Detection (`infer detect`) | Relative Comparison |
| :--- | :--- | :--- | :--- |
| **Cold Run (`time`)** | `0.90 s` (`user: 0.76s`, `sys: 0.10s`) | `3.81 s` (`user: 3.60s`, `sys: 0.13s`) | `4.23×` slower |
| **Warm Page-Cache Run (`time`)** | `0.88 s` (`user: 0.71s`, `sys: 0.14s`) | `3.79 s` (`user: 3.60s`, `sys: 0.11s`) | Stable after first disk read |
| **Profiled Run (`busybox time -v`)** | `0.89 s` (`96%` CPU, `8` major faults) | `3.92 s` (`97%` CPU, `8` major faults) | Compute-bound (`user` > `94%`) |
| **10-Run Total (`for i in 1..10`)** | `8.66 s` (`user: 7.28s`, `sys: 1.04s`) | `38.47 s` (`user: 36.52s`, `sys: 1.20s`) | Consistent across repeated runs |
| **Mean End-to-End Latency** | **`866 ms`** | **`3,847 ms`** | `4.44×` (`25×` more pixels + NMS) |
| **Emulated Throughput** | **`1.15 FPS`** | **`0.26 FPS`** | Single-threaded QEMU TCG baseline |

---

## Build Dependencies & Excluded Artifacts

```text
Linux Kernel:       6.6.0 (AArch64)
BusyBox:            1.36.1
Dropbear:           2024.85
ONNX Runtime:       1.29.0 (ARM64)
Target ISA:         ARM64 / AArch64 (FP + ASIMD/NEON)
Emulator:           QEMU (qemu-system-aarch64)
```

Generated build artifacts (`rootfs.img`, compiled kernel images, `*.ko`, `*.o`, `*.cmd`, downloaded toolchains/archives, and extracted upstream source trees) are intentionally excluded from Git and recreated via the build scripts.

---

## Third-Party Components & AI Assistance Disclosure

* **Third-Party Licenses:** Linux, BusyBox, Dropbear, QEMU, ONNX Runtime, pretrained/quantized model weights, and remote-sensing/aerial datasets remain subject to their respective upstream licenses. The repository license applies solely to original project source files.
* **AI Assistance Disclosure:** Portions of the userspace C inference implementation, quantization scripts, cross-compilation workflows, debugging steps, and technical documentation were developed or refined with assistance from an AI coding collaborator. All code, kernel modules, and benchmarks were reviewed, compiled, integrated, and empirically verified by the project author in QEMU.