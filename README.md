# ARM64 Embedded ONNX Runtime Inference

This project implements an ARM64/AArch64 embedded image-classification
pipeline running inside QEMU.

The system receives a multispectral tile through the `/dev/tile` Linux
character device and performs image classification using ONNX Runtime and
an ONNX model.

## Pipeline

```text
data/highway.raw
        |
        v
    /dev/tile
        |
        v
tile_drv Linux kernel driver
        |
        v
infer userspace application
        |
        v
HWC uint16 -> NCHW float32
        |
        v
Normalization by 10000.0
        |
        v
ONNX Runtime
        |
        v
Classification result
```

## Project components

- `driver/tile/tile_drv.c`
  Linux kernel driver exposing the `/dev/tile` character device.

- `driver/tile/Kbuild`
  Kernel module build configuration.

- `infer.c`
  Userspace application that reads the tile and runs ONNX Runtime inference.

- `data/highway.raw`
  Test input tile used by the inference pipeline.

- `mkimg.sh`
  Script used to build the root filesystem or QEMU image.

- `run.sh`
  Script used to start the ARM64 QEMU environment.

- `ai/`
  Helper scripts for model inspection, data preparation, and preprocessing.

- `preprocess_test.c`
  Test program for validating input preprocessing.

- `tile_read_test.c`
  Test program for reading data from `/dev/tile`.

- `ARC26_QEMU_AArch64_Benchmark_Validity_Report.pdf`
  Measurement log and validity assessment for the QEMU AArch64 test session.

## Input format

The input tile has the following format:

```text
Width:     64
Height:    64
Channels:  6
Type:      uint16
Layout:    HWC
Size:      64 x 64 x 6 x 2 = 49152 bytes
```

The SHA-256 checksum of the tested input file is:

```text
1ff270e57b3e40c6fcd75b1ec48a22a161315fc97f393b085165e953e476325d
```

The input is originally stored as:

```text
HWC uint16
```

The `infer` application converts it to:

```text
NCHW float32
```

The model input shape is:

```text
[1, 6, 64, 64]
```

Each input value is normalized using:

```text
normalized_value = raw_value / 10000.0
```

## Model classes

The model produces the following ten classes:

```text
AnnualCrop
Forest
HerbaceousVegetation
Highway
Industrial
Pasture
PermanentCrop
Residential
River
SeaLake
```

## Building the kernel module

The driver is built as a Linux kernel module for ARM64/AArch64.

The project uses the following Linux kernel version during development:

```text
Linux 6.6
```

The compiled kernel module is generated during the build process and is not
committed to Git.

Generated files such as the following are intentionally ignored:

```text
*.ko
*.o
*.cmd
Module.symvers
modules.order
```

## Building the userspace inference application

The inference application requires:

- An AArch64 cross-compiler
- ONNX Runtime for AArch64
- Linux system libraries
- The ONNX model file

An example cross-compilation command is:

```bash
aarch64-linux-gnu-gcc -O2 \
  -Ionnxruntime/include \
  -o infer infer.c \
  -Lonnxruntime/lib \
  -Wl,--no-as-needed \
  -Wl,-rpath,/usr/lib \
  -l:libonnxruntime.so.1.29.0 \
  -lm -ldl -lrt -lpthread
```

The resulting executable should be an ARM64/AArch64 binary.

Check the binary architecture with:

```bash
file infer
```

## Running inside QEMU

After building the kernel, driver, root filesystem, ONNX Runtime libraries,
model, and userspace application, start QEMU using:

```bash
./run.sh
```

Inside the ARM64 QEMU environment, run:

```sh
export ORT_DISABLE_TELEMETRY=1
cat /data/highway.raw > /dev/tile
/usr/bin/infer
```

The expected result is:

```text
Prediction: Highway (95.14%)
```

The tested sample was classified as:

```text
Highway
```

with a probability of:

```text
95.14%
```

## ONNX Runtime telemetry

ONNX Runtime may display the following warning when no CA certificate
bundle is available:

```text
No readable CA bundle was found; telemetry HTTPS uploads will be unavailable
```

This warning does not prevent local inference.

Telemetry can be disabled for the current shell with:

```sh
export ORT_DISABLE_TELEMETRY=1
```

## SSH access with Dropbear

The ARM64 root filesystem can include Dropbear as a lightweight SSH server.

When Dropbear is included in the generated root filesystem and QEMU is
configured with host port forwarding, the system can be accessed from the
host with:

```bash
ssh -p 2222 root@127.0.0.1
```

The exact SSH command depends on the port forwarding options configured in
`run.sh`.

The project uses the following Dropbear source version:

```text
Dropbear 2024.85
```

Dropbear source archives, generated binaries, and extracted source trees are
not committed to Git. They are downloaded or built as part of the image
creation process.

## Build dependencies

The development environment uses the following components:

```text
Linux kernel:       6.6
BusyBox:            1.36.1
Dropbear:           2024.85
ONNX Runtime:       1.29.0
Architecture:       ARM64/AArch64
Emulator:           QEMU
```

The exact build commands and URLs may depend on the host distribution and
cross-compilation environment.

## Generated files

The following files are intentionally not committed to Git:

- Generated root filesystem files
- `rootfs.img`
- Kernel binaries
- Compiled kernel modules
- Object files
- Downloaded third-party archives
- Extracted Linux, BusyBox, and Dropbear source trees
- ONNX Runtime binaries
- Generated temporary files

These files can be recreated by the build scripts or downloaded from their
respective official sources.

## Current status

The end-to-end ARM64 inference pipeline is operational:

```text
raw tile
  -> /dev/tile
  -> tile_drv
  -> infer
  -> ONNX Runtime
  -> image classification
```

The tested sample was classified as:

```text
Highway
```

with a probability of:

```text
95.14%
```

## Measured results (QEMU AArch64 session)

The following measurements were collected during the QEMU AArch64 test
session, evaluated on 2026-11-28. The QEMU guest was launched with 1024 MB
of RAM. The model is an INT8 quantized ONNX model.

### Validity classification

Because QEMU uses dynamic binary translation over host hardware rather than
cycle-accurate silicon modeling, each metric is classified into one of three
categories:

- **Reliable / Adoptable:** deterministic outputs, memory and storage
  footprints, and driver or functional behavior.
- **Indicative Average Only:** host-dependent wall-clock and CPU timings
  under emulation.
- **Requires Physical Hardware:** real wall-clock latency on a physical
  ARM64 board (such as a Raspberry Pi or RP2350-based board), power
  consumption, thermal behavior, and physical I/O timing.

### Results table

| Measurement | Recorded value | Validity | Notes |
|---|---|---|---|
| Driver boot readiness (`/dev/tile`) | 0.79 s after boot (`[0.792992]`); 49,152 B buffer; major 10, minor 125; mode 0666 | Adoptable (functional/order); Indicative Average (timestamp) | Confirms early module initialization and buffer readiness. The exact timestamp reflects host QEMU startup speed. |
| Total rootfs footprint (`/`) | 59.1 MB | Reliable / Adoptable | Python-free rootfs including ONNX Runtime and the INT8 model. |
| Inference binary size (`/usr/bin/infer`) | 18.0 KB | Reliable / Adoptable | Compiled C binary only; excludes `libonnxruntime.so` and the model file. |
| Kernel module size (`/lib/modules/tile_drv.ko`) | 8.0 KB | Reliable / Adoptable | Compiled size of the out-of-tree character device driver. |
| Guest system RAM (`free -m`) | 907 MB total; 36 MB used; 819 MB free; 812 MB available; 0 swap | Reliable / Adoptable | Guest accounting under a 1 GiB QEMU VM. Firmware or reserved memory leaves 907 MB visible to Linux. |
| Process peak virtual memory (`VmPeak`) | 27,180 kB (26.54 MB) | Reliable / Adoptable | Peak address space reserved by `infer` and the loaded ONNX Runtime libraries. |
| Process resident set snapshot (`VmRSS`) | 512 kB | Indicative Average / point-in-time | Captured immediately after launch, before full library and model paging. Use `VmPeak` as the peak memory bound. |
| Kernel-to-user read time (`cat /dev/tile > /dev/null`) | real 0.00 s; user 0.00 s; sys 0.00 s | Adoptable (sub-10 ms bound); physical I/O pending | Copying 48 KB from the static kernel buffer is negligible compared to inference. Physical DMA or sensor bus timing needs real hardware. |
| 10-run cold latency (`time infer > /dev/null`) | 0.88, 0.87, 0.94, 0.88, 0.96, 0.90, 0.87, 0.94, 0.90, 0.92 s | Indicative Average (emulated cold run) | Includes process spawn, ONNX Runtime initialization, model load, HWC-to-NCHW conversion, and inference. |
| Mean, range, and CPU split (10 runs) | Mean 0.904 s (904 ms); range 0.87–0.96 s; average user ~0.754 s; average sys ~0.114 s | Indicative Average; physical board required | Useful only as an emulated baseline. Real latency claims require physical ARM64 hardware. |
| Classification output and probabilities | Highway (95.14%); River 0.69%; PermanentCrop 0.67%; Industrial 0.63%; AnnualCrop 0.53%; Pasture 0.53%; HerbaceousVegetation 0.48%; SeaLake 0.45%; Forest 0.44%; Residential 0.44% | Reliable / Adoptable | Deterministic output of the INT8 model on `highway.raw`, independent of QEMU timing jitter. |
| Power and thermal behavior | Not measured on QEMU | Requires physical hardware | QEMU does not model real silicon power draw or thermal throttling. |

### Explanation of the measurements

**Driver initialization.** The kernel log shows `tile_drv` loading as an
out-of-tree module at 0.789615 s and registering `/dev/tile` with a 49,152-byte
buffer at 0.792992 s. The log then records `new tile loaded` at 216.999210 s,
when `/data/highway.raw` was written. The sequence and buffer registration
are valid. The 0.79 s elapsed time reflects QEMU startup on the host and is
not a physical board boot time.

**Storage footprints.** The rootfs occupies 59.1 MB, `infer` is 18.0 KB, and
`tile_drv.ko` is 8.0 KB. These are structural build artifacts. They show that
the image is lightweight and contains no Python runtime.

**Memory accounting.** `free -m` reports 907 MB total and 36 MB used under a
1024 MB QEMU guest. During execution, `VmPeak` reached 27,180 kB. `VmPeak`
measures reserved virtual address space, so it is an upper bound on memory
use rather than the physical memory consumed.

**Early RSS snapshot.** The 512 kB `VmRSS` value was read right after `infer`
was launched in the background, before the runtime and model finished
loading. It does not represent steady-state memory use.

**Kernel read timing.** Reading the 48 KB buffer through `/dev/tile` completed
in under 10 ms, the resolution of BusyBox `time`. This confirms that the
virtual buffer copy adds negligible overhead. It does not measure physical
sensor or bus latency.

**Inference latency.** Ten cold runs of `infer` took 0.87 to 0.96 s, with a
mean of 0.904 s. Each run starts the process, loads ONNX Runtime, converts the
input, and runs inference. These figures are an emulated baseline and must not
be reported as real hardware latency.

**Classification output.** `infer` classified `highway.raw` as Highway with
95.14% probability. The next most likely class was River at 0.69%. Model
inference is deterministic over the input tensor, so this result holds
regardless of QEMU timing.

### Validity limits

The following claims are not supported by the QEMU session and require
physical ARM64 hardware before they are made:

- Real-world inference latency
- Power consumption
- Thermal behavior and throttling
- Physical sensor or DMA timing

## Report contents

The file `ARC26_QEMU_AArch64_Benchmark_Validity_Report.pdf` is a four-page
measurement log prepared for the ARC'26 Student Track. It contains:

- **Page 1:** Evaluation rule and the start of the master measurement table,
  covering driver readiness, rootfs size, binary size, kernel module size,
  and guest RAM.
- **Page 2:** The remainder of the master table, covering `VmPeak`, `VmRSS`,
  kernel read time, the 10-run latency series, the CPU split, the
  classification output, and the power and thermal entry.
- **Page 3:** Detailed explanations for driver initialization, storage
  footprints, guest memory accounting, the early RSS snapshot, and kernel
  read timing, each with a validity verdict.
- **Page 4:** Detailed explanations for the 10-run latency series, including
  the physical hardware boundary, and for the classification output and
  probability distribution.

Each metric in the PDF carries one of the three validity categories described
above, so the report can be cited without overstating what QEMU can show.

## SSH access and telemetry notes

Dropbear and ONNX Runtime telemetry are covered in the sections above.
Neither affects the measurements in this report.

## Third-party components

This project uses third-party components, including:

- Linux
- BusyBox
- Dropbear
- QEMU
- ONNX Runtime
- The ONNX model
- Remote-sensing test data

Each third-party component remains subject to its own license.

The MIT license in this repository applies only to the original project code
unless otherwise stated. It does not replace or override the licenses of
third-party components.

## AI assistance disclosure

Parts of the userspace inference code, build commands, debugging process,
and documentation were developed or refined with assistance from an AI
coding assistant.

The project author reviewed, compiled, integrated, and tested the final
implementation. The ARM64 inference pipeline was verified in QEMU using
the `/dev/tile` device, ONNX Runtime, and the ONNX model.

The project author remains responsible for reviewing the code, testing,
security, runtime behavior, and licensing requirements.
