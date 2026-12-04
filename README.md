# CudaSift

GPU-accelerated SIFT feature extraction, descriptor matching, RANSAC homography
estimation, and image warping onto a common canvas &mdash; exposed as a small,
stable C API (`cusift.h`, every symbol prefixed `cusift_`) usable from C, C++,
and Python.

This is a maintained fork of Mårten Björkman's
[Celebrandil/CudaSift](https://github.com/Celebrandil/CudaSift), restructured
into a proper library with a clean public interface, fused pipelines,
deterministic RANSAC, error reporting, device-memory estimation, and Python
bindings. Version 3.0 renamed the whole public surface; see
[docs/migration-3.0.md](docs/migration-3.0.md) for the old-to-new tables.

---

## Features

- **SIFT detection and 128-d descriptors** on the GPU using the original
  CudaSift Difference-of-Gaussians pyramid and Lowe's descriptor.
- **Brute-force descriptor matching** on the GPU, recording the best and
  second-best similarity per keypoint for the ratio test.
- **RANSAC** estimators for both an 8-DOF projective **homography** (4-point
  DLT) and a 4-DOF **similarity** transform (2-point closed form), followed by
  **least-squares refinement** over the inliers (AVX2/FMA on x86 hosts).
- **Image warping** to a common canvas (CPU or GPU), plus the canvas geometry
  on its own: size, origin and where each image's corners land.
- **Pipelines** that fuse extract, match, estimate and warp into one call,
  reusing the device-resident images across stages.
- **Error reporting without exceptions or return codes**: a thread-local error
  record after every call, an optional size-capped log file, and an optional
  callback, so the library is usable from C and from other languages.
- **Device-memory estimation** for every stage, so callers can pre-flight
  their budget before allocating.
- **Embedded-ready**: validated inputs, no silent clamps, every allocation
  checked, a process-local device reset for recovery from sticky CUDA errors,
  and a build default that covers every GPU the toolkit supports.
- **Python bindings** via `ctypes`, packaged under `cusift_py/`.
- **Concurrency-safe**: per-call device contexts replace the original
  `__constant__` / `__device__` globals, so multiple host threads or processes
  can share a single GPU.

## Project layout

```
include/
    cusift.h                 Public C API (the only header callers need)
src/
    cusift.cu                Public API implementation
    cudaSiftH.{cu,h}         Host-side SIFT pipeline
    cudaSiftD.{cu,h}         Device kernels (ScaleDown, Laplace, FindPoints, ...)
    cudaImage.{cu,h}         Pitched device image wrapper
    matching.cu              Descriptor matching + RANSAC kernels
    geomFuncs.{c,h}          AVX2/FMA host-side IRLS homography refinement
    cudautils.h              Error handling, warp-shuffle helpers
    RAII_Guards.hpp          Device/host pointer guards
    cudaSift.h               Internal aggregate header
test/
    main.cpp                 20-test correctness/regression suite
    speed.cpp                Multi-resolution benchmarking harness
    img1.png, img2.png       Sample image pair
docs/
    migration-3.0.md         2.x -> 3.0 rename tables
    image-stitching-with-homography.pdf
                             How the library goes from matches to aligned canvases
    common-canvas-mathematics.pdf
                             The projective geometry of the canvas and the warp
    kernel-correctness-fixes-v2.3.0.md
                             v2.3.0 kernel fixes, and what initial_blur means
cusift_py/
    cusift/                  Python package (ctypes bindings)
examples/
    cuda_optimize.py         Optuna-based parameter tuning example
CMakeLists.txt
cmake/
    cusiftConfig.cmake.in    Template consumed by find_package(cusift)
```

## Requirements

- CUDA Toolkit 11.0 or newer (tested against 13.x).
- A C++17 compiler (MSVC 2019+, GCC 9+, Clang 10+).
- CMake 3.23 or newer.
- (Optional) An AVX2/FMA-capable x86 CPU for the vectorised refinement path;
  other hosts use the scalar fallback.
- (Optional) Python 3.8+ for `cusift_py`.

By default the build compiles one cubin per **major** architecture your
toolkit supports plus PTX for the newest (`CUSIFT_CUDA_ARCHITECTURES=all-major`).
A cubin for X.0 runs on every X.y, so this covers every GPU the toolkit can
drive, including Jetson Orin (8.7). For a build tuned to one board pass
`-DCUSIFT_CUDA_ARCHITECTURES=87` (Orin) or `72` (Xavier, CUDA 11/12 toolkits;
CUDA 13 no longer supports Volta-class parts), and pass
`-DCUSIFT_ALL_CUDA_ARCHS=ON` for a cubin per minor architecture. The project
writes `CMAKE_CUDA_ARCHITECTURES` from this setting on every configure, so a
value cached by an earlier configure (or passed directly) is replaced, with a
status message saying so.

## Building

```bash
git clone https://github.com/rct-scientific-proc/CudaSift.git
cd CudaSift
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j
```

CMake options:

| Option                      | Default     | Description                                     |
| --------------------------- | ----------- | ----------------------------------------------- |
| `CUSIFT_BUILD_SHARED`       | `OFF`       | Build `cusift` as a shared library (DLL/.so).   |
| `CUSIFT_USE_FAST_MATH`      | `OFF`       | Compile CUDA with `--use_fast_math`.            |
| `CUSIFT_CUDA_ARCHITECTURES` | `all-major` | Architectures to build for (`CMAKE_CUDA_ARCHITECTURES` syntax). |
| `CUSIFT_ALL_CUDA_ARCHS`     | `OFF`       | Build for every architecture supported by NVCC. |
| `CUSIFT_ENABLE_AVX2`        | `ON`        | Vectorise the refinement on x86 hosts.          |
| `CUSIFT_ENABLE_OPENMP`      | `ON`        | Thread the host-side warp (adds an OpenMP runtime dependency). |
| `CUSIFT_BUILD_MATLAB`       | `OFF`       | Also build `cusift_matlab`, the `loadlibrary`-friendly library for MATLAB ([matlab/README.md](matlab/README.md)). |
| `CUSIFT_STATIC_RUNTIME`     | `OFF`       | Link the C/C++ runtime into the shared libraries (`/MT`, `-static-libstdc++`), for hosts such as MATLAB that carry their own. |

To install:

```bash
cmake --install build --prefix install
```

This installs the `cusift` library, the `cusift_demo` and `cusift_speed`
executables, and the public header `include/cusift.h`.

## Running the tests

After building, run the full regression suite against the bundled sample
images:

```bash
./build/Release/cusift_demo test/img1.png test/img2.png
```

Expected output ends with:

```
========================================
Results: 20 passed, 0 failed, 20 total
```

For benchmarking across multiple input resolutions:

```bash
./build/Release/cusift_speed test/img1.png test/img2.png
```

Reference figures for one system, from 640×360 to 7680×4320, are under
[Performance](#performance).

## Input intensity range

The default options assume grayscale float32 images with intensities in
**[0, 1]** (an 8-bit image divided by 255, a 16-bit one by 65535). The only
option that depends on the intensity scale is `contrast_threshold`, which is
compared against Difference-of-Gaussians responses in the image's own units;
its default, 2/255 ≈ 0.00784, corresponds to two grey levels of an 8-bit
image. Every other step (edge test, sub-pixel refinement, orientation,
descriptors, matching, homography, warping) is invariant to the intensity
scale, so data in any other range gives the same keypoints once
`contrast_threshold` is scaled by the same factor.

Versions up to 3.0 assumed [0, 255] and defaulted `contrast_threshold` to
2.0. Code that still feeds [0, 255] data should either divide the pixels by
255 or set `contrast_threshold = 2.0`; with the new default unchanged it
would get a threshold 255 times too low and far more, weaker keypoints. The
Python and MATLAB wrappers scale images loaded from files (and MATLAB
integer images) to [0, 1] themselves.

## Quick start (C/C++)

```cpp
#include "cusift.h"
#include <vector>
#include <cstdio>

int main()
{
    cusift_init();

    // Two grayscale float32 images, row-major, values in [0, 1], in host memory
    // (an 8-bit image divided by 255).
    std::vector<float> img1, img2;
    int w1, h1, w2, h2;
    /* ... fill in img1, img2, w1/h1, w2/h2 ... */

    cusift_image in1{img1.data(), w1, h1};
    cusift_image in2{img2.data(), w2, h2};

    cusift_extract_options extract_opts;
    cusift_default_extract_options(&extract_opts);   // contrast_threshold 2/255, for [0, 1]
    /* For [0, 255] data instead: extract_opts.contrast_threshold = 2.0f; */

    cusift_homography_options homography_opts;
    cusift_default_homography_options(&homography_opts);
    homography_opts.seed = 42;        // repeatable; 0 draws a random seed

    cusift_keypoints kp1{}, kp2{};    // zero-initialise once; reusable across calls
    float H[9];
    int inliers = 0;

    cusift_align(&in1, &in2, &kp1, &kp2, &extract_opts, &homography_opts, H, &inliers);

    cusift_error_record err;
    if (cusift_last_error(&err)) {
        std::fprintf(stderr, "%s: %s (%s:%d)\n", err.function, err.message, err.file, err.line);
        return 1;
    }

    /* H is a row-major 3x3 mapping image-1 to image-2 coordinates;
       inliers is the RANSAC inlier count. */

    cusift_keypoints_free(&kp1);
    cusift_keypoints_free(&kp2);
}
```

To get the two images on a common canvas as well, call `cusift_align_and_warp`
with two extra `cusift_image` outputs (release them with `cusift_image_free`),
or `cusift_align_and_warp_to_device` to keep them on the GPU.

The build exports a `cusift::cusift` CMake target you can consume from a
downstream project after `find_package(cusift CONFIG REQUIRED)` (the install
step writes `cusiftConfig.cmake` and a versioned `cusiftConfigVersion.cmake`)
or via `add_subdirectory()`:

```cmake
find_package(cusift CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE cusift::cusift)
```

## Quick start (Python)

```python
import numpy as np
from PIL import Image
from cusift import CuSift, HomographyOptions

sift = CuSift()                      # finds build/Release/cusift.dll or libcusift.so

# float32 in [0, 1], the range the default options assume (a file path works
# too: extract("test/img1.png") loads and scales it the same way)
img1 = np.asarray(Image.open("test/img1.png").convert("L"), dtype=np.float32) / 255
img2 = np.asarray(Image.open("test/img2.png").convert("L"), dtype=np.float32) / 255

kp1, kp2, matches, H, inliers = sift.align(
    img1, img2, homography_options=HomographyOptions(seed=42))
print(f"{len(kp1)} and {len(kp2)} keypoints, {inliers} inliers, H =\n{H}")
kp1.free(); kp2.free()

# or stage by stage
kp1, kp2 = sift.extract(img1), sift.extract(img2)
matches = sift.match(kp1, kp2)
H, inliers = sift.estimate_homography(kp1)
warped1, warped2 = sift.warp(img1, img2, H)       # NaN where no source covers a pixel
canvas = sift.compute_canvas(H, *img1.shape[::-1], *img2.shape[::-1])

# pre-flight device-memory estimate in bytes (also memory_extract/_match/_homography/_warp)
need = sift.memory_pipeline(*img1.shape[::-1], *img2.shape[::-1])
```

`ExtractOptions` and `HomographyOptions` carry the same field names and
defaults as the C structs. See `cusift_py/cusift/cusift.py` for the full
surface and `cusift_py/test.py` for a runnable example.

## MATLAB

Build with `-DCUSIFT_BUILD_MATLAB=ON -DCUSIFT_STATIC_RUNTIME=ON` to get
`cusift_matlab`, a self-contained shared library with a flat C surface
(`include/cusift_matlab.h`) that MATLAB loads with `loadlibrary`; no MEX
file is involved. The `CuSift` class in [matlab/](matlab/) wraps it:

```matlab
sift = CuSift();
[kp1, kp2, H, inliers] = sift.align(imread('test/img1.png'), imread('test/img2.png'));
[w1, w2] = sift.warp(img1, img2, H);
```

See [matlab/README.md](matlab/README.md) for loading, options and lifetimes.

## API surface

All public functions live in [`include/cusift.h`](include/cusift.h) and are
documented inline.

| Function | Purpose |
| --- | --- |
| `cusift_version`, `cusift_init`, `cusift_device_reset` | Library version; device selection; process-local recovery from a sticky CUDA error. |
| `cusift_last_error`, `cusift_set_error_log`, `cusift_set_error_callback`, `cusift_error_log_dropped` | Error reporting: thread-local record, log file, callback. |
| `cusift_default_extract_options`, `cusift_default_homography_options` | Fill an options struct with the documented defaults. |
| `cusift_extract` | DoG detection + descriptors. |
| `cusift_match` | Brute-force descriptor matching of a query set against a train set. |
| `cusift_estimate_homography` | RANSAC homography or similarity with refinement; several attempts via the options. |
| `cusift_compute_canvas` | Canvas size, origin and corner positions for a homography, without warping. |
| `cusift_warp`, `cusift_warp_to_device` | Warp both images to the common canvas, output on the host or the device. |
| `cusift_extract_and_match`, `cusift_align`, `cusift_align_and_warp`, `cusift_align_and_warp_to_device` | Fused pipelines. |
| `cusift_keypoints_free`, `cusift_image_free`, `cusift_device_image_free` | Resource release. |
| `cusift_keypoints_save_json` | Persist a keypoint set, descriptors included. |
| `cusift_memory_extract`, `_match`, `_homography`, `_warp`, `_pipeline` | Pre-flight device-memory accounting per stage. |

## Error handling

The library never throws across the C boundary and never returns error codes.
Every public function (except the resource-release and error-sink setters)
clears the thread-local error state on entry; ask for it after the call:

```c
cusift_error_record err;
if (cusift_last_error(&err)) {
    /* err.function, err.file, err.line, err.cuda_error, err.cuda_error_name,
       err.message; the strings stay valid until the next library call on
       this thread */
}
```

Argument problems (NULL pointers, out-of-range options, images outside
8 to 65535 pixels per side, a cudaMalloc pointer passed as a host image) are
reported the same way rather than by crashing.

### Error log and callback

Every error, and the few warnings the library can emit (the AVX2 refinement
path refusing to run on a CPU without AVX2, a device free failing during
cleanup), can also be appended to a file and delivered to a callback,
independent of the thread-local state:

```c
cusift_set_error_log("", 0);                        /* "" = <temp dir>/cusift-errors.log, 0 = 1 MiB cap */
cusift_set_error_log("/var/log/cusift.log", 4u << 20);
cusift_set_error_log(NULL, 0);                      /* off (the default) */
cusift_set_error_callback(my_handler, user_data);   /* NULL disables */
```

Each line carries a UTC timestamp, severity, thread id, the public function,
source location, CUDA error code and name, and the message. When a line would
push the file past the cap, the file is renamed to `<path>.1` and restarted, so
disk use is bounded at twice the cap. Logging never fails the call being
logged; records that could not be written are counted by
`cusift_error_log_dropped()`. The file can also be enabled without a code
change through `CUSIFT_ERROR_LOG=<path>` (or `default`) and
`CUSIFT_ERROR_LOG_MAX_BYTES`, read on the first error if `cusift_set_error_log`
was never called.

## Device memory estimation

The `cusift_memory_*` family sizes the GPU budget without allocating anything:

```c
size_t bytes = cusift_memory_pipeline(w1, h1, w2, h2, &extract_opts, &homography_opts);
```

The peak typically occurs during SIFT extraction (the scale-space pyramid).
Returned values include all temporary buffers as well as the caller-visible
keypoint and warped-image allocations. Once a homography is known,
`cusift_compute_canvas` gives the exact warp output size instead of the 2x
bound the estimate assumes. Measured peaks are listed under
[Performance](#memory), together with a correction the pipeline estimate
needs for larger images.

## Performance

Reference figures from one desktop system. They depend on the GPU, on the
image content (through the number of keypoints) and on the options, so time
your own images on your own hardware with `cusift_speed`
(see [Running the tests](#running-the-tests)).

- **GPU:** NVIDIA GeForce RTX 4070, 12 GB, driver 621.40; it also drove the
  desktop during the runs.
- **CPU:** Intel Core i7-12700F, 12 cores / 20 threads.
- **Software:** Windows 11, CUDA Toolkit 13.5, MSVC 19.51.
- **Library:** cusift 3.0.0, Release build with the default CMake options, as
  a shared library.

**Images.** Image 1 is a 7680×4320 window, at native resolution, of NASA's
public-domain
[Blue Marble](https://commons.wikimedia.org/wiki/File:Land_shallow_topo_2048.jpg)
mosaic (land surface with shaded topography, 21600×10800). Image 2 is the same
ground seen through a known homography: a 4° rotation, 5 % zoom, a shift of
about 7 % of the frame and slight perspective. The smaller sizes are
area-averaged from that 8K pair, so every size holds the detail a sensor of
that size would record, not an upscaled small image. All images are 8-bit,
each with its own Gaussian noise of one grey level (standard deviation), and
are converted to float32 in [0, 1].

**Method.** Each function is called through the C API on images already in
host memory, with the default options (`max_keypoints` 32768, 5 octaves,
10 000 RANSAC iterations) and a fixed seed. The time is wall-clock time around
the call, so it includes the uploads, downloads and allocations the call
makes. The calls were made from Python through `ctypes`, which adds about a
microsecond to each, so the figures are those of the compiled library. They
do not include the work the `cusift_py` wrapper methods do after a call
returns, such as building a Python object for every keypoint; that was not
timed. Each figure is the median of 25 to 500 calls (about 3 seconds of calls,
within those limits), after 3 warm-up calls. Two complete runs differed by
less than 6 % on every figure, apart from the sub-millisecond CPU warp at
640×360 (0.45 and 0.63 ms). At every size the returned homography was checked
against the known one: it places the image corners within 0.7 px of the truth
up to 2560×1440 and within 2.7 px at the larger sizes.

### Speed

Stages, median milliseconds per call:

| Image size | Megapixels | Keypoints (image 1 / image 2) | `cusift_extract` (one image) | `cusift_match` | `cusift_estimate_homography` | `cusift_warp` (GPU) | `cusift_warp` (CPU) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 640×360 | 0.2 | 1346 / 1271 | 1.91 | 0.16 | 0.66 | 1.20 | 0.45 |
| 1280×720 | 0.9 | 3939 / 3695 | 4.95 | 0.92 | 1.02 | 3.40 | 1.50 |
| 1920×1080 | 2.1 | 7553 / 7066 | 8.49 | 2.81 | 1.48 | 7.29 | 3.26 |
| 2560×1440 | 3.7 | 12545 / 11594 | 13.0 | 5.97 | 1.98 | 12.4 | 5.74 |
| 3840×2160 | 8.3 | 25881 / 24056 | 27.4 | 22.5 | 4.10 | 27.4 | 12.9 |
| 5120×2880 | 14.7 | 32768 / 32768 | 43.3 | 36.8 | 5.04 | 48.8 | 23.2 |
| 7680×4320 | 33.2 | 32768 / 32768 | 78.8 | 38.2 | 5.01 | 107 | 54.2 |
| 1920×1080, bundled pair | 2.1 | 4007 / 4243 | 7.32 | 1.03 | 1.03 | 6.20 | 2.38 |

Pipelines, median milliseconds per call:

| Image size | `cusift_align` | `cusift_align_and_warp` | `cusift_align_and_warp_to_device` | Pairs per second (`cusift_align`) |
| --- | ---: | ---: | ---: | ---: |
| 640×360 | 4.45 | 6.63 | 6.06 | 224 |
| 1280×720 | 11.2 | 14.3 | 11.8 | 89 |
| 1920×1080 | 19.9 | 26.4 | 21.2 | 50 |
| 2560×1440 | 33.0 | 44.2 | 33.7 | 30 |
| 3840×2160 | 79.7 | 110 | 84.4 | 12.5 |
| 5120×2880 | 128 | 177 | 134 | 7.8 |
| 7680×4320 | 178 | 287 | 188 | 5.6 |
| 1920×1080, bundled pair | 14.6 | 19.6 | 15.4 | 68 |

- From 5120×2880 up, both images reach the default `max_keypoints`.
  Matching compares every keypoint of one image with every keypoint of the
  other, so it levels off near 37 ms there, while extraction keeps growing
  with the pixel count.
- A pipeline call costs less than its stages called one by one: at 7680×4320,
  178 ms for `cusift_align` against 201 ms for two extractions, a match and an
  estimate.
- `cusift_warp` on the GPU uploads both images and downloads both canvases,
  and that traffic, not the warp itself, is most of its time: inside the
  pipeline, where the images are already on the device, the warp adds roughly
  1 to 10 ms to `cusift_align` when the canvases stay there
  (`cusift_align_and_warp_to_device`). On this CPU the OpenMP path of
  `cusift_warp` was about twice as fast as its GPU path at every size.
- The last row is the repository's own `test/img1.png` and `test/img2.png`,
  for comparison with a local run.

### Memory

Peak device memory while a call runs, in MiB above the idle level of the
process. The values were read from NVML, which a second thread polled
continuously during the call; NVML reports in 2 MiB steps on this system.
The columns marked "estimate" are what the `cusift_memory_*` functions return
for the same arguments.

| Image size | `cusift_extract` | `cusift_memory_extract` (estimate) | `cusift_warp` (GPU) | `cusift_align` | `cusift_align_and_warp` | `cusift_memory_pipeline` (estimate) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 640×360 | 32 | 48 | 6 | 52 | 54 | 66 |
| 1280×720 | 72 | 83 | 20 | 94 | 100 | 101 |
| 1920×1080 | 132 | 140 | 40 | 156 | 174 | 158 |
| 2560×1440 | 214 | 220 | 72 | 248 | 278 | 238 |
| 3840×2160 | 450 | 449 | 152 | 498 | 570 | 467 |
| 5120×2880 | 774 | 768 | 268 | 850 | 980 | 786 |
| 7680×4320 | 1688 | 1683 | 592 | 1834 | 2148 | 1701 |

- The CUDA context of the process is not in these figures or in any estimate.
  It held about 140 MiB on this system.
- `cusift_match` and `cusift_estimate_homography` hold only the keypoint sets:
  36 MiB and 20 MiB at every size with the default `max_keypoints`, against
  estimates of 36 and 19 MiB from `cusift_memory_match` and
  `cusift_memory_homography`. `cusift_align_and_warp_to_device` peaks where
  `cusift_align_and_warp` does.
- The warp figures are for the canvas of this image pair, 1.3 times the area
  of one input. A larger canvas raises them.
- `cusift_memory_extract` reserves sort space for `max_keypoints` keypoints,
  so it is above the measured peak while the images yield fewer (up to
  2560×1440 here). At the larger sizes it is 1 to 6 MiB below the measured
  peak.
- `cusift_memory_pipeline` falls short of the measured peak of
  `cusift_align_and_warp` from 1920×1080 up, and of `cusift_align` from
  2560×1440 up: 1701 MiB against 2148 MiB for `cusift_align_and_warp` at
  7680×4320. The pipeline keeps the pyramid buffer and both device images
  allocated until it returns, so its peak is the pyramid plus both keypoint
  sets, both images and both canvases, and the estimate does not add those
  together. Until it does, add `cusift_memory_warp` to it: that sum is above
  every measured row here, and stays above them with the worst-case canvas.

## License

MIT. Original copyright &copy; 2017 Mårten Björkman; ongoing modifications
&copy; rct-scientific-proc. See [LICENSE](LICENSE) for the full text.

## References

- Lowe, D. "Distinctive Image Features from Scale-Invariant Keypoints."
  *International Journal of Computer Vision*, 60(2), 91&ndash;110, 2004.
- Björkman, M., Bergström, N., Kragic, D. "Detecting, segmenting and
  tracking unknown objects using multi-label MRF inference." *CVIU*, 118,
  111&ndash;127, January 2014.
- Upstream project: <https://github.com/Celebrandil/CudaSift>
