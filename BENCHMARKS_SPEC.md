# Benchmarks Specification

## Hardware & Software Environment

| Component         | Specification                                              |
|:------------------:|:-----------------------------------------------------------:|
| Operating System  | CachyOS                                                    |
| CPU               | AMD Ryzen 5 5600                                           |
| GPU               | NVIDIA GeForce RTX 4060 (`sm_89`, `8 GB`)                |
| NVIDIA Driver     | `620.85.02`                                         |
| CUDA Toolkit      | CUDA 13.5                                                  |
| System RAM        | `15 GiB`                                              |
| Host C++ Compiler | `g++-14` |

## Build Configuration

All benchmarks are compiled in Release mode with CMake (`>= 4.2`) and CUDA C++20 support:

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DCMAKE_CUDA_HOST_COMPILER=$(which g++-14)
cmake --build build -j $(nproc)
```

Project-level CUDA flags configured in `CMakeLists.txt`:
- `CUDA_SEPARABLE_COMPILATION ON`
- `--use_fast_math`
- 256 threads per CUDA block (`block_threads` in `src/loop/propagators.cuh`)
- CUDA Unified Memory (`cudaMallocManaged`) for particle, hash map, and intermediate buffers

## Benchmark 1: Default Scene (Validation & Full-Run Timing)

Runs the unmodified `src/main.cu` scene end-to-end to measure full-simulation wall-clock performance and produce the XDMF/binary output used for physical validation plots.

### Scene Parameters

| Parameter | Value |
| :--- | :--- |
| Fluid block (`fluid_x × fluid_y × fluid_z`) | `10 × 10 × 12` (`1,200` dynamic particles) |
| Total particles (incl. static boundaries) | `7,452` |
| Particle spacing (`spacing`) | `0.025` |
| Tank footprint (`tank_x × tank_z`) | `28 × 12` |
| Wall height (`wall_height`) | `16` |
| Boundary thickness | `3` layers (`ceil(h / spacing)`) |
| Smoothing radius (`h`) | `0.0625` (`2.5 × spacing`) |
| Rest density (`ρ₀`) | `1000.0` |
| Speed of sound (`c_s`) | `30.0` |
| Polytropic index (`γ`) | `7.0` |
| Viscosity | `0.001` (regularization `0.01`) |
| Gravity | `(0, -9.81, 0)` |
| Time step (`dt`) | `0.00005` s |
| Total steps | `100,000` (`5.0` s simulated time) |
| Export interval (`export_every`) | Every `100` steps (plus step `1` and final step) |
| Spatial hash map size (`hashmap_size`) | `8,192` buckets |

### Timing Methodology

- **Measured runs:** `5` consecutive end-to-end runs timed via `date +%s%N` (nanosecond wall-clock, rounded to 4 decimal places in seconds). Wall-clock timing includes process startup, Unified Memory allocation, and XDMF/binary export every 100 steps.
- **Aggregation:** Trimmed mean of the middle `3` runs (dropping the fastest and slowest):
  - `trimmed_mean_s = (sorted[2] + sorted[3] + sorted[4]) / 3`
  - `ms_per_step = (trimmed_mean_s * 1000) / 100000`
  - `hz = 100000 / trimmed_mean_s`

### Validation Plots

| Plot | Asset | Metric & Reference |
| :--- | :--- | :--- |
| Dam-Break Surge Front | `assets/bench_dambreak.png` | Dimensionless surge front `X* = x_front / a` vs. `T* = t √(g / a)` against Martin & Moyce (1952) experimental data (far tank wall at `X* = 3.0`) |
| Bulk Density Error | `assets/bench_density_over_time.png` | Mean bulk density error (%) for particles with `ρ > 950 kg/m³` over `0–5 s` vs. `2%` reference line |
| Effective Mach Number | `assets/bench_mach_over_time.png` | In-tank effective Mach number (`v99.5 / c_s`) over `0–5 s` vs. WCSPH limit (`Ma = 0.10`) |

## Benchmark 2: GPU Resolution Scaling

Evaluates per-step runtime and particle throughput across three particle resolutions while keeping the physical domain geometry proportional.

### Configurations

| Dynamic Particles | Total Particles | `h / spacing` | Boundary Layers |
| :---: | :---: | :---: | :---: |
| `1,200` | `7,452` | `2.5×` | `3` |
| `4,608` | `18,000` | `2.5×` | `3` |
| `9,600` | `23,712` | `2.0×` | `2` |

*Note:* The `9,600`-particle configuration uses a `2.0×` smoothing-radius multiplier instead of `2.5×`, reducing both neighbor search volume per particle and static boundary thickness (`ceil(2.0) = 2` layers vs. `3`).

### Methodology

- **Steps & I/O:** `2,000` steps per run (`SCALE_STEPS = 2000`) with `export_every = 2000`
- **Runs:** `3` timed runs (`SCALE_RUNS = 3`) via `date +%s%N`.
- **Aggregation:** Median of 3 runs.
