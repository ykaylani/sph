# ykaylani/sph
A CUDA GPU-accelerated fluid simulation written in C++20 using Weakly Compressible Smoothed Particle Hydrodynamics (WCSPH).

![WCSPH Simulation](assets/demo.gif)

## How it works

Each simulation step runs on the GPU in five stages:

1. **Spatial hashing:** Particles are mapped to a uniform 3D grid (cell width $h$), sorted by cell hash with Thrust, and indexed into per-cell ranges for $O(1)$ neighborhood lookup.
2. **Density & pressure:** Each particle queries its $3 \times 3 \times 3$ neighboring cells, accumulates density with the Wendland C2 kernel, and computes pressure via the Tait equation of state (clamped at zero).
3. **Forces:** Symmetric pressure, regularized viscosity, and gravity accelerations are evaluated across neighboring fluid and static boundary particles.
4. **Integration:** Dynamic particle velocities and positions are advanced with semi-implicit Euler ($v \leftarrow v + a\,\Delta t$, $x \leftarrow x + v\,\Delta t$) using double-buffered position arrays.
5. **Export:** At fixed intervals, particle positions, density, pressure, and accelerations are written to binary XDMF files (`output/sphdata.xmf`) for visualization in ParaView.


## Default scene

The scene is hard-coded in `main()` (`src/main.cu`):

| Setting | Value |
| ----- | ----- |
| Fluid block | 10 × 10 × 12 dynamic particles (1,200 total), `0.025` spacing |
| Tank footprint | 28 × 12 (`tank_x` × `tank_z`), `wall_height` 16 |
| Boundary thickness | 3 layers (`ceil(h / spacing)`), static particles |
| Particle mass | Computed via `wendlandLatticeMass(rest_density, smoothing_radius)` |
| Smoothing radius (`h`) | `0.0625` (`2.5 * spacing`) |
| Rest density | `1000.0` |
| Speed of sound | `30.0` |
| Polytropic index | `7.0` |
| Viscosity | `0.001` (regularization `0.01`) |
| Gravity | `(0, -9.81, 0)` |
| Time step (`dt`) | `0.00005` s |
| Steps | `100,000` (5.0 s of simulated time) |
| Export interval | Every 100 steps (plus step 1 and the final step) |
| Spatial hash map size | `8,192` buckets |

## Building

You need a C++ and CUDA toolchain with CUDA C++20 support (including Thrust, which ships with the CUDA Toolkit) and CMake 4.2 or newer, as set in `CMakeLists.txt`.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

A Release build is recommended. `CMakeLists.txt` enables CUDA separable compilation (`CUDA_SEPARABLE_COMPILATION ON`) and passes `--use_fast_math` for CUDA targets. On Windows, it also passes `-Xcompiler=/Zc:preprocessor`.

## Running

```bash
./build/sph
```

The executable takes no command-line arguments and writes its output to `output/sphdata.bin` (raw `float32` particle arrays) and `output/sphdata.xmf` (XDMF 2.0 temporal collection with `Polyvertex` topology) in the current working directory.

## Benchmarks

Benchmarked with an **NVIDIA GeForce RTX 4060** (CUDA 13.5, `sm_89`) and **AMD Ryzen 5 5600**. Full test setups and hardware specifications are documented in [BENCHMARKS_SPEC.md](BENCHMARKS_SPEC.md).

### Validation & Accuracy

![Dam Break](assets/bench_dambreak.png)

Tracks the Martin & Moyce (1952) experimental surge front closely across the collapse. The slightly faster advance between $T^* \approx 1.0$ and wall impact (far wall at $X^* = 3.0$) is typical of coarse-resolution, low-viscosity WCSPH.

![Density Error](assets/bench_density_over_time.png)

Mean bulk density error starts near `0%` and plateaus around `~2.4%` after collapse (t > 0.8s). Because the `10 × 10 × 12` fluid block spreads into a ~3.6-layer sheet across the `28 × 12` tank floor while the smoothing radius spans `2.5` particle spacings, most bulk particles remain within one smoothing radius of the free surface, which introduces mild kernel truncation.

![Mach Number](assets/bench_mach_over_time.png)

The in-tank effective Mach number ($v_{99.5} / c_s$) stays below the standard `Ma = 0.10` weakly compressible limit for the entire `5.0 s` run, peaking near `0.094` during initial collapse and impact before settling around `0.065–0.070` as low-viscosity sloshing persists.

### GPU Scaling

Step time and particle throughput across increasing problem sizes on the RTX 4060 (`2,000` steps per run, median of `3` runs):

![GPU Step Time / Particle Count](assets/bench_step_time.png)

Between `1,200` and `4,608` dynamic particles (`7,452` to `18,000` total), step time rises only slightly (`0.73 ms` to `0.80 ms`), showing that smaller scenes are dominated by per-step kernel launch and sorting overhead rather than raw compute. *Note:* The `9,600`-particle run (`0.52 ms`) uses a `2.0×` smoothing-radius multiplier instead of `2.5×` (reducing neighbor search volume and boundary thickness from `3` to `2` layers), which accounts for its lower latency.

![GPU Throughput / Particle Count](assets/bench_throughput.png)

Effective dynamic-particle throughput increases from `1,635k` to `5,755k` particle-steps/s as larger particle counts improve GPU occupancy, reaching `18,393k` particle-steps/s in the `9,600`-particle (`2.0×` smoothing radius) configuration.

## Configuration

Edit the constants and rebuild:

| What | Where |
| ----- | ----- |
| Tank/fluid dimensions, spacing, smoothing radius, physical parameters, hash map size, steps, `dt`, export interval | `src/main.cu` |
| `SceneSettings` struct defaults | `src/scene/scene_settings.h` |
| Precomputed GPU constants (`uloadConstants`) | `src/scene/constants.cuh` |
| Gravity acceleration | `src/kernel/external_forces/gravity.cu` |
| CUDA block size (`block_threads`) | `src/loop/propagators.cuh` |

## Notes

* Particle mass is stored in the `w` component of `positions_one` and `positions_two`. Static boundary particles are stored contiguously after dynamic fluid particles (`statics_start = dynamic_particle_count`).
* All particle, hash map, and intermediate buffers are allocated with CUDA Unified Memory (`cudaMallocManaged`).
* Released under the MIT License (see `LICENSE`).