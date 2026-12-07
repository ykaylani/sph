# Changelog
All notable changes to this project will be documented in this file.

## [Unreleased]

### Added
- CUDA/C++20 project structure and CMake build configuration
- GPU spatial hashing and neighbor-cell indexing
- WCSPH density and pressure calculations
- Pressure and viscosity force calculations
- Verlet particle integration
- Static boundary particles (floor and walls)
- CSV and XDMF data export
- Poly6 and Wendland C2 smoothing kernels

### Fixed
- Negative pressure values in the equation of state
- Gravity direction
- Hash-cell range indexing
- CUDA kernel launch ordering
- Initial Verlet position update
- Verlet kernel launch syntax

### Changed
- Reorganized the simulation loop around the WCSPH propagator
- Separated hashing, solver, and integration kernels into dedicated modules
- Centralized smoothing-kernel calculations and shared constants
- Standardized hashing interfaces and particle-count naming
- Updated CSV field ordering and exporter particle counts
- Included boundary particles in hashing and density calculations
- Updated CUDA and CMake build options

### Removed
- Standalone Verlet implementation
- Separate pressure and viscosity source files