# Compatible Weight-Adjusted Mass Preconditioning: reproduction code

This repository contains the code and data needed to reproduce the numerical results of

> J. Owezarek and W. Barham, *Compatible Weight-Adjusted Mass Preconditioning*, [preprint (2026)](https://arxiv.org/abs/2612.17006).

It provides an implementation of the WeigHt-Adjusted Mass (WHAM) preconditioner for mass matrices of mapped tensor-product spline de Rham spaces, built on the finite element library [PSYDAC](https://github.com/pyccel/psydac), and the scripts of the four numerical experiments of Section 6.

## Contents

```
implementation/
    wham_preconditioner.py       WHAM preconditioner (construct_wham_preconditioner)
    kronecker_preconditioner.py  Kronecker preconditioner used for comparison
    domains.py                   mappings of the paper (Colella, Kite, Colella3D, Blade, WigglyHalfAnnulus)
    tensors.py                   anisotropic material tensor of experiment 4
    utils.py                     helper functions
    sympde_settings.py           skips SymPDE's symbolic linearity check (see Notes)
experiments/
    experiment1/                 Section 6.1: condition numbers, convergence rates, domains (Figures 1-4)
    experiment2/                 Section 6.2: comparison with other preconditioners (Tables 1-3)
    experiment3/                 Section 6.3: PCG iterations and timings, eigenvalues (Tables 4-7, Figure 5)
    experiment4/                 Section 6.4: anisotropic Maxwell problem (Figures 6-7)
```

Each experiment folder has its own README describing its scripts. Each experiment is split into a `get_*` script, which computes the data and writes it to text files in `data*/`, and a `plot_*` or `make_*_tables` script, which produces the figures or LaTeX tables of the paper from these files. The plotting and table scripts only require NumPy and Matplotlib.

## Installation

The results were obtained with Python 3.12.3 on Ubuntu 24.04 with the package versions in `requirements.txt`. PSYDAC needs a Fortran compiler, an MPI library and HDF5 with MPI support, for example on Ubuntu:

```sh
sudo apt install gfortran libopenmpi-dev openmpi-bin libhdf5-openmpi-dev
```

Create a virtual environment, build h5py with MPI support from source, and install the remaining packages:

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

export CC="mpicc" HDF5_MPI="ON" HDF5_DIR=/usr/lib/x86_64-linux-gnu/hdf5/openmpi   # path of the HDF5 library with MPI support
pip install h5py==3.16.0 --no-cache-dir --no-binary h5py

pip install -r requirements.txt
```

PSYDAC is installed from its GitHub repository at commit [`2f50395`](https://github.com/pyccel/psydac/commit/2f50395da0b3537f0f14cdb0cb22e85877a75d3f) of the `devel` branch, since the LST preconditioner of Loli, Sangalli and Tani used in experiments 2-4 is not contained in any PSYDAC release yet. See the [PSYDAC installation guide](https://github.com/pyccel/psydac#installation) for other systems.

## Running the experiments

The scripts import the package `implementation`, so the root folder of this repository must be on the Python path. Run each script from its own folder:

```sh
export PYTHONPATH=/path/to/this/repository
cd experiments/experiment1
python get_experiment1_data.py --help
```

Called without arguments, each `get_*` script computes all data of the paper (except the finest meshes of Figure 2 and the snapshots of Figure 6, see the table); options allow computing a subset (domains, numbers of cells, degrees, spaces, preconditioners). By default, new results are merged into the existing data file of the same domain: rows of recomputed cases are replaced, all other rows are kept. All computations are serial.

| Result in the paper | Folder | Compute the data | Produce the figure or table |
|---|---|---|---|
| Figure 1 (domains) | `experiment1` | `python domain_to_vtu.py` | ParaView, from `domains_vtu/` |
| Figure 2 (convergence rates) | `experiment1` | `python get_experiment1_rates.py`, then `python get_experiment1_rates.py --domains Colella Kite --ncells 512 --spaces 0` | `python plot_experiment1_rates.py` → `Figures/rates_2d_M0.png` |
| Figures 3, 4 (condition numbers) | `experiment1` | `python get_experiment1_data.py` | `python plot_experiment1_data.py` → `Figures/cn_{2d,3d}_{unpre,wham}.png` |
| Tables 1-3 (comparison of preconditioners) | `experiment2` | `python get_experiment2_data.py` | `python make_experiment2_tables.py` → `Tables/cns_comp_*.tex` |
| Tables 4-7 (PCG iterations and timings) | `experiment3` | `python get_experiment3_data.py` | `python make_experiment3_tables.py` → `Tables/pcg_*.tex` |
| Figure 5 (eigenvalue distribution) | `experiment3` | `python get_experiment3_eigenvalues.py` (and `get_experiment3_data.py` for the iteration counts) | `python plot_experiment3_eigenvalues.py` → `Figures/eigenvalues_M1_n16_p6.png` |
| Figure 6 (Maxwell snapshots) | `experiment4` | `python get_experiment4_data.py --preconditioners wham --snapshots 0 2 4 6 8 10 --time-limit 3600 --data-dir <scratch folder>` | ParaView, from `fields/` |
| Figure 7 and Section 6.4 (Maxwell timings) | `experiment4` | `python get_experiment4_data.py` | `python plot_experiment4_data.py` → `Figures/maxwell_runtime.png` |

The plotting and table scripts also print the numbers quoted in the text of the paper. The snapshots of Figure 6 are computed in a separate run, so that writing them does not affect the timings of Figure 7. This run writes its timings to a scratch folder (any path; it is created if needed) instead of `data/`, and its time limit is raised so that the simulation reaches the final time T = 10 despite the time spent on writing the snapshots.

## Notes

**Data.** The data in the `data*/` folders are those of the paper. They were computed in October 2026 with an earlier version of this code, before the clean-up described in the disclaimer below, in a different environment: a local development version of PSYDAC with small local modifications, SymPDE 0.19.3 with the linearity check disabled in its source code (see below), NumPy 2.5.1 and SciPy 1.17.1. In December 2026, all `get_*` scripts were rerun with the code and package versions of this repository on the same laptop. The rerun reproduced all iteration counts, discrete energies and eigenvalues of experiment 3 exactly, and all condition numbers up to relative differences below 10⁻⁸, while all setup and solve times were 10–15 % longer; we did not determine the cause. With these longer times, the simulation of experiment 4 with the LST preconditioner reached only 19700 of the 20000 time steps within the time limit of 10 minutes; use `--time-limit` to allow more time.

**Timings.** The setup times, solve times and timings of the paper were measured on a laptop with an Intel Core i7-1355U processor (10 cores, 12 threads) and 32 GB of memory, running Ubuntu 24.04 in high-performance power mode, with the default multithreading of NumPy and SciPy (OpenBLAS). They vary between runs and machines; the iteration counts, condition numbers and eigenvalues do not, up to rounding.

**SymPDE linearity check.** When PSYDAC discretizes a bilinear form on a mapped domain, SymPDE pulls the form back to the logical domain and checks symbolically that it is linear. For the mappings and the material tensor of the experiments, this check takes tens of seconds per form and would dominate the setup times, in particular in experiment 4 (about 50 s instead of 4 s for the WHAM preconditioner). All forms are linear by construction, and the check does not change any result. The `get_*` scripts therefore call `skip_sympde_linearity_check()` from `implementation/sympde_settings.py`, and the timings of the paper were measured without the check.

**Compiled kernels.** PSYDAC and pyccel compile the assembly kernels on first use and cache them in the folders `__psydac__/`, `__gpyccel__/` and `__epyccel__/` next to the scripts. The first run of a script therefore takes longer.

## Disclaimer on the use of AI

The design of the experiments and the WHAM implementation are human. Most experiment scripts were generated by AI (Claude, Anthropic) as improvements of human-written scripts; the README of each experiment folder states which files were generated and how they relate to their human-written predecessors. While preparing this repository, the code was further adapted with AI assistance: unused code was removed, the preconditioner was renamed to WHAM as in the paper, and the code was made compatible with the pinned PSYDAC version (`implementation/sympde_settings.py` and the class `_DirichletProjectorWithBcs` in `implementation/wham_preconditioner.py`). These changes do not change any computed result, which was checked against the original data.

## License

This repository, including the data, figures and tables, is licensed under the MIT License; see [`LICENSE`](LICENSE).
