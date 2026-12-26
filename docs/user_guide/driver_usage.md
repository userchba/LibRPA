# Driver Usage

## Data preparation

To run the LibRPA driver for RPA/*GW* calculation, you need to export necessary
data from atomic-basis first-principles code.
The data include

- Atomistic structure
- one-particle orbital energies, occupation numbers and wave functions
- Bloch vectors used in periodic calculation
- Triple co-efficients of resolution of identity (RI)
- Coulomb matrix under the auxiliary basis for RI

### FHI-aims

Export of data required by LibRPA from FHI-aims is supported since the release version
231212 and also in the latest master branch. You can switch it on by adding to your `control.in` file:

```text
output librpa
# legacy switch before 240507 release
print_librpa_input .true.
```

It will dump necessary data files for many-body computation tasks.
Please refer to the FHI-aims manual for more details of the `output librpa` tag.

### ABACUS

Similar to the case with FHI-aims, the latest master branch of ABACUS supports the export of files required by LibRPA.
You only need to add the following line to the `INPUT` file of ABACUS:

```text
rpa 1
```

## LibRPA job

### Input file

Before triggering the LibRPA driver, an input file named `librpa.in` is required
at the working directory. An example is below:

```ini
task = rpa
input_dir = .
nfreq = 16
cs_threshold = 1e-4
```

The driver will read the parameters defined in the file and run the calculation
Please refer to the [guide page of runtime parameters](runtime_parameters)
for more information about the driver and API parameters.

By default, `input_preset = fhi-aims` (also accepted as `aims`) preserves the
historical driver filenames,
including `stru_out`, `basis_out`, `band_out`, `mommat_ks_kpt_*.dat`,
`Cs_data_*`, and `coulomb_mat_*` under `input_dir`. For current ABACUS output,
select:

```ini
input_preset = abacus
```

This selects the short reader-v1 names: `stru_out.txt`, `band_out.txt`,
`vxc.txt`, `bz_sample.txt`, `basis_map.txt`, `wfc_basis.txt`,
`aux_basis.txt`, `aux_basis_s.txt`, `KS_wfc_*`, `Cs_*`, `Cs_shrink_*`,
`sinvS_*`, `V_cut_*`, and `V_full_*`. It also changes `prefix_velocity` to
`velocity_matrix`.

PyATB head/wing sidecars retain their `KS_eigenvector_*` filename contract.
LibRPA reads those files independently of the `KS_wfc_*` ABACUS preset.

For ABACUS datasets produced before
[PR #7849](https://github.com/deepmodeling/abacus-develop/pull/7849)
(merge commit [`42f8ad905d56`](https://github.com/deepmodeling/abacus-develop/commit/42f8ad905d567e965ae53fc554498bdc7e9ccbcc) on `develop`), select:

```ini
input_preset = abacus-legacy
```

If a host code exports the same data under different names, set the corresponding `fn_*` or `prefix_*` driver parameters in `librpa.in`:

```ini
fn_eigocc_scf = band_out_alt
prefix_lri_coeff = Cs_data_alt
prefix_coul_full = coulomb_mat_alt
prefix_coul_cut = coulomb_cut_alt
```

### Crystal symmetry

Set `use_symmetry = t` in `librpa.in` to use crystal symmetry for EXX, RPA/χ₀
and GW. The driver builds the symmetry context from operations in `stru_out`,
basis metadata and k-point grids. The selected stages automatically use
eligible reductions, including LibGDLA χ₀ and GW intermediate reuse and
scalar full-grid k-star reconstruction. Supply orbitals and RI data consistent
with those operations.

Use `use_symmetry = f` for a full-grid calculation without crystal symmetry.
This requires full input data when the calculation would otherwise restore
missing k points. The global setting overrides all three stage switches.
Existing inputs without it keep their per-stage behavior. The default
is off.

### QSGW with an optional band path

Use `task = qsgw` for molecular and periodic QSGW. The driver also computes the
band-path channel when the file selected by `fn_band_kpath_info` (default
`band_kpath_info`) exists under `input_dir`; this requires matching band
energies, wavefunctions, and full Vxc matrices. Without the metadata file,
only the SCF grid is computed, including for periodic inputs. The driver
does not infer geometry or create a path. `qsgw` is the only QSGW task name;
older inputs must switch their task value to `qsgw`.

Mixing is selected automatically after SCF input validation. One global SCF k
point with a full BvK mesh product of 1 permits `none` or `linear`; other SCF
meshes force effective `none` with beta 1, including a one-point IBZ of a larger
mesh. The default mixer remains `none`. For a single-k supercell, for example:

```ini
qsgw_mixer = linear
qsgw_mixing_beta = 0.2
```

The log records requested/effective mixer, SCF count and mesh. This input
convention does not detect physical isolation: a Gamma-only solid also enters
the single-k route and can use `none`. Band-path presence/count does not affect
the route; grid and path use the same effective beta. Geometry, Coulomb and
head/wing settings remain unchanged. Remove the obsolete `qsgw_system_type`
key from input files.

With band inputs, the existing band-cut options remain active and each
iteration writes `KS_band_spin_S_N.dat`, `EXX_band_spin_S_N.dat`, and
`QSGW_band_spin_S_N.dat` for plotting. Native per-update QP diagnostics are
written when `qsgw_output_qp = true`; see [QSGW](qsgw.md#quasiparticle-roots-during-iteration). The driver writes energy data rather
than PNG figures. Continue a checkpoint with the same band-channel presence
and original band inputs. See [QSGW](qsgw.md) for the full Vxc input, analytic
head/wing feedback, output and restart requirements.

### Native G0W0 head/wing velocity

For analytic head/wing correction, the standalone `g0w0` driver and its
`g0w0_band` alias take the velocity from `option_velocity`. `option_velocity =
native` builds it internally from the original DFT H(R), S(R), and r(R) instead
of reading an external velocity matrix. Velocity is evaluated in the SCF
eigenframe already loaded by the driver, retaining the SCF energies,
wavefunctions, occupations, and frequency/response prescription. No velocity
export or second eigensolve is required. Every analytic option (3, 4, 53)
accepts both sources.

An ABACUS example, in addition to the ordinary RI/Coulomb and mean-field inputs, is:

```ini
task = g0w0
input_preset = abacus
replace_w_head = true
option_dielect_func = 3
option_velocity = native
g0w0_fn_hr = OUT.ABACUS/data-HR-sparse_SPIN0.csr
g0w0_fn_sr = OUT.ABACUS/data-SR-sparse_SPIN0.csr
g0w0_fn_rr = OUT.ABACUS/data-rR-sparse.csr
g0w0_hr_unit = Ry
g0w0_rr_unit = Bohr
use_symmetry = false
```

Native velocity requires `replace_w_head = true`. For options 3 and 53 the
shared Wc implementation consumes the analytic wings. Direct library/API callers
use option 3, 4, or 53 and either supply velocity through the public setter or
construct it with `librpa_prepare_native_velocity`.

The source selector is `option_velocity`, with `pyatb` (default) and `native`:

```ini
option_dielect_func = 3
option_velocity = native
```

Use filenames that match the producer. For two collinear spin channels, also set
`g0w0_fn_hr_spin1` to the second spin's Hamiltonian. Paths can be absolute or relative
to `input_dir`; H, S and r retain their independent real-space supports. H units
can be `Ha`, `Ry` or `eV`, and position units `Bohr` or `Angstrom`. Units are decoded
once into Ha/Bohr. S is dimensionless, and the structure reader supplies the lattice
in Bohr. Option 4 uses the same native velocity for the existing analytic head-only
prescription. The `g0w0_band` task alias accepts the same options.

The current native mode requires complete square AO/band frames, with scalar or SOC
wavefunctions. Both a uniform full-BZ mesh and a symmetry-reduced grid whose k stars
cover the full mesh are accepted; SOC additionally needs the magnetic spin operations.
The calculation is distributed from the files to the head and wing. Every rank reads
an equal share of the nonzeros, and the operators stay sparse. The Bloch sums and the
projection use block-cyclic matrices, on the k-point group grids with
`use_kpara_scf_eigvec = true` and on the grid of all ranks otherwise. Only the pairs of
a possibly occupied lower band and an upper band are kept, on the rank that evaluates
their wing contribution, so no rank holds a complete velocity matrix. For a
symmetry-reduced grid, the wavefunctions of the expanded mesh, the velocity, head and
wing always use k-point groups of the full mesh.

The calculation checks the metric residual against 1e-6, Hamiltonian frame and
Hermiticity residuals against 1e-4 eV, and the imaginary velocity diagonal against
1e-8 Ha Bohr. These input checks establish frame consistency within their tolerances;
they do not certify material or basis convergence.

For options 3, 4, and 53, the default `option_velocity = pyatb` preserves the
existing reader: it looks for a velocity matrix produced by an external optical
code under `pyatb_librpa_df/`. When ABACUS writes the real-space H(R), S(R) and
r(R) blocks, prefer `option_velocity = native` — LibRPA then differentiates
those blocks itself and no external velocity file is needed. Every rank reads only
its own band pairs from the file, in the layout described above. With
`output_level = debug`, either path writes `g0w0_velocity.csv` and
`g0w0_headwing.csv` under `output_dir`, containing complete complex velocity, head
and auxiliary-wing arrays. The head/wing snapshot is written before Wc consumes the
auxiliary wing. These diagnostic files do not change the response calculation. At this
output level the velocity keeps all band pairs, distributed over the ranks, and
rank zero collects one band matrix at a time for the file.

### Run the calculation

In the directory containing `librpa.in` and the input data, run
`/path/to/LibRPA/build/chi0_main.exe` directly for a single process.

Both Open MPI examples below use **OpenMP OpenBLAS**. After loading your
modules, [check which BLAS the job uses](install.md#checking-blas-threading).
Apply only the settings for that backend before either `mpirun` command.

- **OpenMP OpenBLAS** uses `OMP_NUM_THREADS`. The examples clear any
  inherited `OPENBLAS_DEFAULT_NUM_THREADS`. Its effect depends on the
  OpenBLAS version and call, so check the thread limit with the probe
  in the installation guide.
- **pthread OpenBLAS** needs a separate thread limit. Keep the `unset`
  line and add `export OPENBLAS_NUM_THREADS=1` as a starting point.
  This avoids oversubscription from extra BLAS threads inside OpenMP
  loops, but also limits BLAS calls outside those loops to one thread.
  Prefer OpenMP OpenBLAS for hybrid runs.
- **Threaded oneMKL** with an OpenMP threading layer gives `MKL_NUM_THREADS`
  priority over `OMP_NUM_THREADS`. Check for inherited
  [`MKL_DOMAIN_NUM_THREADS`](https://www.intel.com/content/www/us/en/docs/onemkl/developer-guide-linux/2023-2/mkl-domain-num-threads.html)
  settings such as `MKL_DOMAIN_BLAS=8` that override the global count.
  Replace the OpenBLAS line with these commands in either example.
  Individual calls may use fewer threads.

  ```bash
  unset MKL_DOMAIN_NUM_THREADS
  export MKL_NUM_THREADS="$OMP_NUM_THREADS"
  ```

#### Pure MPI

Allocate at least four physical cores for four ranks. Limit OpenMP and BLAS
to one thread per rank and check that Open MPI reports a different physical
core for each rank.

```bash
export OMP_NUM_THREADS=1
unset OPENBLAS_DEFAULT_NUM_THREADS  # OpenMP OpenBLAS
mpirun -np 4 --map-by core --bind-to core \
    --report-bindings /path/to/LibRPA/build/chi0_main.exe
```

#### Hybrid MPI/OpenMP parallelism and BLAS threading

This single-node Slurm script targets 16 physical cores, with four MPI
ranks and four OpenMP threads per rank. Use `--hint=nomultithread` where
supported to request one hardware thread per core. On systems with
simultaneous multithreading (SMT), a Slurm CPU may represent a hardware
thread or a physical core. Check the site's allocation policy and adjust
the request so that each rank gets four distinct physical cores.

```bash
#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=4
#SBATCH --hint=nomultithread

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OMP_PLACES=cores
export OMP_PROC_BIND=close
export OMP_MAX_ACTIVE_LEVELS=1
unset OPENBLAS_DEFAULT_NUM_THREADS  # OpenMP OpenBLAS

mpirun -np "$SLURM_NTASKS" --map-by "slot:PE=$OMP_NUM_THREADS" \
    --bind-to core --report-bindings /path/to/LibRPA/build/chi0_main.exe
```

Check the binding report for four physical cores per rank with no overlap.
If `SLURM_CPUS_PER_TASK` counts SMT siblings, set `OMP_NUM_THREADS` and
Open MPI's `PE` to the number of physical cores bound to each rank.
Increasing the thread count alone cannot widen a rank's binding.

LibRPA uses OpenMP loops and calls BLAS for dense matrix operations.
With a shared OpenMP runtime, `OMP_MAX_ACTIVE_LEVELS=1` prevents nested
active OpenMP teams. It cannot limit a separate pthread pool.
The driver's `Maximal number of threads` reports the OpenMP limit.
If a matrix operation still uses only one core per rank, check the loaded
BLAS library and sample CPU use during that operation.

Threaded BLAS does not enable OpenMP in ELPA itself. When LibRPA builds
ELPA from source, set [`-DLIBRPA_ELPA_OPENMP=ON`](compile_options.md#librpa-elpa-openmp)
to enable it (default `OFF`). For an external ELPA, check whether it was
built with OpenMP and whether its OpenMP runtime is compatible with
LibRPA and BLAS.

### Automatic q batching for the periodic LibGDLA response

With `parallel_routing = libri`, `libri_option = libgdla`, `use_gpu = t` and
`use_kpara_scf_eigvec = t` (the driver default for GW and space-time RPA), LibRPA automatically
requests GPU q batches when each SCF k-point group contains one MPI rank. Each rank may own one or several complete k points.
For example, 16 k points on 16 single-rank groups and 64 k points on the
same groups both qualify. If multiple ranks share each k-point matrix,
automatic batching stays off, even if those ranks share a node. CPU defaults
are unchanged. No batch option is needed.

For compressed GW, use `use_shrink_abfs = t` and `use_shrink_chi = t` to
project the response from the full basis. The per-rank log reports the SCF
distribution under `Automatic GPU q batching:`. Each stage still checks its
q grid, symmetry and workspace before using the batch path.

The following existing driver settings override automatic selection.
Setting either CPU switch to true selects only the requested CPU stages.

| Option | Operation |
| --- | --- |
| `use_chi0_q_batch = t` | Batch the ABF projection of the real or SOC periodic LibGDLA response on the CPU. The real path also batches the Fourier transform. |
| `use_wc_q_batch = t` | Batch the response collection for W pools, redistribute compressed Wc to atom pairs in windows, and expand Wc on the CPU before q-to-R or frequency export. |
| `use_gpu_q_batch = t` | Request both options and run their projection products on the dataset's LibDDLA GPU handle. This takes precedence over the two CPU switches. |
| `use_gpu_q_batch = f` | Disable automatic GPU batching. Explicit CPU requests still apply. |

On the GPU path each q owner uses two complex FP64 batched
GEMMs per window. Compression computes `U chi0 U^H` and expansion computes
`U^H Wc U`, where U has the compressed basis on its rows. The intermediate
stays on the device. MPI redistribution, packing and Fourier transforms
remain on the host. Check the `chi0 q batch:` and `Wc q batch:` lines in
per-rank logs for `GPU=1`. If any rank cannot set up the device workspace,
all ranks use CPU batches. Errors during GPU execution stop the calculation.

The real response transform uses a positive, unnormalized three-dimensional FFT on
a complete unshifted mesh with at most 4096 points. Builds with FFTW use
its real transform. Without FFTW only power-of-two dimensions use the
built-in FFT. Other meshes or incomplete R blocks use the original phases in
a tiled real GEMM. SOC uses the existing complex Fourier transform with
unit spin factor. Its already spin-summed blocks enter the same dense
projection at each time node. Look for `chi0 q batch: complex Fourier input`
under the shrink timer. Delayed response transforms retain their original path.

MPI distributes complete matrices in windows with at most one q per
OpenMP thread on each rank. Set `OMP_MAX_ACTIVE_LEVELS=1` with an OpenMP
BLAS, or limit a pthread BLAS to one thread per call. The main temporary
host buffers are capped at 1 GiB per rank. A positive
`libri_chi0_collect_max_bytes` further limits the response buffers.
This excludes inputs, output matrices, metadata and BLAS/MPI working
memory. Device storage per local q is approximately `16 * (n + m)^2`
bytes for original and compressed basis sizes n and m. For a single q point (including Γ), unsupported
ownership or dimensions, or a batch that does not fit, the projection uses
the distributed BLACS grid. With `use_gpu_q_batch = t` and a GPU handle,
this uses two LibDDLA distributed GEMMs per q point. The intermediate stays
on the device and the second product reuses the input buffer. Look for
`Distributed chi0 shrink: GPU=1` and `Distributed Wc unfold: GPU=1` in the
rank logs. If any rank cannot allocate the projection workspace, the grid
uses host GEMMs. Leave all three batch options off for distributed host
projection.

### k-point parallelism for W

W follows the SCF eigenvector setting `use_kpara_scf_eigvec`. The driver switches
it on by default, except for cRPA and conventional RPA, which need complete
wave functions on every rank. Set `use_kpara_scf_eigvec = false` to switch it off.

When enabled, W uses the same group count, rank layout and BLACS grid shape
as the SCF k-point context. Different groups compute different q points,
with all frequencies of one q point kept together. When disabled, all dataset
ranks cooperate on each W matrix. There is no separate W group-count option.
The automatically selected SCF decomposition is printed at startup; a single
SCF group provides no additional W task parallelism. A Γ-only calculation
uses the full dataset grid.

Inputs are collected from their atom-pair owners into the assigned group,
and W is returned to the original dataset distribution for self-energy,
Fourier, symmetry and auxiliary-basis unfolding consumers. Each group
retains two Coulomb matrices and the frequency responses for one q point.
Groups without a q point in the last batch still participate in the input
and output exchanges.

With one MPI rank per group, W can collect all active q points together.
It exchanges the two Coulomb fields separately and streams the response
one frequency at a time. The log reports `W q collection: batched atom
blocks per frequency` when this path is active. Each rank allows up to
256 MiB for each of the send and receive buffers. Larger layouts and
multi-rank groups keep the per-q collection path. Collection, redistribution
and unequal q workloads can limit scaling.

When Wc batching is active, eligible W pools collect several
q points at one frequency in a single exchange. Each pool requests only
its own (atom, q) keys. Distributed symmetry projection of the response
retains the single-q collection. The dielectric factorization stays local
to each pool. Look for `Wc pool chi0 batch:` and check the call count of
`epsilon_prepare_chi0_2d_comm_map2`.

After any full-grid restoration, compressed complex Wc can be transferred
directly from the BLACS grid to the upper atom-pair owners. The line
`Wc q collection:` reports the number of q points and MPI windows per
frequency. The input and output collection paths each cap their q windows
at 64 points and their main packing buffers at 128 MiB per rank. They use
the ordinary collection for bases above 2048 functions or when a batch
does not fit. These limits are separate from the projection workspace.

GPU groups have separate DDLA handles and retain each process's GPU
assignment. External LibDDLA installations need the same subcommunicator
device-assignment behavior as the bundled dependency.
Existing cRPA restrictions on k-distributed eigenvectors still apply.

## Task-specific guides

```{toctree}
:maxdepth: 1

Conventional k-space RPA <conventional_rpa>
QSGW <qsgw>
cRPA <crpa>
Hartree AO operator <hartree>
```
