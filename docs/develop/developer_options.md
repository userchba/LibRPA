# Developer options

These internal options are read from the standalone driver's input and stored
in the C++ `DevOptions` structure (`src/utils/dev_options.h`). They are intended
for development and prototype comparisons rather than the public C/Fortran
options interface.

## RI contraction backend

Set `parallel_routing = libri` to use the LibRI tensor layout. The
driver option `libri_option` selects which library performs the contractions.

```ini
parallel_routing = libri
libri_option = libgdla
```

Omit `libri_option` or set it to `libri` to run LibRI. Selecting `libgdla`
requires a build with `LIBRPA_USE_LIBGDLA=ON`. Device selection still uses
`use_gpu`. The driver prints the layout and backend separately.

Set `libri_option` only with the explicit `libri` route. The driver rejects
it with `auto`, `rtau`, `atompair` or an omitted route. Old inputs with
`parallel_routing = libgdla` select the combination above. Combining that
alias with `libri_option = libri` is an error.

The driver translates the pair to the existing C API routing value before
resolving the linear solver settings. No developer option is needed by
C or Fortran callers.

## Crystal symmetry in periodic calculations

Space-group operations first assign each real-space atom-pair image to
its first generating operation, including lattice returns and periodic
wrapping. After this assignment only seeds with at least one target enter
the contraction. This preserves the operation, spin and gauge of every
restored image. The standalone finite-image builder still returns the
unfolded representatives.

The driver keyword `use_symmetry` sets the EXX, RPA and GW switches
together. Each stage enables the following reductions automatically when
its symmetry switch is on and the input supports them. For a direct
reference, run the full grid with `use_symmetry = f` and the same tolerances.
Use a full-grid dataset for this comparison so the reference has all the
wavefunctions it needs.

Full-grid scalar reuse requires identical occupations and occupied
eigenvalues within `1e-11` Ha throughout each star. When this check fails,
LibRPA keeps the original Green functions and direct C-G products while
retaining the existing output-sector reductions. Input files containing
only irreducible k points still use their usual reconstruction.

### Irreducible X intermediates in periodic χ₀ and GW

LibGDLA can reuse X half-products with real scalar orbitals, one spin,
complete unmasked bands and AO and auxiliary shell layouts. This requires
a LibGDLA build with `set_x_stars`. For a fixed atom pair the ABF, partner
AO and local AO axes transform with transposed real shell rotations.
Missing representatives, different atom pairs and sources in other memory
batches retain direct products.

Inspect `LibGDLA chi0 X stars restored_local_both_signs` in each rank log.
The count includes both signs and may be replicated across ranks. Screening
and symmetry errors in C or G can affect reconstructed products.

The real periodic GW solver also reuses C-G products when it supports
`set_x_stars`. Its shared plan covers both time signs. On a full grid it
checks each rotation against all bands, including empty states, and drops
rotations that map a k point outside its star or violate the spectral
tolerance `1e-11 * max(1, |E|, |E'|)` in Hartree. Inspect
`GW C-G spectrum-compatible operations` and `LibGDLA GW X stars
restored_local_last_call`. The latter counts local reconstructions in the
last solver call, including recomputation across GPU slices. The CPU solver
requires a local source. Compact GPU panels require it in the same slice.

A small error in a C-G product does not bound the error of a quasiparticle
root after analytic continuation. Check the full spectrum as well as the
band edges. For a numerical audit, compare each restored tile with a
direct contraction of the same screened inputs before using it in GW.

### Full-grid Green's functions with irreducible k points

The scalar kBLACS path uses representatives for one spin, one process
per k-point matrix, AO shell layouts, complete unmasked bands and a
complete reduced star mapping. The input AO products must respect the
declared symmetry. The cRPA q-star-only route keeps the original grid.

The algorithm subdivides the crystal stars using the input occupations and
eigenvalues. Members must have identical occupations and agree within
`1e-11` Ha on each band contributing to the requested time signs. A paired
call checks the union of both sign selections. Read `representatives` and
`crystal_stars` in the rank log to distinguish the number of products
per time from the nominal star count. This prefilter cannot detect
inconsistent wavefunctions or bound the AO error.

Each representative owner forms one product per time and rotates it into
all target k gauges before the existing Fourier transform and reduction.
Full-grid occupations already have per-member weights. The separate path
for input files containing only irreducible k points retains its original
star weights. Spinors, masked full-grid calculations and matrices split
across BLACS ranks keep their existing routes.

## Real FP64 Gamma screening

For scalar, non-SOC calculations on a single Gamma k point and q point
with one BvK cell, Wc screening uses real FP64 under the real orbital and
auxiliary-basis input convention. Selection uses this mesh and spinor metadata;
it does not scan matrix values or apply an imaginary-part tolerance. Arbitrary
complex auxiliary-basis representations are outside this real-path contract.

The caller must supply real-valued scalar orbitals and a real-valued auxiliary
basis in the representation actually used for screening. This condition must
remain true after any auxiliary-basis compression or transformation. Complex
storage of real-valued data is allowed, but an arbitrary complex rephasing or
basis transformation is not covered. A single Gamma point and the absence of
SOC alone do not establish this input condition. The implementation assumes
this contract; it neither verifies it by scanning matrix entries nor provides
an automatic complex fallback for inputs that violate it.

This includes no head correction and real head-only corrections (ordinary or
s-projected). Imaginary-frequency scalar dielectric heads use real storage
throughout the internal interface, matching the existing public input.
Dense GW keeps these tiles real through
the cosine transform. Full head/wing, spinor and symmetry-restored chi0
calculations use complex FP64. On a multi-k mesh every q uses complex FP64,
including Gamma, for the Coulomb powers, dielectric solve and Wc products.

## Gamma optical correction inputs

When a head correction is supplied at Gamma, options `5` and `53` construct
the head direction from the s-only submatrix of the bare Coulomb matrix used
in the dielectric. This submatrix must have a real symmetric representation
in the active auxiliary basis, including after compression or transformation.
Complex storage of real-valued entries is allowed. Auxiliary l-shell metadata
must describe that basis, with at least one s shell and a positive s-head mode.
For option `5`, the supplied real imaginary-frequency dielectric heads must
match the calculation's frequency grid.

These s-head conditions also apply to Gamma on a multi-k mesh, where the Wc
calculation uses complex arithmetic. They are separate from the single-Gamma
real-Wc conditions above. Full head/wing options `3` and `53` retain complex
screening; option `3` does not use the s-only head construction.

The s-head implementation extracts real components and uses a real symmetric
eigensolver. It does not test imaginary components against a tolerance or
switch to a complex s-head construction. Inputs with a nonzero imaginary
s-only Coulomb block are outside this contract, including arbitrary complex
rephasings of s functions that produce such a block. Removing the old
imaginary-part diagnostic does not extend the supported input representation.

### Full-BZ Gamma wing contraction

For one exact Gamma point with a closed shell (one spin, scalar orbitals
and occupations 2 followed by 0), the GPU k-BLACS path can sum over
band pairs before projecting onto the real auxiliary coefficients.
For each frequency and Cartesian component it forms
`D = conj(U_occ) F transpose(U_empty)`, where
`F[m,n] = velocity[n,m] / (gap[m,n]^2 + omega^2)`.
The one-sided coefficients multiply `D + transpose(D)`. The conjugation
of the final contracted value is separate. Replacing the transpose with
an adjoint changes the result for complex wavefunctions.

Check for `Gamma wing DDLA AO channels=` in each rank log. Time the
contraction with `Gamma wing AO contraction` and the enclosing preparation
and contraction with `headwing_transform_Cs2mnk_kblacs_para`. The general
path remains available for constrained bands, partial occupations, other
grids and insufficient workspace. No new input flag is required.

## `use_mixed_type_ddla`

- Default: `false`.
- Prerequisites: a `LIBRPA_USE_DDLA=ON` build and `linear_algorithm = ddla`.
- Enable with `use_mixed_type_ddla = true` in the driver input.

The option selects mixed real/complex FP64 products in eligible cRPA
pair-density contractions. The CPU-handle path keeps the real coefficients
in native storage. Wc selects its scalar type independently.

## Direct 2D G0W0 memory controls

The direct single-point shrink path stores real response tiles as FP64 when
both the tensor and the transform are real. It widens one frequency at a time
for complex screening. With one time group, the inverse cosine transform
reuses the frequency tiles for the time-domain screened interaction.

Set the following optional environment variables consistently on all MPI
ranks before launch. Each defaults to off.

- `LIBRPA_DISTRIBUTED_GAMMA=1` reads the local block-cyclic part of the
  transform directly from v1 files after optical preparation. Each rank
  checks the header of each record and reads intersecting payloads in
  stripes of at most 4 MiB. Records that cross a block boundary can be
  read by more than one rank. Entries must be finite and exactly real,
  with complete coverage and no overlap. The transform is borrowed by both
  projections until the one-shot sigma build returns. This mode takes
  precedence over `LIBRPA_SHARE_GAMMA_SINVS`.
  Use the standalone LibGDLA G0W0 driver with scalar Gamma input, both
  shrink flags, `LIBRPA_TAU_GROUPS=1`, no symmetry reduction, no cRPA,
  no restart and no response export or debug output. The full complex
  head/wing calculation is completed before retaining real Wc tiles for
  the cosine transform. Its weights are real and the final real output
  obeys `Re(U^H Wc U) = U^T Re(Wc) U` for exactly real U. This does not
  change the distribution of localized AO input or optical velocities.
  Check for `Distributed Gamma U` in each rank log and `Direct Gamma Wc`
  in the driver output. Use `LIBRPA_STREAM_ABF=1` to limit device
  residency between projections.

- `LIBRPA_SHARE_GAMMA_SINVS=1` lets the one-shot MPI G0W0 driver share a
  read-only transform on each node during the sigma build. This requires
  LibGDLA routing, one k point, one transform, both shrink flags and no
  EXX, RPA or GW symmetry reduction. The driver checks byte equality on
  the node before releasing private copies. Allow enough MPI shared-memory
  storage for one complete transform in addition to the initial private
  copies. This does not reduce the input-reading peak or change reusable
  library datasets.
- `LIBRPA_STREAM_ABF=1` releases the direct projection GPU cache between
  calls. Each shrink or unfold stages the distributed transform again and
  uses scratch of the product scalar type. This trades additional transfers
  and allocations for more free device memory during contractions. A
  projection still needs its full local workspace while it runs.

Compare both host and device peaks through the entire calculation. Passing
the first response contraction alone does not establish that screening and
the self-energy fit.

### Distributed native optical preparation

Set `LIBRPA_GAMMA_OPTICS=1` on every rank of the standalone driver to
distribute the AO operators, upper-triangular velocities and wavefunction
panels as well. This is an opt-in extension to `LIBRPA_DISTRIBUTED_GAMMA=1`.
Use the native velocity source and distributed route, one time group,
k-parallel SCF eigenvectors, one closed-shell scalar spin channel, exact
Gamma, and a full head/wing correction (3 or 53). The driver dispatch
uses the DDLA GPU wing path, with nonempty SCF and AO tiles. Use a build
with LibRI, LibGDLA and DDLA GPU support. A declined contraction stops the
calculation to prevent a replicated fallback. This path does not produce
a full velocity matrix for restart, debugging or later API consumers.

The input reader accepts real ABACUS modern and legacy text CSR records
with sorted, unique columns and zero-based row pointers. It reads the
file twice. The root scans metadata and sparse byte offsets with bounded
buffers. The grid then decodes disjoint row ranges and routes nonzeros
to the SCF block-cyclic layout. Each owner forms H, S, their derivatives
and the three position operators in translation order. Distributed
conjugate transposes complete the Hermitian and position terms. H is
checked for Hermiticity before projection. The native frame, metric and
diagonal-imaginary tests retain the existing thresholds.

Each upper-triangular band pair has one owner. The head reduction combines
nine scalars per frequency, and the wing contraction exchanges only the
current band panels. With A orbitals, O occupied bands and E empty bands,
the maximum collective panel holds max(A bo, (A + 3 bo) be) complex
numbers, with bo = min(O,128), be = min(E,384). Empty wavefunction
panels are read from the distributed frame once per occupied panel.
The nominal collective payload per rank is A O + A E ceil(O / bo) +
3 O E complex values, excluding MPI protocol and reductions for status.
Budget this extra communication as the occupied space grows. Local AO
outputs and two intermediate products also scale with the number of
frequency channels. The panel sizes bound band scratch, not the entire
device workspace.

Check every rank for `Gamma optics local AO bytes=`, `velocity_bytes=`
and `Gamma wing panels occ=`. Sum the first two across ranks and compare
against 11 and 3 complex A-by-A matrices respectively. Confirm
`Gamma wing DDLA AO channels=` and compare velocity diagnostics, the
head tensor, wing, gap and every QP row. Measure the optical preparation
window separately and then the full driver. A smaller optical peak may
leave the later response or self-energy peak unchanged.
