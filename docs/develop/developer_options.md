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

### Time-reversed spin channels in periodic SOC calculations

Set the internal environment variable `LIBRPA_SOC_TR_REUSE=1` on every
MPI rank to test spin-pair reuse (default off). This optimization uses
the complex periodic LibGDLA route with two spinor components, one spin
channel, k-distributed eigenvectors, complete bands and zero LibRI G
threshold. The response also requires an empty band mask. It is independent
of the crystal symmetry switches and of the GW signed-time batching option.

In a real orbital basis, time reversal gives
\(G_{11}(R,\tau)=G_{00}(R,\tau)^*\) and
\(G_{10}(R,\tau)=-G_{01}(R,\tau)^*\). The real RI coefficients preserve
these relations in C-G. For each channel pair and time node the solver
checks the actual local G blocks at both time signs. The MPI-wide maximum
absolute residual must be at most `1e-10` and at most `1e-8` times the
maximum partner magnitude for each sign. A mismatch in support, shape or
values on any rank keeps both direct contractions for that pair.

The two signs from the off-diagonal spin partners cancel in the bubble,
so the pair contributes twice the real part of the upper-channel bubble.
GW also checks that the imaginary part of the screened interaction in
cell and time space meets the same bounds. It restores the missing spin
channel with the appropriate sign before the frequency transform and
before joint spatial spin restoration. This operation does not enable
scalar X-star rotations for spinors.

For each accepted GPU spin pair, a LibGDLA build providing
`cal_chi0s_spinor()` also checks the screened periodic G blocks for
both signs. Hermitian fields allow adjoint mirrors. Two skew-symmetric
fields allow transpose mirrors because their signs cancel in χ₀.
The test requires real C and reversed support, including self-mirrors.
Each sign must meet absolute and relative bounds of 1e-11 and 1e-8.
Check `SOC chi0 mirror` for the selected relation and the number of
local blocks restored. A failed check retains direct evaluation of
both orientations. Older builds use the ordinary χ₀ call.

With this same setting, the periodic SOC GPU driver requests checked
adjoint mirrors for paired GW on full real-space rows when LibGDLA
supports them. The library verifies real C, Hermitian W and both signs
of G after folding and screening. Each call chooses direct or mirrored
closures using the same communication plan. In the `GW compact` log,
`mirrored` counts restored blocks per sign across all ranks. Check
`reused_w` on the second spin call and `reused_x` on each call.
An older library continues to use the ordinary paired calculation.

Inspect `SOC TR chi0`, `SOC TR Wc` and `SOC TR GW` in the rank logs.
Count successful checks on **one** rank and confirm the counts against
`Call cal_chi0s` and `Call LibGDLA cal_Sigmas`. Compare every imaginary-axis
self-energy and quasiparticle root with a run omitting the variable.
Analytic continuation may amplify small changes in the imaginary-axis data.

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

### Distributed wing contraction

Every wing uses one algorithm: any k mesh, spin, spinor and occupation, with or
without k-star symmetry, on the world grid or on the k-point process groups. It sums
over the band pairs before it projects on the auxiliary functions, so the number of
distributed products follows the frequencies and axes and not the auxiliary functions.
For bands `i < j` with occupations `f` and energy difference `e`,

`A[i,j] = f_i (1 - f_j) v[j,i] / (e^2 + omega^2)`,
`B[i,j] = f_j (1 - f_i) v[j,i] / (e^2 + omega^2)`,
`M = u (u A^T)^H + (u B^T) u^H`,

and the wing is `sum_pq C[p,q](mu) M[q,p] + conj(C[p,q](mu) M^H[q,p])` with the
Fourier-transformed RI coefficients `C`. Each spinor component adds its own `M`.
`B` is nonzero only for partial occupations.

The products call `LaConnector`. The backend is the one of the world grid: DDLA on the
GPU with `use_gpu = true`, DDLA on the CPU with `linear_algorithm = ddla` or
`eigensolver_method = ddla`, and ScaLAPACK otherwise. The native velocity and the QSGW
state matrices use the same rule. The timer `Distributed wing contraction` covers the
products; `headwing_Cs_ijk_redist` covers the communication of `C`.

## `use_mixed_type_ddla`

- Default: `false`.
- Prerequisites: a `LIBRPA_USE_DDLA=ON` build and `linear_algorithm = ddla`.
- Enable with `use_mixed_type_ddla = true` in the driver input.

The option selects mixed real/complex FP64 products in eligible cRPA
pair-density contractions. The CPU-handle path keeps the real coefficients
in native storage. Wc selects its scalar type independently.
