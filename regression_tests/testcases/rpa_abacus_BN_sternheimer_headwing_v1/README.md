# Compact Delta-ST RPA regression

This case reuses the established BN reader-v1 head/wing dataset and adds a
small synthetic Delta-Sternheimer fixture under `librpa/fixtures`.

The fixture contains two q points, two imaginary frequencies per q, and 34 by
34 Hermitian response matrices in the existing two-atom auxiliary basis. The
matrix values are deterministic tridiagonal software-test data; they are not a
physical BN response. Gamma uses analytic q-averaged head/wing while the second
q point uses the ordinary body. The checked result is the summed
`Total Sternheimer EcRPA`.

The analytic wing needs the LibRI layout of the RI coefficients, which the
default `parallel_routing` selects. At the same frequencies the wing equals that
of the RPA case `rpa_abacus_BN_headwing_sym_shrink_v1_libri`, which uses the same
dataset.

Run `generate_sternheimer_fixture.py` from this directory to regenerate the
visible fixture copy. Pass an extracted `dataset/` path to update the files that
are packed into the shared BN archive.
