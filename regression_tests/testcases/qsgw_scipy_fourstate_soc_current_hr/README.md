# SciPy four-state SOC model: QSGW with `current_hr` velocity

This is the model of `g0w0_scipy_fourstate_soc_full_native_headwing`. Its README
describes the operators. The dataset is the same, but H(R) is in Ry, because
`task = qsgw` reads the Hamiltonian in that unit.

Two updates cover the complex spinor H(R), S(R) and r(R): the first head and wing come
from the DFT Hamiltonian, the second from the updated one. The compared quantities
do not depend on the phases of the states or on rotations of a Kramers pair. The
reference is from commit dcc15656 on one rank, which kept complete matrices on every
rank.
