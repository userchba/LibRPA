#!/usr/bin/env python3
"""Cross-check standalone Hartree and two H2 QSGW updates with the LibRI backend."""
import argparse
import os
from pathlib import Path
import re
import subprocess
import tarfile

import numpy as np

from verify_qsgw_restart import compare, matrices

CASES = Path(__file__).resolve().parents[1] / "testcases"


def run(args, name, directory, route):
    case = CASES / name
    work = directory / route
    work.mkdir()
    text = (case / "librpa/librpa.in").read_text()
    text, replaced = re.subn(r"(?m)^parallel_routing *= *libri$",
                             "parallel_routing = libri\nlibri_option = " + route, text)
    if replaced != 1:
        raise ValueError("Unexpected input route in " + name)
    text = text.replace("output_dir = .\n", "output_dir = librpa.d\n")
    text += "\neigensolver_method = scalapack\n"
    if route == "libgdla" and args.backend != "CPU":
        text += "use_gpu = true\n"
    (work / "librpa.in").write_text(text)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with (work / "run.log").open("w") as log:
        subprocess.run([args.mpiexec, "-np", str(args.ranks), str(args.binary.resolve())],
                       cwd=work, env=env, check=True, stdout=log, stderr=subprocess.STDOUT)
    log = (work / "run.log").read_text()
    required = ["libRPA finished successfully", "parallel_routing = libri", "libri_option = " + route]
    if route == "libgdla":
        required.append("LibGDLA periodic Hartree backend=" + args.backend)
        if name.startswith("qsgw"):
            required += ["Time for LibGDLA G0W0 setup", "LibGDLA periodic EXX backend=" + args.backend,
                         "LibGDLA periodic chi0 backend=" + args.backend,
                         "LibGDLA periodic CWCG enabled (" + args.backend]
        if re.search(r"LibRI (chi0|EXX|CWCG) backend=", log):
            raise AssertionError("Unexpected LibRI kernel in " + str(work))
    else:
        if "LibGDLA periodic" in log:
            raise AssertionError("Unexpected LibGDLA kernel in " + str(work))
        if name.startswith("qsgw"):
            required += ["LibRI " + stage + " backend=" for stage in ("chi0", "EXX", "CWCG")]
    for marker in required:
        if marker not in log:
            raise AssertionError(f"Missing {marker} in {work}")
    return work


def phase_error(a, b):
    """H2 has nondegenerate eigenstates. WFC rows and rotation columns carry phases."""
    left, right = [matrices(d / "librpa.d/qsgw_matrices.dat", 0, 2) for d in (a, b)]
    if left.keys() != right.keys():
        raise AssertionError("Different QSGW matrix indices")
    groups = {}
    for key in left:
        if key[2] in ("rotation_u", "wfc_spinor0"):
            state = key[7] if key[2] == "rotation_u" else key[6]
            groups.setdefault((key[:6], state), []).append(key)
    if not groups:
        raise AssertionError("Missing wavefunctions and rotations")
    error = 0.
    for keys in groups.values():
        x, y = [np.array([complex(*data[key][1:]) for key in keys]) for data in (left, right)]
        aligned = x * np.exp(1j * np.angle(np.vdot(x, y)))
        np.testing.assert_allclose(aligned, y, atol=1e-8, rtol=0, equal_nan=False)
        error = max(error, float(np.max(abs(aligned - y))))
    return error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--backend", choices=["CPU", "HIP", "CUDA"], default="CPU")
    parser.add_argument("--ranks", type=int, default=2)
    parser.add_argument("--mpiexec", default="mpirun")
    args = parser.parse_args()
    for name in ("hartree_abacus_H2", "qsgw_abacus_H2_hartree"):
        directory = args.workspace / name
        directory.mkdir(parents=True)
        with tarfile.open(CASES / name / "dataset.tar.gz") as dataset:
            dataset.extractall(directory, filter="data")
        a, b = [run(args, name, directory, route) for route in ("libri", "libgdla")]
        if name.startswith("qsgw"):
            print(name, compare(a, b, 1, 2), "phase_aligned", phase_error(a, b))
        else:
            x, y = [np.loadtxt(d / "hartree_ao.dat", skiprows=6) for d in (a, b)]
            if x.shape != (300, 5):
                raise AssertionError("Incomplete H2 AO output")
            np.testing.assert_array_equal(x[:, :3], y[:, :3])
            np.testing.assert_allclose(x[:, 3:], y[:, 3:], atol=2e-12, rtol=0, equal_nan=False)
            print(name, "maximum_AO_difference_Ha", np.max(abs(x[:, 3:] - y[:, 3:])))


if __name__ == "__main__":
    main()
