#!/usr/bin/env python3
"""Check LibGDLA dispatch and the existing reference results in a fresh workspace.

Run from a compute allocation, e.g.
python3 verification/verify_libgdla_periodic.py /path/to/chi0_main.exe --backend CPU --workspace run1
Use --backend HIP or CUDA with one GPU per rank and compact kernels enabled.
"""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
REAL = "g0w0_band_abacus_BN_sym_shrink_libri"
SPLIT_STARS = "g0w0_aims_Si_sym_libri"
FULL_SOC = "g0w0_scipy_fourstate_soc_full_native_headwing"
CASES = (
    REAL,
    "g0w0_band_abacus_BN_soc_libri",
    "g0w0_scipy_fourstate_soc_ibz_native_headwing",
    FULL_SOC,
    SPLIT_STARS,
)


def prepare(workspace, backend):
    workspace.mkdir(parents=True, exist_ok=False)
    for name in CASES:
        folder = workspace / "testcases" / name
        shutil.copytree(ROOT / "testcases" / name, folder)
        path = folder / "librpa/librpa.in"
        data, count = re.subn(r"(?m)^parallel_routing[ \t]*=[ \t]*libri[ \t]*$",
                              "parallel_routing = libri\nlibri_option = libgdla", path.read_text())
        if count != 1:
            raise ValueError("Check parallel_routing in " + str(path))
        data += "\neigensolver_method = scalapack\n"
        # Exercise the driver switch on both grids. Keep the IBZ spinor
        # case on its legacy per-stage inputs for compatibility coverage.
        if name in (REAL, FULL_SOC):
            data = re.sub(r"(?m)^use_symmetry_(?:exx|gw|rpa)[ \t]*=.*$", "", data)
            data += "use_symmetry = " + ("t" if name == REAL else "f") + "\n"
        if backend != "CPU":
            data += "use_gpu = t\n"
        path.write_text(data)


def check_wc_streaming(rank_log):
    # Verbose builds record both events on every rank, including ranks with
    # no local W blocks. A numerically correct eager expansion also passes
    # the energy comparison, but groups all unfolds before the first setter.
    # Optional W(R,iw) export also unfolds blocks before the time transform.
    log = rank_log.read_text().partition("Timer start: g0w0_build_spacetime_wt_ft_wc.")[2]
    events = re.findall(r"Timer start: (unfold_Wc_abfs|g0w0_build_spacetime_3)\.", log)
    if not events:
        return
    expected = ["unfold_Wc_abfs", "g0w0_build_spacetime_3"]
    if len(events) < 4 or events != expected * (len(events) // 2):
        raise RuntimeError("Expected one Wc unfold per time point before set_Ws in " + str(rank_log))


def check_dispatch(output, name, backend, paired):
    log = output.read_text()
    required = ["libRPA finished successfully", "parallel_routing = libri",
                "libri_option = libgdla", "LibGDLA periodic chi0 backend=" + backend]
    if name == REAL:
        for rank in output.parent.glob("librpa_para_*_myid_*.out"):
            check_wc_streaming(rank)
    if name in (REAL, FULL_SOC):
        value = "true" if name == REAL else "false"
        required += ["use_symmetry_" + stage + " = " + value for stage in ("exx", "gw", "rpa")]
    if name == FULL_SOC and re.search(r"Reducing .*real-space", log):
        raise RuntimeError("Unexpected crystal symmetry reduction in " + str(output))
    if name == SPLIT_STARS:
        # This producer has inequivalent occupied energies within a star.
        # Retain output sectors but never reconstruct G or C-G intermediates.
        for rank in output.parent.glob("librpa_para_*_myid_*.out"):
            if re.search(r"GF full-grid k-stars:|X stars restored_local_", rank.read_text()):
                raise RuntimeError("Unexpected star reuse for split occupied states in " + str(rank))
    if name in (REAL, SPLIT_STARS):
        required += ["LibGDLA periodic EXX backend=" + backend,
                     "LibGDLA periodic CWCG enabled (" + backend,
                     "Reducing chi0 real-space blocks", "Reducing EXX real-space contractions",
                     "Reducing GW real-space self-energy outputs"]
    else:
        required += ["symmetry=off scalar=spinor", "LibGDLA periodic spinor EXX backend=" + backend,
                     "LibGDLA periodic spinor CWCG enabled (" + backend]
        for bra in (1, 2):
            for ket in (1, 2):
                required.append("i_spinor_bra {} i_spinor_ket {}".format(bra, ket))
    required.append("signed_calls=" + ("paired" if paired else "separate"))
    missing = [item for item in required if item not in log]
    if missing or (not paired and "signed_calls=paired" in log):
        raise RuntimeError("Unexpected dispatch in {}. Missing {}".format(output, missing))
    print("Verified", backend, name, "paired" if paired else "separate", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--backend", choices=["CPU", "HIP", "CUDA"], default="CPU")
    parser.add_argument("-n", type=int, default=4)
    parser.add_argument("--nthreads", type=int, default=2)
    parser.add_argument("--mpiexec", default="mpirun")
    args = parser.parse_args()
    prepare(args.workspace, args.backend)
    env = os.environ.copy()
    if args.backend != "CPU":
        env["LIBGDLA_PERIODIC_GW_COMPACT"] = "1"
    for paired, cases in ((True, CASES), (False, (REAL, CASES[2]))):
        tag = "paired" if paired else "separate"
        if paired:
            env.pop("LIBGDLA_PERIODIC_GW_PAIR", None)
        else:
            env["LIBGDLA_PERIODIC_GW_PAIR"] = "0"
        subprocess.run([sys.executable, str(ROOT / "run_regression.py"), "full",
                        str(args.executable.resolve()), "--xml", str(ROOT / "testsuite.xml"),
                        "--dir-ref", str(ROOT / "refs"), "--use-libri", "--mpiexec", args.mpiexec,
                        "-n", str(args.n), "--nthreads", str(args.nthreads), "-d", tag,
                        "-o", tag + ".log", "--only", *cases], cwd=args.workspace, env=env, check=True)
        for name in cases:
            check_dispatch(args.workspace / tag / "testcases" / name / "librpa/librpa.out",
                           name, args.backend, paired)


if __name__ == "__main__":
    main()
