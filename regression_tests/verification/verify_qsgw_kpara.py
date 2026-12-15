#!/usr/bin/env python3
"""Check k-parallel QSGW against replicated GW builds and across MPI restarts."""
import argparse
import json
from pathlib import Path
import tarfile

from verify_qsgw_restart import compare, run, stage_input


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("work_dir", type=Path)
    parser.add_argument("--mpiexec", default="mpiexec")
    parser.add_argument("--backend", choices=("libri", "libgdla"), default="libgdla")
    parser.add_argument("--ranks", type=int, default=4)
    args = parser.parse_args()
    if args.ranks < 2:
        parser.error("use at least two MPI ranks")
    root = args.work_dir.resolve()
    root.mkdir(parents=True, exist_ok=False)
    cases = Path(__file__).resolve().parents[1] / "testcases"
    report = {}
    for case in ("qsgw_aims_Si_k333_headonly_libri", "qsgw_abacus_H2_hartree",
                 "qsgw_band_aims_mole_H2O_libri"):
        home = root / case
        home.mkdir()
        with tarfile.open(cases / case / "dataset.tar.gz") as archive:
            archive.extractall(home, filter="data")

        def execute(name, kpara, ranks, end=2, restart="none"):
            directory = home / name
            controls = dict(output_dir="librpa.d", parallel_routing="libri",
                            libri_option=args.backend, use_gpu="false",
                            use_symmetry="false" if "band_" in case else "true",
                            use_kpara_scf_eigvec="true" if kpara else "false",
                            qsgw_output_qp="true", qsgw_write_iteration_matrices="true",
                            qsgw_min_iter=end, qsgw_max_iter=end,
                            qsgw_checkpoint_file="qsgw_checkpoint.bin",
                            qsgw_restart_file=restart)
            stage_input(cases / case / "librpa/librpa.in", home / "dataset",
                        directory, controls)
            run(args.binary.resolve(), args.mpiexec, ranks, directory)
            log = (directory / "run.log").read_text()
            assert "libRPA finished successfully" in log
            # Fewer k points than ranks may form a single BLACS group.
            if "Si_k333" in case:
                assert ("W q parallelism:" in log) == kpara
            if kpara:
                assert "g0w0_build_gf_libri_kblacs_para" in log
                for rank in range(ranks):
                    trace = directory / f"librpa_para_nprocs_{ranks}_myid_{rank}.out"
                    assert "QSGW k-BLACS GW build" in trace.read_text()
            return directory

        reference = execute("replicated", False, args.ranks)
        parallel = execute("parallel", True, args.ranks)
        report[case] = {"trajectory": compare(reference, parallel, 1, 2)}
        if "Si_k333" in case:
            initial = execute("initial", True, args.ranks, end=1)
            checkpoint = initial / "librpa.d/qsgw_checkpoint.bin"
            resumed = execute("resumed", True, args.ranks - 1, restart=checkpoint)
            report[case]["boundary"] = compare(initial, resumed, 1, 1, exact_boundary=True)
            report[case]["continued"] = compare(reference, resumed, 2, 2)
        print(json.dumps(report[case]), flush=True)
    (root / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
