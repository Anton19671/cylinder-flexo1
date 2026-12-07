#!/usr/bin/env python3
"""Compare independently saved fresh Rawat FDM/MVI modes; no eigensolve."""
import argparse
import json
from pathlib import Path
import numpy as np
from rawat_zhong_grid_rank_audit import _modal_spec, write, THEORIES
from modal_mvi_rawat_te1_cc_audit import check_comparable_cases, harmonic_numbers
from modal_mvi_case_comparison import compare_modal_results

SOURCE_SHA = "ba8b31e94a84fb01081eb9f06596b808dac24dd1"

def unique(root, name):
    hits = list(root.rglob(name))
    if len(hits) != 1:
        raise ValueError(f"EXPECTED_ONE_ARTIFACT: {name}, found {len(hits)}")
    return hits[0]

def read_saved(root, theory, grid, rank):
    method = "MVI" if rank else "FDM"
    label = f"{theory}_{grid}x{grid}_{method}" + (str(rank) if rank else "")
    meta = json.loads(unique(root, label + "_report.json").read_text())
    case = json.loads(unique(root, label + "_CASE.json").read_text())
    if (meta["checkout_sha"] != SOURCE_SHA or meta["status"] != "COMPUTED"
            or meta["theory"] != theory or meta["method"] != method
            or meta["rank"] != (rank or None) or meta["grid"] != [grid, grid]):
        raise ValueError("SAVED_RUN_IDENTITY_OR_STATUS_MISMATCH")
    with np.load(unique(root, label + "_fields.npz"), allow_pickle=False) as data:
        f = data["frequencies_hz"].copy()
        q = data["mechanical_modes"].copy()
    if not np.array_equal(f, np.asarray(meta["frequencies_hz"])):
        raise ValueError("FREQUENCY_METADATA_MISMATCH")
    if harmonic_numbers(q) != meta["harmonics"]:
        raise ValueError("HARMONIC_METADATA_MISMATCH")
    return meta, case, f, q

def main():
    p = argparse.ArgumentParser()
    p.add_argument("theory", choices=THEORIES)
    p.add_argument("grid", type=int)
    p.add_argument("--root", type=Path, default=Path("saved"))
    args = p.parse_args()
    output = Path("saved_modal_comparison")
    output.mkdir(exist_ok=True)
    ref, fc, ff, fq = read_saved(args.root, args.theory, args.grid, 0)
    if ref["cutoff_rotational_pair_incomplete"]:
        raise ValueError("REFERENCE_ROTATIONAL_PAIR_INCOMPLETE")
    prepared, density, _ = _modal_spec(fc)
    results = []
    for rank in range(1, 9):
        comp = {"theory": args.theory, "grid": [args.grid]*2, "rank": rank,
                "source_checkout_sha": SOURCE_SHA, "status": "ERROR"}
        try:
            trial, vc, vf, vq = read_saved(args.root, args.theory, args.grid, rank)
            check_comparable_cases(fc, vc)
            comp.update(compare_modal_results(ff, vf, fq, vq,
                        prepared.problem.functional, density))
            comp["fdm_elapsed_s"] = ref["solve_elapsed_s"]
            comp["mvi_elapsed_s"] = trial["solve_elapsed_s"]
            comp["same_harmonic_sequence"] = ref["harmonics"] == trial["harmonics"]
            if not comp["same_harmonic_sequence"]:
                comp["status"] = "FAIL"
                comp["issues"].append("HARMONIC_SEQUENCE_MISMATCH")
            comp["minimum_observed_mass_mac"] = min(
                group["minimum_mass_mac"] for group in comp["mode_subspaces"])
        except Exception as exc:
            comp["status"] = "ERROR"
            comp["error"] = repr(exc)
        write(output / f"MVI{rank}.json", comp)
        results.append(comp)
        print("[ZHONG-SAVED-MAC] " + json.dumps(comp, allow_nan=False), flush=True)
    write(output / "SUMMARY.json", {"results": results})
    return 0 if all(r["status"] == "PASS" for r in results) else 1

if __name__ == "__main__":
    raise SystemExit(main())
