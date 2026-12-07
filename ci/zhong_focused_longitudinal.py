#!/usr/bin/env python3
"""Longitudinal refinement with fixed periodic Fourier grid for Rawat.

Use precisely the same physical FDM model and constraints as the square
grid study. Existing 33x17 results from the angular study are not rerun.
The existing Fourier resource gate is respected, not relaxed.
"""
import argparse
import json
import rawat_zhong_grid_rank_audit as audit

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("theory", choices=("CUF_TE1", "CUF_TE4"))
    parser.add_argument("nx", type=int, choices=(13, 21, 49, 59, 65, 81, 89))
    args = parser.parse_args()
    nx, ns = args.nx, 17
    # CUF full end clamps remove two nodes per component. The physical
    # Fourier implementation currently allows at most 900 axial DOFs.
    if audit.COUNTS[args.theory] * (nx - 2) > 900:
        raise ValueError("FOURIER_AXIAL_BLOCK_RESOURCE_LIMIT")
    audit.OUT.mkdir(exist_ok=True)
    label = f"{args.theory}_{nx}x{ns}_FDM"
    row, _, _, _ = audit.solve(args.theory, nx, ns, "FDM")
    valid = (row["modal_eigensolver"] == "FULL_FOURIER_BLOCK_GENERALIZED_EIGEN"
             and all(s["source"] == "FDM_FULL_SECTOR" and s["frequency_hz"] is not None
                     for s in row["sectors"]))
    report = {
        "study": "FIXED_CIRCUMFERENTIAL_LONGITUDINAL_CONVERGENCE",
        "checkout_sha": row["checkout_sha"], "theory": args.theory,
        "nx": nx, "ns": ns,
        "status": "COMPUTED" if valid else "FULL_SECTOR_NOT_VERIFIED",
        "axial_m1_verified": False,
        "sectors": row["sectors"] if valid else None,
        "solve_elapsed_s": row["solve_elapsed_s"],
        "case_file": label + "_CASE.json",
        "fields_file": label + "_fields.npz"
    }
    audit.write(audit.OUT / (label + "_longitudinal_report.json"), report)
    print("[ZHONG-LONGITUDINAL] " + json.dumps(report, allow_nan=False), flush=True)
    return 0 if valid else 1

if __name__ == "__main__":
    raise SystemExit(main())
