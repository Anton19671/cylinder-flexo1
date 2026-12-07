#!/usr/bin/env python3
"""Isolate circumferential refinement for Zhong's 7 December questions.

The axial grid, physical model, boundary conditions and SBP42/Fourier
discretization are unchanged. The production FDM solver is called afresh.
A missing full-sector solution cannot be replaced by a global candidate.
"""
import argparse
import json
import rawat_zhong_grid_rank_audit as audit

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("theory", choices=("CUF_TE1", "CUF_TE4"))
    parser.add_argument("ns", type=int, choices=(13, 17, 21, 33, 49))
    args = parser.parse_args()
    nx = 33
    audit.OUT.mkdir(exist_ok=True)
    label = f"{args.theory}_{nx}x{args.ns}_FDM"
    row, _, _, _ = audit.solve(args.theory, nx, args.ns, "FDM")
    n5 = next(s for s in row["sectors"] if s["n"] == 5)
    valid = (row["modal_eigensolver"] == "FULL_FOURIER_BLOCK_GENERALIZED_EIGEN"
             and n5["source"] == "FDM_FULL_SECTOR"
             and n5["frequency_hz"] is not None)
    report = {
        "study": "FIXED_AXIAL_CIRCUMFERENTIAL_CONVERGENCE",
        "checkout_sha": row["checkout_sha"],
        "theory": args.theory,
        "nx": nx, "ns": args.ns,
        "n": 5, "frequency_hz": n5["frequency_hz"] if valid else None,
        "source": n5["source"],
        "status": "COMPUTED" if valid else "FULL_SECTOR_NOT_VERIFIED",
        "axial_m1_verified": False,
        "radial_axial_signature": n5["radial_axial_signature"],
        "solve_elapsed_s": row["solve_elapsed_s"],
        "case_file": label + "_CASE.json",
        "fields_file": label + "_fields.npz"
    }
    audit.write(audit.OUT / (label + "_angular_report.json"), report)
    print("[ZHONG-ANGULAR] " + json.dumps(report, allow_nan=False), flush=True)
    return 0 if valid else 1

if __name__ == "__main__":
    raise SystemExit(main())
