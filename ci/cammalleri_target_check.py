#!/usr/bin/env python3
"""Independent smoke test of opt-in targeted modal MVI, using production dispatch.

The normal MVI global spectrum remains a separate test. FDM is run or a
previous verified FDM report is read only after the MVI candidates have
been saved; no FDM eigenfield or eigenvalue enters the MVI calculation.
"""
from __future__ import annotations
import argparse
import json
import subprocess
import time
from pathlib import Path
import numpy as np
from cylinder_paths import activate
activate()
from cylinder_modal_reference import solve_modal_case, _modal_rank_capacity_audit
from modal_literature_diagnostics import axial_harmonic_signature

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "config/verification/rawat2016/modal_linear"
OUT = ROOT / "cammalleri_target_check"
THEORIES = ("KL", "FSDT", "REDDY", "CUF_TE1", "CUF_TE2", "CUF_TE3", "CUF_TE4")
COUNTS = dict(zip(THEORIES, (3, 5, 5, 6, 9, 12, 15)))

def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n",
                    encoding="utf-8")

def case_for(theory, grid, rank=None, n=None):
    if rank is None:
        source = BASE / f"RAWAT2016_{theory}_17x17_MODAL_FDM.json"
        key, scheme = "fdm_grid", "SBP42_FOURIER_ODD_CSR"
    else:
        source = BASE / f"mvi_13x13/RAWAT2016_{theory}_13x13_MODAL_MVI1.json"
        key, scheme = "mvi_grid", "SBP42_FOURIER_ODD"
    case = json.loads(source.read_text(encoding="utf-8"))
    case["geometry"] = {"L": .305, "R": .076, "h": .000254}
    case["material"] = {"E0": 207.e9, "nu0": .3}
    case["modal"] = {"density_kg_m3": 7833, "n_modes": 12 if n is None else 1}
    case[key] = {"nx": grid, "ns": grid, "operator_scheme": scheme}
    if rank is not None:
        case["rank"] = rank
        case["reference_mvi"]["max_sweeps"] = 32
        case["modal"]["mvi_spectrum_method"] = "UNRESTRICTED"
        if n is not None:
            case["modal"]["mvi_target_harmonic"] = n
    case["output_dir"] = f"OUTPUT_CAMMALLERI_TARGET_{theory}_{grid}_{rank}_{n}"
    return case

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("theory", choices=THEORIES)
    parser.add_argument("grid", type=int, choices=(21, 33, 41, 49, 59))
    parser.add_argument("rank", type=int, choices=range(1,9))
    parser.add_argument("--reference-report", type=Path, default=None,
                        help="Previously verified FDM GROUP_SUMMARY.json; read only after MVI")
    args = parser.parse_args()
    theory, grid, rank = args.theory, args.grid, args.rank
    OUT.mkdir(exist_ok=True)
    sha = subprocess.check_output(["git","rev-parse","HEAD"], cwd=ROOT, text=True).strip()
    report = dict(theory=theory, grid=[grid,grid], rank=rank, checkout_sha=sha,
                  candidates=[], status="INCOMPLETE")
    prefix = f"{theory}_{grid}x{grid}_MVI{rank}"
    result_file = OUT / (prefix+"_report.json")
    for n in (1,2,3):
        case = case_for(theory,grid,rank,n)
        label = prefix+f"_n{n}"
        row = dict(n=n, method="MVI", status="ERROR")
        write(OUT/(label+"_CASE.json"), case)
        start = time.perf_counter()
        try:
            result = solve_modal_case(case)
            row["solve_elapsed_s"] = time.perf_counter()-start
            q = np.asarray(result["mechanical_modes"],float)
            f = np.asarray(result["frequencies_hz"],float)
            if (result["method"]!="MVI" or result["rank"]!=rank
                    or result["theory"]!=theory
                    or result["modal_solver_branch"]!="MVI_FIXED_RANK_YX"
                    or result["classical_unrestricted_mvi"] is not True
                    or result["harmonic_sector_restriction"] is not False
                    or result["mvi_target_harmonic"]!=n
                    or q.shape!=(1,COUNTS[theory],grid,grid)
                    or f.shape!=(1,) or not np.isfinite(q).all()
                    or not np.isfinite(f).all() or f[0]<=0.):
                raise ValueError("TARGET_IDENTITY_OR_FIELD_FAILED")
            residual = float(result["mvi_target_full_eigenpair_residual"])
            if not np.isfinite(residual) or residual>1.e-6:
                raise ValueError("TARGET_FULL_EIGENPAIR_FAILED")
            from cylinder_modal_harmonic_spectrum import _pure_harmonic_fraction
            fraction = _pure_harmonic_fraction(q[0],n)
            if fraction<1.-1.e-8:
                raise ValueError("TARGET_HARMONIC_FAILED")
            _modal_rank_capacity_audit(q, result["electrical_modes"], rank)
            radial = 2 if theory in THEORIES[:3] else 2*(int(theory[-1])+1)
            signature = axial_harmonic_signature(q[0,radial],n)
            row.update(status="EIGENPAIR_VERIFIED", frequency_hz=float(f[0]),
                       full_residual=residual, harmonic_fraction=fraction,
                       sweeps=result["mvi_sweeps"], axial_signature=signature,
                       lowest_family_verified=False,
                       audit=result["mvi_multistart_audit"])
            np.savez_compressed(OUT/(label+"_fields.npz"),
                                frequencies_hz=f, mechanical_modes=q)
        except Exception as exc:
            row["error"] = repr(exc)
        report["candidates"].append(row)
        write(result_file, report)
        print("[CAMMALLERI-TARGET] "+json.dumps(row,allow_nan=False),flush=True)

    # Reference retrieval/computation is strictly downstream of independent MVI.
    try:
        if args.reference_report is None:
            fdm = solve_modal_case(case_for(theory,grid))
            report["fdm_reference_checkout_sha"] = sha
        else:
            group = json.loads(args.reference_report.read_text(encoding="utf-8"))
            if (group.get("theory")!=theory or group.get("grid")!=[grid,grid]
                    or group.get("group")!="FDM" or len(group.get("runs",[]))!=1):
                raise ValueError("FDM_SAVED_GROUP_IDENTITY_FAILED")
            fdm = group["runs"][0]
            reference_case_file = args.reference_report.parent / (
                f"{theory}_{grid}x{grid}_FDM_CASE.json")
            reference_case = json.loads(reference_case_file.read_text(encoding="utf-8"))
            expected_case = case_for(theory,grid)
            # Output paths are the only allowed CASE difference.
            reference_case.pop("output_dir",None)
            expected_case.pop("output_dir",None)
            if reference_case!=expected_case:
                raise ValueError("FDM_SAVED_CASE_MISMATCH")
            if (fdm.get("status")!="COMPUTED"
                    or fdm.get("checkout_sha")!=group.get("checkout_sha")
                    or not fdm.get("global_spectrum_completeness_verified")
                    or fdm.get("grid")!=[grid,grid]
                    or fdm.get("expected_constitutive_law")!=fdm.get("constitutive_law")
                    or fdm.get("rank") is not None
                    or fdm.get("branch")!="MKR_FULL_SPACE"):
                raise ValueError("FDM_SAVED_REPORT_NOT_VERIFIED")
            report["fdm_reference_checkout_sha"] = fdm["checkout_sha"]
        if fdm["method"]!="FDM" or fdm["theory"]!=theory:
            raise ValueError("FDM_REFERENCE_IDENTITY_FAILED")
        references = {}
        for n in (1,2,3):
            family = [x for x in fdm["harmonic_family_scan"]
                      if int(x["n"])==n and int(x["axial_mode_index"])==1]
            if len(family)!=1:
                raise ValueError("FDM_REFERENCE_MISSING_FAMILY")
            value = float(family[0]["frequency_hz"])
            if not np.isfinite(value) or value<=0.:
                raise ValueError("FDM_REFERENCE_INVALID_FREQUENCY")
            references[n] = value
        report["fdm_references_hz"] = references
        for row in report["candidates"]:
            row["fdm_hz"] = references[row["n"]]
            if row["status"]=="EIGENPAIR_VERIFIED":
                err = abs(row["frequency_hz"]/row["fdm_hz"]-1.)
                row["relative_frequency_error_percent"] = 100.*err
                row["same_grid_fdm_family_matched"] = bool(err<=1.e-6)
        report["status"] = ("PASS" if all(
            r.get("same_grid_fdm_family_matched",False)
            for r in report["candidates"]) else "FAIL")
    except Exception as exc:
        report["fdm_error"] = repr(exc)
        report["status"] = "FAIL"
    write(result_file, report)
    print("[CAMMALLERI-TARGET-SUMMARY] "+json.dumps(report,allow_nan=False),flush=True)
    return 0 if report["status"]=="PASS" else 1

if __name__=="__main__":
    raise SystemExit(main())
