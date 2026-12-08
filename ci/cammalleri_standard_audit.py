#!/usr/bin/env python3
"""Cammalleri-Castellano benchmark using unchanged production modal dispatch.
Adapted from the existing Rawat audit harness. No separate solver or fallback.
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
from cylinder_modal_reference import _effective_modal_case, _modal_spec, solve_modal_case
from modal_mvi_rawat_te1_cc_audit import check_comparable_cases, harmonic_numbers
from modal_mvi_case_comparison import compare_modal_results
from modal_literature_diagnostics import axial_harmonic_signature

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "config/verification/rawat2016/modal_linear"
OUT = ROOT / "cammalleri_standard_audit"
THEORIES = ("KL", "FSDT", "REDDY", "CUF_TE1", "CUF_TE2", "CUF_TE3", "CUF_TE4")
COUNTS = dict(zip(THEORIES, (3, 5, 5, 6, 9, 12, 15)))
GRIDS = (13, 17, 21, 25, 33, 41, 49, 57, 59, 65, 69, 79, 81, 89)
N_MODES = 12

def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")

def make_case(theory, nx, ns, method, rank=None):
    if method == "FDM":
        path = BASE / f"RAWAT2016_{theory}_17x17_MODAL_FDM.json"
        key, scheme = "fdm_grid", "SBP42_FOURIER_ODD_CSR"
    elif method == "MVI" and type(rank) is int and 1 <= rank <= 8:
        path = BASE / f"mvi_13x13/RAWAT2016_{theory}_13x13_MODAL_MVI1.json"
        key, scheme = "mvi_grid", "SBP42_FOURIER_ODD"
    else:
        raise ValueError("UNSUPPORTED_METHOD_OR_RANK")
    case = json.loads(path.read_text(encoding="utf-8"))
    actual = case["theory"] if case["theory"] != "CUF" else "CUF_" + case["cuf_model"]
    if actual != theory or case["method"] != method:
        raise ValueError("SOURCE_CASE_IDENTITY_MISMATCH")
    if (case["geometry"] != {"L": 2, "R": 1, "h": .05}
        or case["material"] != {"E0": 210000000000, "nu0": .3}
        or case["geometry_model"] != "LINEAR" or case["scale_model"] != "MACRO"
        or case["calculation_kind"] != "MODAL" or case["quadrature"]["n_gauss"] != 9
        or case["modal"]["density_kg_m3"] != 7850):
        raise ValueError("RAWAT_PHYSICAL_CASE_MISMATCH")
    bc = case["boundary_conditions"]["variational"]
    if bc.get("electrical") != {} or any(
        bc["mechanical"][side] != {"support": "CLAMPED", "higher": "NATURAL"}
        for side in ("left", "right")):
        raise ValueError("RAWAT_BOUNDARY_MISMATCH")
    case["geometry"] = {"L": .305, "R": .076, "h": .000254}
    case["material"] = {"E0": 207e9, "nu0": .3}
    case["modal"]["density_kg_m3"] = 7833
    case[key] = {"nx": nx, "ns": ns, "operator_scheme": scheme}
    case["modal"]["n_modes"] = N_MODES
    if method == "MVI":
        case["rank"] = rank
        case["reference_mvi"]["max_sweeps"] = 32
        case["modal"]["mvi_spectrum_method"] = "UNRESTRICTED"
    label = f"{theory}_{nx}x{ns}_{method}" + (str(rank) if rank is not None else "")
    case["output_dir"] = "OUTPUT_CAMMALLERI_STANDARD_" + label
    if _effective_modal_case(case) != case:
        raise ValueError("SILENT_CASE_NORMALIZATION_FORBIDDEN")
    return case, label, str(path.relative_to(ROOT))

def solve(theory, nx, ns, method, rank=None):
    case, label, source = make_case(theory, nx, ns, method, rank)
    write(OUT / (label + "_CASE.json"), case)
    law = "SHELL_PLANE_STRESS" if theory in THEORIES[:3] else "FULL_3D"
    row = {"theory": theory, "method": method, "rank": rank, "grid": [nx, ns],
           "source_case": source, "expected_constitutive_law": law,
           "checkout_sha": subprocess.check_output(["git","rev-parse","HEAD"], cwd=ROOT, text=True).strip(),
           "axial_m1_verified": False, "status": "ERROR"}
    start = time.perf_counter()
    print("[CAMMALLERI-STANDARD] START " + label, flush=True)
    try:
        # A fresh normal dispatch, independent for each rank.
        result = solve_modal_case(case)
        row["solve_elapsed_s"] = time.perf_counter() - start
        if result["theory"] != theory or result["method"] != method or result["constitutive_law"] != law:
            raise ValueError("RESULT_MODEL_METHOD_OR_LAW_MISMATCH")
        if theory=="KL" and result.get("shell_formulation")!="KL_KOITER_LINEAR_MIDSURFACE":
            raise ValueError("KL_KOITER_FORMULATION_NOT_ACTIVE")
        if method == "FDM":
            if result["modal_solver_branch"] != "MKR_FULL_SPACE" or "rank" in result:
                raise ValueError("FDM_BRANCH_MISMATCH")
        elif (result["modal_solver_branch"] != "MVI_FIXED_RANK_YX"
              or result["rank"] != rank or result["classical_unrestricted_mvi"] is not True
              or result["harmonic_sector_restriction"] is not False):
            raise ValueError("MVI_BRANCH_OR_RANK_MISMATCH")
        f = np.asarray(result["frequencies_hz"], float)
        q = np.asarray(result["mechanical_modes"], float)
        if (f.shape != (N_MODES,) or q.shape != (N_MODES, COUNTS[theory], nx, ns)
            or not np.isfinite(f).all() or not np.isfinite(q).all() or np.any(f <= 0)):
            raise ValueError("INCOMPLETE_OR_INVALID_SPECTRUM")
        wave = harmonic_numbers(q)
        radial = 2 if theory in THEORIES[:3] else 2*(int(theory[-1])+1)
        # Persist the actual retained eigenfields even if a particular n is absent.
        np.savez_compressed(OUT / (label + "_fields.npz"), mechanical_modes=q,
                            frequencies_hz=f, circumferential_wavenumbers=np.asarray(wave,int))
        sectors = []
        for n in range(1,9):
            indices = [i for i, k in enumerate(wave) if k == n]
            i = min(indices, key=lambda i: f[i]) if indices else None
            family = [r for r in (result.get("harmonic_family_scan") or [])
                      if int(r["n"]) == n and int(r["axial_mode_index"]) == 1]
            if len(family) > 1:
                raise ValueError(f"FDM_SECTOR_AMBIGUOUS_N_{n}")
            value = float(family[0]["frequency_hz"]) if family else (float(f[i]) if i is not None else None)
            # A global mode can be absent, or differ from the first sector branch.
            # Never attach the axial signature of a different mode to that branch.
            signature=None
            if i is not None and value is not None and np.isclose(f[i],value,rtol=1.e-7,atol=1.e-8):
                try:
                    signature=axial_harmonic_signature(q[i,radial],n)
                except ValueError:
                    pass
            sectors.append({"n": n, "frequency_hz": value,
                            "source": "FDM_FULL_SECTOR" if family else
                            (method+"_RETAINED_GLOBAL_CANDIDATE" if i is not None else "NOT_RETURNED"),
                            "radial_axial_signature":signature,
                            "axial_m1_verified": False})
        row.update(status="COMPUTED", constitutive_law=result["constitutive_law"],
                   shell_formulation=result["shell_formulation"],
                   branch=result["modal_solver_branch"], frequencies_hz=f.tolist(), harmonics=wave,
                   sectors=sectors, mvi_sweeps=result.get("mvi_sweeps"),
                   harmonic_family_scan=result.get("harmonic_family_scan"),
                   global_spectrum_completeness_verified=result.get("global_spectrum_completeness_verified",False),
                   modal_eigensolver=result.get("modal_eigensolver"),
                   mode_discovery_indices=result.get("mode_discovery_indices"),
                   cutoff_rotational_pair_incomplete=result.get("cutoff_rotational_pair_incomplete"))
        # Preserve every solved family; a missing branch stays explicitly missing.
        row["requested_harmonics_returned"]=all(item["frequency_hz"] is not None for item in sectors)
        return row, f, q, case
    except Exception as exc:
        row["error"] = repr(exc)
        raise
    finally:
        row["elapsed_s"] = time.perf_counter() - start
        write(OUT / (label + "_report.json"), row)
        print("[CAMMALLERI-STANDARD] " + json.dumps(row, allow_nan=False), flush=True)

def main():
    from cylinder_modal_large_harmonic import require_modal_mvi_resources
    parser = argparse.ArgumentParser()
    parser.add_argument("theory", choices=THEORIES)
    parser.add_argument("nx", type=int)
    parser.add_argument("ns", type=int)
    parser.add_argument("group", choices=("FDM","MVI_LOW","MVI_HIGH"))
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    nx, ns = args.nx, args.ns
    ranks = (0,) if args.group == "FDM" else range(1,5) if args.group == "MVI_LOW" else range(5,9)
    sha = subprocess.check_output(["git","rev-parse","HEAD"], cwd=ROOT, text=True).strip()
    rows = []
    for rank in ranks:
        method = "MVI" if rank else "FDM"
        label = f"{args.theory}_{nx}x{ns}_{method}" + (str(rank) if rank else "")
        path = OUT / (label + "_report.json")
        try:
            if rank:
                try:
                    require_modal_mvi_resources(nx, ns, COUNTS[args.theory], rank)
                except ValueError as exc:
                    row = dict(theory=args.theory, grid=[nx,ns], method=method, rank=rank,
                               checkout_sha=sha, status="UNSUPPORTED_RESOURCE_LIMIT", error=str(exc))
                    write(path,row)
                    rows.append(row)
                    continue
            row, _, _, _ = solve(args.theory, nx, ns, method, rank or None)
        except Exception as exc:
            row = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else dict(
                theory=args.theory, grid=[nx,ns], method=method, rank=rank or None,
                checkout_sha=sha, status="ERROR", error=repr(exc))
            if not path.is_file():
                write(path,row)
        rows.append(row)
    write(OUT/"GROUP_SUMMARY.json", {"checkout_sha":sha,"theory":args.theory,
          "grid":[nx,ns],"group":args.group,"runs":rows})
    return 1 if any(row["status"]=="ERROR" for row in rows) else 0

if __name__ == "__main__":
    raise SystemExit(main())
