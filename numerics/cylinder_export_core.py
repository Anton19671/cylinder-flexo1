"""Common, read-only export layout and recorded solver timing.

No physical quantity or elapsed calculation time is reconstructed from an
export duration. Legacy result paths remain authoritative for GUI/restarts.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

DIRECTORIES = ("EXCEL", "IMAGES", "DATA", "LOGS", "CHECKPOINT")
METHODS = ("FDM",) + tuple(f"MVI-{i}" for i in range(1, 9))


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, filename = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp",
                                   dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write("\n")
        os.replace(filename, path)
    finally:
        if os.path.exists(filename):
            os.unlink(filename)


def solver_version():
    """Capture the checkout at calculation time, never at re-export time."""
    project = Path(__file__).resolve().parents[1]
    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(project), *args], text=True,
            stderr=subprocess.DEVNULL, timeout=5).strip()
    try:
        sha = git("rev-parse", "HEAD")
        dirty = bool(git("status", "--porcelain"))
        return {"solver_git_sha": sha, "solver_git_dirty": dirty,
                "solver_git_source": "calculation_checkout"}
    except (OSError, subprocess.SubprocessError):
        return {"solver_git_sha": None, "solver_git_dirty": None,
                "solver_git_source": "unavailable_at_calculation"}


def layout(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    for name in DIRECTORIES:
        (root / name).mkdir(exist_ok=True)
    return root


def initialize_run(root, case):
    root = layout(root)
    atomic_json(root / "CASE.json", case)


def start_timing(summary, *, resumed=False, version=None):
    """The measured scope is calls to the selected numerical solve routine.

    Field recovery, saving arrays, and export are deliberately outside it.
    An old resumed run without timing remains unknown, not zero.
    """
    version = solver_version() if version is None else dict(version)
    if resumed and summary.get("accepted_steps", 0):
        prior = {key: summary.get(key) for key in version}
        versions = list(summary.get("solver_git_segments") or [prior])
        if versions[-1] != version:
            versions.append(version)
        summary["solver_git_segments"] = versions
        if prior != version:
            summary.update(solver_git_sha=None, solver_git_dirty=None,
                           solver_git_source="mixed_or_unknown_resume")
        summary.setdefault("solver_wall_s", None)
        summary.setdefault("field_recovery_wall_s", None)
    else:
        summary.update(version)
        summary["solver_wall_s"] = 0.0
        summary["field_recovery_wall_s"] = 0.0
    summary["solver_session_wall_s"] = 0.0
    summary["solver_time_scope"] = (
        "selected_numerical_solve_calls_excluding_recovery_and_export")


def record_solve_time(root, summary, started, index):
    """Record the measured duration immediately, before any field recovery."""
    elapsed = time.perf_counter() - started
    summary["solver_session_wall_s"] += elapsed
    if summary["solver_wall_s"] is not None:
        summary["solver_wall_s"] += elapsed
    atomic_json(Path(root) / "LOGS" / "SOLVER_TIMING.json", {
        "last_attempted_step": index,
        "last_solve_wall_s": elapsed,
        "solver_wall_s": summary["solver_wall_s"],
        "solver_session_wall_s": summary["solver_session_wall_s"],
        "solver_time_scope": summary["solver_time_scope"],
        "solver_git_sha": summary.get("solver_git_sha"),
        "solver_git_dirty": summary.get("solver_git_dirty"),
        "solver_git_source": summary.get("solver_git_source")})
    return elapsed


def record_recovery_time(summary, started):
    elapsed = time.perf_counter() - started
    if summary["field_recovery_wall_s"] is not None:
        summary["field_recovery_wall_s"] += elapsed
    return elapsed


def method_label(summary):
    method = str(summary.get("method", "")).upper()
    if method in ("MKR", "МКР", "FDM"):
        return "FDM"
    if method in ("MVI", "МВИ"):
        rank = summary.get("rank")
        return f"MVI-{rank}" if rank in range(1, 9) else "MVI"
    return method


def load_case(root):
    path = Path(root) / "REFERENCE_CASE.json"
    if not path.is_file():
        path = Path(root) / "CASE.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def write_metadata(root, summary, case=None, *, export_mode=None,
                   export_payload_wall_s=None):
    """Keep immutable legacy source files; publish a common summary separately."""
    root = layout(root)
    case = load_case(root) if case is None else case
    if case is not None:
        atomic_json(root / "CASE.json", case)
    report = dict(summary)
    report["method_label"] = method_label(summary)
    if report.get("method") in ("MKR", "МКР"):
        report["method"] = "FDM"
    for key in ("solver_wall_s", "field_recovery_wall_s", "solver_git_sha",
                "solver_git_dirty", "solver_git_source", "solver_time_scope"):
        report.setdefault(key, None)
    if export_mode is not None:
        report["export_mode"] = export_mode
        report["export_payload_wall_s"] = export_payload_wall_s
        report["export_time_scope"] = "export_payload_before_final_benchmark_and_manifest"
    report["source_summary"] = "FINAL_RUN_SUMMARY.json"
    atomic_json(root / "SUMMARY.json", report)
    return report


def index_saved_artifacts(root):
    """Index the existing byte-exact arrays and logs without duplicating them.

    Paths are relative to the run root, not to the manifest's subdirectory.
    Old GUI and restart paths are intentionally kept in place.
    """
    root = layout(root)
    groups = {"DATA": [], "LOGS": [], "CHECKPOINT": []}
    for path in sorted(root.iterdir()):
        if not path.is_file() or path.suffix.lower() == ".tmp":
            continue
        name = path.name
        upper = name.upper()
        item = {"path": name, "bytes": path.stat().st_size,
                "storage": "original_run_root"}
        if path.suffix.lower() == ".npz":
            groups["DATA"].append(item)
            if ("STEP_" in upper or "CHECKPOINT" in upper or
                    "INITIAL" in upper) and "FAILED" not in upper:
                groups["CHECKPOINT"].append(item)
        elif ("HISTORY" in upper or "PROGRESS" in upper or "LOG" in upper or
              (upper.startswith("REFERENCE_") and
               path.suffix.lower() in (".json", ".jsonl", ".csv", ".txt")
               and upper != "REFERENCE_CASE.JSON")):
            groups["LOGS"].append(item)
    # New logs are written in LOGS directly, while legacy files remain in place.
    for path in sorted((root / "LOGS").iterdir()):
        if path.is_file() and path.name != "FILES.json" and path.suffix != ".tmp":
            groups["LOGS"].append({"path":path.relative_to(root).as_posix(),
                                   "bytes":path.stat().st_size,"storage":"structured"})
    for folder, entries in groups.items():
        atomic_json(root / folder / "FILES.json",
                    {"path_base": "run_root", "files": entries})


def _cell(value):
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False)
    return value


def _per_mode(summary, key, i):
    value = summary.get(key)
    return value[i] if isinstance(value, (tuple, list)) and i < len(value) else None


def write_benchmark(root, summary, case=None):
    """Compact one-run workbook: missing methods and unavailable values blank.

    It is not a cross-run matched comparison and never infers spectral
    completeness or fills another method's results.
    """
    from cylinder_excel_tables import LabeledWorkbook, write_labeled_table
    from cylinder_reference_progress_adapter import accepted_reference_steps

    root = Path(root)
    label = method_label(summary)
    case = load_case(root) if case is None else case
    case = case or {}
    grid = case.get("mvi_grid" if label.startswith("MVI") else "fdm_grid") or case.get("grid") or {}
    passport = ("calculation_kind", "theory", "geometry_model", "status",
                "converged", "rank", "accepted_steps", "requested_steps", "n_modes",
                "solver_wall_s", "solver_time_scope", "field_recovery_wall_s",
                "modal_solve_wall_s", "dynamic_analytics_wall_s",
                "export_payload_wall_s", "solver_git_sha", "solver_git_dirty",
                "solver_git_source", "global_spectrum_completeness_verified",
                "modal_spectrum_selection", "mesh_convergence_verified")
    tmp = root / ".BENCHMARK.tmp.xlsx"
    with LabeledWorkbook(str(tmp), {"constant_memory": True}) as wb:
        write_labeled_table(wb, "RUN", ("setting", "value"), [
            ("method", label), ("nx", grid.get("nx")), ("ns", grid.get("ns")),
            ("operator_scheme", grid.get("operator_scheme")),
            ("comparison_scope", "single_run_only; absent methods intentionally blank"),
            *((key, _cell(summary.get(key))) for key in passport)])
        if summary.get("calculation_kind") == "MODAL":
            frequencies = summary.get("frequencies_hz") or []
            write_labeled_table(wb, "FREQUENCIES",
                ("mode", *METHODS, "circumferential_n", "axial_mode_index",
                 "effective_component_rank", "mode_wall_time_s",
                 "eigen_equation_residual_relative"),
                ((i+1, *(f if m == label else None for m in METHODS),
                  _per_mode(summary, "circumferential_wavenumbers", i),
                  _per_mode(summary, "axial_mode_indices", i),
                  _per_mode(summary, "modal_max_component_separation_rank", i),
                  _per_mode(summary, "mode_wall_time_s", i),
                  _per_mode(summary, "eigen_equation_residual_relative", i))
                 for i, f in enumerate(frequencies)))
        else:
            steps = accepted_reference_steps(root)
            columns = ("index", "time_s", "load_factor", "status",
                       *METHODS, "admissible_residual_scaled",
                       "projected_residual_scaled", "iterations", "solver_wall_s")
            # Long histories are split by the Excel sheet row limit.
            limit = 1048575
            for offset in range(0, max(1, len(steps)), limit):
                part = steps[offset:offset+limit]
                write_labeled_table(wb, f"STEPS_{offset//limit+1}", columns,
                    ((s.get("index"), s.get("time_s"), s.get("load_factor"),
                      s.get("status"), *(s.get("w_middle_abs_max_m") if m == label
                                         else None for m in METHODS),
                      s.get("admissible_residual_scaled"),
                      s.get("projected_residual_scaled"), s.get("iterations"),
                      s.get("solver_wall_s")) for s in part))
        write_labeled_table(wb, "NOTES", ("setting", "value"), (
            ("modal_frequency_unit", "Hz"),
            ("step_method_columns", "max absolute midsurface radial coefficient [m]"),
            ("missing_values", "not recorded / not applicable; never estimated"),
            ("timing", "solver time excludes saved-field recovery and export"),
            ("spectrum", "completeness requires independent verification; not inferred"),
            ("modal_fields", "mass-normalized eigenvectors, not physical amplitudes")))
    os.replace(tmp, root / "BENCHMARK.xlsx")
    return root / "BENCHMARK.xlsx"
