"""Common export metadata never invents old solver times or comparisons."""
import json
import time

from cylinder_export_core import (initialize_run, start_timing, record_solve_time,
    record_recovery_time, write_metadata, index_saved_artifacts, method_label)


def test_timing_is_recorded_before_recovery(tmp_path):
    case={"geometry":{"L":1.0}}
    initialize_run(tmp_path,case)
    version={"solver_git_sha":"a"*40,"solver_git_dirty":False,
             "solver_git_source":"calculation_checkout"}
    summary={"method":"MVI","rank":6}
    start_timing(summary,version=version)
    elapsed=record_solve_time(tmp_path,summary,time.perf_counter(),1)
    stored=json.loads((tmp_path/"LOGS"/"SOLVER_TIMING.json").read_text())
    assert elapsed >= 0 and stored["solver_wall_s"]==elapsed
    assert stored["solver_git_sha"]==version["solver_git_sha"]
    record_recovery_time(summary,time.perf_counter())
    assert summary["solver_wall_s"]==elapsed
    result=write_metadata(tmp_path,summary,case,export_mode="FAST",
                          export_payload_wall_s=42.)
    assert result["solver_wall_s"]==elapsed
    assert result["export_payload_wall_s"]==42.
    assert result["method_label"]=="MVI-6"


def test_legacy_reexport_and_resume_do_not_claim_a_version(tmp_path):
    old={"method":"MKR","accepted_steps":2}
    result=write_metadata(tmp_path,old,{"geometry":{}})
    assert result["method"]=="FDM" and result["solver_git_sha"] is None
    assert result["solver_wall_s"] is None
    assert method_label(old)=="FDM"
    start_timing(old,resumed=True,version={
        "solver_git_sha":"b"*40,"solver_git_dirty":False,
        "solver_git_source":"calculation_checkout"})
    record_solve_time(tmp_path,old,time.perf_counter(),3)
    assert old["solver_wall_s"] is None and old["solver_git_sha"] is None
    assert old["solver_session_wall_s"]>=0


def test_manifest_keeps_exact_legacy_array_in_place(tmp_path):
    initialize_run(tmp_path,{})
    source=tmp_path/"REFERENCE_MODAL_MODES.npz"
    source.write_bytes(b"immutable original")
    index_saved_artifacts(tmp_path)
    data=json.loads((tmp_path/"DATA"/"FILES.json").read_text())
    assert data["files"][0]["path"]==source.name
    assert source.read_bytes()==b"immutable original"
    assert not (tmp_path/"DATA"/source.name).exists()
