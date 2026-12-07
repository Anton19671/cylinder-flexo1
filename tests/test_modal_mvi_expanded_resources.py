"""Expanded grid resource gates; real preparation and trace certificates."""
import json
from pathlib import Path
import numpy as np
import pytest
from cylinder_modal_large_harmonic import require_modal_mvi_resources
from cylinder_modal_reference import _check_unrestricted_modal_mvi_bounds, _modal_spec
from cylinder_modal_mvi import _SeparatedModalProblem
from cylinder_modal_axial_traces import axial_trace_xy_basis

ROOT=Path(__file__).resolve().parents[1]
CASE=ROOT/"config/verification/rawat2016/modal_linear/mvi_13x13/RAWAT2016_KL_13x13_MODAL_MVI1.json"

@pytest.mark.parametrize("size",[59,69,81,101])
@pytest.mark.parametrize("rank",range(1,9))
def test_kl_resource_gate_accepts_requested_grids(size,rank):
    report=require_modal_mvi_resources(size,size,3,rank)
    assert report==_check_unrestricted_modal_mvi_bounds(size,size,3,rank)
    assert report["projected_directions"]==3*rank*size
    assert report["estimated_working_bytes"]<=report["budget_bytes"]

def test_129_is_not_an_unconditional_dense_allocation():
    assert require_modal_mvi_resources(129,129,3,1)["ndof"]==3*129**2
    with pytest.raises(ValueError,match="MODAL_MVI_RESOURCE_LIMIT"):
        require_modal_mvi_resources(129,129,3,8)
    with pytest.raises(ValueError,match="MODAL_MVI_UNRESTRICTED_DIRECTION_LIMIT"):
        require_modal_mvi_resources(69,69,15,8)
    with pytest.raises(ValueError,match="MODAL_MVI_UNRESTRICTED_GRID_LIMIT"):
        require_modal_mvi_resources(131,131,3,1)

@pytest.mark.parametrize("size,rank",[(59,8),(69,8),(101,1)])
def test_real_kl_preparation_preserves_theory_and_rank(size,rank):
    case=json.loads(CASE.read_text(encoding="utf-8"))
    case["mvi_grid"]={"nx":size,"ns":size,"operator_scheme":"SBP42_FOURIER_ODD"}
    case["rank"]=rank
    case["modal"]["n_modes"]=2
    prepared,density,_=_modal_spec(case)
    op=_SeparatedModalProblem(prepared,density,rank)
    assert op.large_harmonic and op.f.theory=="KL" and op.rank==rank
    assert op.f.material.constitutive_law=="SHELL_PLANE_STRESS"
    assert op.shape==(3,size,size)
    assert op.resource_estimate==require_modal_mvi_resources(size,size,3,rank)
    assert [b.shape[1] for b in op.axial_trace_bases]==[size-2,size-2,size-4]
    rng=np.random.default_rng(42)
    x=np.stack([(b@rng.normal(size=b.shape[1]))[None,:] for b in op.axial_trace_bases])
    y=rng.normal(size=(3,1,size))
    for axis in ("X","Y"):
        b=axial_trace_xy_basis(x,y,axis,op.axial_trace_bases,op.scales)
        q=b@rng.normal(size=b.shape[1])
        np.testing.assert_allclose(op.cm@q,0.,atol=1.e-9)
