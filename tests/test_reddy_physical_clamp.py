"""Full C-C means immobility of the physical Reddy end cross section."""
from types import SimpleNamespace
import numpy as np
import pytest
from flexo_gradient_g3d import G3DMaterial
from cylinder_functional_assembly import CylinderFunctional, surface_sbp42_fourier
from cylinder_variational_boundary import compile_boundary_program
from cylinder_modal_axial_traces import uniform_axial_mechanical_traces
from independent_mkr.linear_models import StrongModelCase, IndependentStrongModel
from independent_mvi.linear_models import VariationalModelCase, IndependentVariationalModel

THEORIES=("KL","FSDT","REDDY","CUF_TE1","CUF_TE2","CUF_TE3","CUF_TE4")
NCOMP=(3,5,5,6,9,12,15)

def reference(theory,support):
    f=CylinderFunctional(theory,G3DMaterial(100.,.3,0.,0.,0.,0.),
        radius_m=1.,thickness_m=.05,
        surface_operators=surface_sbp42_fourier(13,13,2.,1.),
        n_gauss=9,geometry_model="LINEAR")
    spec={"mechanical":{side:{"support":support,"higher":"NATURAL"}
                        for side in ("left","right")}}
    q=np.zeros((f.n_mechanical,*f.ops.shape))
    return SimpleNamespace(functional=f,spec=spec,kind="STATIC"),q

@pytest.mark.parametrize("theory,count",zip(THEORIES,NCOMP))
def test_reference_clamp_preserves_exact_model_specific_trace_count(theory,count):
    p,q=reference(theory,"CLAMPED")
    f=p.functional
    assert f.theory==theory and f.n_mechanical==count
    rows=compile_boundary_program(f,q,spec=p.spec).constraints
    expected=2*13*(count+(theory in ("KL","REDDY")))
    assert len(rows)==expected
    bases,fixed,c=uniform_axial_mechanical_traces(p,q)
    assert len(bases)==count
    for i,b in enumerate(bases):
        assert b.shape==(13,9 if i==2 and theory in ("KL","REDDY") else 11)
        np.testing.assert_allclose(b[[0,-1]],0.,atol=1.e-12)
        if i==2 and theory in ("KL","REDDY"):
            np.testing.assert_allclose(f.ops.Dx[[0,-1]]@b,0.,atol=1.e-10)

@pytest.mark.parametrize("support",["FREE","SIMPLY_SUPPORTED","GUIDED","SYMMETRY"])
def test_other_reddy_supports_do_not_get_clamp_slope(support):
    p,q=reference("REDDY",support)
    r=compile_boundary_program(p.functional,q,spec=p.spec)
    assert not any("REDDY slope" in row.label for row in r.constraints)

def test_reddy_end_displacement_detects_missing_slope():
    p,q=reference("REDDY","CLAMPED")
    f=p.functional
    x=np.linspace(0.,2.,13)
    q[2]=x[:,None]*(2.-x[:,None])
    result=compile_boundary_program(f,q,spec=p.spec)
    slope_rows=[row for row in result.constraints if "REDDY slope" in row.label]
    assert len(slope_rows)==26
    assert max(abs(row.defect(q,None)) for row in slope_rows)>1.
    bases,_,_=uniform_axial_mechanical_traces(p,np.zeros_like(q))
    q[2]=np.broadcast_to((bases[2]@np.arange(1.,10.))[:,None],(13,13))
    assert result.constraint_max_defect(q,None)<1.e-9
    # Analytic independent displacement restriction of the current
    # axial cubic Reddy ansatz: at the ends U=-4*z^3*w_x/(3*h^2).
    slope=f.ops.Dx[[0,-1]]@q[2]
    for z in np.linspace(-f.h/2,f.h/2,9):
        np.testing.assert_allclose(-4*z**3/(3*f.h**2)*slope,0.,atol=1.e-11)

@pytest.mark.parametrize("theory",THEORIES)
def test_independent_linear_clamps_do_not_substitute_theory_or_method(theory):
    fd=IndependentStrongModel(StrongModelCase(theory=theory,nx=13,ns=13))
    vi=IndependentVariationalModel(VariationalModelCase(theory=theory,nx=13,ns=13),rank=8)
    assert fd.case.theory==vi.case.theory==theory
    assert vi.rank==8
    for model in (fd,vi):
        for i,b in enumerate(model.basis):
            assert b.shape==(13,9 if i==2 and theory in ("KL","REDDY") else 11)
            np.testing.assert_allclose(b[[0,-1]],0.,atol=1.e-12)
            if i==2 and theory in ("KL","REDDY"):
                np.testing.assert_allclose(model.dx[[0,-1]]@b,0.,atol=1.e-10)
