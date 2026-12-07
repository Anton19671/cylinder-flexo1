"""Physics identity gates, not a physical shell benchmark."""
import numpy as np
import pytest
from flexo_gradient_g3d import G3DMaterial, enthalpy_parts, enthalpy_derivatives
from cylinder_functional_assembly import CylinderFunctional, surface_sbp42_fourier
from cylinder_kelvin_voigt import viscous_stress_and_power
from independent_mkr.linear_models import _elastic_tensor as fd_tensor
from independent_mvi.linear_models import _elastic_tensor as vi_tensor

THEORIES=("KL","FSDT","REDDY","CUF_TE1","CUF_TE2","CUF_TE3","CUF_TE4")
CLASSICAL=THEORIES[:3]

@pytest.mark.parametrize("theory", THEORIES)
@pytest.mark.parametrize("nu", [0., .3, .48])
def test_macro_law_matches_independent_linear_tensors_and_energy(theory, nu):
    E=210.e9
    raw=G3DMaterial(E,nu,0.,0.,0.,0.)
    material=raw.for_shell(theory)
    e=np.array([.001,-.002,.0004,.003,-.004,.005])
    g=np.zeros((6,3)); field=np.zeros(3)
    q=fd_tensor(theory,E,nu)
    np.testing.assert_allclose(q,vi_tensor(theory,E,nu))
    sigma,hyper,D=enthalpy_derivatives(e,g,field,material)
    np.testing.assert_allclose(sigma,q@e,rtol=2.e-14,atol=1.e-6)
    assert enthalpy_parts(e,g,field,material)["classical"] == pytest.approx(.5*e@q@e,rel=2.e-14)
    np.testing.assert_array_equal(hyper,0.)
    np.testing.assert_array_equal(D,0.)
    visc,power=viscous_stress_and_power(e,material,.125)
    np.testing.assert_allclose(visc,.125*sigma,rtol=2.e-14,atol=1.e-6)
    assert power == pytest.approx(.125*e@q@e,rel=2.e-14)
    assert material.constitutive_law == ("SHELL_PLANE_STRESS" if theory in CLASSICAL else "FULL_3D")
    assert raw.shell_theory is None

@pytest.mark.parametrize("theory", THEORIES)
@pytest.mark.parametrize("geometry", ["LINEAR","VON_KARMAN","GREEN_LAGRANGE"])
def test_functional_exact_identity(theory,geometry):
    f=CylinderFunctional(theory,G3DMaterial(100.,.3,0.,0.,0.,0.),
        radius_m=1.,thickness_m=.05,surface_operators=surface_sbp42_fourier(9,5,1.,1.),
        n_gauss=9,geometry_model=geometry)
    assert f.material.shell_theory == f.theory == theory
    assert f.geometry_model == geometry
    assert f.n_mechanical == (3,5,5,6,9,12,15)[THEORIES.index(theory)]
    assert f.material.constitutive_law == ("SHELL_PLANE_STRESS" if theory in CLASSICAL else "FULL_3D")

@pytest.mark.parametrize("theory", THEORIES)
@pytest.mark.parametrize("gradient", ["G3D","GZ"])
def test_active_coupling_unchanged(theory,gradient):
    raw=G3DMaterial(100.,.3,.01,.001,.002,.2,gradient)
    bound=raw.for_shell(theory)
    e=np.array([.01,.02,.03,.004,.005,.006])
    g=np.arange(18,dtype=float).reshape(6,3)*.001
    field=np.array([.1,.2,.3])
    assert bound.constitutive_law == "FULL_3D"
    assert enthalpy_parts(e,g,field,bound) == enthalpy_parts(e,g,field,raw)
    for a,b in zip(enthalpy_derivatives(e,g,field,bound),enthalpy_derivatives(e,g,field,raw)):
        np.testing.assert_array_equal(a,b)

@pytest.mark.parametrize("a,b",[("FSDT","REDDY"),("REDDY","FSDT"),("KL","CUF_TE1"),("CUF_TE1","CUF_TE2")])
def test_bound_material_cannot_be_substituted(a,b):
    m=G3DMaterial(100.,.3,0.,0.,0.,0.).for_shell(a)
    assert m.for_shell(a) is m
    with pytest.raises(ValueError,match="SHELL_CONSTITUTIVE_THEORY_MISMATCH"):
        m.for_shell(b)
    with pytest.raises(ValueError,match="SHELL_CONSTITUTIVE_THEORY_MISMATCH"):
        CylinderFunctional(b,m,radius_m=1.,thickness_m=.05,
            surface_operators=surface_sbp42_fourier(9,5,1.,1.),n_gauss=9)
