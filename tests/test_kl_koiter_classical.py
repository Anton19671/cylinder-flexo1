"""Independent checks for the classical Koiter linear cylinder formulation."""
from types import SimpleNamespace
import numpy as np
import pytest
from flexo_gradient_g3d import G3DMaterial
from cylinder_kl_koiter import jet_maps, local_stiffness, is_classical_koiter
from cylinder_kl_g3d_weak import KLSurfaceJets,FIELDS,thickness_weak_coefficients,thickness_enthalpy
from cylinder_kl_exact_inertia import kl_inertial_coefficients_from_jets,kl_kinetic_energy
from cylinder_kelvin_voigt import kelvin_voigt_thickness_weak
from cylinder_functional_assembly import CylinderFunctional,surface_sbp42_fourier
from cylinder_modal_linear_physics import _LocalMechanicalTangent
from cylinder_modal_separated_projector import exact_linear_inertial_jet_matrix
from independent_mkr.linear_models import StrongModelCase,IndependentStrongModel
from independent_mvi.linear_models import VariationalModelCase,IndependentVariationalModel

def jets(q):
    return KLSurfaceJets(*list(q.T),*(np.zeros(1) for _ in range(3)))

def explicit(q,R,z):
    u,v,w=q
    return np.array([u[1]-z*w[3],
                     v[2]+w[0]/R+z*(2*v[2]/R+w[0]/R**2-w[5]),
                     u[2]+v[1]+z*(2*v[1]/R-2*w[4])])

def test_rigid_motions_and_flat_limit():
    R=1.3
    a,b=jet_maps(R)
    q=np.zeros((3,10))
    # Uniform transverse translation: at theta=0, w=1,v=0.
    q[2,0]=1.;q[1,2]=-1./R;q[2,5]=-1./R**2
    np.testing.assert_allclose(a@q.ravel(),0.,atol=1.e-14)
    np.testing.assert_allclose(b@q.ravel(),0.,atol=1.e-14)
    # Rotation about the cylinder axis.
    q[:]=0.;q[1,0]=R
    np.testing.assert_allclose(a@q.ravel(),0.)
    np.testing.assert_allclose(b@q.ravel(),0.)
    # Transverse rigid rotation, at x=.4,theta=.7.
    x,t=.4,.7
    q[:]=0.;q[0,0]=-R*np.cos(t);q[0,2]=np.sin(t)
    q[1,0]=-x*np.sin(t);q[1,1]=-np.sin(t);q[1,2]=-x*np.cos(t)/R
    q[2,0]=x*np.cos(t);q[2,1]=np.cos(t);q[2,4]=-np.sin(t)/R
    q[2,5]=-x*np.cos(t)/R**2
    np.testing.assert_allclose(a@q.ravel(),0.,atol=1.e-14)
    np.testing.assert_allclose(b@q.ravel(),0.,atol=1.e-14)
    a,b=jet_maps(1.e20)
    q=np.arange(30,dtype=float).reshape(3,10)
    np.testing.assert_allclose(a@q.ravel(),[q[0,1],q[1,2],q[0,2]+q[1,1]])
    np.testing.assert_allclose(b@q.ravel(),[-q[2,3],-q[2,5],-2*q[2,4]])

def test_analytic_energy_variation_and_viscosity():
    R,h,E,nu=1.,.05,210e9,.3
    mat=G3DMaterial(E,nu,0,0,0,0)
    rng=np.random.default_rng(42)
    q=rng.normal(size=(3,10))*1.e-4
    d=rng.normal(size=(3,10))*1.e-4
    Q=E/(1-nu**2)*np.array([[1,nu,0],[nu,1,0],[0,0,(1-nu)/2]])
    z,w=np.polynomial.legendre.leggauss(9)
    z*=h/2;w*=h/2
    energy=sum(.5*wi*explicit(q,R,zi)@Q@explicit(q,R,zi) for zi,wi in zip(z,w))
    variation=sum(wi*explicit(d,R,zi)@Q@explicit(q,R,zi) for zi,wi in zip(z,w))
    kw=dict(radius_m=R,thickness_m=h,n_gauss=9,geometry_model="LINEAR")
    weak=thickness_weak_coefficients(jets(q),mat,**kw)
    np.testing.assert_allclose(weak.energy_j_per_m2,energy,rtol=1.e-13)
    np.testing.assert_allclose(np.sum(d*weak.mechanical),variation,rtol=1.e-13)
    np.testing.assert_allclose(thickness_enthalpy(jets(q),mat,**kw),energy,rtol=1.e-13)
    k=local_stiffness(R,h,E,nu)
    np.testing.assert_allclose(k,k.T,rtol=1.e-15,atol=1.e-8)
    np.testing.assert_allclose(k@q.ravel(),weak.mechanical.ravel())
    visc=kelvin_voigt_thickness_weak(jets(q),jets(d),mat,theory="KL",eta_s=.2,**kw)
    np.testing.assert_allclose(visc.mechanical.ravel(),.2*k@d.ravel())
    np.testing.assert_allclose(visc.power_w_per_m2,.2*d.ravel()@k@d.ravel())
    assert not is_classical_koiter(G3DMaterial(E,nu,.01,0,0,0).for_shell("KL"),"LINEAR")
    assert not is_classical_koiter(mat.for_shell("KL"),"GREEN_LAGRANGE")

def test_mass_and_shared_modal_operators():
    R,h,rho=1.,.05,7850.
    mat=G3DMaterial(210e9,.3,0,0,0,0)
    ops=surface_sbp42_fourier(9,7,2.,R)
    f=CylinderFunctional("KL",mat,radius_m=R,thickness_m=h,
        surface_operators=ops,n_gauss=9,geometry_model="LINEAR")
    assert f.shell_formulation=="KL_KOITER_LINEAR_MIDSURFACE"
    rng=np.random.default_rng(123)
    q=rng.normal(size=(3,9,7))*1.e-5
    zero=np.zeros_like(q)
    result=f.evaluate(q)
    np.testing.assert_allclose(result.total_enthalpy_j,result.energy_parts_j["classical"],rtol=1.e-13)
    problem=SimpleNamespace(spec=None,kind="STATIC")
    tangent=_LocalMechanicalTangent(problem,f,2.e-6)
    np.testing.assert_allclose(tangent.action(q),result.mechanical_residual.ravel(),rtol=1.e-12,atol=1.e-8)
    from cylinder_surface_linear_algebra import apply_axial,apply_periodic
    qx=apply_axial(q,ops.Dx);qs=apply_periodic(q,ops.Ds)
    n=np.stack((-qx[2],q[1]/R-qs[2],np.zeros_like(q[0])))
    z,w=np.polynomial.legendre.leggauss(9)
    z*=h/2;w*=h/2
    expected=sum(.5*rho*wi*np.sum(f.W*np.sum((q+zi*n)**2,axis=0)) for zi,wi in zip(z,w))
    m=f.mass_action(q,density_kg_m3=rho,mechanical=zero)
    np.testing.assert_allclose(.5*np.sum(q*m),expected,rtol=1.e-13)
    np.testing.assert_allclose(kl_kinetic_energy(zero,q,Dx=ops.Dx,Ds=ops.Ds,
        wx=ops.wx,ws=ops.ws,radius_m=R,thickness_m=h,density_kg_m3=rho,
        geometry_model="LINEAR",midsurface_measure=True),expected,rtol=1.e-13)
    loc=exact_linear_inertial_jet_matrix(f,rho,tangent)
    qj=np.zeros((3,10,9,7));qj[:,0]=q;qj[:,1]=qx;qj[:,2]=qs
    vals=(loc@qj.reshape(30,-1)).reshape(3,10,9,7)
    np.testing.assert_allclose(.5*np.sum(f.W*np.sum(qj*vals,axis=(0,1))),expected,rtol=1.e-13)

def test_independent_linear_operators_use_same_koiter_energy():
    # Keep each spatial operator independent. Compare only physical local tensors.
    s=IndependentStrongModel(StrongModelCase(theory="KL",nx=13,ns=13))
    v=IndependentVariationalModel(VariationalModelCase(theory="KL",nx=13,ns=13),1)
    np.testing.assert_allclose(s.stiffness,v.stiffness,rtol=1.e-13,atol=1.e-7)
    np.testing.assert_allclose(s.mass,v.mass,rtol=1.e-13,atol=1.e-9)
    c=s.case
    k=local_stiffness(c.radius_m,c.thickness_m,c.young_pa,c.poisson)
    indices=[i*10+j for j in range(6) for i in range(3)]
    np.testing.assert_allclose(s.stiffness.transpose(0,2,1,3).reshape(18,18),
        k[np.ix_(indices,indices)],rtol=1.e-13,atol=1.e-6)
