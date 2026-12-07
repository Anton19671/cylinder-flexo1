"""Classical LINEAR Koiter elasticity on a cylindrical midsurface.

Ciarlet, Mathematical modelling of linearly elastic shells, Acta Numerica
10 (2001), 103-214, DOI 10.1017/S0962492901000022.
Ciarlet and Mardare, CR Math. 356 (2018), 1243-1250,
DOI 10.1016/j.crma.2018.09.007.

x and s=R*theta are arc-length coordinates, w is outward. B0 is the
linearized change of metric / 2, B1 is minus the change of the second
fundamental form, in engineering shear ordering. All terms follow from
these tensors; no benchmark numbers enter the kernel.
Classical homogeneous isotropic plane stress only. VK, GL, gradient and
flexoelectric extensions are not derived by this module.
"""
from functools import lru_cache
import numpy as np

FORMULATION = "KL_KOITER_LINEAR_MIDSURFACE"
FIELDS = ("q","qx","qs","qxx","qxs","qss","qxxx","qxxs","qxss","qsss")
ORDERS = ((0,0),(1,0),(0,1),(2,0),(1,1),(0,2),(3,0),(2,1),(1,2),(0,3))
INDEX = dict(zip(ORDERS,FIELDS))

def is_classical_koiter(material, geometry_model):
    return (str(geometry_model).strip().upper()=="LINEAR"
            and material.shell_theory=="KL"
            and material.constitutive_law=="SHELL_PLANE_STRESS")

def shell_formulation(material, geometry_model):
    return FORMULATION if is_classical_koiter(material,geometry_model) else "EXACT_THICKNESS_METRIC"

@lru_cache(maxsize=64)
def jet_maps(R):
    R=float(R)
    if not np.isfinite(R) or R<=0:
        raise ValueError("KOITER_RADIUS_INVALID")
    a=np.zeros((3,30)); b=np.zeros_like(a)
    a[0,1]=1.
    a[1,12]=1.; a[1,20]=1./R
    a[2,2]=1.; a[2,11]=1.
    b[0,23]=-1.
    b[1,25]=-1.; b[1,12]=2./R; b[1,20]=1./R**2
    b[2,24]=-2.; b[2,11]=2./R
    a.setflags(write=False); b.setflags(write=False)
    return a,b

@lru_cache(maxsize=64)
def local_stiffness(R,h,E,nu):
    R,h,E,nu=map(float,(R,h,E,nu))
    if not np.isfinite([R,h,E,nu]).all() or not (R>h/2>0 and E>0 and -1<nu<.5):
        raise ValueError("KOITER_GEOMETRY_OR_MATERIAL_INVALID")
    a,b=jet_maps(R)
    q=E/(1-nu**2)*np.array([[1.,nu,0.],[nu,1.,0.],[0.,0.,(1-nu)/2.]])
    k=h*(a.T@q@a)+h**3/12*(b.T@q@b)
    k.setflags(write=False)
    return k

def jet_vector(jets):
    return np.stack([getattr(jets,name) for name in FIELDS],axis=1).reshape(30)

def weak_energy_and_force(jets,R,h,material):
    q=jet_vector(jets)
    k=local_stiffness(R,h,material.young_pa,material.poisson)
    f=k@q
    return float(.5*q@f),f.reshape(3,10)

def recover_midsurface_strain(jets,R,z):
    """Thin-shell strain e0+z*kappa and midsurface-frame derivatives.

    Not exact 3D orthonormal strain at radius R+z. Transverse strains
    omitted by the shell kinematics are zero.
    """
    from flexo_gradient_g3d import covariant_strain_gradients
    a,b=jet_maps(R)
    q=jet_vector(jets)
    def six(t):
        out=np.zeros(6);out[[0,1,3]]=t
        return out
    def shift(dx,ds):
        columns=[]
        for x,s in ORDERS:
            name=INDEX.get((x+dx,s+ds))
            columns.append(np.zeros(3) if name is None else getattr(jets,name))
        return np.stack(columns,axis=1).reshape(30)
    B=a+z*b
    e=six(B@q)
    g=covariant_strain_gradients(e,six(B@shift(1,0)),six(B@shift(0,1)),
                                 six(b@q),radius_m=R,z_m=0.)
    return e,g
