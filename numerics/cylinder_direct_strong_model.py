"""Native field-to-equation assembly for experimental direct-strong MKR.

KL, FSDT, Reddy and CUF TE1--TE4 own their field preparation and coefficient
assembly here. Only local material, kinematic and inertial laws are shared.
No CylinderFunctional, SurfaceOperators, MVI solver or reference variational
assembly is imported. This is not automatic production/GUI dispatch.
"""
from functools import partial
import math
import numpy as np

from flexo_gradient_g3d import G3DMaterial
from cylinder_kinematic_models import normalized_model
from cylinder_direct_strong_fdm import DirectStrongGrid, direct_strong_jet_balance
from cylinder_mkr_field_jets import MKRFieldJets, MECHANICAL_JETS, ELECTRIC_JETS


THEORIES=("KL", "FSDT", "REDDY", "CUF_TE1", "CUF_TE2", "CUF_TE3", "CUF_TE4")


def _state(value, shape, label):
    a=np.asarray(value,float)
    if a.shape!=shape or not np.isfinite(a).all():
        raise ValueError(f"{label}: finite shape {shape} required")
    return a


def _identical_angular_jets(*groups):
    """Exact equality only: never average or approximate a general field."""
    return all(np.all(a==a[..., :1]) for group in groups for a in group)


def _nonnegative(value, label):
    if isinstance(value,(bool,np.bool_)):
        raise ValueError(label+": finite nonnegative number required")
    v=float(value)
    if not math.isfinite(v) or v<0:
        raise ValueError(label+": finite nonnegative number required")
    return v


class DirectStrongShell:
    """MKR-owned constitutive-jet producer and direct bulk/end balance.

    Uses the same normalized physical thickness basis as the local kernels.
    Mechanical fields are (nfield,nx,ns), potential fields (P+1,nx,ns).
    Velocity/acceleration, when supplied, belong to the mechanical fields
    only. Electric inertia is never added.

    This preserves the existing trapezoid-route kinematic stencils. It does
    not establish their high-order boundary convergence or prove equivalence
    to the independent primal/dual linear MKR or a complete source §40 scheme.
    """
    def __init__(self, theory, material, *, grid, thickness_m, n_gauss=12,
                 geometry_model="GREEN_LAGRANGE"):
        if not isinstance(theory,str) or theory.upper() not in THEORIES:
            raise ValueError("theory must be KL, FSDT, REDDY or CUF_TE1..4")
        if not isinstance(material,G3DMaterial):
            raise TypeError("G3DMaterial required")
        if not isinstance(grid,DirectStrongGrid):
            raise TypeError("DirectStrongGrid required")
        if isinstance(thickness_m,(bool,np.bool_)):
            raise ValueError("require R>h/2>0")
        h=float(thickness_m)
        if not math.isfinite(h) or not grid.radius_m>h/2>0:
            raise ValueError("require R>h/2>0")
        if type(n_gauss) is not int or n_gauss<2:
            raise ValueError("n_gauss must be an integer >=2")
        self.theory=theory.upper()
        self.material=material.for_shell(self.theory)
        self.grid=grid
        self.thickness_m=h
        self.n_gauss=n_gauss
        self.geometry_model=normalized_model(geometry_model)
        from cylinder_kl_koiter import is_classical_koiter, shell_formulation
        self.classical_koiter=is_classical_koiter(self.material,self.geometry_model)
        self.shell_formulation=shell_formulation(self.material,self.geometry_model)
        self.electrical_on=material.kappa_f_per_m>0
        self.n_mechanical=(3 if self.theory=="KL" else
                           5 if self.theory in ("FSDT","REDDY") else
                           3*(int(self.theory[-1])+1))
        self.derivative_orders=MECHANICAL_JETS[:6 if self.theory.startswith("CUF") else 10]
        self.field_jets=MKRFieldJets(grid)
        params=dict(radius_m=grid.radius_m,thickness_m=h,n_gauss=n_gauss,
                    geometry_model=self.geometry_model)
        if self.theory.startswith("CUF"):
            from cuf_g3d_weak import CUFSurfaceJets, thickness_weak_coefficients
            self._jet_type=CUFSurfaceJets
        elif self.theory in ("FSDT","REDDY"):
            from cylinder_director_g3d import DirectorSurfaceJets, thickness_weak_coefficients
            self._jet_type=DirectorSurfaceJets
            params["theory"]=self.theory
        else:
            from cylinder_kl_g3d_weak import KLSurfaceJets, thickness_weak_coefficients
            self._jet_type=KLSurfaceJets
        self._local=partial(thickness_weak_coefficients,material=self.material,**params)
        self.kl_face_load=None

    @property
    def shape(self):
        return (self.n_mechanical,self.grid.nx,self.grid.ns)

    @property
    def area_weights(self):
        wx=self.grid.axial_weights
        return np.broadcast_to(wx[:,None]*self.grid.ds,
                               (self.grid.nx,self.grid.ns)).copy()

    def _point_jets(self, mder, eder, i, j):
        values=[a[:,i,j] for a in mder]
        if self.theory.startswith("CUF"):
            values=[a.reshape(3,int(self.theory[-1])+1) for a in values]
        return self._jet_type(*values,*(a[:,i,j] for a in eder))

    def coefficients(self, mechanical, electrical=None, *, velocity=None,
                     acceleration=None, density_kg_m3=None, eta_s=0.,
                     mass_damping_rate_per_s=0.):
        """Complete unweighted continuum jet densities on MKR's own fields.

        Includes the conservative electromechanical law, Kelvin--Voigt
        mechanics, consistent inertia and mass damping. Does not step time
        or solve a field problem. The caller supplies an instantaneous state.
        """
        q=_state(mechanical,self.shape,"MKR displacement")
        nx,ns=self.grid.nx,self.grid.ns
        if self.electrical_on:
            p=np.asarray(electrical,float)
            if p.ndim!=3 or p.shape[1:]!=(nx,ns) or not 1<=len(p)<=5:
                raise ValueError("active potential requires shape (P+1,nx,ns), P=0..4")
            p=_state(p,p.shape,"MKR potential")
        else:
            if electrical is not None:
                raise ValueError("electric field is OFF")
            p=np.zeros((1,nx,ns))
        eta=_nonnegative(eta_s,"viscosity")
        alpha=_nonnegative(mass_damping_rate_per_s,"mass damping")
        dynamic=(velocity is not None or acceleration is not None or
                 density_kg_m3 is not None or eta>0 or alpha>0)
        if dynamic and (velocity is None or acceleration is None or density_kg_m3 is None):
            raise ValueError("dynamic MKR requires velocity, acceleration and density together")
        mder=self.field_jets.prepare(q,self.derivative_orders)
        eder=self.field_jets.prepare(p,ELECTRIC_JETS)
        mc=np.zeros((len(mder),*self.shape))
        ec=np.zeros((3,*p.shape)) if self.electrical_on else None
        if dynamic:
            v=_state(velocity,self.shape,"MKR velocity")
            a=_state(acceleration,self.shape,"MKR acceleration")
            rho=_nonnegative(density_kg_m3,"density")
            if rho==0:
                raise ValueError("density must be positive")
            vd=self.field_jets.prepare(v,self.derivative_orders)
            ad=self.field_jets.prepare(a,self.derivative_orders)
            zero_elec=tuple(np.zeros((1,nx,ns)) for _ in ELECTRIC_JETS)
            if eta:
                from cylinder_kelvin_voigt import kelvin_voigt_thickness_weak
            if self.theory in ("FSDT","REDDY"):
                from cylinder_director_g3d import kinetic_weak_coefficients
                inertia=partial(kinetic_weak_coefficients,theory=self.theory,
                    radius_m=self.grid.radius_m,thickness_m=self.thickness_m,
                    density_kg_m3=rho,n_gauss=self.n_gauss)
        # The homogeneous cylinder local law has no explicit theta argument.
        # Identical prepared jets (including dynamic jets) produce identical
        # local coefficients. Reuse their evaluation, not a modified stencil.
        same=_identical_angular_jets(mder,eder,*( (vd,ad) if dynamic else () ))
        for i in range(nx):
            for j in range(1 if same else ns):
                local=self._local(self._point_jets(mder,eder,i,j))
                mc[:,:,i,j]=local.mechanical.reshape(self.n_mechanical,len(mder)).T
                if ec is not None:
                    ec[:,:,i,j]=local.electrical.T
                if dynamic and eta:
                    visc=kelvin_voigt_thickness_weak(
                        self._point_jets(mder,zero_elec,i,j),
                        self._point_jets(vd,zero_elec,i,j),self.material,
                        theory=self.theory,radius_m=self.grid.radius_m,
                        thickness_m=self.thickness_m,eta_s=eta,
                        n_gauss=self.n_gauss,geometry_model=self.geometry_model)
                    mc[:,:,i,j]+=visc.mechanical.T
                if dynamic and self.theory in ("FSDT","REDDY"):
                    mc[:3,:,i,j]+=inertia(self._point_jets(ad,zero_elec,i,j)).T
                    if alpha:
                        mc[:3,:,i,j]+=alpha*inertia(self._point_jets(vd,zero_elec,i,j)).T
        if same:
            mc[:]=mc[..., :1]
            if ec is not None:
                ec[:]=ec[..., :1]
        if dynamic and self.theory.startswith("CUF"):
            from cuf_g3d_weak import mass_matrix_te
            n=int(self.theory[-1])+1
            mass=mass_matrix_te(radius_m=self.grid.radius_m,
                thickness_m=self.thickness_m,rho_kg_m3=rho,te_order=n-1)
            # Nodal inertia: no face averaging of primary velocities.
            acceleration_field=(a+alpha*v).reshape(3,n,nx,ns)
            mc[0]+=np.einsum("ij,cjkl->cikl",mass,acceleration_field).reshape(self.shape)
        elif dynamic and self.theory=="KL":
            from cylinder_kl_exact_inertia import kl_inertial_coefficients_from_jets
            params=dict(radius_m=self.grid.radius_m,thickness_m=self.thickness_m,
                        density_kg_m3=rho,geometry_model=self.geometry_model,
                        midsurface_measure=self.classical_koiter)
            mc[:3]+=kl_inertial_coefficients_from_jets(mder[:3],vd[:3],ad[:3],**params)
            if alpha:
                # M(q)*v: zero velocity in this evaluation excludes the
                # gyroscopic velocity-square term from Rayleigh damping.
                zeros=tuple(np.zeros_like(q) for _ in range(3))
                mc[:3]+=alpha*kl_inertial_coefficients_from_jets(mder[:3],zeros,vd[:3],**params)
        if self.kl_face_load is not None:
            _,external_coeff=self.kl_face_load.local_work(*mder[:3])
            mc[:3]-=np.swapaxes(external_coeff,0,1)
        if not np.isfinite(mc).all() or (ec is not None and not np.isfinite(ec).all()):
            raise ValueError("nonfinite MKR constitutive coefficients")
        return mc,ec

    def axial_inertial_natural_components(self, mechanical):
        """Determine which zero-order axial end actions depend on acceleration.

        Only KL and Reddy have gradient-dependent kinetic energy in the
        implemented kinematics. Differentiate their *local inertial law*
        with respect to every independent acceleration jet (a, a_x, a_s),
        at the actual physical end. This is an exact linear basis test at
        fixed displacement, not a cancellation-prone difference of full
        nonlinear constitutive balances. Unit density is valid here because
        the inertial map is linear in positive density. It avoids repeated
        G3D/flexoelectric constitutive integrations during initialization.

        Returned (side, component) pairs are only a dynamical trace
        classification, not a claim that all axial physical orders have
        been certified. Natural end equations remain checked after solve.
        """
        q=_state(mechanical,self.shape,"initial inertial support displacement")
        if self.theory not in ("KL","REDDY"):
            return frozenset()

        n=self.n_mechanical
        amplitudes=np.zeros((2,n),float)
        if self.theory=="KL":
            from cylinder_kl_exact_inertia import kl_inertial_coefficients_from_jets
            qder=self.field_jets.prepare(q,MECHANICAL_JETS[:3])
            for side_index,node in enumerate((0,self.grid.nx-1)):
                for j in range(self.grid.ns):
                    local_q=tuple(d[:,node:node+1,j:j+1]
                                  for d in qder)
                    zeros=tuple(np.zeros((n,1,1),float)
                                for _ in range(3))
                    for jet in range(3):
                        for field in range(n):
                            ajets=[v.copy() for v in zeros]
                            ajets[jet][field,0,0]=1.
                            inertia=kl_inertial_coefficients_from_jets(
                                local_q,zeros,ajets,
                                radius_m=self.grid.radius_m,
                                thickness_m=self.thickness_m,
                                density_kg_m3=1.,
                                geometry_model=self.geometry_model,
                                midsurface_measure=self.classical_koiter)
                            amplitudes[side_index]=np.maximum(
                                amplitudes[side_index],np.abs(inertia[1,:,0,0]))
        else:
            # Reddy's kinetic director is linear and independent of q.
            # All end locations share the same local acceleration-jet map.
            from cylinder_director_g3d import (
                DirectorSurfaceJets, FIELDS, ELECTRICAL_FIELDS,
                kinetic_weak_coefficients,
            )
            zeros=np.zeros(n,float)
            electric=np.zeros(1,float)
            origin=DirectorSurfaceJets(
                *(zeros.copy() for _ in FIELDS),
                *(electric.copy() for _ in ELECTRICAL_FIELDS))
            local=np.zeros(n,float)
            for name in ("q","qx","qs"):
                for field in range(n):
                    basis=np.zeros(n,float)
                    basis[field]=1.
                    inertia=kinetic_weak_coefficients(
                        origin.replaced(**{name:basis}),
                        theory="REDDY",radius_m=self.grid.radius_m,
                        thickness_m=self.thickness_m,
                        density_kg_m3=1.,n_gauss=self.n_gauss)
                    local=np.maximum(local,np.abs(inertia[:,1]))
            amplitudes[:]=local

        reference=float(np.max(amplitudes))
        if not np.isfinite(reference):
            raise ValueError("INITIAL_INERTIAL_END_SENSITIVITY_NONFINITE")
        if reference==0.:
            return frozenset()
        tol=256.*np.finfo(float).eps*reference
        return frozenset(
            (side,c)
            for side_index,side in enumerate(("left","right"))
            for c in range(n) if amplitudes[side_index,c]>tol)

    def balance(self, mechanical, electrical=None, *, mechanical_load=None,
                electrical_charge=None, velocity=None, acceleration=None,
                density_kg_m3=None, eta_s=0., mass_damping_rate_per_s=0.):
        mc,ec=self.coefficients(mechanical,electrical,velocity=velocity,
            acceleration=acceleration,density_kg_m3=density_kg_m3,
            eta_s=eta_s,mass_damping_rate_per_s=mass_damping_rate_per_s)
        return direct_strong_jet_balance(mc,self.derivative_orders,self.grid,ec,
            mechanical_load=mechanical_load,electrical_charge=electrical_charge)

    def solve(self, mechanical, electrical=None, *, axial_orders, mechanical_ends,
              mechanical_state_scale, mechanical_equation_scale,
              electrical_ends=None, electric_gauge=None,
              electrical_state_scale=None, electrical_equation_scale=None,
              mechanical_load=None, electrical_charge=None, settings=None):
        """Opt-in stationary solve with explicit field-specific physical ends.

        All seven theories use their native MKR preparation. Differential
        orders, end conditions and dimensional scales remain caller inputs;
        the maximum stored jet is not used to guess physical orders.
        """
        from cylinder_direct_strong_boundary import (
            assemble_physical_end_rows, stationary_essential_scales,
        )
        from cylinder_direct_strong_newton import (
            StrongNewtonSettings, solve_strong_nonlinear_equations,
        )
        settings=StrongNewtonSettings() if settings is None else settings
        if not isinstance(settings,StrongNewtonSettings):
            raise TypeError("StrongNewtonSettings required")
        # The Newton tolerance is dimensionless, but essential rows have
        # displacement/rotation/potential units, not force/charge units.
        # Keep all original bulk and natural-row scales unchanged.
        mechanical_equation_scale=stationary_essential_scales(
            self.grid,self.shape,mechanical_ends,mechanical_equation_scale,
            scaled_absolute_tolerance=settings.scaled_absolute_tolerance)
        if electrical is not None:
            electrical_equation_scale=stationary_essential_scales(
                self.grid,np.asarray(electrical).shape,electrical_ends,
                electrical_equation_scale,electric=True,
                scaled_absolute_tolerance=settings.scaled_absolute_tolerance)
        def equation(q,p):
            balance=self.balance(q,p,mechanical_load=mechanical_load,
                                 electrical_charge=electrical_charge)
            rows=assemble_physical_end_rows(balance,q,self.grid,
                axial_orders=axial_orders,mechanical_ends=mechanical_ends,
                electrical=p,electrical_ends=electrical_ends,
                gauge_closed_elsewhere=electric_gauge is not None)
            return rows.mechanical,rows.electrical
        return solve_strong_nonlinear_equations(equation,mechanical,electrical,
            mechanical_state_scale=mechanical_state_scale,
            mechanical_equation_scale=mechanical_equation_scale,
            electrical_state_scale=electrical_state_scale,
            electrical_equation_scale=electrical_equation_scale,
            electric_gauge=electric_gauge,
            settings=settings)


__all__=("DirectStrongShell", "THEORIES")
