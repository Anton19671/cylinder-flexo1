"""Experimental exact 1D-factor modal assembly, following sandwich.

The input columns are the original admissible frozen-partner directions,
not a new trial space. No full nodal K/M, Fourier eigensolve, rank change,
or tolerance change. The production dispatcher is deliberately untouched.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from cylinder_functional_assembly import MECHANICAL_DERIVATIVES
from cylinder_modal_separated_projector import (
    exact_inertial_jet_matrix, _spring_free_modal_edges)


@dataclass(frozen=True)
class CompactColumns:
    shape: tuple
    components: np.ndarray
    axial: np.ndarray
    angular: np.ndarray

    @property
    def nbytes(self):
        return self.components.nbytes + self.axial.nbytes + self.angular.nbytes

    def dense(self):
        """Reference conversion for verification, never used in assembly."""
        nc, nx, ns = self.shape
        result = np.zeros((nc*nx*ns, len(self.components)))
        for j, c in enumerate(self.components):
            result[c*nx*ns:(c+1)*nx*ns, j] = (
                self.axial[j,:,None]*self.angular[j,None,:]).ravel()
        return result


def compact_columns(nc, nx, ns, scales, directions):
    """Use exactly the existing component/axial/angular column order."""
    scale = np.asarray(scales, float).reshape(nc, nx, ns)
    if not np.all(np.isfinite(scale)) or np.any(scale <= 0):
        raise ValueError("COMPACT_INVALID_SCALE")
    if not np.all(scale == scale[:, :1, :1]):
        raise ValueError("COMPACT_REQUIRES_COMPONENT_CONSTANT_SCALES")
    entries = list(directions)
    components = np.asarray([c for c, _, _ in entries], dtype=int)
    axial = np.asarray([x*scale[c, 0, 0] for c,x,_ in entries],
                       dtype=float).reshape(-1,nx)
    angular = np.asarray([s for _,_,s in entries],
                         dtype=float).reshape(-1,ns)
    if (np.any(components < 0) or np.any(components >= nc)
            or not np.isfinite(axial).all() or not np.isfinite(angular).all()):
        raise ValueError("COMPACT_INVALID_FACTORS")
    return CompactColumns((nc,nx,ns),components,axial,angular)


class DirectModalAssembly:
    """Immutable material/derivative integrals for a single physical CASE."""
    def __init__(self, problem, density, local_tangent):
        f = problem.functional
        if (f.electrical_on or local_tangent is None or
            not _spring_free_modal_edges(problem) or
            not (f.theory in ("KL","FSDT","REDDY") or
                 f.theory in ("CUF_TE1","CUF_TE2","CUF_TE3","CUF_TE4"))):
            raise ValueError("COMPACT_UNSUPPORTED_PHYSICAL_CASE")
        self.shape = (f.n_mechanical, *f.ops.shape)
        nc,nx,ns = self.shape
        self.nd = int(f.n_derivatives)
        self.spec = MECHANICAL_DERIVATIVES[:self.nd]
        self.local_k = np.asarray(local_tangent.local, float).copy()
        mass = exact_inertial_jet_matrix(f,density,local_tangent)
        if mass is None:
            raise ValueError("COMPACT_UNSUPPORTED_INERTIA")
        self.local_m = np.asarray(mass,float).copy()
        if (self.local_k.shape != (nc*self.nd,)*2
                or self.local_m.shape != self.local_k.shape
                or not np.isfinite(self.local_k).all()
                or not np.isfinite(self.local_m).all()):
            raise ValueError("COMPACT_INVALID_LOCAL_OPERATORS")
        wx, ws = np.asarray(f.ops.wx,float), np.asarray(f.ops.ws,float)
        if (wx.shape != (nx,) or ws.shape != (ns,) or
            not np.allclose(f.W,wx[:,None]*ws[None,:],
                            rtol=1e-13,atol=0.)):
            raise ValueError("COMPACT_NONSEPARABLE_WEIGHTS")
        px = sorted(set(dx for _,dx,_ in self.spec))
        ps = sorted(set(ds for _,_,ds in self.spec))
        # Precompute D_a^T H D_b once, not once per candidate and halfstep.
        self.gx = {(a,b): np.asarray(f.dxp[a]).T @
                   (wx[:,None]*np.asarray(f.dxp[b]))
                   for a in px for b in px}
        self.gs = {(a,b): np.asarray(f.dsp[a]).T @
                   (ws[:,None]*np.asarray(f.dsp[b]))
                   for a in ps for b in ps}
        self.terms = []
        for d,(_,dx1,ds1) in enumerate(self.spec):
            for e,(_,dx2,ds2) in enumerate(self.spec):
                lk=self.local_k[d::self.nd,e::self.nd]
                lm=self.local_m[d::self.nd,e::self.nd]
                if np.any(lk != 0.) or np.any(lm != 0.):
                    self.terms.append((dx1,dx2,ds1,ds2,lk,lm))

    def project_mass(self, factors):
        """Direct mass-only contraction for the SAME admissible seed basis.

        CUF uses its constant thickness inertia. KL and director models
        retain all nonzero derivative-inertia couplings. No stiffness or
        full-grid mass columns need be formed in this operation.
        """
        if factors.shape != self.shape:
            raise ValueError("COMPACT_WRONG_GRID")
        c = factors.components
        if not len(c):
            return np.empty((0,0))
        terms = [(a,b,d,e,lm) for a,b,d,e,_,lm in self.terms
                 if np.any(lm != 0.)]
        ax,ix=np.unique(factors.axial,axis=0,return_inverse=True)
        an,is_=np.unique(factors.angular,axis=0,return_inverse=True)
        gx={key:(ax@self.gx[key])@ax.T
            for key in {(a,b) for a,b,_,_,_ in terms}}
        gs={key:(an@self.gs[key])@an.T
            for key in {(d,e) for _,_,d,e,_ in terms}}
        m=np.zeros((len(c),len(c)))
        groups=[np.flatnonzero(c==j) for j in range(self.shape[0])]
        for i,ii in enumerate(groups):
            if not len(ii): continue
            for j,jj in enumerate(groups):
                if not len(jj): continue
                active=[(a,b,d,e,lm[i,j]) for a,b,d,e,lm in terms
                        if lm[i,j]!=0.]
                if not active: continue
                mb=np.zeros((len(ii),len(jj)))
                xi=np.ix_(ix[ii],ix[jj]); si=np.ix_(is_[ii],is_[jj])
                for a,b,d,e,mc in active:
                    mb+=mc*(gx[a,b][xi]*gs[d,e][si])
                m[np.ix_(ii,jj)]=mb
        if not np.isfinite(m).all():
            raise ValueError("COMPACT_NONFINITE_SEED_MASS")
        return m

    def project(self, factors):
        """Exact tensor contractions; dense reduced K/M only, no dense B."""
        if factors.shape != self.shape:
            raise ValueError("COMPACT_WRONG_GRID")
        c = factors.components
        if not len(c):
            return np.empty((0,0)),np.empty((0,0))
        # Identical free-node/frozen profiles share their 1D Gram entries.
        # No tolerance or approximate deduplication is used.
        ax,ix=np.unique(factors.axial,axis=0,return_inverse=True)
        an,is_=np.unique(factors.angular,axis=0,return_inverse=True)
        gx={key:(ax@g)@ax.T for key,g in self.gx.items()}
        gs={key:(an@g)@an.T for key,g in self.gs.items()}
        k=np.zeros((len(c),len(c))); m=np.zeros_like(k)
        # Work in field blocks; exact zero material couplings need no work.
        # Preserve the original column order and unsymmetrized local values.
        groups=[np.flatnonzero(c==j) for j in range(self.shape[0])]
        for i,ii in enumerate(groups):
            if not len(ii): continue
            for j,jj in enumerate(groups):
                if not len(jj): continue
                kb=np.zeros((len(ii),len(jj))); mb=np.zeros_like(kb)
                xi=np.ix_(ix[ii],ix[jj]); si=np.ix_(is_[ii],is_[jj])
                for a,b,d,e,lk,lm in self.terms:
                    kc,mc=lk[i,j],lm[i,j]
                    if kc==0. and mc==0.: continue
                    value=gx[a,b][xi]*gs[d,e][si]
                    if kc!=0.: kb+=kc*value
                    if mc!=0.: mb+=mc*value
                k[np.ix_(ii,jj)]=kb
                m[np.ix_(ii,jj)]=mb
        if not np.isfinite(k).all() or not np.isfinite(m).all():
            raise ValueError("COMPACT_NONFINITE_PROJECTION")
        return k,m
