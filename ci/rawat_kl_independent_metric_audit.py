#!/usr/bin/env python3
"""Independent spectral Rayleigh-Ritz audit of Rawat KL metric conventions.

This is NOT a replacement for FDM or MVI; no project solver code is imported.
C-C trace factors are exact polynomial factors, no penalty or fitted constant.
All four frequencies are lowest axial branches with positive radial envelopes.
The WQEM comparator is Zhong's Dec 7, 2026 report, Table 2, Fourier 33x33.
The thin covariant variant is an independently defined mathematical
hypothesis, not a claim about unseen WQEM implementation.
"""
import json
import numpy as np
from scipy.linalg import eigh
from numpy.polynomial.legendre import Legendre, leggauss

R, L, h, E, nu, rho = 1., 2., .05, 210e9, .3, 7850.
Q = E/(1-nu**2)*np.array([[1.,nu,0.],[nu,1.,0.],[0.,0.,(1-nu)/2]])
WQEM = np.array([341.635570,268.746368,277.332166,353.499361])
FDM81 = np.array([341.77700315638145,269.039181826347,
                  277.84372157228023,354.1900235978191])

def solve(n, N, variant):
    t, wt = leggauss(max(2*N+8,80))
    wt *= L/2
    jets = np.zeros((3,3,len(t),3*N))
    for c in range(3):
        trace = Legendre([1,0,-1])*(2/3)
        if c==2:
            trace = trace*trace
        for i in range(N):
            b = trace*Legendre.basis(i)
            for d in range(3):
                jets[c,d,:,c*N+i] = b.deriv(d)(t)*(2/L)**d
    U,Ux,_ = jets[0]
    V,Vx,_ = jets[1]
    W,Wx,Wxx = jets[2]
    k = n/R
    z,wz = leggauss(12)
    z *= h/2
    wz *= h/2
    K = np.zeros((3*N,3*N))
    M = np.zeros_like(K)
    for zz,ww in zip(z,wz):
        H=1+zz/R
        if variant=="EXACT_PHYSICAL_METRIC":
            eps=np.stack([Ux-zz*Wxx,
                k*V+(W/R+zz*k*k*W)/H,
                H*Vx-k*U/H+zz*k*(1+1/H)*Wx])
            weight=H
        elif variant=="MIDSURFACE_COVARIANT_LINEAR_Z":
            eps=np.stack([Ux,k*V+W/R,Vx-k*U])+zz*np.stack([
                -Wxx,k*k*W+2*k*V/R+W/R**2,2*Vx/R+2*k*Wx])
            weight=1.
        else:
            raise ValueError(variant)
        # Identical displacement ansatz for both variants.
        velocity=np.stack([U-zz*Wx,H*V+zz*k*W,W])
        K+=ww*weight*np.einsum("ati,ab,btj,t->ij",eps,Q,eps,wt,optimize=True)
        M+=ww*weight*rho*np.einsum("ati,atj,t->ij",velocity,velocity,wt,optimize=True)
    scale=np.sqrt(np.diag(M))
    K=K/scale[:,None]/scale[None,:]
    M=M/scale[:,None]/scale[None,:]
    eig,vec=eigh(K,M,subset_by_index=(0,0))
    field=W@(vec[:,0]/scale)
    return dict(n=n,frequency_hz=float(np.sqrt(eig[0])/(2*np.pi)),
                radial_symmetry_defect=float(np.max(np.abs(field-field[::-1]))/
                                             np.max(np.abs(field))),
                interior_radial_sign_changes=int(np.count_nonzero(field[1:]*field[:-1]<0)))

def main():
    report={}
    for variant,ref in (("EXACT_PHYSICAL_METRIC",FDM81),
                        ("MIDSURFACE_COVARIANT_LINEAR_Z",WQEM)):
        runs=[]
        previous=None
        for N in (12,16,24,32):
            rows=[solve(n,N,variant) for n in (2,3,4,5)]
            f=np.array([r["frequency_hz"] for r in rows])
            runs.append(dict(axial_polynomial_count=N,rows=rows,
                             max_difference_hz=float(np.max(np.abs(f-ref))),
                             consecutive_max_change_hz=None if previous is None
                             else float(np.max(np.abs(f-previous)))))
            previous=f
        report[variant]=runs
        # Diagnostic tolerance, not a modification of production acceptance.
        limit=2.e-4 if variant=="EXACT_PHYSICAL_METRIC" else 1.e-5
        assert runs[-1]["max_difference_hz"]<limit
        assert runs[-1]["consecutive_max_change_hz"]<1.e-5
        assert all(r["interior_radial_sign_changes"]==0 and
                   r["radial_symmetry_defect"]<1.e-8 for r in runs[-1]["rows"])
    print("[KL-METRIC-AUDIT] "+json.dumps(report,allow_nan=False),flush=True)

if __name__=="__main__":
    main()
