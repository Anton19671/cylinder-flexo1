"""Independent CUF modal reference for the Cammalleri cylinder.
No production eigensolver or material implementation imported.
Exact linear cylindrical strains, SBP42 axial derivative and diagonal norm,
one Fourier sector, all CUF thickness coefficients immobile at both ends.
The first sector eigenpair is not an independent literature axial-m certificate.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh, solve
from numpy.polynomial.legendre import leggauss

R,L,H,E,RHO=.076,.305,.000254,207e9,7833.

def sbp42(n):
    if n < 9:
        raise ValueError("SBP42 requires at least 9 axial nodes")
    closure=(((0,-24/17),(1,59/34),(2,-4/17),(3,-3/34)),((0,-.5),(2,.5)),((0,4/43),(1,-59/86),(3,59/86),(4,-4/43)),((0,3/98),(2,-59/98),(4,32/49),(5,-4/49)))
    D=np.zeros((n,n)); dx=L/(n-1)
    for i in range(n):
        if i<4: row=closure[i]
        elif i>=n-4: row=tuple((n-1-j,-a) for j,a in closure[n-1-i])
        else: row=((i-2,1/12),(i-1,-2/3),(i+1,2/3),(i+2,-1/12))
        for j,a in row: D[i,j]=a/dx
    w=np.ones(n); w[:4]=[17/48,59/48,43/48,49/48]; w[-4:]=w[:4][::-1]
    return D,w*dx

def pencil(order,nx,n,nu):
    if order not in (1,2,3,4) or not -1 < nu < .5:
        raise ValueError("invalid CUF order or Poisson ratio")
    p=order+1; nc=3*p; c=2*nc
    G=E/(2*(1+nu)); la=E*nu/((1+nu)*(1-2*nu)); C33=la+2*G
    Q=E/(1-nu**2)*np.array([[1.,nu,0],[nu,1.,0],[0,0,(1-nu)/2]])
    C=np.zeros((6,6)); C[:3,:3]=la; C[:3,:3]+=2*G*np.eye(3); C[3:,3:]=G*np.eye(3)
    k=np.zeros((c,c),complex); components=np.zeros((3,c,c),complex); m=np.zeros((nc,nc))
    wave=1j*n/R
    zeta,wz=leggauss(16)
    u,v,w=slice(0,p),slice(p,2*p),slice(2*p,3*p)
    ux,vx,wx=slice(nc,nc+p),slice(nc+p,nc+2*p),slice(nc+2*p,2*nc)
    for t,wt in zip(zeta,wz*H/2):
        z=t*H/2; metric=1+z/R; wt*=metric
        b=np.array([t**i for i in range(p)]); bz=np.array([0]+[2*i*t**(i-1)/H for i in range(1,p)])
        B=np.zeros((6,c),complex)
        B[0,ux]=b
        B[1,v]=wave*b/metric; B[1,w]=b/(R*metric)
        B[2,w]=bz
        B[3,u]=wave*b/metric; B[3,vx]=b
        B[4,u]=bz; B[4,wx]=b
        B[5,v]=bz-b/(R*metric); B[5,w]=wave*b/metric
        k+=wt*B.conj().T@C@B
        P=B[[0,1,3],:]; normal=B[2,:]+la/C33*(B[0,:]+B[1,:]); shear=B[[4,5],:]
        components[0]+=wt*P.conj().T@Q@P
        components[1]+=wt*C33*np.outer(normal.conj(),normal)
        components[2]+=wt*G*shear.conj().T@shear
        m+=wt*RHO*np.kron(np.eye(3),np.outer(b,b))
    D,weights=sbp42(nx); A=np.eye(nx)[:,1:-1]; B=D@A; W=weights[:,None]
    factors=((A.T@(W*A), A.T@(W*B)),(B.T@(W*A),B.T@(W*B)))
    def assemble(a):
        return sum(np.kron(a[i*nc:(i+1)*nc,j*nc:(j+1)*nc],factors[i][j]) for i in range(2) for j in range(2))
    K=assemble(k); M=np.kron(m,factors[0][0]); parts=[assemble(a) for a in components]
    return .5*(K+K.conj().T),M,parts

def first_mode(order,nx,n,nu=.3):
    K,M,parts=pencil(order,nx,n,nu)
    values,vectors=eigh(K,M,subset_by_index=(0,0),driver='gvx',check_finite=True)
    q=vectors[:,0]
    def quality(q):
        kv,mv=K@q,M@q
        value=float(np.vdot(q,kv).real/np.vdot(q,mv).real)
        res=float(np.linalg.norm(kv-value*mv)/(np.linalg.norm(kv)+abs(value)*np.linalg.norm(mv)))
        return value,res
    for _ in range(4):
        lam,res=quality(q)
        if res<=1.e-7: break
        trial=solve(K-(lam*.999)*M,M@q,assume_a='her',check_finite=False)
        q=trial/np.sqrt(np.vdot(trial,M@trial).real)
    lam,res=quality(q)
    if lam<=0 or not np.isfinite(lam) or res>1.e-6:
        raise ValueError(f'uncertified independent pencil {res}')
    energy=float(np.vdot(q,K@q).real)
    f=[100*float(np.vdot(q,P@q).real)/energy for P in parts]
    if abs(sum(f)-100)>1.e-5 or min(f)<-1.e-7:
        raise ValueError("independent energy split does not close")
    return {'order':order,'nx':nx,'n':n,'nu':nu,'frequency_hz':float(np.sqrt(lam)/(2*np.pi)),'relative_eigen_residual':res,'plane_stress_in_plane_pct':f[0],'transverse_normal_penalty_pct':f[1],'transverse_shear_pct':f[2],'energy_split_closure_pct':sum(f)-100,'axial_m1_verified':False}

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',default='cammalleri_independent_sectors.json')
    p.add_argument('--nx',nargs='+',type=int,default=[13,21,33])
    p.add_argument('--orders',nargs='+',type=int,default=[1,2,3,4])
    p.add_argument('--n',nargs='+',type=int,default=[5,6,7])
    p.add_argument('--nu',nargs='+',type=float,default=[.3])
    a=p.parse_args()
    rows=[]
    for nx in a.nx:
        for nu in a.nu:
            for order in a.orders:
                for n in a.n:
                    r=first_mode(order,nx,n,nu); rows.append(r); print(json.dumps(r),flush=True)
                    Path(a.output).write_text(json.dumps(rows,indent=2)+'\n')
if __name__=='__main__': main()
