#!/usr/bin/env python3
"""Independent full-solve A/B: compact assembly versus CLASSIC and FDM.

Only the construction of projected K/M changes. The same dense physical
basis is retained for membership, deflation, and field recovery. No change
to the production dispatcher, seed plan, rank or convergence tolerances.
"""
from __future__ import annotations
import argparse
from hashlib import blake2b
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import numpy as np
from rawat_zhong_grid_rank_audit import make_case, THEORIES, N_MODES
from modal_mvi_rawat_te1_cc_audit import harmonic_numbers
from modal_compact_assembly_ab import compact_space
from cylinder_modal_reference import solve_modal_case
import cylinder_modal_mvi as mvi
from cylinder_modal_compact_assembly import DirectModalAssembly


class ExperimentalCompactMVI(mvi._SeparatedModalProblem):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self._compact=self._compact_basis=self._direct=None
        self._direct_cache={}
        self.stats=dict(compact_projections=0,classic_projections=0,
                        compact_cache_hits=0,compact_basis_s=0.,
                        compact_projection_s=0.,direct_setup_s=0.)

    def projected_bases(self,x,y,axis):
        self._compact=self._compact_basis=None
        # The temporary INITIAL harmonic conditioning retains original code.
        if (not self.large_harmonic or self.ne or
                getattr(self,"circumferential_harmonic",None) is not None):
            return super().projected_bases(x,y,axis)
        t=perf_counter()
        factors=compact_space(self,x,y,axis)
        if not len(factors.components):
            return super().projected_bases(x,y,axis)
        if self._direct is None:
            start=perf_counter()
            self._direct=DirectModalAssembly(
                self.prepared.problem,self.density,self._local_tangent)
            self.stats["direct_setup_s"]+=perf_counter()-start
        bm=factors.dense()
        if not np.isfinite(bm).all():
            raise ValueError("COMPACT_FULL_SOLVE_INVALID_BASIS")
        self._compact_basis,self._compact=bm,factors
        self.stats["compact_basis_s"]+=perf_counter()-t
        return bm,np.empty((0,0))

    def cached_cuf_projection(self,bm):
        if bm is not self._compact_basis or self._compact is None:
            self.stats["classic_projections"]+=1
            return super().cached_cuf_projection(bm)
        factors=self._compact
        t=perf_counter()
        self.stats["compact_projections"]+=1
        try:
            if bm.shape[1]>512:
                return self._direct.project(factors)
            arrays=(factors.components,factors.axial,factors.angular)
            h=blake2b(digest_size=16)
            for a in arrays:
                h.update(np.ascontiguousarray(a).view(np.uint8))
            key=(factors.shape,bm.shape[1],h.digest())
            cache=self._direct_cache
            entry=cache.get(key)
            if entry is not None and all(np.array_equal(a,b)
                    for a,b in zip(arrays,entry[0])):
                cache.pop(key)
                cache[key]=entry
                self.stats["compact_cache_hits"]+=1
                return entry[1][0].copy(),entry[1][1].copy()
            matrices=self._direct.project(factors)
            size=factors.nbytes+sum(a.nbytes for a in matrices)
            # Original and compact caches share the original overall budget.
            limit=max(0,mvi.MAX_PROJECTED_CACHE_BYTES-sum(
                e[0].nbytes+sum(a.nbytes for a in e[1])
                for e in getattr(self,"_projected_basis_cache",{}).values()))
            cache.pop(key,None)
            used=sum(e[2] for e in cache.values())
            while cache and (len(cache)>=64 or used+size>limit):
                used-=cache.pop(next(iter(cache)))[2]
            if size<=limit:
                cache[key]=(tuple(a.copy() for a in arrays),
                            tuple(a.copy() for a in matrices),size)
            return matrices
        finally:
            self.stats["compact_projection_s"]+=perf_counter()-t


class ExperimentalSeedMassMVI(ExperimentalCompactMVI):
    """Second experiment: replace only the columnwise seed mass assembly."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.stats.update(seed_mass_direct_calls=0,
                          seed_mass_reference_calls=0,
                          seed_mass_s=0.)

    def seed_projected_mass(self,bm):
        t=perf_counter()
        try:
            if bm is self._compact_basis and self._compact is not None:
                self.stats["seed_mass_direct_calls"]+=1
                return self._direct.project_mass(self._compact)
            self.stats["seed_mass_reference_calls"]+=1
            return super().seed_projected_mass(bm)
        finally:
            self.stats["seed_mass_s"]+=perf_counter()-t


def run(theory,n,method,rank=None,direct=False,seed_mass=False):
    if seed_mass and (not direct or method!="MVI"):
        raise ValueError("Seed-mass experiment requires compact MVI")
    case,_,_=make_case(theory,n,n,method,rank)
    created=[]
    def factory(*args,**kwargs):
        cls=ExperimentalSeedMassMVI if seed_mass else ExperimentalCompactMVI
        op=cls(*args,**kwargs)
        created.append(op)
        return op
    start=perf_counter()
    if direct:
        with patch.object(mvi,"_SeparatedModalProblem",new=factory):
            result=solve_modal_case(case)
    else:
        result=solve_modal_case(case)
    elapsed=perf_counter()-start
    f=np.asarray(result["frequencies_hz"],float)
    q=np.asarray(result["mechanical_modes"],float)
    assert f.shape==(N_MODES,) and len(q)==N_MODES
    assert np.isfinite(f).all() and np.all(f>0) and np.isfinite(q).all()
    assert result["theory"]==theory and result["method"]==method
    if method=="MVI":
        assert result["rank"]==rank
        assert result["classical_unrestricted_mvi"] is True
        assert result["harmonic_sector_restriction"] is False
    if direct:
        assert len(created)==1 and created[0].stats["compact_projections"]>0
        if seed_mass:
            assert created[0].stats["seed_mass_direct_calls"]>0
    return dict(seconds=elapsed,frequencies=f.tolist(),
                harmonics=harmonic_numbers(q),
                sweeps=result.get("mvi_sweeps"),
                stats=created[0].stats if direct else None,
                branch=result["modal_solver_branch"],
                eigensolver=result.get("modal_eigensolver"))


def compare(a,b):
    if sorted(a["harmonics"])!=sorted(b["harmonics"]):
        return None
    aa=sorted(zip(a["harmonics"],a["frequencies"]))
    bb=sorted(zip(b["harmonics"],b["frequencies"]))
    return max(abs(f-g)/abs(f) for (_,f),(_,g) in zip(aa,bb))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("theory",choices=THEORIES)
    p.add_argument("rank",type=int,choices=range(1,9))
    p.add_argument("--grid",type=int,default=17)
    args=p.parse_args()
    row=dict(theory=args.theory,grid=[args.grid]*2,rank=args.rank,
             n_modes=N_MODES,status="ERROR")
    try:
        # Same runner, same thread count. Each invocation is independent.
        for key,method,direct in (
                ("fdm","FDM",False),("old","MVI",False),("new","MVI",True)):
            row[key]=run(args.theory,args.grid,method,
                         args.rank if method=="MVI" else None,direct)
            print("[COMPACT-FULL-STAGE] "+json.dumps(dict(
                theory=args.theory,grid=args.grid,rank=args.rank,
                variant=key,result=row[key]),allow_nan=False),flush=True)
        a,b,c=row["fdm"],row["old"],row["new"]
        row["old_new_max_relative_frequency_error"]=compare(b,c)
        row["fdm_old_max_relative_frequency_error"]=compare(a,b)
        row["fdm_new_max_relative_frequency_error"]=compare(a,c)
        row["old_over_new"]=b["seconds"]/c["seconds"]
        row["new_over_fdm"]=c["seconds"]/a["seconds"]
        err=row["old_new_max_relative_frequency_error"]
        row["status"]="PASS" if err is not None and err<=1e-7 else "FAIL"
    except Exception as exc:
        row["error"]=repr(exc)
    Path("compact_full_ab.json").write_text(json.dumps(row,indent=2,allow_nan=False)+"\n")
    print("[COMPACT-FULL-AB] "+json.dumps(row,allow_nan=False),flush=True)
    return int(row["status"]!="PASS")


if __name__=="__main__":
    raise SystemExit(main())
