#!/usr/bin/env python3
"""Cold-assembly A/B on the actual Rawat frozen X/Y spaces, without solving."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from rawat_zhong_grid_rank_audit import make_case, THEORIES, COUNTS
from cylinder_modal_reference import _modal_spec
from cylinder_modal_mvi import _SeparatedModalProblem
from cylinder_modal_separated_space import (
    normalize_modal_partner, fixed_trace_xy_basis)
from cylinder_modal_axial_traces import axial_trace_xy_basis
from cylinder_modal_large_harmonic import MAX_PROJECTED_DIRECTIONS
from cylinder_modal_separated_projector import exact_separated_cuf_projection
from cylinder_modal_compact_assembly import DirectModalAssembly


def rel(a,b):
    return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-30))


def compact_space(op,x,y,axis):
    args=dict(max_directions=MAX_PROJECTED_DIRECTIONS,compact=True)
    if op.axial_trace_bases is not None:
        return axial_trace_xy_basis(x,y,axis,op.axial_trace_bases,
                                    op.scales[:op.nm],**args)
    return fixed_trace_xy_basis(x,y,axis,op.fixed_mask,
                                op.scales[:op.nm],**args)


def benchmark(theory,n,rank):
    case,_,_=make_case(theory,n,n,"MVI",rank)
    prepared,density,_=_modal_spec(case)
    op=_SeparatedModalProblem(prepared,density,rank)
    if not op.large_harmonic or op.ne:
        raise ValueError("EXPERIMENT_REQUIRES_LARGE_MECHANICAL_BRANCH")
    # Actual admissible seed; no solved FDM field, no previous rank.
    x,y,_,p=op.admissible_start(700+rank,[],harmonic_seed=3)
    assert p is None
    t=perf_counter()
    direct=DirectModalAssembly(prepared.problem,density,op._local_tangent)
    setup=perf_counter()-t
    for axis in ("Y","X"):
        xx,yy=normalize_modal_partner(x,y,axis,op.fixed_mask)
        t=perf_counter()
        bm,be=op.projected_bases(xx,yy,axis)
        basis_old=perf_counter()-t
        assert not be.shape[1]
        t=perf_counter()
        old=exact_separated_cuf_projection(
            prepared.problem,density,op._local_tangent,bm)
        project_old=perf_counter()-t
        assert old is not None
        t=perf_counter()
        compact=compact_space(op,xx,yy,axis)
        basis_new=perf_counter()-t
        t=perf_counter()
        new=direct.project(compact)
        project_new=perf_counter()-t
        # Independently check the exact basis, all entries of K/M, and
        # selected physical weak-action columns. Not a spectral solve.
        rebuilt=compact.dense()
        basis_error=rel(rebuilt,bm)
        del rebuilt
        err_k,err_m=rel(new[0],old[0]),rel(new[1],old[1])
        weak_k=weak_m=0.
        for j in sorted({0,bm.shape[1]//2,bm.shape[1]-1}):
            weak_k=max(weak_k,rel(new[0][:,j],bm.T@op.stiffness(bm[:,j])))
            weak_m=max(weak_m,rel(new[1][:,j],bm.T@op.mass(bm[:,j])))
        passed=(basis_error<2e-14 and err_k<2e-12 and err_m<2e-12
                and weak_k<4e-8 and weak_m<2e-10)
        row=dict(theory=theory,grid=[n,n],rank=rank,axis=axis,
                 status="PASS" if passed else "FAIL",
                 directions=bm.shape[1],basis_relative_error=basis_error,
                 K_relative_error=err_k,M_relative_error=err_m,
                 weak_K_relative_error=weak_k,weak_M_relative_error=weak_m,
                 old_basis_s=basis_old,new_basis_s=basis_new,
                 old_projection_s=project_old,new_projection_s=project_new,
                 fixed_setup_s=setup,old_basis_bytes=bm.nbytes,
                 compact_basis_bytes=compact.nbytes,
                 cold_assembly_speedup=(basis_old+project_old)/
                                       max(basis_new+project_new,1e-30))
        print("[COMPACT-AB] "+json.dumps(row,allow_nan=False),flush=True)
        yield row
        del bm,be,old,new,compact


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("theory",choices=THEORIES)
    parser.add_argument("--grid",type=int,default=17)
    args=parser.parse_args()
    rows=[]
    for rank in range(1,9):
        try:
            rows.extend(benchmark(args.theory,args.grid,rank))
        except Exception as exc:
            row=dict(theory=args.theory,grid=[args.grid]*2,rank=rank,
                     status="ERROR",error=repr(exc))
            rows.append(row)
            print("[COMPACT-AB] "+json.dumps(row),flush=True)
        Path("compact_assembly_ab.json").write_text(
            json.dumps(rows,indent=2,allow_nan=False)+"\n")
    return 0 if len(rows)==16 and all(r["status"]=="PASS" for r in rows) else 1


if __name__=="__main__":
    raise SystemExit(main())
