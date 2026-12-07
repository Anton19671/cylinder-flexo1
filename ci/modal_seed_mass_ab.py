"""Verify the mass-only assembly on the actual frozen X/Y bases."""
import argparse
import json
from time import perf_counter
from pathlib import Path
import numpy as np
from scipy.linalg import cholesky
from rawat_zhong_grid_rank_audit import make_case, THEORIES
from modal_compact_assembly_ab import compact_space,rel
from cylinder_modal_reference import _modal_spec
from cylinder_modal_mvi import _SeparatedModalProblem
from cylinder_modal_separated_space import normalize_modal_partner
from cylinder_modal_compact_assembly import DirectModalAssembly
from modal_compact_full_ab import run,compare


def matrix_check(theory,n):
    rows=[]
    for rank in range(1,9):
        case,_,_=make_case(theory,n,n,"MVI",rank)
        prepared,density,_=_modal_spec(case)
        op=_SeparatedModalProblem(prepared,density,rank)
        x,y,_,p=op.admissible_start(700+rank,[],harmonic_seed=3)
        assert p is None
        direct=DirectModalAssembly(prepared.problem,density,op._local_tangent)
        # Actual admissible seed X space, including all boundary directions.
        xx,yy=normalize_modal_partner(x,y,"X",op.fixed_mask)
        bm,be=op.projected_bases(xx,yy,"X")
        assert not be.shape[1]
        factors=compact_space(op,xx,yy,"X")
        assert rel(factors.dense(),bm)<2e-14
        t=perf_counter()
        old=op.seed_projected_mass(bm)
        old_s=perf_counter()-t
        t=perf_counter()
        new=direct.project_mass(factors)
        new_s=perf_counter()-t
        err=rel(new,old)
        pair_err=rel(new,direct.project(factors)[1])
        chol=cholesky(.5*(new+new.T),lower=True,check_finite=True)
        assert np.isfinite(chol).all()
        row=dict(theory=theory,grid=[n,n],rank=rank,
                 directions=bm.shape[1],old_s=old_s,new_s=new_s,
                 speedup=old_s/max(new_s,1e-30),
                 relative_error=err,pair_relative_error=pair_err,
                 status="PASS" if err<2e-10 and pair_err<2e-14 else "FAIL")
        print("[SEED-MASS-AB] "+json.dumps(row,allow_nan=False),flush=True)
        rows.append(row)
        Path("seed_mass_matrix.json").write_text(json.dumps(rows,indent=2)+"\n")
    return int(any(r["status"]!="PASS" for r in rows))


def full_check(theory,n,rank):
    row=dict(theory=theory,grid=[n,n],rank=rank,status="ERROR")
    try:
        # Same job: independent FDM, compact v1, compact v2 runs.
        for key,method,fast,seed in (
                ("fdm","FDM",False,False),
                ("v1","MVI",True,False),
                ("v2","MVI",True,True)):
            row[key]=run(theory,n,method,
                         rank if method=="MVI" else None,
                         direct=fast,seed_mass=seed)
            print("[SEED-MASS-FULL-STAGE] "+json.dumps(dict(
                theory=theory,grid=n,rank=rank,variant=key,
                result=row[key]),allow_nan=False),flush=True)
        a,b,c=row["fdm"],row["v1"],row["v2"]
        err=compare(b,c)
        row.update(v1_v2_relative_frequency_error=err,
                   fdm_v2_relative_frequency_error=compare(a,c),
                   v1_over_v2=b["seconds"]/c["seconds"],
                   v2_over_fdm=c["seconds"]/a["seconds"])
        row["status"]="PASS" if err is not None and err<=1e-7 else "FAIL"
    except Exception as exc:
        row["error"]=repr(exc)
    Path("seed_mass_full.json").write_text(json.dumps(row,indent=2,allow_nan=False)+"\n")
    print("[SEED-MASS-FULL-AB] "+json.dumps(row,allow_nan=False),flush=True)
    return int(row["status"]!="PASS")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("theory",choices=THEORIES)
    p.add_argument("--grid",type=int,default=17)
    p.add_argument("--rank",type=int,choices=range(1,9))
    args=p.parse_args()
    raise SystemExit(matrix_check(args.theory,args.grid) if args.rank is None
                     else full_check(args.theory,args.grid,args.rank))
