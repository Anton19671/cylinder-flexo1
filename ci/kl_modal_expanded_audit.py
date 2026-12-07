#!/usr/bin/env python3
"""Actual independent KL FDM / MVI solves on requested refined grids."""
import argparse, json, resource
import numpy as np
import rawat_zhong_grid_rank_audit as audit
from cylinder_modal_reference import _modal_spec
from cylinder_modal_large_harmonic import require_modal_mvi_resources
from modal_mvi_case_comparison import compare_modal_results
from modal_mvi_rawat_te1_cc_audit import check_comparable_cases

p=argparse.ArgumentParser()
p.add_argument("grid",type=int,choices=(13,17,21,33,49,59,69,79,81,89,101,129))
p.add_argument("rank",type=int,choices=range(9))
args=p.parse_args()
audit.OUT.mkdir(exist_ok=True)
n,r=args.grid,args.rank
if r:
    report=require_modal_mvi_resources(n,n,3,r)
    print("[RESOURCE-ESTIMATE] "+json.dumps(report),flush=True)
    # No FDM field is available when MVI is computed.
    vr,vf,vq,vc=audit.solve("KL",n,n,"MVI",r)
    fr,ff,fq,fc=audit.solve("KL",n,n,"FDM")
    check_comparable_cases(fc,vc)
    prepared,density,_=_modal_spec(fc)
    result=compare_modal_results(ff,vf,fq,vq,prepared.problem.functional,density)
    result.update(grid=[n,n],rank=r,theory="KL",
                  mvi_elapsed_s=vr["solve_elapsed_s"],fdm_elapsed_s=fr["solve_elapsed_s"],
                  fdm_hz=[s["frequency_hz"] for s in fr["sectors"]],
                  mvi_hz=[s["frequency_hz"] for s in vr["sectors"]],
                  axial_m1_verified=False,
                  peak_rss_linux_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
else:
    fr,ff,fq,fc=audit.solve("KL",n,n,"FDM")
    result=dict(grid=[n,n],rank=None,theory="KL",status="COMPUTED",
                fdm_hz=[s["frequency_hz"] for s in fr["sectors"]],
                fdm_elapsed_s=fr["solve_elapsed_s"],axial_m1_verified=False,
                peak_rss_linux_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
audit.write(audit.OUT/f"KL_{n}_rank{r}_audit.json",result)
print("[EXPANDED-AUDIT] "+json.dumps(result,allow_nan=False),flush=True)
if r and result["status"]!="PASS":
    raise ValueError("INDEPENDENT_MVI_VERIFICATION_FAILED")
