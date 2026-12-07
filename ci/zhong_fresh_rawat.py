#!/usr/bin/env python3
"""Fresh Rawat calculations, independently per theory/grid/method.

No saved solution is a seed. No method is substituted for another.
The resource gate is a real preflight, not a numerical result.
"""
import argparse
import json
import subprocess
from pathlib import Path
import rawat_zhong_grid_rank_audit as audit
from cylinder_modal_large_harmonic import require_modal_mvi_resources


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("theory",choices=audit.THEORIES)
    parser.add_argument("grid",type=int,choices=audit.GRIDS)
    parser.add_argument("group",choices=("FDM","MVI_LOW","MVI_HIGH"))
    args=parser.parse_args()
    audit.OUT.mkdir(exist_ok=True)
    n=args.grid
    ranks=(0,) if args.group=="FDM" else range(1,5) if args.group=="MVI_LOW" else range(5,9)
    sha=subprocess.check_output(["git","rev-parse","HEAD"],cwd=audit.ROOT,text=True).strip()
    rows=[]
    for rank in ranks:
        method="MVI" if rank else "FDM"
        label=f"{args.theory}_{n}x{n}_{method}"+(str(rank) if rank else "")
        try:
            if rank:
                try:
                    require_modal_mvi_resources(n,n,audit.COUNTS[args.theory],rank)
                except ValueError as exc:
                    row=dict(theory=args.theory,grid=[n,n],method=method,rank=rank,
                             checkout_sha=sha,status="UNSUPPORTED_RESOURCE_LIMIT",error=str(exc),
                             frequencies_hz=None,sectors=None)
                    audit.write(audit.OUT/(label+"_report.json"),row)
                    rows.append(row)
                    print("[FRESH-RAWAT] "+json.dumps(row,allow_nan=False),flush=True)
                    continue
            row,_,_,_=audit.solve(args.theory,n,n,method,rank or None)
        except Exception as exc:
            path=audit.OUT/(label+"_report.json")
            row=json.loads(path.read_text(encoding="utf-8")) if path.is_file() else dict(
                theory=args.theory,grid=[n,n],method=method,rank=rank or None,
                checkout_sha=sha,status="ERROR",error=repr(exc))
            if not path.is_file():
                audit.write(path,row)
        rows.append(row)
        print("[FRESH-RAWAT] "+json.dumps(row,allow_nan=False),flush=True)
    audit.write(audit.OUT/"GROUP_SUMMARY.json",{"checkout_sha":sha,"theory":args.theory,
                "grid":[n,n],"group":args.group,"runs":rows})
    return 1 if any(row["status"]=="ERROR" for row in rows) else 0


if __name__=="__main__":
    raise SystemExit(main())
