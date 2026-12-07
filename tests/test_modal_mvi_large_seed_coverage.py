"""Guard large-grid low-rank initial partners; no solver substitution."""
from types import SimpleNamespace
import pytest
from cylinder_modal_mvi import _modal_seed_plan

@pytest.mark.parametrize("theory,ncomp,n",[
    ("KL",3,59),("KL",3,69),("CUF_TE4",15,13),("FSDT",5,33),("REDDY",5,33)])
@pytest.mark.parametrize("rank",[1,2,3])
def test_large_grid_low_rank_retains_both_phases(theory,ncomp,n,rank):
    f=SimpleNamespace(theory=theory,n_mechanical=ncomp)
    op=SimpleNamespace(f=f,rank=rank,n_components=ncomp,nx=n,ns=n)
    seeds=_modal_seed_plan(op,8,10)
    ids=[s["index"] for s in seeds]
    assert len(set(ids))==len(ids)
    covered={(s["n"],s["phase"],s.get("component_phase","uniform"))
             for s in seeds if s["kind"]=="harmonic_partner"}
    target="circumferential_quadrature" if rank==1 else "uniform"
    for k in range(1,min(n//2,8)+1):
        for phase in ("cos","sin"):
            assert (k,phase,target) in covered
    assert all(s["kind"] in ("random","harmonic_partner") for s in seeds)

def test_higher_rank_and_short_spectrum_bank_unchanged():
    f=SimpleNamespace(theory="KL",n_mechanical=3)
    for rank,requested in ((4,10),(1,8)):
        op=SimpleNamespace(f=f,rank=rank,n_components=3,nx=59,ns=59)
        seeds=_modal_seed_plan(op,8,requested)
        assert all(s.get("n",0)<=1 for s in seeds)
