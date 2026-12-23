"""Paired fixed-sigma intervention. Run with python -m scripts.siyi_fixed_sigma."""
from types import SimpleNamespace
import argparse
import numpy as np
import pandas as pd
import torch
from scripts.siyi_cross import P1, OLD, match
from scripts.siyi_scale import setup
from src.utils.seed import derive_seed, make_torch_generator

OUT = OLD.parent / "siyi_cross" / "fixed_sigma"
LEVELS = .01 * 8000 ** ((np.arange(10) + .5) / 10)


def experiment(seed, sigma, levels):
    tag = f"A0_{seed}"
    row = pd.read_csv(OLD / "plan.csv").query("arm=='A0' and seed==@seed").iloc[0]
    data, dist, net = setup(SimpleNamespace(**row.to_dict()))
    train = data["train"]
    assert len(train) == 5000
    state, reference = [torch.load(root/tag/"ckpts/800.pt", weights_only=True) for root in (P1, OLD)]
    assert all(match(state[k], reference[k]) for k in ("model", "optim"))
    prior = np.load(P1/tag/"transfer_800.npz")
    def rng(label):
        return make_torch_generator(derive_seed(seed, label))

    def validation(n, legacy):
        g = rng("transfer_validation" if legacy else "fixed_sigma_validation")
        x = dist.sample(n, generator=g)
        e = torch.randn(x.shape, generator=g)
        u = torch.rand(n, generator=g)
        batches = []
        for i, level in enumerate(levels[:10] if legacy else levels):
            s = torch.exp(np.log(.01)+np.log(8000.)*(i+u)/10) if legacy else torch.full((n,),float(level))
            y = x + s[:,None]*e
            batches.append((y, s, dist.posterior_mean(y,s).float()))
        return batches

    @torch.no_grad()
    def evaluate(batches):
        net.eval()
        return np.array([(net.forward_F(y,s)-t).square().mean().item() for y,s,t in batches])

    old = validation(128, True)
    test = validation(2048, False)
    net.load_state_dict(state["model"])
    np.testing.assert_array_equal(evaluate(old),prior["before"])
    before = evaluate(test)
    outcomes = {}
    for arm in ("mixed","fixed"):
        net.load_state_dict(state["model"])
        opt = torch.optim.Adam(net.parameters())
        opt.load_state_dict(reference["optim"] if arm=="mixed" else state["optim"])
        assert all(v["step"].item()==800 for v in opt.state.values())
        g = rng("transfer_fork")
        for h in range(1,21):
            x = train[torch.randint(len(train),(64,),generator=g)]
            e = torch.randn(x.shape,generator=g)
            v = torch.rand(64,generator=g)
            s = torch.exp(np.log(.01)+np.log(8000.)*v) if arm=="mixed" else torch.full_like(v,float(sigma))
            net.train()
            opt.zero_grad(set_to_none=True)
            (net.forward_F(x+s[:,None]*e,s)-x).square().mean().backward()
            opt.step()
            if h in (1,5,10,20):
                outcomes[arm,h] = evaluate(test)
                if arm=="mixed" and h in (1,20):
                    np.testing.assert_array_equal(prior["before"]-evaluate(old),prior["actual"][int(h==20),:,3])
    for h in (1,5,10,20):
        f,m = outcomes["fixed",h], outcomes["mixed",h]
        for i,sig in enumerate(levels):
            yield seed,h,round(10*np.log(sig/.01)/np.log(8000)+.5,1),sig,before[i],f[i],m[i],before[i]-f[i],m[i]-f[i]


if __name__=="__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--mid", action="store_true")
    mid = parser.parse_args().mid
    sigma = np.sqrt(.01*80) if mid else LEVELS[1]
    if mid:
        OUT = OUT.parent / "fixed_mid"
        LEVELS = .01 * 8000 ** (np.arange(1,20) / 20)
    OUT.mkdir(exist_ok=True)
    df = pd.DataFrame([r for seed in (401,402,403) for r in experiment(seed,sigma,LEVELS)],
        columns="seed steps bin sigma before fixed mixed gain vs_mixed".split())
    assert len(df)==12*len(LEVELS) and np.isfinite(df.values).all()
    df.to_csv(OUT/"runs.csv",index=False)
    df["zone"] = pd.cut(df.bin,[0,3,7,10],labels=["low","mid","high"])
    reg=df[df.bin%1==0].groupby(["seed","steps","zone"],observed=True)[["gain","vs_mixed"]].mean()
    reg.to_csv(OUT/"regions.csv")
    print(LEVELS, reg.groupby(["steps","zone"],observed=True).median(),sep="\n")
    for col in ["gain","vs_mixed"]:
        curve=df.groupby(["bin","steps"])[col].median().unstack()
        curve.to_csv(OUT/f"{col}.csv")
        print(curve.round(5))
