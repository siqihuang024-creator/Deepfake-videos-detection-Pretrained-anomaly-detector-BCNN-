"""Install missing Pyro support only in the selected existing virtual environment.

Uses --no-deps, preserves existing torch/numpy, and verifies imports in a fresh
process. Run as an explicit CPU Slurm job, never automatically from inference.
"""
import importlib.util
import json
import shutil
import subprocess
import sys

PACKAGES={"pyro":"pyro-ppl==1.9.1","pyroapi":"pyro-api==0.1.2",
          "opt_einsum":"opt_einsum==3.4.0","tqdm":"tqdm==4.67.1"}


def main():
    if sys.prefix==sys.base_prefix:
        raise RuntimeError("Run with the already selected .venv-gend Python")
    import torch
    import numpy as np
    before=dict(torch=str(torch.__version__),numpy=str(np.__version__),cuda_build=torch.version.cuda)
    missing=[package for module,package in PACKAGES.items() if importlib.util.find_spec(module) is None]
    print("ENV_BEFORE: "+json.dumps(before),flush=True)
    if missing:
        if importlib.util.find_spec("pip") is not None:
            command=[sys.executable,"-m","pip","install","--no-deps"]+missing
        elif shutil.which("uv"):
            command=[shutil.which("uv"),"pip","install","--python",sys.executable,"--no-deps"]+missing
        else:
            subprocess.run([sys.executable,"-m","ensurepip","--upgrade"],check=True)
            command=[sys.executable,"-m","pip","install","--no-deps"]+missing
        subprocess.run(command,check=True)
    # Fresh process avoids retaining stale imports if a module was just installed.
    program='''import json, math, torch, numpy, pyro, pyroapi, opt_einsum, tqdm
import pyro.distributions as dist
from pyro.infer import SVI, TraceGraph_ELBO
def model(data):
    weight=pyro.sample("weight",dist.Normal(0.,1.))
    with pyro.plate("observations",len(data)):
        pyro.sample("obs",dist.Normal(weight,1.),obs=data)
def guide(data):
    loc=pyro.param("loc",torch.tensor(0.))
    pyro.sample("weight",dist.Normal(loc,1.))
loss=SVI(model,guide,pyro.optim.SGD({"lr":.001}),TraceGraph_ELBO()).step(torch.ones(4))
assert math.isfinite(loss)
print(json.dumps(dict(torch=str(torch.__version__),numpy=str(numpy.__version__),cuda_build=torch.version.cuda,pyro=pyro.__version__,cpu_svi_finite=True,no_cuda_calls=True)))
'''
    process=subprocess.run([sys.executable,"-c",program],check=True,stdout=subprocess.PIPE,
                           encoding="utf-8",errors="replace")
    after=json.loads(process.stdout.strip().splitlines()[-1])
    if any(after[k]!=v for k,v in before.items()):
        raise RuntimeError("Existing torch/numpy/CUDA build version changed")
    print("ENV_VERIFIED: "+json.dumps(after),flush=True)
    print("MISSING_PACKAGES_INSTALLED: "+json.dumps(missing),flush=True)


if __name__=="__main__":
    main()
