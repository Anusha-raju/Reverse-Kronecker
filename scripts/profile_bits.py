import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import torch.nn.functional as F

print("threads", torch.get_num_threads(), "interop", torch.get_num_interop_threads())
print("mkl", torch.backends.mkl.is_available(), "mkldnn", torch.backends.mkldnn.is_available())

def bench(fn, n=20):
    fn(); t0 = time.time()
    for _ in range(n):
        fn()
    return (time.time() - t0) / n * 1000

a = torch.randn(768, 96); b = torch.randn(96, 8192)
print(f"matmul 768x96x8192      {bench(lambda: a@b):7.1f} ms  "
      f"-> {768*96*8192*2/bench(lambda: a@b)*1e-6:.1f} GFLOPS")
c = torch.randn(1024, 1024); d = torch.randn(1024, 1024)
print(f"matmul 1024^3           {bench(lambda: c@d):7.1f} ms  "
      f"-> {2*1024**3/bench(lambda: c@d)*1e-6:.1f} GFLOPS")

from rk.model import Backbone, ModelConfig
mcfg = ModelConfig(d_model=96, n_layer=3, n_head=4, seq_len=96)
bb = Backbone(mcfg)
x = torch.randn(8, 96, 96)
print(f"backbone fwd            {bench(lambda: bb(x)):7.1f} ms")
def fwdbwd():
    y = bb(x).sum(); y.backward()
print(f"backbone fwd+bwd        {bench(fwdbwd, 10):7.1f} ms")
