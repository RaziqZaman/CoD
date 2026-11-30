"""Verify real forward/backward CUDA operations and native Blackwell support."""
import argparse
import json
import platform
import subprocess
import time
from .utils import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='runs/environment/cuda_smoke.json',
                        help='Write new environment checks outside published results')
    args = parser.parse_args()
    import torch
    assert torch.cuda.is_available(), 'CUDA is unavailable; do not substitute CPU experiments.'
    torch.cuda.set_device(0)
    arch = torch.cuda.get_arch_list()
    capability = torch.cuda.get_device_capability(0)
    assert capability != (12, 0) or 'sm_120' in arch, arch
    torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    x = torch.randn(1024, 1024, device='cuda', requires_grad=True)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        y = (x @ x.T).square().mean()
    y.backward()
    torch.cuda.synchronize()
    assert torch.isfinite(y) and torch.isfinite(x.grad).all()
    out = dict(status='passed', python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
               gpu=torch.cuda.get_device_name(0), capability=list(capability), architectures=arch,
               bf16=torch.cuda.is_bf16_supported(), elapsed_seconds=time.perf_counter()-t,
               peak_vram_bytes=torch.cuda.max_memory_allocated(), loss=y.item(),
               driver=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).strip())
    write_json(args.output, out)
    print(json.dumps(out, indent=2))

if __name__ == '__main__':
    main()
