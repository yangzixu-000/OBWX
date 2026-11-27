import os
import random
import sys
import numpy as np
import torch

def _set_python_hash_seed(seed: int = 42):

    os.environ['PYTHONHASHSEED'] = str(seed)

def set_seed(seed: int = 42):

    _set_python_hash_seed(seed)

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        if hasattr(torch, 'use_deterministic_algorithms'):
            try:
                torch.use_deterministic_algorithms(True)
            except RuntimeError as e:

                print(f"Warning: {e}", file=sys.stderr)

        print(f"Random seed set to {seed} (deterministic mode, CUDA)")
    else:
        print(f"Random seed set to {seed} (CPU mode)")

def worker_init_fn(worker_id: int):

    base_seed = 42
    worker_seed = base_seed + worker_id

    random.seed(worker_seed)
    np.random.seed(worker_seed)
    torch.manual_seed(worker_seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(worker_seed)

def worker_init_fn_factory(base_seed: int = 42):

    def _worker_init_fn(worker_id: int):
        worker_seed = base_seed + worker_id
        random.seed(worker_seed)
        np.random.seed(worker_seed)
        torch.manual_seed(worker_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(worker_seed)

    return _worker_init_fn

def set_deterministic_mode(enable: bool = True):

    if not torch.cuda.is_available():
        print("CUDA not available, skipping cuDNN settings.")
        return

    torch.backends.cudnn.deterministic = enable
    torch.backends.cudnn.benchmark = not enable

    if hasattr(torch, 'use_deterministic_algorithms'):
        try:
            torch.use_deterministic_algorithms(enable)
        except RuntimeError as e:
            print(f"Warning: {e}", file=sys.stderr)

    mode = "deterministic" if enable else "performance"
    print(f"CUDNN set to {mode} mode")

def reset_seed(seed: int = 42):

    set_seed(seed)
