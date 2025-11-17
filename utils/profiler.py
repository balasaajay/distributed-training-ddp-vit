import contextlib
from torch.profiler import (
    profile,
    ProfilerActivity,
    tensorboard_trace_handler
)
import torch

def get_profiler(enable: bool, rank: int, epoch: int):
    if not enable:
        return contextlib.nullcontext()

    return profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        schedule=torch.profiler.schedule(wait=2, warmup=2, active=6, repeat=1),
        on_trace_ready=tensorboard_trace_handler(
            f"./profiler_logs/rank_{rank}_epoch_{epoch}"
        ),
        record_shapes=True,
        profile_memory=True,
        with_stack=True
    )
