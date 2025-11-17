import torch
import torch.distributed as dist
import os

def init_distributed():
    dist.init_process_group("nccl")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    return dist

def should_profile(epoch, rank, world_size):
    # Profile exactly one GPU per epoch
    return (epoch % world_size) == rank
