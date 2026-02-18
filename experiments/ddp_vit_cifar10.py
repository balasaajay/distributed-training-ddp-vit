import os
import time
import contextlib
from typing import Tuple

import torch
import torch.distributed as dist
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP

from torchvision import datasets, transforms
from torchvision.transforms import (
    RandomCrop,
    RandomHorizontalFlip,
    Normalize,
    ToTensor,
    RandAugment,
)
from torchvision.models import VisionTransformer

from tqdm import tqdm

from torch.profiler import (
    profile,
    ProfilerActivity,
    tensorboard_trace_handler,
)


# ---------------------------
# Reproducibility (best-effort; exact determinism in DDP is tricky)
# ---------------------------
torch.manual_seed(42)
torch.cuda.manual_seed(42)
torch.cuda.manual_seed_all(42)


def setup_distributed() -> Tuple[int, int, torch.device]:
    """Initialize process group and return (rank, world_size, device)."""
    dist.init_process_group(backend="nccl")

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    rank = dist.get_rank()
    world_size = dist.get_world_size()
    return rank, world_size, device


def get_dataloaders(batch_size: int, world_size: int, rank: int) -> Tuple[DataLoader, DataLoader]:
    train_transform = transforms.Compose(
        [
            RandAugment(num_ops=2, magnitude=5),
            RandomCrop(32, padding=4),
            RandomHorizontalFlip(),
            ToTensor(),
            Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ]
    )
    test_transform = transforms.Compose(
        [
            ToTensor(),
            Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ]
    )

    train_ds = datasets.CIFAR10("./data", train=True, download=True, transform=train_transform)
    val_ds = datasets.CIFAR10("./data", train=False, download=True, transform=test_transform)

    train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, drop_last=False)
    val_sampler = DistributedSampler(val_ds, num_replicas=world_size, rank=rank, shuffle=False, drop_last=False)

    # You can tune num_workers/pin_memory for speed; kept conservative here
    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=train_sampler, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, sampler=val_sampler, num_workers=2, pin_memory=True)

    return train_loader, val_loader


def allreduce_sum(x: torch.Tensor) -> torch.Tensor:
    dist.all_reduce(x, op=dist.ReduceOp.SUM)
    return x


def allreduce_max(x: torch.Tensor) -> torch.Tensor:
    dist.all_reduce(x, op=dist.ReduceOp.MAX)
    return x


def train():
    lr = 2e-4
    epochs = 2
    batch_size = 128

    rank, world_size, device = setup_distributed()

    train_loader, val_loader = get_dataloaders(batch_size=batch_size, world_size=world_size, rank=rank)

    model = VisionTransformer(
        image_size=32,
        patch_size=4,
        num_layers=10,
        num_heads=3,
        hidden_dim=192,
        mlp_dim=768,
        num_classes=10,
        dropout=0.1,
        attention_dropout=0.1,
    ).to(device)

    # Wrap with DDP
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    model = DDP(model, device_ids=[local_rank])

    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)

    # (Optional) scheduler
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)

    for epoch in range(epochs):
        # Important for correct shuffling across ranks/epochs
        train_loader.sampler.set_epoch(epoch)

        # ---------------------------
        # TRAIN
        # ---------------------------
        model.train()
        epoch_start = time.perf_counter()

        enable_profiling = False
        prof_ctx = (
            profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                schedule=torch.profiler.schedule(wait=2, warmup=2, active=6, repeat=1),
                on_trace_ready=tensorboard_trace_handler(f"./profiler_logs/rank_{rank}_epoch_{epoch}"),
                record_shapes=True,
                profile_memory=True,
                with_stack=True,
            )
            if enable_profiling
            else contextlib.nullcontext()
        )

        # Accumulate *per-example* loss across the whole epoch (weighted by batch size)
        train_loss_sum_local = 0.0
        train_count_local = 0
        images_local = 0

        with prof_ctx as prof:
            for X, y in tqdm(train_loader, desc=f"[Rank {rank}] Train Epoch {epoch}", disable=(rank != 0)):
                X = X.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)

                bs = y.size(0)
                images_local += bs

                pred = model(X)
                loss = loss_fn(pred, y)

                optimizer.zero_grad(set_to_none=True)
                loss.backward()

                # Gradient clipping (optional)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

                optimizer.step()

                # Accumulate epoch stats (use .item() here because it’s a scalar)
                train_loss_sum_local += loss.item() * bs
                train_count_local += bs

                if enable_profiling:
                    prof.step()

        # Scheduler step per-epoch (StepLR expects epoch stepping)
        scheduler.step()

        elapsed_local = time.perf_counter() - epoch_start

        # ---------------------------
        # Reduce TRAIN metrics
        # ---------------------------
        # Global images processed
        images_tensor = torch.tensor([images_local], device=device, dtype=torch.long)
        allreduce_sum(images_tensor)

        # Use max elapsed across ranks for conservative / correct global throughput
        elapsed_tensor = torch.tensor([elapsed_local], device=device, dtype=torch.float32)
        allreduce_max(elapsed_tensor)

        # True global epoch train loss = (sum loss over all examples) / (sum examples)
        train_loss_sum_tensor = torch.tensor([train_loss_sum_local], device=device, dtype=torch.float32)
        train_count_tensor = torch.tensor([train_count_local], device=device, dtype=torch.long)
        allreduce_sum(train_loss_sum_tensor)
        allreduce_sum(train_count_tensor)

        global_train_loss = (train_loss_sum_tensor / train_count_tensor.clamp_min(1)).item()
        global_imgs_per_sec = (images_tensor.float() / elapsed_tensor.clamp_min(1e-6)).item()

        if rank == 0:
            print(
                f"Epoch {epoch}: {global_imgs_per_sec:.1f} images/sec | "
                f"time (max rank): {elapsed_tensor.item():.2f}s | world_size: {world_size}"
            )
            print(f"Train loss (global avg): {global_train_loss:.6f}")

        # ---------------------------
        # VALIDATION
        # ---------------------------
        model.eval()
        val_loss_sum_local = 0.0
        val_count_local = 0
        correct_local = 0

        with torch.no_grad():
            for X, y in tqdm(val_loader, desc=f"[Rank {rank}] Val Epoch {epoch}", disable=(rank != 0)):
                X = X.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)

                bs = y.size(0)
                pred = model(X)
                loss = loss_fn(pred, y)

                val_loss_sum_local += loss.item() * bs
                val_count_local += bs
                correct_local += (pred.argmax(1) == y).sum().item()

        # Reduce VAL metrics across ranks
        val_loss_sum_tensor = torch.tensor([val_loss_sum_local], device=device, dtype=torch.float32)
        val_count_tensor = torch.tensor([val_count_local], device=device, dtype=torch.long)
        correct_tensor = torch.tensor([correct_local], device=device, dtype=torch.long)

        allreduce_sum(val_loss_sum_tensor)
        allreduce_sum(val_count_tensor)
        allreduce_sum(correct_tensor)

        global_val_loss = (val_loss_sum_tensor / val_count_tensor.clamp_min(1)).item()
        global_acc = (correct_tensor.float() / val_count_tensor.clamp_min(1)).item()

        if rank == 0:
            print({"epoch_num": epoch, "val_loss": global_val_loss, "val_accuracy": global_acc})

    # Cleanup
    dist.destroy_process_group()


if __name__ == "__main__":
    train()


# Notes:
# Initial accuracy - 0.27
#CIFAR is small → large ViT overfits quickly
# (1) AdamW is better than SGD for this task.
# (2) Gradient clipping is important for training.
# (3) DistributedDataParallel is important for training.
# (4) DistributedSampler is important for training.
# (5) Learning rate adjusted from 3e-5 to 1e-4 for AdamW.
# (6) Batch size adjusted from 256 to 128.
# (7) set_epoch is important TO AVOID data duplication or overlap across different processes in subsequent epochs.
# (8) update data normalization for CIFAR10.
# (9) add LR scheduler and call it in the training loop.
# (10) Bug: Normalizing validation loss by the train dataloader siz. should be valid_dataloader
# (11) shiffle=False for data shuffling for validation sampler
# (12) add RandomCrop and RandomHorizontalFlip for data augmentation. --> accuracy with all above is 0.66
# (13) Replace StepLR with cosine warmup scheduler --> accuracy with this droped to 0.30 (removed cosine warmup scheduler)
# (14) apply data augmentation only to training set, not to validation set.  --> accuracy back to 0.65
#    (ViTs rely heavily on heavy augmentation to generalize on CIFAR-10.) 
# (15) call scheduler.step() in the training loop per batch not per epoch  -> accuracy back to 0.21 (removed)
# (16) Update patch size to 2 for better performance of ViT --> ViT became worse with accuracy reduced to 0.10 and loss nan
# Switching to patch_size=2 requires downsizing the model (→ hidden_dim≈192, heads≈3), adding dropout + drop-path, 
# and lowering LR to prevent instability and reach higher accuracy --> accuracy back to 0.44
# (17) reduce label smoothing to 0.05, increase epochs to 40, increase LR to 2e-4 --> accuracy up to 0.77
# (18) add timing and print images/sec
# (19) add profiling with torch.profiler


# bench mark numbers

# custom ViT: for 5 epochs - {'epoch_num': 4, 'loss': 1.3494534507582459, 'accuracy': 0.5537} memeory/gpu: 1902 MB
# Run 1:
# Epoch 0: 2726.9 images/sec, time taken per epoch: 18.34s, world size: 3
# Epoch 1: 2888.5 images/sec, time taken per epoch: 17.31s, world size: 3

# Run 2:
# Epoch 0: 1754.7 images/sec, time taken per epoch: 28.49s, world size: 2
# Epoch 1: 1965.7 images/sec, time taken per epoch: 25.44s, world size: 2

# Run 3:
# Epoch 0: 995.3 images/sec, time taken per epoch: 50.24s, world size: 1
# Epoch 1: 1005.6 images/sec, time taken per epoch: 49.72s, world size: 1

# Observations:
# 1. Throughput scales almost linearly with the number of GPUs: ~1k imgs/s on 1 GPU → ~2k on 2 GPUs → ~2.7–2.9k on 3 GPUs.
# 2. Wall-clock per epoch falls in sync (≈50 s → 25 s → 18 s), so adding ranks gives tangible job-time reduction.
# 3. Efficiency is good but not perfect: 2 GPUs give 1.97× speedup, 3 GPUs about 2.8×—there’s some scaling overhead, but it’s small.
# 4. Later epochs within a run are slightly faster than the first (e.g. 2726 → 2888 imgs/s), suggesting better cache warmup or data loader overlap after the initial iteration.

# resnet-18 bench marknumbers {'epoch_num': 4, 'loss': 1.1167168956768663, 'accuracy': 0.6604}; memeory/gpu: 855MB
# Run 1:
# Epoch 0: 1189.0 images/sec, time taken per epoch: 42.05s, world size: 1
# Epoch 2: 1208.3 images/sec, time taken per epoch: 41.38s, world size: 1

# Run 2:
# Epoch 0: 3231.4 images/sec, time taken per epoch: 15.47s, world size: 3
# Epoch 1: 3428.9 images/sec, time taken per epoch: 14.58s, world size: 3


# profiler:
# tensorboard --logdir=./profiler_logs
# http://localhost:6006/
# Observations:
# “I profiled a ViT CIFAR-10 DDP benchmark on a 3-GPU node using the PyTorch profiler + TensorBoard.
# Average step time was about 150 ms; roughly 34% of that was CUDA kernels, 22% CPU execution, and the rest was categorized as ‘Other’, with NCCL communication under 0.1%.
# The GPU hotspots were fused multi-head attention and GEMM kernels, which is expected for ViT.
# Peak memory usage was only about 1.3 GB per GPU, so there’s plenty of headroom — we’re clearly compute-bound and under-utilizing the GPU memory, not comm-bound or memory-copy bound.
# My next optimization steps were to increase per-GPU batch size, enable AMP, and tune the DataLoader workers to push GPU utilization up.
