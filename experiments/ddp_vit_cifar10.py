import os
from typing import Dict

import torch
from filelock import FileLock
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.transforms import Normalize, ToTensor
from torchvision.models import VisionTransformer, resnet18
from tqdm import tqdm
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist
from torch.utils.data.distributed import DistributedSampler
import torch.multiprocessing as mp
from torchvision.transforms import RandomCrop, RandomHorizontalFlip, Normalize, ToTensor, RandAugment
from transformers import get_cosine_schedule_with_warmup
import time, contextlib

from torch.profiler import (
    profile,
    record_function,
    ProfilerActivity,
    tensorboard_trace_handler,
)

# set random seed
torch.manual_seed(42)
torch.cuda.manual_seed(42)
torch.cuda.manual_seed_all(42)


def get_dataloaders(batch_size, dist):
    # Transform to normalize the input images.
    train_transform = transforms.Compose([RandAugment(num_ops=2, magnitude=5), RandomCrop(32, padding=4), RandomHorizontalFlip(), ToTensor(), Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))])
    test_transform = transforms.Compose([ToTensor(), Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))])
    training_dataset = datasets.CIFAR10('./data', train=True, download=True, transform=train_transform)
    testing_dataset = datasets.CIFAR10('./data', train=False, download=True, transform=test_transform)
    training_sampler = DistributedSampler(training_dataset, num_replicas=dist.get_world_size(), rank=dist.get_rank())
    testing_sampler = DistributedSampler(testing_dataset, num_replicas=dist.get_world_size(), rank=dist.get_rank(), shuffle=False)
    train_loader = DataLoader(training_dataset, batch_size=batch_size, sampler=training_sampler)
    test_loader = DataLoader(testing_dataset, batch_size=batch_size, sampler=testing_sampler)

    return train_loader, test_loader

def setup():
    dist.init_process_group("nccl")
    # print("Rank:", dist.get_rank(), " Initialized process group")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    # print("Rank:", dist.get_rank(), " Set CUDA device to:", torch.cuda.current_device())
    return dist

def should_profile(epoch, rank, world_size):
    return (epoch % world_size) == rank

def train_func():
    lr = 2e-4
    epochs = 2
    batch_size = 128
    
    dist = setup()
    world_size = dist.get_world_size()
    rank = dist.get_rank()

    # Get data loaders inside the worker training function.
    train_dataloader, valid_dataloader = get_dataloaders(batch_size=batch_size, dist=dist)

    model = VisionTransformer(
        image_size=32,   # CIFAR-10 image size is 32x32
        patch_size=4,    # Patch size is 4x4
        num_layers=10,   # Number of transformer layers
        num_heads=3,     # Number of attention heads
        hidden_dim=192,  # Hidden size (can be adjusted)
        mlp_dim=768,     # MLP dimension (can be adjusted)
        num_classes=10,   # CIFAR-10 has 10 classes
        dropout=0.1,      # Dropout rate
        attention_dropout=0.1, # Attention dropout rate
    )

    # model = resnet18(num_classes=10)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)

    #add ddp for model
    model = DDP(model, device_ids=[int(os.environ["LOCAL_RANK"])])

    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    # optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=0.05)

    # add LR scheduler
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
    # scheduler = get_cosine_schedule_with_warmup(
    #     optimizer,
    #     num_warmup_steps=500,
    #     num_training_steps=epochs * len(train_dataloader)
    # )

    # Model training loop.
    for epoch in range(epochs):
        train_dataloader.sampler.set_epoch(epoch)
        epoch_start = time.perf_counter()
        local_images = 0
        model.train()
        # enable_profiling = should_profile(epoch, rank, world_size)
        enable_profiling = False
        prof_ctx = profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            schedule=torch.profiler.schedule(
                wait=2,
                warmup=2,
                active=6,
                repeat=1
            ),
            on_trace_ready=tensorboard_trace_handler(f"./profiler_logs/rank_{rank}_epoch_{epoch}"),
            record_shapes=True,
            profile_memory=True,
            with_stack=True
        ) if enable_profiling else contextlib.nullcontext()
        
        with prof_ctx as prof:
            for X, y in tqdm(train_dataloader, desc=f"Train Epoch {epoch}"):
                X, y = X.to(device), y.to(device)
                local_images += X.size(0)
                pred = model(X)
                loss = loss_fn(pred, y)
                optimizer.zero_grad()
                loss.backward()
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                
                if enable_profiling:
                    prof.step()

        # print images/sec
        elapsed = time.perf_counter() - epoch_start
        images_tensor = torch.tensor([local_images], device=device)
        dist.all_reduce(images_tensor, op=dist.ReduceOp.SUM)
        # collect training loss from all ranks
        loss_tensor = torch.tensor([loss.item()], device=device)
        dist.all_reduce(loss_tensor, op=dist.ReduceOp.SUM)
        training_loss = loss_tensor.item() / world_size
        if dist.get_rank() == 0:
            imgs_per_sec = images_tensor.item() / elapsed
            print(f"Epoch {epoch}: {imgs_per_sec:.1f} images/sec, time taken per epoch: {elapsed:.2f}s, world size: {world_size}")
        
            # print training loss
            print(f"Training loss: {training_loss}")

        # Validation loop  --> test accuracy and loss
        model.eval()
        valid_loss, num_correct, num_total = 0, 0, 0
        with torch.no_grad():
            for X, y in tqdm(valid_dataloader, desc=f"Valid Epoch {epoch}"):
                X, y = X.to(device), y.to(device)
                pred = model(X)
                loss = loss_fn(pred, y)

                valid_loss += loss.item()
                num_total += y.shape[0]
                num_correct += (pred.argmax(1) == y).sum().item()

        valid_loss /= len(valid_dataloader)
        accuracy = num_correct / num_total
         
        if dist.get_rank() == 0:
            print({"epoch_num": epoch, "loss": valid_loss, "accuracy": accuracy})


if __name__ == "__main__":
    train_func()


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