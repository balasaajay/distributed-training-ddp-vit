import time
import torch
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from tqdm import tqdm

from utils.dist import init_distributed, should_profile
from utils.profiler import get_profiler
from utils.metrics import reduce_loss, reduce_images, compute_accuracy
from data.datasets import get_dataloaders
from models.vit_cifar import build_vit_cifar

import contextlib

def train():

    lr = 2e-4
    epochs = 40
    batch_size = 128

    dist = init_distributed()
    world_size = dist.get_world_size()
    rank = dist.get_rank()
    device = torch.device("cuda", rank)
    model = build_vit_cifar()
    model.to(device)
    model = DDP(model, device_ids=[rank])

    train_loader, test_loader = get_dataloaders(batch_size, dist)

    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)

    for epoch in range(epochs):
        train_loader.sampler.set_epoch(epoch)

        # enable_prof = should_profile(epoch, rank, world_size)
        # prof_ctx = get_profiler(enable_prof, rank, epoch)

        enable_prof = False
        prof_ctx = contextlib.nullcontext()


        model.train()
        epoch_start = time.perf_counter()
        local_images = 0
        running_loss = 0.0

        with prof_ctx as prof:
            for X, y in tqdm(train_loader):
                X, y = X.cuda(), y.cuda()

                pred = model(X)
                loss = loss_fn(pred, y)

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                local_images += X.size(0)
                running_loss += loss.item() * X.size(0)
                if enable_prof:
                    prof.step()

        total_images = reduce_images(local_images, dist)
        elapsed = time.perf_counter() - epoch_start
        avg_local_loss = running_loss / max(local_images, 1)
        train_loss = reduce_loss(avg_local_loss, dist)

        # Reduce and log stats on rank 0
        if rank == 0:
            print(f"Epoch {epoch}: {total_images/elapsed:.1f} img/s, loss={train_loss:.4f}")

        dist.barrier()

        # Validation
        model.eval()
        correct, total, val_loss = 0, 0, 0

        with torch.no_grad():
            for X, y in test_loader:
                X, y = X.cuda(), y.cuda()
                pred = model(X)
                loss = loss_fn(pred, y)

                val_loss += loss.item()
                total += y.size(0)
                correct += compute_accuracy(pred, y)

        if rank == 0:
            print({"epoch": epoch, "accuracy": correct/total, "val_loss": val_loss / len(test_loader)})


if __name__ == "__main__":
    train()
