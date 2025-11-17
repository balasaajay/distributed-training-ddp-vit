import torch
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torchvision import datasets, transforms

def get_dataloaders(batch_size, dist):

    train_tf = transforms.Compose([
        transforms.RandAugment(num_ops=2, magnitude=5),
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2023, 0.1994, 0.2010))
    ])

    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2023, 0.1994, 0.2010))
    ])

    train_ds = datasets.CIFAR10("./data", train=True, download=True, transform=train_tf)
    test_ds = datasets.CIFAR10("./data", train=False, download=True, transform=test_tf)

    train_sampler = DistributedSampler(train_ds, num_replicas=dist.get_world_size(), rank=dist.get_rank())
    test_sampler = DistributedSampler(test_ds, num_replicas=dist.get_world_size(), rank=dist.get_rank(), shuffle=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=train_sampler)
    test_loader = DataLoader(test_ds, batch_size=batch_size, sampler=test_sampler)

    return train_loader, test_loader
