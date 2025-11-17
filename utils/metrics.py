import torch

def reduce_loss(loss, dist):
    loss_tensor = torch.tensor([loss], device="cuda")
    dist.all_reduce(loss_tensor)
    return loss_tensor.item() / dist.get_world_size()

def reduce_images(count, dist):
    count_tensor = torch.tensor([count], device="cuda")
    dist.all_reduce(count_tensor)
    return count_tensor.item()

def compute_accuracy(pred, target):
    return (pred.argmax(1) == target).sum().item()
