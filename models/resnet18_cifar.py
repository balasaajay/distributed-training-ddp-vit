import torch
from torchvision.models import resnet18

def build_resnet18_cifar(num_classes: int = 10):
    """
    Build a CIFAR-10 friendly ResNet-18 model.

    """

    model = resnet18(num_classes=num_classes)

    return model
