import torch
from torchvision.models import VisionTransformer

def build_vit_cifar():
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
    )
    return model
