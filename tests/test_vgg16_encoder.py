import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


import torch
from models.vgg16_encoder import VGG16Encoder


device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


encoder = VGG16Encoder(pretrained=True)
encoder = encoder.to(device)
encoder.eval()


dummy_image = torch.randn(1, 3, 224, 224).to(device)


with torch.no_grad():
    features = encoder(dummy_image)

print("\nVGG16 INFORMATION")
print("----------------------------")
print("Input image shape:", dummy_image.shape)
print("Extracted feature shape:", features.shape)
print("Feature dimension:", encoder.feature_dim)


trainable = sum(
    p.numel() for p in encoder.parameters()
    if p.requires_grad
)

frozen = sum(
    p.numel() for p in encoder.parameters()
    if not p.requires_grad
)

print("Trainable CNN parameters:", trainable)
print("Frozen CNN parameters:", frozen)

print("\nVGG16 ENCODER TEST COMPLETED!")
