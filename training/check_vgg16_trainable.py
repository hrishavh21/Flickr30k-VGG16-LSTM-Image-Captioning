import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from models.vgg16_encoder import VGG16Encoder

encoder = VGG16Encoder(pretrained=True)

trainable = sum(
    p.numel() for p in encoder.parameters()
    if p.requires_grad
)

frozen = sum(
    p.numel() for p in encoder.parameters()
    if not p.requires_grad
)

print("\nVGG16 PARAMETER STATUS")
print("----------------------------")
print("Trainable CNN parameters:", trainable)
print("Frozen CNN parameters:", frozen)

for name, parameter in encoder.features.named_parameters():
    print(name, "Trainable:", parameter.requires_grad)