
import sys
import json
import torch
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from models.vgg16_lstm_model import VGG16LSTMModel


device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

vocab_path = (
    PROJECT_ROOT /
    "data/processed/flickr30k/vocabulary.json"
)

with open(vocab_path, "r", encoding="utf-8") as f:
    vocabulary = json.load(f)

vocab_size = vocabulary["vocab_size"]

model = VGG16LSTMModel(vocab_size).to(device)

images = torch.randn(2, 3, 224, 224).to(device)
captions = torch.randint(
    0, vocab_size, (2, 10)
).to(device)

model.eval()

with torch.no_grad():
    outputs = model(images, captions)

print("\nVGG16 + LSTM MODEL INFORMATION")
print("--------------------------------")
print("Device:", device)
print("Vocabulary size:", vocab_size)
print("Input image shape:", images.shape)
print("Input caption shape:", captions.shape)
print("Output shape:", outputs.shape)

print("\nVGG16 + LSTM MODEL TEST COMPLETED!")
