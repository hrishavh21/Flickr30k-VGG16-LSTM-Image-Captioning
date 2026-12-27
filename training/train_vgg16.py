
import sys
import json
import torch
import torch.nn as nn
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from models.vgg16_lstm_model import VGG16LSTMModel
from training.flickr30k_dataloader import get_dataloaders


BATCH_SIZE = 2
EPOCHS = 6

CNN_LR = 1e-5
LSTM_LR = 1e-4

PATIENCE = 3
MIN_DELTA = 0.001

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "flickr30k"
VOCAB_PATH = DATA_DIR / "vocabulary.json"

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

BEST_MODEL_PATH = (
    CHECKPOINT_DIR / "best_vgg16_lstm_flickr30k.pth"
)



with open(VOCAB_PATH, "r", encoding="utf-8") as file:
    vocabulary = json.load(file)

vocab_size = vocabulary["vocab_size"]



print("Loading Flickr30k DataLoaders...")

train_loader, dev_loader, test_loader = get_dataloaders(
    batch_size=BATCH_SIZE
)



print("\nInitializing VGG16 + LSTM model...")

model = VGG16LSTMModel(
    vocab_size=vocab_size
).to(DEVICE)



criterion = nn.CrossEntropyLoss(
    ignore_index=0
)



cnn_parameters = [
    p for p in model.encoder.parameters()
    if p.requires_grad
]

lstm_parameters = list(model.decoder.parameters())

optimizer = torch.optim.Adam(
    [
        {
            "params": cnn_parameters,
            "lr": CNN_LR
        },
        {
            "params": lstm_parameters,
            "lr": LSTM_LR
        }
    ],
    weight_decay=1e-5
)



start_epoch = 0
best_val_loss = float("inf")
patience_counter = 0

if BEST_MODEL_PATH.exists():

    print("\nLoading existing checkpoint...")

    checkpoint = torch.load(
        BEST_MODEL_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    if checkpoint["vocab_size"] != vocab_size:
        raise ValueError(
            "Checkpoint vocabulary size does not match current vocabulary!"
        )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    start_epoch = checkpoint["epoch"]
    best_val_loss = checkpoint["val_loss"]

    print("Checkpoint loaded successfully!")
    print("Previous best epoch:", start_epoch)
    print("Previous best validation loss:", best_val_loss)

else:
    print("\nNo checkpoint found. Starting training from Epoch 1.")



def train_one_epoch():

    model.train()

    total_loss = 0.0
    total_tokens = 0

    for batch_idx, (images, captions) in enumerate(train_loader):

        images = images.to(DEVICE)
        captions = captions.to(DEVICE)

        targets = captions[:, 1:]

        optimizer.zero_grad(set_to_none=True)

        outputs = model(images, captions)

        loss = criterion(
            outputs.reshape(-1, vocab_size),
            targets.reshape(-1)
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=5.0
        )

        optimizer.step()

        valid_tokens = (targets != 0).sum().item()

        total_loss += loss.item() * valid_tokens
        total_tokens += valid_tokens

        if (batch_idx + 1) % 500 == 0:
            print(
                f"Batch [{batch_idx + 1}/{len(train_loader)}] "
                f"Loss: {loss.item():.4f}"
            )

    return total_loss / max(total_tokens, 1)



def validate():

    model.eval()

    total_loss = 0.0
    total_tokens = 0

    with torch.no_grad():

        for images, captions in dev_loader:

            images = images.to(DEVICE)
            captions = captions.to(DEVICE)

            targets = captions[:, 1:]

            outputs = model(images, captions)

            loss = criterion(
                outputs.reshape(-1, vocab_size),
                targets.reshape(-1)
            )

            valid_tokens = (targets != 0).sum().item()

            total_loss += loss.item() * valid_tokens
            total_tokens += valid_tokens

    return total_loss / max(total_tokens, 1)



print("\n======================================")
print("VGG16 + LSTM FLICKR30K TRAINING")
print("======================================")

print("Device:", DEVICE)
print("Vocabulary size:", vocab_size)
print("Batch size:", BATCH_SIZE)
print("Total epochs:", EPOCHS)
print("Starting epoch:", start_epoch + 1)
print("CNN learning rate:", CNN_LR)
print("LSTM learning rate:", LSTM_LR)
print("Early stopping patience:", PATIENCE)

if start_epoch >= EPOCHS:

    print("\nTraining has already reached the configured epoch limit.")

else:

    for epoch in range(start_epoch, EPOCHS):

        print(f"\nEpoch [{epoch + 1}/{EPOCHS}]")

        train_loss = train_one_epoch()

        val_loss = validate()

        print("\nEpoch Results")
        print("------------------------------")
        print(f"Training Loss:   {train_loss:.4f}")
        print(f"Validation Loss: {val_loss:.4f}")

       
        significant_improvement = (
            val_loss < best_val_loss - MIN_DELTA
        )

      
        if val_loss < best_val_loss:

            best_val_loss = val_loss

            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": val_loss,
                    "vocab_size": vocab_size
                },
                BEST_MODEL_PATH
            )

            print("Best model checkpoint saved!")

      
        if significant_improvement:

            patience_counter = 0
            print("Validation loss improved significantly.")

        else:

            patience_counter += 1

            print(
                f"No significant improvement: "
                f"{patience_counter}/{PATIENCE}"
            )

       
        if patience_counter >= PATIENCE:

            print("\nEarly stopping triggered!")
            print("Training stopped to avoid unnecessary epochs.")
            break


print("\n======================================")
print("TRAINING SESSION COMPLETED!")
print("Best validation loss:", best_val_loss)
print("Checkpoint:", BEST_MODEL_PATH)
print("======================================")
