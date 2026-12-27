
import json
import sys
from pathlib import Path

import torch
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
from nltk.translate.meteor_score import meteor_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from models.vgg16_lstm_model import VGG16LSTMModel
from training.flickr30k_dataloader import Flickr30kDataset


# -----------------------------------
# CONFIGURATION
# -----------------------------------

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "flickr30k"

CHECKPOINT_PATH = (
    PROJECT_ROOT / "checkpoints" /
    "best_vgg16_lstm_flickr30k.pth"
)

VOCAB_PATH = DATA_DIR / "vocabulary.json"

TEST_TOKENIZED_PATH = DATA_DIR / "test_tokenized.json"
TEST_ORIGINAL_PATH = DATA_DIR / "test.json"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MAX_LENGTH = 30


# -----------------------------------
# LOAD VOCABULARY
# -----------------------------------

with open(VOCAB_PATH, "r", encoding="utf-8") as file:
    vocab_data = json.load(file)

word_to_id = {
    word: int(index)
    for word, index in vocab_data["word_to_index"].items()
}

id_to_word = {
    index: word
    for word, index in word_to_id.items()
}

vocab_size = len(word_to_id)

print("Vocabulary size:", vocab_size)


# -----------------------------------
# LOAD TEST DATA
# -----------------------------------

test_dataset = Flickr30kDataset(TEST_TOKENIZED_PATH)

with open(TEST_ORIGINAL_PATH, "r", encoding="utf-8") as file:
    original_data = json.load(file)


# -----------------------------------
# PREPARE REFERENCE CAPTIONS
# -----------------------------------

reference_map = {}

for item in original_data:

    image_name = Path(item["image_path"]).name

    captions = []

    for caption in item["captions"]:

        caption = caption.replace("startseq", "")
        caption = caption.replace("endseq", "")

        captions.append(
            caption.lower().strip().split()
        )

    reference_map[image_name] = captions


# -----------------------------------
# LOAD TRAINED VGG16 + LSTM MODEL
# -----------------------------------

model = VGG16LSTMModel(
    vocab_size=vocab_size
)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=False
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.to(DEVICE)
model.eval()

print("VGG16 + LSTM checkpoint loaded successfully!")
print("Device:", DEVICE)


# -----------------------------------
# GENERATE CAPTION
# -----------------------------------

def generate_caption(image):

    image = image.unsqueeze(0).to(DEVICE)

    generated_words = []

    with torch.no_grad():

        features = model.encoder(image)

        hidden = torch.tanh(
            model.decoder.feature_to_hidden(features)
        ).unsqueeze(0)

        cell = torch.tanh(
            model.decoder.feature_to_cell(features)
        ).unsqueeze(0)

        current_word = word_to_id["startseq"]

        for _ in range(MAX_LENGTH):

            token = torch.tensor(
                [[current_word]],
                dtype=torch.long,
                device=DEVICE
            )

            embedding = model.decoder.embedding(token)

            output, (hidden, cell) = model.decoder.lstm(
                embedding,
                (hidden, cell)
            )

            scores = model.decoder.fc(output.squeeze(1))

            predicted_id = scores.argmax(dim=1).item()

            predicted_word = id_to_word.get(
                predicted_id, "<unk>"
            )

            if predicted_word == "endseq":
                break

            if predicted_word not in ["<pad>", "startseq"]:
                generated_words.append(predicted_word)

            current_word = predicted_id

    return generated_words


# -----------------------------------
# EVALUATE UNIQUE TEST IMAGES
# -----------------------------------

unique_indices = {}

for index, item in enumerate(test_dataset.data):

    image_name = Path(item["image"]).name

    if image_name not in unique_indices:
        unique_indices[image_name] = index


references = []
hypotheses = []

meteor_scores = []

cider_references = {}
cider_hypotheses = {}

smooth = SmoothingFunction().method1

print("\nStarting Flickr30k test evaluation...")
print("Unique test images:", len(unique_indices))


for count, (image_name, index) in enumerate(
    unique_indices.items(), start=1
):

    image, _ = test_dataset[index]

    prediction = generate_caption(image)

    if image_name not in reference_map:
        raise KeyError(
            f"Reference captions missing for {image_name}"
        )

    refs = reference_map[image_name]

    references.append(refs)
    hypotheses.append(prediction)

    # METEOR
    meteor_scores.append(
        meteor_score(refs, prediction)
    )

    # CIDEr input
    image_id = str(count)

    cider_references[image_id] = [
        " ".join(ref) for ref in refs
    ]

    cider_hypotheses[image_id] = [
        " ".join(prediction)
    ]

    if count % 100 == 0:
        print(
            f"Processed {count}/{len(unique_indices)} images"
        )


# -----------------------------------
# BLEU SCORES
# -----------------------------------

bleu1 = corpus_bleu(
    references,
    hypotheses,
    weights=(1, 0, 0, 0),
    smoothing_function=smooth
)

bleu4 = corpus_bleu(
    references,
    hypotheses,
    weights=(0.25, 0.25, 0.25, 0.25),
    smoothing_function=smooth
)


# -----------------------------------
# METEOR SCORE
# -----------------------------------

meteor = sum(meteor_scores) / len(meteor_scores)


# -----------------------------------
# CIDEr SCORE
# -----------------------------------

try:

    from pycocoevalcap.cider.cider import Cider

    cider_scorer = Cider()

    cider, _ = cider_scorer.compute_score(
        cider_references,
        cider_hypotheses
    )

except ImportError:

    print("\nCIDEr package is not installed.")
    print("Install it using: pip install pycocoevalcap")
    cider = None


# -----------------------------------
# FINAL RESULTS
# -----------------------------------

print("\n" + "=" * 55)
print("       VGG16 + LSTM - FLICKR30K TEST RESULTS")
print("=" * 55)

print(f"BLEU-1 : {bleu1:.4f}")
print(f"BLEU-4 : {bleu4:.4f}")
print(f"METEOR : {meteor:.4f}")

if cider is not None:
    print(f"CIDEr  : {cider:.4f}")

print("Test images evaluated:", len(hypotheses))

print("=" * 55)
