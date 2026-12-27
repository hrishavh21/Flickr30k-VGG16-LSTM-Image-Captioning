
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed" / "flickr30k"

# Load vocabulary
with open(DATA_DIR / "vocabulary.json", "r", encoding="utf-8") as file:
    vocabulary = json.load(file)

word_to_index = vocabulary["word_to_index"]

print("Vocabulary size:", len(word_to_index))


def tokenize_caption(caption):
    words = caption.lower().strip().split()
    words = ["startseq"] + words + ["endseq"]

    return [
        word_to_index.get(word, word_to_index["<unk>"])
        for word in words
    ]



for split in ["train", "dev", "test"]:

    input_file = DATA_DIR / f"{split}.json"
    output_file = DATA_DIR / f"{split}_tokenized.json"

    with open(input_file, "r", encoding="utf-8") as file:
        data = json.load(file)

    tokenized_data = []

    for item in data:

        image_path = item["image_path"]
        captions = item["captions"]

        for caption in captions:

            token_ids = tokenize_caption(caption)

            tokenized_data.append({
                "image": image_path,
                "tokens": token_ids
            })

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(tokenized_data, file)

    print(f"{split}: {len(tokenized_data)} records saved")

print("\nFLICKR30K TOKENIZATION COMPLETED!")
