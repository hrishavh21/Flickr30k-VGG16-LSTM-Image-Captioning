
import json
from pathlib import Path
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "flickr30k"

SPECIAL_TOKENS = [
    "<pad>",
    "<unk>",
    "startseq",
    "endseq"
]

word_counter = Counter()


train_file = DATA_DIR / "train.json"

with open(train_file, "r", encoding="utf-8") as file:
    records = json.load(file)

print("Reading Flickr30k training captions...")

for record in records:

    for caption in record["captions"]:

        words = caption.lower().strip().split()

        word_counter.update(words)


word_to_index = {}

for token in SPECIAL_TOKENS:
    word_to_index[token] = len(word_to_index)

for word, frequency in sorted(word_counter.items()):

    if word not in word_to_index:
        word_to_index[word] = len(word_to_index)

vocabulary = {
    "word_to_index": word_to_index,
    "vocab_size": len(word_to_index)
}

output_file = DATA_DIR / "vocabulary.json"

with open(output_file, "w", encoding="utf-8") as file:

    json.dump(
        vocabulary,
        file,
        indent=4,
        ensure_ascii=False
    )

print("\nVOCABULARY CREATED SUCCESSFULLY!")

print("Vocabulary size:", len(word_to_index))

print("Special tokens:")
for token in SPECIAL_TOKENS:
    print(token, ":", word_to_index[token])

print("\nSaved to:", output_file)
