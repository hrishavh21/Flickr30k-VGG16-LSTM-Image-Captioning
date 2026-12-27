
from pathlib import Path
from datasets import load_dataset
from PIL import Image
import random
import json



PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "flickr30k"

IMAGE_DIR = DATA_DIR / "images"

for split in ["train", "dev", "test"]:
    (IMAGE_DIR / split).mkdir(parents=True, exist_ok=True)

DATA_DIR.mkdir(parents=True, exist_ok=True)



print("Loading Flickr30k dataset...")

dataset = load_dataset(
    "AminDehnavi/flickr30k",
    split="train"
)

print("Total images:", len(dataset))



indices = list(range(len(dataset)))

random.Random(42).shuffle(indices)

train_end = int(0.80 * len(indices))
dev_end = int(0.90 * len(indices))

splits = {
    "train": indices[:train_end],
    "dev": indices[train_end:dev_end],
    "test": indices[dev_end:]
}



for split_name, split_indices in splits.items():

    print(f"\nProcessing {split_name}...")

    records = []

    for count, idx in enumerate(split_indices):

        item = dataset[idx]

        image = item["image"].convert("RGB")

        filename = f"flickr30k_{idx:05d}.jpg"

        image_path = IMAGE_DIR / split_name / filename

        image.save(image_path, format="JPEG", quality=95)

        captions = [
            caption.strip()
            for caption in item["captions"]
            if isinstance(caption, str) and caption.strip()
        ]

        records.append({
            "image_path": f"{split_name}/{filename}",
            "captions": captions
        })

        if (count + 1) % 1000 == 0:
            print(f"Processed {count + 1}/{len(split_indices)}")

    output_file = DATA_DIR / f"{split_name}.json"

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(records, file, ensure_ascii=False, indent=2)

    print(f"Saved {len(records)} images to {output_file}")

print("\nFlickr30k download and processing completed!")

for split_name, split_indices in splits.items():
    print(f"{split_name}: {len(split_indices)} images")
