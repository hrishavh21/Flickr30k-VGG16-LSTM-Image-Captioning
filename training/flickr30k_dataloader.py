
import json
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from torch.nn.utils.rnn import pad_sequence




PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "flickr30k"

IMAGE_DIR = DATA_DIR / "images"



image_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])




class Flickr30kDataset(Dataset):

    def __init__(self, json_file):

        with open(json_file, "r", encoding="utf-8") as file:
            self.data = json.load(file)

        print("Loaded records:", len(self.data))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):

        item = self.data[index]

        image_path = IMAGE_DIR / item["image"]

        image = Image.open(image_path).convert("RGB")

        image = image_transform(image)

        captions = torch.tensor(
            item["tokens"],
            dtype=torch.long
        )

        return image, captions




def collate_fn(batch):

    images, captions = zip(*batch)

    images = torch.stack(images, dim=0)

    captions = pad_sequence(
        captions,
        batch_first=True,
        padding_value=0
    )

    return images, captions



def get_dataloaders(batch_size=4):

    train_dataset = Flickr30kDataset(
        DATA_DIR / "train_tokenized.json"
    )

    dev_dataset = Flickr30kDataset(
        DATA_DIR / "dev_tokenized.json"
    )

    test_dataset = Flickr30kDataset(
        DATA_DIR / "test_tokenized.json"
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_fn
    )

    dev_loader = DataLoader(
        dev_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn
    )

    return train_loader, dev_loader, test_loader
