
import torch

from flickr30k_dataloader import get_dataloaders


print("Testing Flickr30k DataLoader...")

train_loader, dev_loader, test_loader = get_dataloaders(
    batch_size=4
)


images, captions = next(iter(train_loader))

print("\nDATALOADER INFORMATION")
print("----------------------------")

print("Image batch shape:", images.shape)

print("Caption batch shape:", captions.shape)

print("Image data type:", images.dtype)

print("Caption data type:", captions.dtype)

print("Training batches:", len(train_loader))

print("Validation batches:", len(dev_loader))

print("Testing batches:", len(test_loader))

print("\nFIRST CAPTION TOKEN IDS:")
print(captions[0].tolist())

print("\nDATALOADER TEST COMPLETED!")
