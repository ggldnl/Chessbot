"""
Trains the piece recognizer on the images collected with vision.recognition.collect.

Fine-tunes a MobileNetV3-small pretrained on ImageNet. Run it on the PC (a GPU helps but is not
needed), then copy the model file to the Pi. Epochs and the rest are in config.py.

Usage:
    python -m chessbot.vision.recognition.train
"""

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from chessbot import config
from chessbot.vision.recognition.dataset import IMAGE_HEIGHT, IMAGE_WIDTH
from chessbot.vision.recognition.model import MEAN, STD, make_model


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Same images twice: with random changes for training, untouched for validation
    augment = transforms.Compose([
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),
        transforms.RandomAffine(degrees=5, translate=(0.05, 0.05), scale=(0.95, 1.05)),
        transforms.RandomHorizontalFlip(),
        transforms.Resize((IMAGE_HEIGHT, IMAGE_WIDTH)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    plain = transforms.Compose([
        transforms.Resize((IMAGE_HEIGHT, IMAGE_WIDTH)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    train_images = datasets.ImageFolder(config.DATASET_DIR, transform=augment)
    val_images = datasets.ImageFolder(config.DATASET_DIR, transform=plain)
    labels = train_images.classes
    print(f"{len(train_images)} images, labels: {labels}")

    # 85% for training, 15% for validation
    order = torch.randperm(len(train_images)).tolist()
    split = int(0.85 * len(order))
    train_loader = DataLoader(Subset(train_images, order[:split]), batch_size=config.TRAIN_BATCH, shuffle=True, num_workers=2)
    val_loader = DataLoader(Subset(val_images, order[split:]), batch_size=config.TRAIN_BATCH, num_workers=2)

    model = make_model(len(labels), pretrained=True).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.TRAIN_LEARNING_RATE)
    loss_fn = torch.nn.CrossEntropyLoss()

    best_accuracy = 0
    for epoch in range(config.TRAIN_EPOCHS):
        model.train()
        total_loss = 0
        for images, targets in train_loader:
            images, targets = images.to(device), targets.to(device)
            loss = loss_fn(model(images), targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(images)

        model.eval()
        correct = 0
        with torch.no_grad():
            for images, targets in val_loader:
                predictions = model(images.to(device)).argmax(dim=1).cpu()
                correct += (predictions == targets).sum().item()
        accuracy = correct / (len(order) - split)
        print(f"Epoch {epoch + 1}/{config.TRAIN_EPOCHS}: loss {total_loss / split:.3f}, validation accuracy {accuracy:.1%}")

        if accuracy >= best_accuracy:
            best_accuracy = accuracy
            torch.save({"labels": labels, "weights": model.state_dict()}, config.MODEL_FILE)
    print(f"Best validation accuracy {best_accuracy:.1%}, model saved in {config.MODEL_FILE}")


if __name__ == "__main__":
    main()
