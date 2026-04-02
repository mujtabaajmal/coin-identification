import os, json, math, random
from collections import Counter

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms
from timm import create_model
import numpy as np
from tqdm.auto import tqdm

DATA_DIR = os.environ.get("COIN_DATA_DIR", "./coin_dataset")
SAVE_PATH = "best_efficientnet_b3_v2.pth"
BATCH = 32
EPOCHS = 25
LR = 5e-4
WEIGHT_DECAY = 1e-4
LABEL_SMOOTH = 0.1
NUM_WORKERS = 2
SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_tf = transforms.Compose([
    transforms.Resize(256),
    transforms.RandomResizedCrop(224, scale=(0.75, 1.0)),
    transforms.RandomRotation(25),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.25, hue=0.02),
    transforms.RandomAffine(degrees=0, translate=(0.10, 0.10)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
])

val_tf = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
])

train_data = datasets.ImageFolder(os.path.join(DATA_DIR,"train"), transform=train_tf)
val_data   = datasets.ImageFolder(os.path.join(DATA_DIR,"validation"), transform=val_tf)
test_data  = datasets.ImageFolder(os.path.join(DATA_DIR,"test"), transform=val_tf)

targets = train_data.targets
counts = Counter(targets)
num_classes = len(train_data.classes)
class_weight = torch.tensor([1.0/counts[i] for i in range(num_classes)], dtype=torch.float32)
sample_weights = torch.tensor([class_weight[t] for t in targets], dtype=torch.float32)
sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

train_loader = DataLoader(train_data, batch_size=BATCH, sampler=sampler, num_workers=NUM_WORKERS, pin_memory=True)
val_loader   = DataLoader(val_data, batch_size=BATCH*2, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
test_loader  = DataLoader(test_data, batch_size=BATCH*2, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

model = create_model("efficientnet_b3", pretrained=True, num_classes=num_classes).to(device)
criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTH)
optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

def cosine_with_warmup(optimizer, warmup_steps, total_steps):
    def lr_lambda(step):
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

total_steps = EPOCHS * len(train_loader)
scheduler = cosine_with_warmup(optimizer, warmup_steps=int(0.1*total_steps), total_steps=total_steps)
scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())

best_val = 0.0
patience, max_patience = 0, 5

for epoch in range(1, EPOCHS+1):
    model.train()
    running, correct, total = 0.0, 0, 0

    pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}")
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
            logits = model(images)
            loss = criterion(logits, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        running += loss.item() * labels.size(0)
        pred = logits.argmax(1)
        correct += (pred == labels).sum().item()
        total += labels.size(0)
        pbar.set_postfix(batch_loss=loss.item())

    train_loss = running / total
    train_acc = correct / total

    model.eval()
    v_loss, v_correct, v_total = 0.0, 0, 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)
            v_loss += loss.item() * labels.size(0)
            v_correct += (logits.argmax(1) == labels).sum().item()
            v_total += labels.size(0)

    val_loss = v_loss / v_total
    val_acc = v_correct / v_total
    print(f"Epoch {epoch}/{EPOCHS} | Train Acc: {train_acc:.3f} | Val Acc: {val_acc:.3f}")

    if val_acc > best_val:
        best_val = val_acc
        patience = 0
        torch.save({
            "model_state": model.state_dict(),
            "classes": train_data.classes
        }, SAVE_PATH)
        print(f"Saved best checkpoint at {SAVE_PATH} (Val Acc {val_acc:.3f})")
    else:
        patience += 1
        if patience >= max_patience:
            print("Early stopping")
            break

model.load_state_dict(torch.load(SAVE_PATH, map_location=device)["model_state"])
model.eval()
t_correct, t_total = 0, 0
with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        t_correct += (logits.argmax(1) == labels).sum().item()
        t_total += labels.size(0)
print(f"Test Acc: {t_correct/t_total:.3f}")
