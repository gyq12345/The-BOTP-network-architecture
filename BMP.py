import os
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
import torchvision.models as models
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

img_size = 150
batch_size = 32
lr = 2e-4
epochs = 40

tactile_dir = r"E:/gyq/chuxiu/借用数据/触觉"
output_dir = rf"E:/gyq/chuxiu/借用数据/tactile_only_v1"
os.makedirs(output_dir, exist_ok=True)

def list_subdirs(root):
    return sorted([d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))])

tactile_classes = list_subdirs(tactile_dir)
tactile_map = {c: i for i, c in enumerate(tactile_classes)}
num_tactile = len(tactile_classes)
print(f"Tactile: {num_tactile} classes")

def collect_paths(root, class_map):
    exts = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
    paths, labels = [], []
    for cname, idx in class_map.items():
        cdir = os.path.join(root, cname)
        files = [os.path.join(cdir, f) for f in os.listdir(cdir)
                 if os.path.isfile(os.path.join(cdir, f)) and f.lower().endswith(exts)]
        for fp in sorted(files):
            paths.append(fp)
            labels.append(idx)
    return np.array(paths), np.array(labels, dtype=np.int64)

t_paths, t_labels = collect_paths(tactile_dir, tactile_map)

def split_indices(labels, test_size=0.4, seed=42):
    idx_all = np.arange(len(labels))
    idx_train, idx_temp = train_test_split(idx_all, test_size=test_size, random_state=seed, stratify=labels)
    idx_val, idx_test = train_test_split(idx_temp, test_size=0.5, random_state=seed, stratify=labels[idx_temp])
    return idx_train, idx_val, idx_test

t_idx_train, t_idx_val, t_idx_test = split_indices(t_labels)

transform_t = transforms.Compose([
    transforms.Resize((img_size, img_size)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

class TactileDataset(Dataset):
    def __init__(self, paths, labels):
        self.paths, self.labels = paths, labels
    def __len__(self): return len(self.paths)
    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("L")
        w, h = img.size
        roi_h = h // 5
        img_cropped = img.crop((0, 0, w, 4 * roi_h))
        return transform_t(img_cropped), int(self.labels[idx])

t_train_loader = DataLoader(Subset(TactileDataset(t_paths, t_labels), t_idx_train), batch_size=batch_size, shuffle=True)
t_val_loader = DataLoader(Subset(TactileDataset(t_paths, t_labels), t_idx_val), batch_size=batch_size)
t_test_loader = DataLoader(Subset(TactileDataset(t_paths, t_labels), t_idx_test), batch_size=batch_size)

class TactileNet(nn.Module):
    def __init__(self, in_ch=1, embed_dim=64, num_classes=10):
        super().__init__()
        resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        resnet.conv1 = nn.Conv2d(in_ch, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.feature_extractor = nn.Sequential(*list(resnet.children())[:-1])
        self.projector = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, embed_dim),
            nn.BatchNorm1d(embed_dim),
            nn.ReLU()
        )
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        features = self.projector(self.feature_extractor(x))
        return self.classifier(features)

model = TactileNet(num_classes=num_tactile).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=lr)
criterion = nn.CrossEntropyLoss()

@torch.no_grad()
def eval_single(loader):
    model.eval()
    all_true, all_pred = [], []
    for x, y in loader:
        logits = model(x.to(device))
        all_true.extend(y.numpy())
        all_pred.extend(logits.argmax(1).cpu().numpy())
    acc = (np.array(all_true) == np.array(all_pred)).mean()
    return acc, all_true, all_pred

history = {"epoch": [], "acc": [], "loss": []}
best_score = -1

print(f"\nTraining Tactile Network... Target Output: {output_dir}")
for ep in range(1, epochs + 1):
    model.train()
    total_loss, batches = 0.0, 0

    for x, y in t_train_loader:
        optimizer.zero_grad()
        l = criterion(model(x.to(device)), y.to(device))
        l.backward()
        optimizer.step()
        total_loss += l.item()
        batches += 1

    avg_loss = total_loss / batches
    val_acc, _, _ = eval_single(t_val_loader)

    history["epoch"].append(ep)
    history["acc"].append(val_acc)
    history["loss"].append(avg_loss)

    print(f"Epoch {ep:02d}/{epochs} | Loss: {avg_loss:.4f} | Val Acc: {val_acc:.3f}")

    if val_acc > best_score:
        best_score = val_acc
        torch.save(model.state_dict(), os.path.join(output_dir, "best_tactile.pth"))

model.load_state_dict(torch.load(os.path.join(output_dir, "best_tactile.pth")))
test_acc, y_true, y_pred = eval_single(t_test_loader)
print(f"\n[Final Test Result] Tactile Acc: {test_acc:.4f}")

pd.DataFrame(history).to_excel(os.path.join(output_dir, "training_history.xlsx"), index=False)

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(history["epoch"], history["acc"], label='Val Acc', marker='o', color='blue')
plt.title('Accuracy Curve'); plt.xlabel('Epoch'); plt.legend(); plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(history["epoch"], history["loss"], label='Train Loss', marker='o', color='red')
plt.title('Loss Curve'); plt.xlabel('Epoch'); plt.legend(); plt.grid(True)
plt.tight_layout(); plt.savefig(os.path.join(output_dir, "training_curves.png"), dpi=300); plt.show()

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=tactile_classes, yticklabels=tactile_classes)
plt.title("Tactile Confusion Matrix"); plt.tight_layout()
plt.savefig(os.path.join(output_dir, "cm_tactile.png"), dpi=300); plt.show()
