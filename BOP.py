import os
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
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

olfactory_dir = r"E:/gyq/chuxiu/借用数据/嗅觉"
output_dir = rf"E:/gyq/chuxiu/借用数据/olfactory_only_v1"
os.makedirs(output_dir, exist_ok=True)

def list_subdirs(root):
    return sorted([d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))])

olfactory_classes = list_subdirs(olfactory_dir)
olf_map = {c: i for i, c in enumerate(olfactory_classes)}
num_olf = len(olfactory_classes)
print(f"Olfactory: {num_olf} classes")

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

o_paths, o_labels = collect_paths(olfactory_dir, olf_map)

def split_indices(labels, test_size=0.4, seed=42):
    idx_all = np.arange(len(labels))
    idx_train, idx_temp = train_test_split(idx_all, test_size=test_size, random_state=seed, stratify=labels)
    idx_val, idx_test = train_test_split(idx_temp, test_size=0.5, random_state=seed, stratify=labels[idx_temp])
    return idx_train, idx_val, idx_test

o_idx_train, o_idx_val, o_idx_test = split_indices(o_labels)

transform_o = transforms.Compose([
    transforms.Resize((img_size, img_size)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

class OlfactoryDataset(Dataset):
    def __init__(self, paths, labels):
        self.paths, self.labels = paths, labels
    def __len__(self): return len(self.paths)
    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        return transform_o(img), int(self.labels[idx])

o_train_loader = DataLoader(Subset(OlfactoryDataset(o_paths, o_labels), o_idx_train), batch_size=batch_size, shuffle=True)
o_val_loader = DataLoader(Subset(OlfactoryDataset(o_paths, o_labels), o_idx_val), batch_size=batch_size)
o_test_loader = DataLoader(Subset(OlfactoryDataset(o_paths, o_labels), o_idx_test), batch_size=batch_size)

class OlfactoryNet(nn.Module):
    def __init__(self, in_ch=3, img_size=150, patch_size=15, embed_dim=64, depth=3, heads=4, num_classes=10):
        super().__init__()
        self.n_patches = (img_size // patch_size) ** 2
        self.patch_embed = nn.Conv2d(in_ch, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.pos_embedding = nn.Parameter(torch.zeros(1, self.n_patches, embed_dim))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=heads, dim_feedforward=embed_dim * 2,
            dropout=0.1, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.norm = nn.LayerNorm(embed_dim)
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        x = self.patch_embed(x).flatten(2).transpose(1, 2)
        x = x + self.pos_embedding
        x = self.transformer(x)
        features = self.norm(x).mean(dim=1)
        return self.classifier(features)

model = OlfactoryNet(num_classes=num_olf).to(device)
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

print(f"\nTraining Olfactory Network... Target Output: {output_dir}")
for ep in range(1, epochs + 1):
    model.train()
    total_loss, batches = 0.0, 0

    for x, y in o_train_loader:
        optimizer.zero_grad()
        l = criterion(model(x.to(device)), y.to(device))
        l.backward()
        optimizer.step()
        total_loss += l.item()
        batches += 1

    avg_loss = total_loss / batches
    val_acc, _, _ = eval_single(o_val_loader)

    history["epoch"].append(ep)
    history["acc"].append(val_acc)
    history["loss"].append(avg_loss)

    print(f"Epoch {ep:02d}/{epochs} | Loss: {avg_loss:.4f} | Val Acc: {val_acc:.3f}")

    if val_acc > best_score:
        best_score = val_acc
        torch.save(model.state_dict(), os.path.join(output_dir, "best_olfactory.pth"))

model.load_state_dict(torch.load(os.path.join(output_dir, "best_olfactory.pth")))
test_acc, y_true, y_pred = eval_single(o_test_loader)
print(f"\n[Final Test Result] Olfactory Acc: {test_acc:.4f}")

pd.DataFrame(history).to_excel(os.path.join(output_dir, "training_history.xlsx"), index=False)

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(history["epoch"], history["acc"], label='Val Acc', marker='x', color='green')
plt.title('Accuracy Curve'); plt.xlabel('Epoch'); plt.legend(); plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(history["epoch"], history["loss"], label='Train Loss', marker='x', color='orange')
plt.title('Loss Curve'); plt.xlabel('Epoch'); plt.legend(); plt.grid(True)
plt.tight_layout(); plt.savefig(os.path.join(output_dir, "training_curves.png"), dpi=300); plt.show()

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", xticklabels=olfactory_classes, yticklabels=olfactory_classes)
plt.title("Olfactory Confusion Matrix"); plt.tight_layout()
plt.savefig(os.path.join(output_dir, "cm_olfactory.png"), dpi=300); plt.show()