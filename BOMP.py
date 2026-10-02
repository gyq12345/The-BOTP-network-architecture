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
from sklearn.metrics import confusion_matrix, classification_report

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
num_workers = 0

tactile_dir = r"E:/gyq/chuxiu/借用数据/触觉"
olfactory_dir = r"E:/gyq/chuxiu/借用数据/嗅觉"
output_dir = rf"E:/gyq/chuxiu/借用数据/dual_hybrid_v6_final"
os.makedirs(output_dir, exist_ok=True)

def list_subdirs(root):
    return sorted([d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))])

tactile_classes = list_subdirs(tactile_dir)
olfactory_classes = list_subdirs(olfactory_dir)

tactile_map = {c: i for i, c in enumerate(tactile_classes)}
olf_map = {c: i for i, c in enumerate(olfactory_classes)}

num_tactile = len(tactile_classes)
num_olf = len(olfactory_classes)

print(f"Tactile: {num_tactile} classes | Olfactory: {num_olf} classes")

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
o_paths, o_labels = collect_paths(olfactory_dir, olf_map)

def split_indices(labels, test_size=0.4, seed=42):
    idx_all = np.arange(len(labels))
    idx_train, idx_temp = train_test_split(idx_all, test_size=test_size, random_state=seed, stratify=labels)
    idx_val, idx_test = train_test_split(idx_temp, test_size=0.5, random_state=seed, stratify=labels[idx_temp])
    return idx_train, idx_val, idx_test

t_idx_train, t_idx_val, t_idx_test = split_indices(t_labels)
o_idx_train, o_idx_val, o_idx_test = split_indices(o_labels)

transform_t = transforms.Compose([
    transforms.Resize((img_size, img_size)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

transform_o = transforms.Compose([
    transforms.Resize((img_size, img_size)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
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

class OlfactoryDataset(Dataset):
    def __init__(self, paths, labels):
        self.paths, self.labels = paths, labels

    def __len__(self): return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        return transform_o(img), int(self.labels[idx])

t_train_loader = DataLoader(Subset(TactileDataset(t_paths, t_labels), t_idx_train), batch_size=batch_size, shuffle=True)
t_val_loader = DataLoader(Subset(TactileDataset(t_paths, t_labels), t_idx_val), batch_size=batch_size)
t_test_loader = DataLoader(Subset(TactileDataset(t_paths, t_labels), t_idx_test), batch_size=batch_size)

o_train_loader = DataLoader(Subset(OlfactoryDataset(o_paths, o_labels), o_idx_train), batch_size=batch_size, shuffle=True)
o_val_loader = DataLoader(Subset(OlfactoryDataset(o_paths, o_labels), o_idx_val), batch_size=batch_size)
o_test_loader = DataLoader(Subset(OlfactoryDataset(o_paths, o_labels), o_idx_test), batch_size=batch_size)

class ResNetEncoder(nn.Module):
    def __init__(self, in_ch=1, embed_dim=64):
        super().__init__()
        resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        if in_ch != 3:
            resnet.conv1 = nn.Conv2d(in_ch, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.feature_extractor = nn.Sequential(*list(resnet.children())[:-1])
        self.projector = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, embed_dim),
            nn.BatchNorm1d(embed_dim),
            nn.ReLU()
        )

    def forward(self, x):
        x = self.feature_extractor(x)
        return self.projector(x)

class ViTEncoder(nn.Module):
    def __init__(self, in_ch=3, img_size=150, patch_size=15, embed_dim=64, depth=3, heads=4):
        super().__init__()
        self.patch_size = patch_size
        self.n_patches = (img_size // patch_size) ** 2
        self.patch_embed = nn.Conv2d(in_ch, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.pos_embedding = nn.Parameter(torch.zeros(1, self.n_patches, embed_dim))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=heads, dim_feedforward=embed_dim * 2,
            dropout=0.1, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        x = self.patch_embed(x).flatten(2).transpose(1, 2)
        x = x + self.pos_embedding
        x = self.transformer(x)
        return self.norm(x).mean(dim=1)

class HybridMultiTaskNet(nn.Module):
    def __init__(self, num_t, num_o):
        super().__init__()
        self.enc_t = ResNetEncoder(in_ch=1, embed_dim=64)
        self.enc_o = ViTEncoder(in_ch=3, embed_dim=64)
        self.fusion = nn.Sequential(
            nn.Linear(64 + 64, 128), nn.LayerNorm(128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU()
        )
        self.head_t = nn.Linear(64, num_t)
        self.head_o = nn.Linear(64, num_o)

    def forward_t_only(self, xt):
        ft = self.enc_t(xt)
        z = self.fusion(torch.cat([ft, torch.zeros_like(ft)], dim=1))
        return self.head_t(z)

    def forward_o_only(self, xo):
        fo = self.enc_o(xo)
        z = self.fusion(torch.cat([torch.zeros_like(fo), fo], dim=1))
        return self.head_o(z)

model = HybridMultiTaskNet(num_tactile, num_olf).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=lr)
criterion = nn.CrossEntropyLoss()

@torch.no_grad()
def eval_single(loader, mode="tactile"):
    model.eval()
    all_true, all_pred = [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model.forward_t_only(x) if mode == "tactile" else model.forward_o_only(x)
        all_true.extend(y.cpu().numpy())
        all_pred.extend(logits.argmax(1).cpu().numpy())
    acc = (np.array(all_true) == np.array(all_pred)).mean()
    return acc, all_true, all_pred

history = {"epoch": [], "t_acc": [], "o_acc": [], "t_loss": [], "o_loss": []}
best_score = -1

print(f"\nTraining Version with Loss Tracker... Target Output: {output_dir}")
for ep in range(1, epochs + 1):
    model.train()

    total_t_loss, t_batches = 0.0, 0
    total_o_loss, o_batches = 0.0, 0

    for xt, yt in t_train_loader:
        optimizer.zero_grad()
        l = criterion(model.forward_t_only(xt.to(device)), yt.to(device))
        l.backward()
        optimizer.step()
        total_t_loss += l.item()
        t_batches += 1

    for xo, yo in o_train_loader:
        optimizer.zero_grad()
        l = criterion(model.forward_o_only(xo.to(device)), yo.to(device))
        l.backward()
        optimizer.step()
        total_o_loss += l.item()
        o_batches += 1

    avg_t_loss = total_t_loss / t_batches if t_batches > 0 else 0
    avg_o_loss = total_o_loss / o_batches if o_batches > 0 else 0

    t_val_acc, _, _ = eval_single(t_val_loader, "tactile")
    o_val_acc, _, _ = eval_single(o_val_loader, "olf")

    score = (t_val_acc + o_val_acc) / 2

    history["epoch"].append(ep)
    history["t_acc"].append(t_val_acc)
    history["o_acc"].append(o_val_acc)
    history["t_loss"].append(avg_t_loss)
    history["o_loss"].append(avg_o_loss)

    print(f"Epoch {ep:02d}/{epochs} | T-Loss: {avg_t_loss:.4f} | O-Loss: {avg_o_loss:.4f} | T-Acc: {t_val_acc:.3f} | O-Acc: {o_val_acc:.3f}")

    if score > best_score:
        best_score = score
        torch.save(model.state_dict(), os.path.join(output_dir, "best_hybrid_final.pth"))

model.load_state_dict(torch.load(os.path.join(output_dir, "best_hybrid_final.pth")))
t_test_acc, y_t, p_t = eval_single(t_test_loader, "tactile")
o_test_acc, y_o, p_o = eval_single(o_test_loader, "olf")

print(f"\n[Final Test Result] Tactile: {t_test_acc:.4f} | Olfactory: {o_test_acc:.4f}")

history_df = pd.DataFrame(history)
history_df.to_excel(os.path.join(output_dir, "training_history_final.xlsx"), index=False)

plt.figure(figsize=(10, 6))
plt.plot(history["epoch"], history["t_acc"], label='Tactile Acc (Val)', marker='o', markersize=3, color='blue')
plt.plot(history["epoch"], history["o_acc"], label='Olfactory Acc (Val)', marker='x', markersize=3, color='green')
plt.title('Training Accuracy Curve')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "accuracy_curve.png"), dpi=300)
plt.show()

plt.figure(figsize=(10, 6))
plt.plot(history["epoch"], history["t_loss"], label='Tactile Loss (Train)', marker='o', markersize=3, color='blue')
plt.plot(history["epoch"], history["o_loss"], label='Olfactory Loss (Train)', marker='x', markersize=3, color='green')
plt.title('Training Loss Curve')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "loss_curve.png"), dpi=300)
plt.show()

def save_cm(y_true, y_pred, classes, name):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues" if name == "Tactile" else "Greens", xticklabels=classes, yticklabels=classes)
    plt.title(f"{name} Confusion Matrix")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"cm_{name.lower()}.png"), dpi=300)
    plt.show()

save_cm(y_t, p_t, tactile_classes, "Tactile")
save_cm(y_o, p_o, olfactory_classes, "Olfactory")
