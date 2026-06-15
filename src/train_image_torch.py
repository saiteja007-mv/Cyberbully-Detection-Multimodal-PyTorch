"""
PyTorch (cu128 / RTX 5070 Ti) port of the Keras VGG16 image model.

Same idea as train_text_torch.py: native-Windows TF has no GPU, so the Keras
image notebook trains on CPU. This uses torchvision VGG16 on the Blackwell GPU.

Run with the GPU interpreter (NOT anaconda):
    & "C:/Users/saite/AppData/Local/Programs/Python/Python312/python.exe" train_image_torch.py
Watch: nvidia-smi -l 2

Faithful to the original: ImageNet-pretrained VGG16, frozen feature extractor,
new head Linear(.,128)->ReLU->Linear(.,n_classes), 224x224 input. Corrected to
2-class CrossEntropy (folders bully / non_bully) + bf16 autocast.
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from torchvision.models import vgg16, VGG16_Weights
from sklearn.metrics import classification_report
import numpy as np
import os

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # src/ -> project root, so data/ & models/ resolve
BATCH = 16          # 12 GB VRAM: VGG16 @224 is heavy, keep batch small
EPOCHS = 5
TRAIN_DIR, TEST_DIR = "data/images_dataset/train", "data/images_dataset/test"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[device] {device} "
      f"({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")
assert device.type == "cuda", "GPU not visible -- wrong interpreter/kernel (see CLAUDE.md)."

# ImageNet normalisation (required for pretrained VGG16)
tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

full_train = datasets.ImageFolder(TRAIN_DIR, transform=tf)
test_ds = datasets.ImageFolder(TEST_DIR, transform=tf)
classes = full_train.classes                      # ['bully', 'non_bully']
n_val = int(0.2 * len(full_train))
train_ds, val_ds = random_split(full_train, [len(full_train) - n_val, n_val],
                                generator=torch.Generator().manual_seed(42))

dl_tr = DataLoader(train_ds, batch_size=BATCH, shuffle=True, num_workers=0)
dl_val = DataLoader(val_ds, batch_size=BATCH, num_workers=0)
dl_te = DataLoader(test_ds, batch_size=BATCH, num_workers=0)

model = vgg16(weights=VGG16_Weights.IMAGENET1K_V1)
for p in model.features.parameters():             # freeze conv base
    p.requires_grad = False
model.classifier = nn.Sequential(                 # new trainable head
    nn.Linear(512 * 7 * 7, 128), nn.ReLU(), nn.Dropout(0.5),
    nn.Linear(128, len(classes)),
)
model = model.to(device)

opt = torch.optim.Adam(model.classifier.parameters())
crit = nn.CrossEntropyLoss()

def evaluate(dl):
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for xb, yb in dl:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(xb.to(device)).argmax(1)
            ys.append(yb.numpy()); ps.append(pred.cpu().numpy())
    return np.concatenate(ys), np.concatenate(ps)

for ep in range(1, EPOCHS + 1):
    model.train()
    tot = 0.0
    for xb, yb in dl_tr:
        xb, yb = xb.to(device), yb.to(device)
        opt.zero_grad()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = crit(model(xb), yb)
        loss.backward()
        opt.step()
        tot += loss.item() * len(xb)
    ys, ps = evaluate(dl_val)
    print(f"epoch {ep}/{EPOCHS}  loss {tot/len(train_ds):.4f}  val_acc {(ys==ps).mean():.4f}")

ys, ps = evaluate(dl_te)
print(classification_report(ys, ps, target_names=classes, digits=3))

torch.save({"state_dict": model.state_dict(), "classes": classes},
           "models/image_vgg16_torch.pt")
print("[saved] models/image_vgg16_torch.pt")
