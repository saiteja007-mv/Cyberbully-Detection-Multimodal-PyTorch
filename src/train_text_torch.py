"""
PyTorch (cu128 / RTX 5070 Ti) port of the Keras BiLSTM text model.

Why this exists: TensorFlow >= 2.11 has NO GPU on native Windows, so the Keras
notebooks train CPU-only on host BOBBY. This reproduces the same architecture in
PyTorch, which DOES use the Blackwell GPU via the bundled cu128 runtime.

Run with the GPU interpreter (NOT anaconda):
    & "C:/Users/saite/AppData/Local/Programs/Python/Python312/python.exe" train_text_torch.py
Watch utilisation in another terminal: nvidia-smi -l 2

Faithful to the original where it matters (same preprocessing, vocab=2000,
maxlen=100, Embedding(2000,64) -> BiLSTM(64) -> Dropout -> Dense(64) -> 6 out),
but uses CrossEntropyLoss (correct multi-class) instead of the original
sigmoid + binary_crossentropy, and bf16 autocast (Blackwell-friendly).
"""
import json
import re
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

import os
import nltk
nltk.download("stopwords", quiet=True)

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # src/ -> project root, so data/ & models/ resolve
CSV = "data/twitter.csv"
NUM_WORDS = 2000          # vocab cap, matches Keras Tokenizer(num_words=2000)
MAXLEN = 100
EMBED = 64
HIDDEN = 64
BATCH = 64
EPOCHS = 5
PAD, OOV = 0, 1           # reserved indices

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[device] {device} "
      f"({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")
assert device.type == "cuda", "GPU not visible -- wrong interpreter/kernel (see CLAUDE.md)."

# ---- preprocessing (identical regex pipeline to Algorithm.txt) ----
stop = set(w.lower() for w in nltk.corpus.stopwords.words("english")) \
       | {chr(i) for i in range(97, 123)}

def clean(text: str) -> str:
    t = re.sub(r"http\S+", "", str(text).lower())
    t = re.sub(r"\s+", " ", t)
    t = re.sub(r"\n", "", t)
    t = re.sub(r"[^9A-Za-z ]", "", t)
    return " ".join(w for w in t.split(" ") if w and w not in stop)

import pandas as pd
df = pd.read_csv(CSV)
texts = df["tweet_text"].apply(clean).tolist()
labels = sorted(df["cyberbullying_type"].unique())          # 6 classes, stable order
label2id = {l: i for i, l in enumerate(labels)}
y = np.array([label2id[c] for c in df["cyberbullying_type"]], dtype=np.int64)  # int64: Windows np defaults to int32, CE needs Long

# ---- vocab: top (NUM_WORDS-2) tokens by frequency, like Keras ----
freq = Counter(w for s in texts for w in s.split())
vocab = {w: i + 2 for i, (w, _) in enumerate(freq.most_common(NUM_WORDS - 2))}

def encode(s: str):
    ids = [vocab.get(w, OOV) for w in s.split()][:MAXLEN]
    return ids + [PAD] * (MAXLEN - len(ids))           # post-pad / post-truncate

X = np.array([encode(s) for s in texts], dtype=np.int64)

# 60 / 20 / 20 train / val / test
X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.4, random_state=42, stratify=y)
X_val, X_te, y_val, y_te = train_test_split(X_tmp, y_tmp, test_size=0.5, random_state=42, stratify=y_tmp)

def loader(Xs, ys, shuffle):
    ds = TensorDataset(torch.from_numpy(Xs), torch.from_numpy(ys))
    return DataLoader(ds, batch_size=BATCH, shuffle=shuffle, drop_last=False)

dl_tr, dl_val, dl_te = loader(X_tr, y_tr, True), loader(X_val, y_val, False), loader(X_te, y_te, False)

class BiLSTM(nn.Module):
    def __init__(self, vocab_size, n_classes):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, EMBED, padding_idx=PAD)
        self.lstm = nn.LSTM(EMBED, HIDDEN, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(0.2)
        self.fc1 = nn.Linear(HIDDEN * 2, 64)
        self.fc2 = nn.Linear(64, n_classes)

    def forward(self, x):
        x = self.emb(x)
        _, (h, _) = self.lstm(x)                       # h: [2, B, HIDDEN]
        h = torch.cat([h[0], h[1]], dim=1)             # concat both directions
        h = self.drop(torch.relu(self.fc1(h)))
        return self.fc2(h)

model = BiLSTM(NUM_WORDS, len(labels)).to(device)
opt = torch.optim.Adam(model.parameters())
crit = nn.CrossEntropyLoss()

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
    # val acc
    model.eval()
    correct = n = 0
    with torch.no_grad():
        for xb, yb in dl_val:
            xb, yb = xb.to(device), yb.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(xb).argmax(1)
            correct += (pred == yb).sum().item(); n += len(yb)
    print(f"epoch {ep}/{EPOCHS}  loss {tot/len(X_tr):.4f}  val_acc {correct/n:.4f}")

# ---- test report ----
model.eval()
preds = []
with torch.no_grad():
    for xb, _ in dl_te:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            preds.append(model(xb.to(device)).argmax(1).cpu().numpy())
preds = np.concatenate(preds)
print(classification_report(y_te, preds, target_names=labels, digits=3))

torch.save(model.state_dict(), "models/text_bilstm_torch.pt")
with open("models/vocab_torch.json", "w", encoding="utf-8") as f:
    json.dump({"vocab": vocab, "labels": labels, "maxlen": MAXLEN,
               "num_words": NUM_WORDS, "pad": PAD, "oov": OOV}, f)
print("[saved] models/text_bilstm_torch.pt + models/vocab_torch.json")
