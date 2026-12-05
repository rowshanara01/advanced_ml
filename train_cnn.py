"""
ছবির Deep Learning: CNN + Transfer Learning (PyTorch)

১) Fashion-MNIST (নিজের CNN, ইন্টারনেট থেকে ডেটা নামবে):
     python train_cnn.py --epochs 12
২) নিজের ছবির ফোল্ডার (ResNet18 transfer learning):
     python train_cnn.py --data-dir my_images --arch resnet18 --pretrained --epochs 8
   my_images/ এর ভেতরে প্রতিটা ক্লাসের আলাদা ফোল্ডার: my_images/cat/*.jpg, my_images/dog/*.jpg ...
"""
import argparse, json, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import get_device, build_model

p = argparse.ArgumentParser()
p.add_argument("--data-dir", default=None)
p.add_argument("--arch", default="small_cnn", choices=["small_cnn", "resnet18"])
p.add_argument("--pretrained", action="store_true")
p.add_argument("--freeze-backbone", action="store_true")
p.add_argument("--epochs", type=int, default=12)
p.add_argument("--batch-size", type=int, default=128)
p.add_argument("--lr", type=float, default=2e-3)
p.add_argument("--patience", type=int, default=4, help="early stopping")
p.add_argument("--out", default="outputs/cnn")
args = p.parse_args()

torch.manual_seed(42); np.random.seed(42)
device = get_device()
use_amp = device.type == "cuda"            # mixed precision: GPU-তে দ্রুত ও কম মেমোরি
print("device:", device)
Path(args.out).mkdir(parents=True, exist_ok=True)


# ---------------- ডেটা ----------------
def split_indices(n, val=0.1, test=0.1):
    idx = np.random.permutation(n)
    nv, nt = int(n * val), int(n * test)
    return idx[nv + nt:], idx[:nv], idx[nv:nv + nt]


if args.data_dir is None:                               # Fashion-MNIST
    meta = dict(in_ch=1, resize=28, crop=None, mean=(0.2860,), std=(0.3530,))
    train_tf = transforms.Compose([transforms.RandomHorizontalFlip(), transforms.RandomCrop(28, padding=2),
                                   transforms.ToTensor(), transforms.Normalize(meta["mean"], meta["std"])])
    eval_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(meta["mean"], meta["std"])])
    full_train = datasets.FashionMNIST("data", train=True, download=True, transform=train_tf)
    full_eval = datasets.FashionMNIST("data", train=True, download=True, transform=eval_tf)
    test_ds = datasets.FashionMNIST("data", train=False, download=True, transform=eval_tf)
    tr_i, va_i, _ = split_indices(len(full_train), 0.1, 0.0)
    train_ds, val_ds = Subset(full_train, tr_i), Subset(full_eval, va_i)
    classes = full_train.classes
else:                                                   # নিজের ফোল্ডার
    meta = dict(in_ch=3, resize=256, crop=224, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    train_tf = transforms.Compose([transforms.RandomResizedCrop(224), transforms.RandomHorizontalFlip(),
                                   transforms.ColorJitter(0.2, 0.2, 0.2), transforms.ToTensor(),
                                   transforms.Normalize(meta["mean"], meta["std"])])
    eval_tf = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
                                  transforms.Normalize(meta["mean"], meta["std"])])
    full_train = datasets.ImageFolder(args.data_dir, transform=train_tf)
    full_eval = datasets.ImageFolder(args.data_dir, transform=eval_tf)
    tr_i, va_i, te_i = split_indices(len(full_train))
    train_ds, val_ds, test_ds = Subset(full_train, tr_i), Subset(full_eval, va_i), Subset(full_eval, te_i)
    classes = full_train.classes

nw = 2
train_dl = DataLoader(train_ds, args.batch_size, shuffle=True, num_workers=nw, pin_memory=use_amp)
val_dl = DataLoader(val_ds, args.batch_size, num_workers=nw)
test_dl = DataLoader(test_ds, args.batch_size, num_workers=nw)
print(f"classes={classes}  train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}")

# ---------------- মডেল ----------------
model = build_model(args.arch, len(classes), meta["in_ch"], args.pretrained, args.freeze_backbone).to(device)
params = [q for q in model.parameters() if q.requires_grad]
opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, epochs=args.epochs, steps_per_epoch=len(train_dl))
crit = nn.CrossEntropyLoss(label_smoothing=0.1)
scaler = torch.cuda.amp.GradScaler(enabled=use_amp)


def run_epoch(dl, train):
    model.train(train)
    tot_loss = correct = n = 0
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for x, y in dl:
            x, y = x.to(device), y.to(device)
            with torch.autocast(device_type="cuda" if use_amp else "cpu", enabled=use_amp):
                out = model(x)
                loss = crit(out, y)
            if train:
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(params, 1.0)       # gradient clipping: ওজন বিস্ফোরণ ঠেকায়
                scaler.step(opt); scaler.update(); sched.step()
            tot_loss += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            n += len(y)
    return tot_loss / n, correct / n


# ---------------- ট্রেনিং লুপ + early stopping ----------------
hist, best, bad = [], 0.0, 0
for ep in range(1, args.epochs + 1):
    t0 = time.time()
    tl, ta = run_epoch(train_dl, True)
    vl, va = run_epoch(val_dl, False)
    hist.append((tl, vl, ta, va))
    print(f"epoch {ep:02d}  train loss {tl:.3f} acc {ta:.3f} | val loss {vl:.3f} acc {va:.3f} | {time.time()-t0:.0f}s")
    if va > best:
        best, bad = va, 0
        torch.save({"arch": args.arch, "classes": classes, "meta": meta, "state_dict": model.state_dict()},
                   f"{args.out}/model.pt")
    else:
        bad += 1
        if bad >= args.patience:
            print("early stopping: val আর ভালো হচ্ছে না"); break

# ---------------- চূড়ান্ত পরীক্ষা (test সেট শুধু একবার) ----------------
ckpt = torch.load(f"{args.out}/model.pt", map_location=device)
model.load_state_dict(ckpt["state_dict"]); model.eval()
ys, ps = [], []
with torch.no_grad():
    for x, y in test_dl:
        ps += model(x.to(device)).argmax(1).cpu().tolist(); ys += y.tolist()
print("\nTEST রিপোর্ট:\n", classification_report(ys, ps, target_names=classes, digits=3))

fig, ax = plt.subplots(1, 2, figsize=(13, 5))
h = np.array(hist)
ax[0].plot(h[:, 0], label="train loss"); ax[0].plot(h[:, 1], label="val loss"); ax[0].legend(); ax[0].set_title("Loss")
cm = confusion_matrix(ys, ps)
ax[1].imshow(cm, cmap="Blues"); ax[1].set_title("Confusion matrix")
ax[1].set_xticks(range(len(classes))); ax[1].set_xticklabels(classes, rotation=90, fontsize=7)
ax[1].set_yticks(range(len(classes))); ax[1].set_yticklabels(classes, fontsize=7)
plt.tight_layout(); plt.savefig(f"{args.out}/report.png", dpi=110)
print("সেভ হয়েছে:", f"{args.out}/model.pt, report.png")
