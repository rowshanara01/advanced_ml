"""ছবির প্রজেক্টের শেয়ার্ড অংশ: মডেল আর প্রিপ্রসেসিং (train ও serve একই কোড ব্যবহার করে,
নাহলে production-এ ফলাফল আলাদা আসে - এটা একটা খুব সাধারণ বাগ)।"""
import torch
import torch.nn as nn
from torchvision import models, transforms


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def conv_block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.MaxPool2d(2), nn.Dropout2d(0.1),
    )


class SmallCNN(nn.Module):
    """নিজের হাতে বানানো CNN: Conv -> BatchNorm -> ReLU -> Pool, তিন স্তর, শেষে Global Avg Pool।"""
    def __init__(self, n_classes=10, in_ch=1):
        super().__init__()
        self.features = nn.Sequential(conv_block(in_ch, 32), conv_block(32, 64), conv_block(64, 128))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, n_classes))

    def forward(self, x):
        return self.head(self.features(x))


def build_model(arch, n_classes, in_ch=1, pretrained=False, freeze_backbone=False):
    if arch == "small_cnn":
        return SmallCNN(n_classes, in_ch)
    if arch == "resnet18":
        w = models.ResNet18_Weights.DEFAULT if pretrained else None
        m = models.resnet18(weights=w)
        if freeze_backbone:                      # transfer learning: শুধু শেষ স্তর শিখবে
            for p in m.parameters():
                p.requires_grad = False
        m.fc = nn.Linear(m.fc.in_features, n_classes)
        return m
    raise ValueError(arch)


def make_eval_tf(meta):
    """meta = {in_ch, resize, crop, mean, std}"""
    t = [transforms.Grayscale(meta["in_ch"]) if meta["in_ch"] == 1 else transforms.Lambda(lambda im: im.convert("RGB")),
         transforms.Resize(meta["resize"])]
    if meta.get("crop"):
        t.append(transforms.CenterCrop(meta["crop"]))
    t += [transforms.ToTensor(), transforms.Normalize(meta["mean"], meta["std"])]
    return transforms.Compose(t)
