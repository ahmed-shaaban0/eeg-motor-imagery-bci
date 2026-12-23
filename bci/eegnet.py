"""EEGNet-8,2 (Lawhern et al., 2018) with a small training loop."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class EEGNet(nn.Module):
    def __init__(self, n_channels=64, n_samples=480, n_classes=2, f1=8, d=2, kernel=80, dropout=0.25):
        super().__init__()
        f2 = f1 * d
        self.temporal = nn.Sequential(nn.Conv2d(1, f1, (1, kernel), padding="same", bias=False), nn.BatchNorm2d(f1))
        self.spatial = nn.Conv2d(f1, f2, (n_channels, 1), groups=f1, bias=False)
        self.after_spatial = nn.Sequential(nn.BatchNorm2d(f2), nn.ELU(), nn.AvgPool2d((1, 4)), nn.Dropout(dropout))
        self.separable = nn.Sequential(
            nn.Conv2d(f2, f2, (1, 16), padding="same", groups=f2, bias=False),
            nn.Conv2d(f2, f2, 1, bias=False),
            nn.BatchNorm2d(f2),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(f2 * (n_samples // 32), n_classes)

    def forward(self, x):  # x: [batch, channels, samples]
        h = self.temporal(x.unsqueeze(1))
        h = self.separable(self.after_spatial(self.spatial(h)))
        return self.classifier(h.flatten(1))

    @torch.no_grad()
    def constrain(self):
        """Max-norm constraints from the paper: 1 on spatial filters, 0.25 on the classifier."""
        self.spatial.weight.copy_(torch.renorm(self.spatial.weight, 2, 0, 1.0))
        self.classifier.weight.copy_(torch.renorm(self.classifier.weight, 2, 0, 0.25))


def standardize(x: np.ndarray) -> np.ndarray:
    """One scale per trial set, so amplitudes are comparable across subjects without mixing channels."""
    return x / x.std()


def fit_eegnet(x, y, epochs=60, batch=64, lr=1e-3, weight_decay=1e-3, seed=0, device=None) -> EEGNet:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    model = EEGNet(x.shape[1], x.shape[2]).to(device)
    xt = torch.as_tensor(x, dtype=torch.float32, device=device)
    yt = torch.as_tensor(y, dtype=torch.long, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps = epochs * max(1, len(xt) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=4 * lr, total_steps=steps)
    gen = torch.Generator().manual_seed(seed)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(xt), generator=gen).to(device)
        for i in range(max(1, len(xt) // batch)):
            idx = perm[i * batch : (i + 1) * batch]
            loss = F.cross_entropy(model(xt[idx]), yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            model.constrain()
    return model.eval()


@torch.no_grad()
def predict(model, x, batch=256):
    device = next(model.parameters()).device
    out = [
        model(torch.as_tensor(x[i : i + batch], dtype=torch.float32, device=device)).softmax(1).cpu()
        for i in range(0, len(x), batch)
    ]
    return torch.cat(out).numpy()
