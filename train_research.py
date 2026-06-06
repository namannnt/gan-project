#!/usr/bin/env python3
"""
Research-grade training:
- CTGAN baseline with target (300 epochs)
- DP-GAN 4 noise levels with target (300 epochs, deeper arch)
"""
import sys, os
sys.path.insert(0, os.getcwd())
os.environ["PYTHONIOENCODING"] = "utf-8"

import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import joblib
from ctgan import CTGAN
from opacus import PrivacyEngine
from opacus.validators import ModuleValidator
from torch.utils.data import DataLoader, TensorDataset
from dp.dp_gan import Generator, Discriminator
from datetime import datetime

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# Load data with target
X_train  = pd.read_csv("data/processed_scaled/X_train_scaled.csv")
y_train  = pd.read_csv("data/processed_scaled/y_train.csv")
train_df = X_train.copy()
train_df["target"] = y_train.values
cols   = train_df.columns.tolist()
n_feat = len(cols)
N      = 68638

print(f"Training data: {train_df.shape}")

# ── 1. CTGAN Baseline ──────────────────────────────────────────────────────
print("\n" + "="*60)
print("CTGAN BASELINE (300 epochs, with target)")
print("="*60)
ctgan = CTGAN(epochs=300, batch_size=500, pac=10, verbose=True)
ctgan.fit(train_df)
syn_base = ctgan.sample(N)
syn_base.to_csv("data/synthetic/synthetic_baseline.csv", index=False)
joblib.dump(ctgan, "models/saved/ctgan_baseline.pkl")
print(f"Saved: synthetic_baseline.csv  shape={syn_base.shape}")


# ── 2. DP-GAN with target ──────────────────────────────────────────────────
def train_dpgan(noise, epochs=300, batch_size=512, latent=128, max_grad=1.0):
    print(f"\n{'='*60}")
    print(f"DP-GAN sigma={noise} | epochs={epochs}")
    print(f"{'='*60}")

    data_t  = torch.tensor(train_df.values.astype("float32"))
    dataset = TensorDataset(data_t)
    loader  = DataLoader(dataset, batch_size=batch_size,
                         shuffle=True, drop_last=True)

    G = Generator(latent, n_feat).to(device)
    D = Discriminator(n_feat).to(device)
    D = ModuleValidator.fix(D)

    opt_G = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
    opt_D = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))
    sched = torch.optim.lr_scheduler.StepLR(opt_G, step_size=100, gamma=0.5)

    pe = PrivacyEngine()
    D, opt_D, loader = pe.make_private(
        module=D, optimizer=opt_D, data_loader=loader,
        noise_multiplier=noise, max_grad_norm=max_grad,
        poisson_sampling=False,
    )

    loss_fn = nn.BCELoss()
    start   = datetime.now()

    for epoch in range(1, epochs + 1):
        for (rb,) in loader:
            rb = rb.to(device); bs = rb.size(0)
            rl = torch.ones(bs, 1).to(device)
            fl = torch.zeros(bs, 1).to(device)

            opt_D.zero_grad()
            with torch.no_grad():
                z = torch.randn(bs, latent).to(device)
            fake = G(torch.randn(bs, latent).to(device))
            ld = loss_fn(D(rb), rl) + loss_fn(D(fake.detach()), fl)
            ld.backward(); opt_D.step()

            opt_G.zero_grad()
            lg = loss_fn(D(G(torch.randn(bs, latent).to(device))), rl)
            lg.backward(); opt_G.step()

        sched.step()

        if epoch % 50 == 0:
            eps = pe.get_epsilon(1e-5)
            print(f"  Epoch {epoch}/{epochs} | D:{ld.item():.4f} "
                  f"G:{lg.item():.4f} | eps={eps:.4f} | {datetime.now()-start}")

    eps = pe.get_epsilon(1e-5)

    # Generate
    G.eval()
    parts = []
    with torch.no_grad():
        for i in range(0, N, 10000):
            n = min(10000, N - i)
            parts.append(G(torch.randn(n, latent).to(device)).cpu().numpy())
    syn = np.concatenate(parts)
    df  = pd.DataFrame(syn, columns=cols)

    # Binarize target
    t = df["target"]
    df["target"] = ((t - t.min()) / (t.max() - t.min() + 1e-8) > 0.5).astype(int)

    tag = str(noise).replace(".", "_")
    df.to_csv(f"data/synthetic/synthetic_dp_{tag}.csv", index=False)
    torch.save(G.state_dict(), f"models/saved/dpgan_noise_{tag}.pt")
    print(f"  Saved: synthetic_dp_{tag}.csv | eps={eps:.4f} | shape={df.shape}")
    return eps


results = []
for noise in [0.5, 1.0, 2.0, 5.0]:
    try:
        eps = train_dpgan(noise)
        results.append((noise, eps, "OK"))
    except Exception as e:
        print(f"  ERROR sigma={noise}: {e}")
        results.append((noise, None, str(e)))

print("\n" + "="*60)
print("TRAINING COMPLETE")
print("="*60)
print(f"\n  {'Noise':<8} {'Epsilon':<12} Status")
for noise, eps, status in results:
    eps_s = f"{eps:.4f}" if eps else "N/A"
    print(f"  {noise:<8} {eps_s:<12} {status}")
print()
