"""
DP-GAN: PyTorch GAN + Opacus DP-SGD
Research-grade implementation:
- Deeper architecture
- Learning rate scheduling
- DP applied to Discriminator only (correct approach)
- GPU support
"""
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import os
from opacus import PrivacyEngine
from opacus.validators import ModuleValidator
from torch.utils.data import DataLoader, TensorDataset
from datetime import datetime


class Generator(nn.Module):
    def __init__(self, latent_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.1),
            nn.Linear(256, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, output_dim),
        )

    def forward(self, z):
        return self.net(z)


class Discriminator(nn.Module):
    """No BatchNorm — Opacus requirement for per-sample gradients."""
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(256, 256),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x)


class DPGAN:

    def __init__(self, noise_multiplier=1.0, epochs=300,
                 batch_size=512, latent_dim=128, max_grad_norm=1.0):

        self.data_path   = "data/processed_scaled/X_train_scaled.csv"
        self.output_path = "data/synthetic"
        self.model_path  = "models/saved"
        os.makedirs(self.output_path, exist_ok=True)
        os.makedirs(self.model_path,  exist_ok=True)

        self.noise_multiplier = noise_multiplier
        self.epochs           = epochs
        self.batch_size       = batch_size
        self.latent_dim       = latent_dim
        self.max_grad_norm    = max_grad_norm

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.G      = None
        self.cols   = None
        self.epsilon = None

    def load_data(self):
        df   = pd.read_csv(self.data_path)
        data = torch.tensor(df.values, dtype=torch.float32)
        return df.columns.tolist(), data

    def train(self):
        cols, data = self.load_data()
        self.cols  = cols
        n_feat     = data.shape[1]

        print(f"  Samples : {data.shape[0]} | Features: {n_feat}")
        print(f"  Device  : {self.device}")
        print(f"  Noise σ : {self.noise_multiplier} | Epochs: {self.epochs}\n")

        G = Generator(self.latent_dim, n_feat).to(self.device)
        D = Discriminator(n_feat).to(self.device)
        D = ModuleValidator.fix(D)

        opt_G = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
        opt_D = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))

        sched_G = torch.optim.lr_scheduler.StepLR(opt_G, step_size=100, gamma=0.5)

        dataset = TensorDataset(data)
        loader  = DataLoader(dataset, batch_size=self.batch_size,
                             shuffle=True, drop_last=True)

        pe = PrivacyEngine()
        D, opt_D, loader = pe.make_private(
            module=D, optimizer=opt_D, data_loader=loader,
            noise_multiplier=self.noise_multiplier,
            max_grad_norm=self.max_grad_norm,
            poisson_sampling=False,
        )

        loss_fn = nn.BCELoss()
        start   = datetime.now()

        for epoch in range(1, self.epochs + 1):
            for (rb,) in loader:
                rb = rb.to(self.device)
                bs = rb.size(0)
                rl = torch.ones(bs, 1).to(self.device)
                fl = torch.zeros(bs, 1).to(self.device)

                # Discriminator (DP-SGD)
                opt_D.zero_grad()
                with torch.no_grad():
                    z    = torch.randn(bs, self.latent_dim).to(self.device)
                    fake = G(z)
                loss_D = loss_fn(D(rb), rl) + loss_fn(D(fake.detach()), fl)
                loss_D.backward()
                opt_D.step()

                # Generator
                opt_G.zero_grad()
                z      = torch.randn(bs, self.latent_dim).to(self.device)
                loss_G = loss_fn(D(G(z)), rl)
                loss_G.backward()
                opt_G.step()

            sched_G.step()

            if epoch % 50 == 0:
                eps = pe.get_epsilon(1e-5)
                print(f"  Epoch {epoch:3d}/{self.epochs} | "
                      f"D:{loss_D.item():.4f} G:{loss_G.item():.4f} | "
                      f"ε={eps:.4f} | {datetime.now()-start}")

        self.epsilon = pe.get_epsilon(1e-5)
        self.G       = G

        tag = str(self.noise_multiplier).replace(".", "_")
        torch.save(G.state_dict(), f"{self.model_path}/dpgan_noise_{tag}.pt")
        print(f"\n  Done | ε={self.epsilon:.4f} | model saved")
        return self.epsilon

    def generate(self, n_samples=68638):
        assert self.G is not None
        self.G.eval()
        # Generate in batches to avoid OOM
        batch = 10000
        parts = []
        with torch.no_grad():
            for i in range(0, n_samples, batch):
                n = min(batch, n_samples - i)
                z = torch.randn(n, self.latent_dim).to(self.device)
                parts.append(self.G(z).cpu().numpy())
        syn = np.concatenate(parts)
        df  = pd.DataFrame(syn, columns=self.cols)
        tag = str(self.noise_multiplier).replace(".", "_")
        out = f"{self.output_path}/synthetic_dp_{tag}.csv"
        df.to_csv(out, index=False)
        print(f"  Saved: {out}  shape={df.shape}")
        return df
