#!/usr/bin/env python3
"""PHASE 4: DP-GAN Training - 5 noise levels"""
import sys
import os
from datetime import datetime

sys.path.insert(0, os.getcwd())
from dp.dp_gan import DPGAN


def main():
    print("\n" + "="*60)
    print("PHASE 4: DP-GAN (PyTorch + Opacus DP-SGD)")
    print("="*60)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    noise_levels = [0.1, 0.5, 1.0, 2.0, 5.0]
    results = []

    for noise in noise_levels:
        print(f"\n{'='*60}")
        print(f"  noise_multiplier = {noise}")
        print(f"{'='*60}")
        try:
            model = DPGAN(noise_multiplier=noise, epochs=100, batch_size=512)
            eps   = model.train()
            syn   = model.generate(n_samples=68638)
            results.append((noise, eps, len(syn), "✅"))
        except Exception as e:
            print(f"  ✗ ERROR: {e}")
            import traceback; traceback.print_exc()
            results.append((noise, None, 0, f"❌ {e}"))

    print("\n" + "="*60)
    print("PHASE 4 SUMMARY")
    print("="*60)
    print(f"\n  {'Noise σ':<10} {'Epsilon ε':<14} {'Samples':<10} Status")
    print(f"  {'-'*52}")
    for noise, eps, n, status in results:
        eps_str = f"{eps:.4f}" if eps and eps != float('inf') else str(eps)
        print(f"  {noise:<10} {eps_str:<14} {n:<10} {status}")

    print(f"\nCompleted: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("\n✓ NEXT: Phase 5 – Evaluation\n")


if __name__ == "__main__":
    main()
