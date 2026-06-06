#!/usr/bin/env python3
"""PHASE 4: Differential Privacy GAN - 5 noise levels"""
import sys
import os
from datetime import datetime

sys.path.insert(0, os.getcwd())
from dp.dp_ctgan import DPCTGAN


def main():
    print("\n" + "="*60)
    print("PHASE 4: DP-GAN TRAINING (Opacus DP-SGD)")
    print("="*60)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    noise_levels = [0.1, 0.5, 1.0, 2.0, 5.0]
    results = []

    for noise in noise_levels:
        print(f"\n{'='*60}")
        print(f"Training DP-GAN | noise_multiplier = {noise}")
        print(f"{'='*60}")
        try:
            model = DPCTGAN(
                noise_multiplier=noise,
                epochs=300,
                max_physical_batch_size=64,
                max_grad_norm=1.0,
            )
            epsilon = model.train()
            synthetic = model.generate_samples(n_samples=297)
            results.append({
                "noise_multiplier": noise,
                "epsilon": round(epsilon, 4),
                "status": "✓ Success",
                "samples": len(synthetic),
            })
        except Exception as e:
            print(f"  ✗ ERROR for noise={noise}: {e}")
            import traceback
            traceback.print_exc()
            results.append({"noise_multiplier": noise, "epsilon": None,
                            "status": f"✗ Failed: {e}", "samples": 0})

    # Summary
    print("\n" + "="*60)
    print("PHASE 4 SUMMARY")
    print("="*60)
    print(f"\n{'Noise σ':<12} {'Epsilon ε':<14} {'Samples':<10} Status")
    print("-" * 55)
    for r in results:
        eps = f"{r['epsilon']:.4f}" if r['epsilon'] else "N/A"
        print(f"{r['noise_multiplier']:<12} {eps:<14} {r['samples']:<10} {r['status']}")

    print(f"\nCompleted: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("\nGenerated files in data/synthetic/:")
    for r in results:
        if r['samples'] > 0:
            tag = str(r['noise_multiplier']).replace('.', '_')
            print(f"  synthetic_dp_noise_{tag}.csv")
    print("\n✓ NEXT: Phase 5 - Evaluation\n")


if __name__ == "__main__":
    main()
