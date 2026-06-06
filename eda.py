"""Exploratory Data Analysis Module - Phase 1"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

class EDAAnalysis:
    def __init__(self, data):
        self.data = data
        self.plots_dir = 'results/plots'
        os.makedirs(self.plots_dir, exist_ok=True)
        sns.set_style("whitegrid")

    def plot_feature_distributions(self):
        features = self.data.drop('target', axis=1)
        n = len(features.columns)
        ncols = 3
        nrows = (n + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols, figsize=(16, nrows * 3.5))
        axes = axes.ravel()
        for idx, col in enumerate(features.columns):
            axes[idx].hist(features[col], bins=30, edgecolor='black', color='skyblue', alpha=0.7)
            axes[idx].set_title(f'{col}', fontweight='bold')
            axes[idx].set_xlabel(col)
            axes[idx].set_ylabel('Frequency')
        for idx in range(len(features.columns), len(axes)):
            fig.delaxes(axes[idx])
        plt.suptitle('Feature Distributions', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'{self.plots_dir}/01_feature_distributions.png', dpi=150, bbox_inches='tight')
        plt.close()
        print("  ✓ 01_feature_distributions.png")

    def plot_target_distribution(self):
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        counts = self.data['target'].value_counts().sort_index()
        colors = ['#ff9999', '#66b3ff']
        axes[0].bar(counts.index, counts.values, color=colors, edgecolor='black')
        axes[0].set_title('Target Count')
        axes[0].set_xlabel('Target (0=No Disease, 1=Disease)')
        axes[0].set_ylabel('Count')
        for i, v in enumerate(counts.values):
            axes[0].text(counts.index[i], v + 1, str(v), ha='center', fontweight='bold')
        pcts = counts / len(self.data) * 100
        labels = [f'No Disease\n{pcts.values[0]:.1f}%', f'Disease\n{pcts.values[1]:.1f}%']
        axes[1].pie(pcts.values, labels=labels, colors=colors, startangle=90,
                    wedgeprops={'edgecolor': 'black'})
        axes[1].set_title('Target Percentage')
        plt.suptitle('Class Distribution', fontsize=13, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'{self.plots_dir}/02_target_distribution.png', dpi=150, bbox_inches='tight')
        plt.close()
        print("  ✓ 02_target_distribution.png")

    def plot_correlation_heatmap(self):
        fig, ax = plt.subplots(figsize=(12, 10))
        corr = self.data.corr()
        sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm',
                    center=0, square=True, linewidths=0.5, ax=ax)
        ax.set_title('Correlation Matrix', fontweight='bold', fontsize=14)
        plt.tight_layout()
        plt.savefig(f'{self.plots_dir}/03_correlation_heatmap.png', dpi=150, bbox_inches='tight')
        plt.close()
        print("  ✓ 03_correlation_heatmap.png")

    def plot_feature_vs_target(self):
        features = self.data.drop('target', axis=1)
        n = len(features.columns)
        ncols = 3
        nrows = (n + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols, figsize=(16, nrows * 3.5))
        axes = axes.ravel()
        for idx, col in enumerate(features.columns):
            d0 = self.data[self.data['target'] == 0][col]
            d1 = self.data[self.data['target'] == 1][col]
            bp = axes[idx].boxplot([d0, d1], labels=['No Disease', 'Disease'],
                                   patch_artist=True, widths=0.6)
            for patch, color in zip(bp['boxes'], ['#ff9999', '#66b3ff']):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)
            axes[idx].set_title(f'{col} by Target', fontweight='bold')
            axes[idx].grid(alpha=0.3, axis='y')
        for idx in range(len(features.columns), len(axes)):
            fig.delaxes(axes[idx])
        plt.suptitle('Features by Target', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'{self.plots_dir}/04_features_vs_target.png', dpi=150, bbox_inches='tight')
        plt.close()
        print("  ✓ 04_features_vs_target.png")

    def generate_statistics(self):
        os.makedirs('results/metrics', exist_ok=True)
        stats = self.data.describe()
        stats.to_csv('results/metrics/data_statistics.csv')
        print("  ✓ data_statistics.csv")
        return stats

    def generate_all_plots(self):
        print("\n" + "="*60)
        print("GENERATING EDA PLOTS")
        print("="*60)
        self.plot_feature_distributions()
        self.plot_target_distribution()
        self.plot_correlation_heatmap()
        self.plot_feature_vs_target()
        self.generate_statistics()
        print("✓ All plots saved to results/plots/")
