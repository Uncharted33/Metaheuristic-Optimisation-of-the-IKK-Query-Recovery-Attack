import os
import json
import itertools
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu


def extract_scores(folder_path):
    scores = []

    for file in os.listdir(folder_path):
        with open(os.path.join(folder_path, file), "r") as f:
            data = json.load(f)
            scores.append(data["score"])

    return scores


def load_score_lists(root_folder, folder_order):
    return [
        extract_scores(os.path.join(root_folder, folder))
        for folder in folder_order
    ]


def run_mannwhitney_tests(score_lists, labels, alpha=0.05):
    results = []
    comparisons = list(itertools.combinations(range(len(score_lists)), 2))
    corrected_alpha = alpha / len(comparisons)

    for i, j in comparisons:
        u_stat, p_value = mannwhitneyu(
            score_lists[i],
            score_lists[j],
            alternative="less"
        )

        results.append({
            "comparison": f"{labels[i]} vs {labels[j]}",
            "U": u_stat,
            "p": p_value,
            "significant_uncorrected": p_value < alpha,
            "significant_bonferroni": p_value < corrected_alpha
        })

    return results, corrected_alpha


def plot_score_distributions(score_lists, labels, path, title="Score distributions by algorithm"):
    plt.figure(figsize=(8, 5))

    # Boxplot
    plt.boxplot(
        score_lists,
        labels=labels,
        showmeans=True,
        patch_artist=False
    )

    # Add individual points with slight jitter
    for i, scores in enumerate(score_lists, start=1):
        x = np.random.normal(i, 0.04, size=len(scores))
        plt.scatter(x, scores, alpha=0.6, s=25)

    plt.ylabel("Score")
    plt.xlabel("Algorithm")
    plt.title(title)
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.show()

def main():
    root = "<LOCAL_PATH>"
    imagePath = "<LOCAL_PATH>"

    folder_order = [
        "ES",
        "GA",
        "SA"
    ]

    labels = ["ES", "GA", "SA"]

    score_lists = load_score_lists(root, folder_order)

    # Plot distributions
    plot_score_distributions(score_lists, labels, imagePath)

    # Run Mann-Whitney U tests
    results, corrected_alpha = run_mannwhitney_tests(score_lists, labels)

    print(f"Bonferroni-corrected alpha: {corrected_alpha:.4f}\n")

    for r in results:
        print(
            f"{r['comparison']}: "
            f"U={r['U']:.2f}, "
            f"p={r['p']:.8f}, "
            f"significant after Bonferroni={r['significant_bonferroni']}"
        )

if __name__ == "__main__":
    main()