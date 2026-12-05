import os
import numpy as np
import matplotlib.pyplot as plt


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PLOT_DIR = os.path.join(BASE_DIR, "results", "plots")


def create_plot_directory():
    os.makedirs(PLOT_DIR, exist_ok=True)


def plot_accuracy_distribution(accuracies):
    create_plot_directory()

    plt.figure(figsize=(8, 5))
    plt.hist(accuracies, bins=20, edgecolor="black")
    plt.title("Monte Carlo Accuracy Distribution")
    plt.xlabel("Accuracy")
    plt.ylabel("Frequency")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "accuracy_distribution.png"))
    plt.close()


def plot_accuracy_iterations(accuracies):
    create_plot_directory()

    plt.figure(figsize=(8, 5))
    plt.plot(
        range(1, len(accuracies) + 1),
        accuracies,
        marker="o"
    )
    plt.title("Accuracy Across Iterations")
    plt.xlabel("Iteration")
    plt.ylabel("Accuracy")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "accuracy_iterations.png"))
    plt.close()


def plot_cumulative_mean(accuracies):
    create_plot_directory()

    cumulative_mean = np.cumsum(accuracies) / np.arange(
        1,
        len(accuracies) + 1
    )

    plt.figure(figsize=(8, 5))
    plt.plot(
        range(1, len(accuracies) + 1),
        cumulative_mean,
        marker="o"
    )
    plt.title("Cumulative Mean Accuracy")
    plt.xlabel("Iteration")
    plt.ylabel("Cumulative Mean Accuracy")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "cumulative_mean.png"))
    plt.close()


def plot_smoothing_results(alphas, accuracies, variances):
    create_plot_directory()

    fig, ax1 = plt.subplots(figsize=(8, 5))

    ax1.plot(
        alphas,
        accuracies,
        marker="o",
        label="Mean Accuracy"
    )

    ax1.set_xlabel("Alpha")
    ax1.set_ylabel("Mean Accuracy")
    ax1.set_title("Alpha vs Accuracy and Variance")
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()

    ax2.plot(
        alphas,
        variances,
        marker="s",
        linestyle="--",
        label="Sample Variance"
    )

    ax2.set_ylabel("Sample Variance")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()

    ax1.legend(lines1 + lines2, labels1 + labels2)

    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "smoothing_results.png"))
    plt.close(fig)


def plot_model_comparison(custom_accuracy, sklearn_accuracy):
    create_plot_directory()

    models = [
        "Custom Naive Bayes",
        "Sklearn Naive Bayes"
    ]

    accuracies = [
        custom_accuracy,
        sklearn_accuracy
    ]

    plt.figure(figsize=(8, 5))
    plt.bar(models, accuracies)

    plt.title("Custom NB vs Sklearn NB")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1)

    for i, value in enumerate(accuracies):
        plt.text(
            i,
            value,
            f"{value:.4f}",
            ha="center",
            va="bottom"
        )

    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "model_comparison.png"))
    plt.close()


def plot_preprocessing_results(strategies, accuracies, variances):
    create_plot_directory()

    positions = np.arange(len(strategies))

    fig, ax1 = plt.subplots(figsize=(9, 5))

    ax1.bar(
        positions,
        accuracies,
        width=0.4,
        label="Mean Accuracy"
    )

    ax1.set_xlabel("Preprocessing Strategy")
    ax1.set_ylabel("Mean Accuracy")
    ax1.set_xticks(positions)
    ax1.set_xticklabels(strategies, rotation=15)
    ax1.set_title("Preprocessing Strategy Comparison")
    ax1.grid(axis="y", alpha=0.3)

    ax2 = ax1.twinx()

    ax2.plot(
        positions,
        variances,
        marker="o",
        linestyle="--",
        label="Sample Variance"
    )

    ax2.set_ylabel("Sample Variance")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()

    ax1.legend(lines1 + lines2, labels1 + labels2)

    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "preprocessing_comparison.png"))
    plt.close(fig)