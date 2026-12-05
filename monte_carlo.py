import numpy as np
from sklearn.model_selection import train_test_split

from preprocess import (
    build_vocabulary,
    transform
)

from naive_bayes import NaiveBayes
from evaluation import calculate_accuracy


def calculate_mean(accuracies):
    if len(accuracies) == 0:
        return 0.0

    return float(np.mean(accuracies))


def calculate_variance(accuracies):
    if len(accuracies) < 2:
        return 0.0

    return float(np.var(accuracies, ddof=1))


def calculate_standard_deviation(accuracies):
    if len(accuracies) < 2:
        return 0.0

    return float(np.std(accuracies, ddof=1))


def run_monte_carlo(
    df,
    iterations=100,
    alpha=1.0,
    test_size=0.2,
    strategy="standard",
    verbose=False
):
    if iterations < 1:
        raise ValueError("Iterations must be at least 1")

    accuracies = []

    for i in range(iterations):

        X_train, X_test, y_train, y_test = train_test_split(
            df["message"],
            df["label"],
            test_size=test_size,
            random_state=i,
            stratify=df["label"]
        )

        vocabulary = build_vocabulary(
            X_train,
            strategy
        )

        X_train_vector = transform(
            X_train,
            vocabulary,
            strategy
        )

        X_test_vector = transform(
            X_test,
            vocabulary,
            strategy
        )

        model = NaiveBayes(alpha=alpha)

        model.fit(
            X_train_vector,
            y_train.tolist()
        )

        predictions = model.predict(X_test_vector)

        accuracy = calculate_accuracy(
            y_test.tolist(),
            predictions
        )

        accuracies.append(accuracy)

        if verbose:
            print(
                f"Iteration {i + 1} -> Accuracy: {accuracy:.4f}"
            )

    return {
        "accuracies": accuracies,
        "mean": calculate_mean(accuracies),
        "variance": calculate_variance(accuracies),
        "standard_deviation": calculate_standard_deviation(accuracies)
    }


def run_smoothing_experiment(
    df,
    alphas=None,
    iterations=30,
    test_size=0.2
):
    if alphas is None:
        alphas = [0.01, 0.1, 0.5, 1.0, 2.0, 5.0]

    results = {}

    for alpha in alphas:

        print(f"\nTesting Alpha = {alpha}")

        experiment = run_monte_carlo(
            df,
            iterations=iterations,
            alpha=alpha,
            test_size=test_size
        )

        results[alpha] = experiment

        print("Mean Accuracy:", experiment["mean"])
        print("Sample Variance:", experiment["variance"])
        print(
            "Sample Standard Deviation:",
            experiment["standard_deviation"]
        )

    return results


def run_preprocessing_experiment(
    df,
    strategies=None,
    iterations=30,
    alpha=1.0,
    test_size=0.2
):
    if strategies is None:
        strategies = [
            "standard",
            "remove_numbers",
            "remove_stopwords"
        ]

    results = {}

    for strategy in strategies:

        print(f"\nTesting Preprocessing: {strategy}")

        experiment = run_monte_carlo(
            df,
            iterations=iterations,
            alpha=alpha,
            test_size=test_size,
            strategy=strategy
        )

        results[strategy] = experiment

        print("Mean Accuracy:", experiment["mean"])
        print("Sample Variance:", experiment["variance"])
        print(
            "Sample Standard Deviation:",
            experiment["standard_deviation"]
        )

    return results