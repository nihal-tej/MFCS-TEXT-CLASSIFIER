from pathlib import Path

from sklearn.naive_bayes import MultinomialNB

from preprocess import (
    load_dataset,
    split_dataset,
    build_vocabulary,
    transform
)

from naive_bayes import NaiveBayes

from evaluation import (
    calculate_accuracy,
    calculate_precision,
    calculate_recall,
    calculate_f1,
    confusion_matrix
)

from monte_carlo import (
    run_monte_carlo,
    run_smoothing_experiment,
    run_preprocessing_experiment
)

from visualization import (
    plot_accuracy_distribution,
    plot_accuracy_iterations,
    plot_cumulative_mean,
    plot_smoothing_results,
    plot_model_comparison,
    plot_preprocessing_results
)


def main():

    base_dir = Path(__file__).resolve().parent
    dataset_path = base_dir / "spam.csv"

    df = load_dataset(dataset_path)

    print("\n========== MODEL EVALUATION ==========")

    X_train, X_test, y_train, y_test = split_dataset(df)

    vocabulary = build_vocabulary(X_train)

    X_train_vector = transform(X_train, vocabulary)
    X_test_vector = transform(X_test, vocabulary)

    y_train = y_train.tolist()
    y_test = y_test.tolist()

    model = NaiveBayes(alpha=1.0)
    model.fit(X_train_vector, y_train)

    predictions = model.predict(X_test_vector)

    accuracy = calculate_accuracy(y_test, predictions)
    precision = calculate_precision(y_test, predictions)
    recall = calculate_recall(y_test, predictions)
    f1 = calculate_f1(y_test, predictions)

    matrix = confusion_matrix(
        y_test,
        predictions,
        model.classes
    )

    print("Accuracy :", round(accuracy * 100, 2), "%")
    print("Precision:", round(precision * 100, 2), "%")
    print("Recall   :", round(recall * 100, 2), "%")
    print("F1 Score :", round(f1 * 100, 2), "%")
    print("Classes  :", model.classes)
    print("Confusion Matrix:\n", matrix)

    print("\n========== MONTE CARLO EXPERIMENT ==========")

    mc_results = run_monte_carlo(
        df,
        iterations=100,
        alpha=1.0,
        test_size=0.2
    )

    print("\nMonte Carlo Results")
    print("Iterations:", len(mc_results["accuracies"]))
    print("Expected Accuracy:", mc_results["mean"])
    print("Sample Variance:", mc_results["variance"])
    print(
        "Sample Standard Deviation:",
        mc_results["standard_deviation"]
    )

    print("\n========== SMOOTHING EXPERIMENT ==========")

    smoothing_results = run_smoothing_experiment(
        df,
        alphas=[0.01, 0.1, 0.5, 1.0, 2.0, 5.0],
        iterations=30,
        test_size=0.2
    )

    alphas = list(smoothing_results.keys())

    smoothing_accuracies = [
        smoothing_results[alpha]["mean"]
        for alpha in alphas
    ]

    smoothing_variances = [
        smoothing_results[alpha]["variance"]
        for alpha in alphas
    ]

    print("\nSmoothing Comparison")

    for alpha, result in smoothing_results.items():
        print("\nAlpha:", alpha)
        print("Mean Accuracy:", result["mean"])
        print("Sample Variance:", result["variance"])
        print(
            "Sample Standard Deviation:",
            result["standard_deviation"]
        )

    print("\n========== PREPROCESSING EXPERIMENT ==========")

    preprocessing_results = run_preprocessing_experiment(
        df,
        strategies=[
            "standard",
            "remove_numbers",
            "remove_stopwords"
        ],
        iterations=30,
        alpha=1.0,
        test_size=0.2
    )

    strategies = list(preprocessing_results.keys())

    preprocessing_accuracies = [
        preprocessing_results[strategy]["mean"]
        for strategy in strategies
    ]

    preprocessing_variances = [
        preprocessing_results[strategy]["variance"]
        for strategy in strategies
    ]

    print("\nPreprocessing Comparison")

    for strategy, result in preprocessing_results.items():
        print("\nStrategy:", strategy)
        print("Mean Accuracy:", result["mean"])
        print("Sample Variance:", result["variance"])
        print(
            "Sample Standard Deviation:",
            result["standard_deviation"]
        )

    print("\n========== MODEL COMPARISON ==========")

    sklearn_model = MultinomialNB(alpha=1.0)

    sklearn_model.fit(X_train_vector, y_train)

    sklearn_predictions = sklearn_model.predict(X_test_vector)

    sklearn_accuracy = calculate_accuracy(
        y_test,
        sklearn_predictions.tolist()
    )

    print(
        "Custom Naive Bayes Accuracy:",
        round(accuracy * 100, 2),
        "%"
    )

    print(
        "Sklearn Naive Bayes Accuracy:",
        round(sklearn_accuracy * 100, 2),
        "%"
    )

    print("\n========== VISUALIZATION ==========")

    plot_accuracy_distribution(
        mc_results["accuracies"]
    )

    plot_accuracy_iterations(
        mc_results["accuracies"]
    )

    plot_cumulative_mean(
        mc_results["accuracies"]
    )

    plot_smoothing_results(
        alphas,
        smoothing_accuracies,
        smoothing_variances
    )

    plot_model_comparison(
        accuracy,
        sklearn_accuracy
    )

    plot_preprocessing_results(
        strategies,
        preprocessing_accuracies,
        preprocessing_variances
    )

    print("\nAll experiments completed successfully.")
    print("Graphs saved in results/plots/")


if __name__ == "__main__":
    main()