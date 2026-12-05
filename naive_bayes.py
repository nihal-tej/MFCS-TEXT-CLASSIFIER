
import numpy as np
from collections import Counter


class NaiveBayes:

    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.classes = []
        self.priors = {}
        self.word_counts = {}
        self.likelihoods = {}
        self.total_words = {}
        self.vocabulary_size = 0

    def fit(self, X, y):
        self.classes = sorted(set(y))
        self.vocabulary_size = len(X[0])

        self.calculate_priors(y)
        self.calculate_word_counts(X, y)
        self.calculate_likelihoods()

    def calculate_priors(self, y):
        total_samples = len(y)

        for c in self.classes:
            class_count = sum(1 for label in y if label == c)
            self.priors[c] = class_count / total_samples

    def calculate_word_counts(self, X, y):
        for c in self.classes:
            self.word_counts[c] = np.zeros(
                self.vocabulary_size, dtype=np.float64
            )

            for vector, label in zip(X, y):
                if label == c:
                    self.word_counts[c] += np.array(vector)

            self.total_words[c] = np.sum(self.word_counts[c])

    def apply_smoothing(self, count, total_words):
        numerator = count + self.alpha
        denominator = total_words + self.alpha * self.vocabulary_size

        return numerator / denominator

    def calculate_likelihoods(self):
        for c in self.classes:
            self.likelihoods[c] = np.array([
                self.apply_smoothing(count, self.total_words[c])
                for count in self.word_counts[c]
            ])

    def predict_proba(self, X):
        probabilities = []

        for vector in X:
            scores = {}

            for c in self.classes:
                score = np.log(self.priors[c])

                log_likelihoods = np.log(self.likelihoods[c])

                score += np.dot(vector, log_likelihoods)

                scores[c] = score

            max_score = max(scores.values())

            exp_scores = {
                c: np.exp(scores[c] - max_score)
                for c in self.classes
            }

            total = sum(exp_scores.values())

            probabilities.append({
                c: exp_scores[c] / total
                for c in self.classes
            })

        return probabilities

    def predict(self, X):
        probabilities = self.predict_proba(X)

        predictions = []

        for probability in probabilities:
            predicted_class = max(
                probability,
                key=probability.get
            )

            predictions.append(predicted_class)

        return predictions
