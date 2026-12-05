
import numpy as np


def confusion_matrix(y_true, y_pred, classes=None):
    if classes is None:
        classes = sorted(set(y_true) | set(y_pred))

    matrix = np.zeros((len(classes), len(classes)), dtype=int)

    class_index = {c: i for i, c in enumerate(classes)}

    for actual, predicted in zip(y_true, y_pred):
        matrix[class_index[actual]][class_index[predicted]] += 1

    return matrix


def calculate_accuracy(y_true, y_pred):
    if len(y_true) == 0:
        return 0.0

    correct = sum(a == p for a, p in zip(y_true, y_pred))

    return correct / len(y_true)


def calculate_precision(y_true, y_pred, positive_class="spam"):
    tp = sum(a == positive_class and p == positive_class
             for a, p in zip(y_true, y_pred))

    fp = sum(a != positive_class and p == positive_class
             for a, p in zip(y_true, y_pred))

    return tp / (tp + fp) if (tp + fp) > 0 else 0.0


def calculate_recall(y_true, y_pred, positive_class="spam"):
    tp = sum(a == positive_class and p == positive_class
             for a, p in zip(y_true, y_pred))

    fn = sum(a == positive_class and p != positive_class
             for a, p in zip(y_true, y_pred))

    return tp / (tp + fn) if (tp + fn) > 0 else 0.0


def calculate_f1(y_true, y_pred, positive_class="spam"):
    precision = calculate_precision(y_true, y_pred, positive_class)
    recall = calculate_recall(y_true, y_pred, positive_class)

    if precision + recall == 0:
        return 0.0

    return 2 * precision * recall / (precision + recall)
