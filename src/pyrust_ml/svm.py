from .linear_model import _LinearClassifier


class LinearSVC(_LinearClassifier):
    """L2 regularized squared-hinge classifier with a regularized intercept."""

    _hinge = True
