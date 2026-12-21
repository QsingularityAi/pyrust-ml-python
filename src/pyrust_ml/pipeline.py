"""A sequential pipeline usable with NumPy alone."""


class Pipeline:
    def __init__(self, steps):
        self.steps = list(steps)
        if not self.steps or len(dict(self.steps)) != len(self.steps):
            raise ValueError("Pipeline needs uniquely named steps")
        self.named_steps = dict(self.steps)

    def fit(self, X, y=None):
        for _, step in self.steps[:-1]:
            X = step.fit_transform(X, y)
        self.steps[-1][1].fit(X, y)
        return self

    def _apply(self, X, method, *args):
        for _, step in self.steps[:-1]:
            X = step.transform(X)
        return getattr(self.steps[-1][1], method)(X, *args)

    def predict(self, X):
        return self._apply(X, "predict")

    def transform(self, X):
        return self._apply(X, "transform")

    def predict_proba(self, X):
        return self._apply(X, "predict_proba")

    def compile(self, **options):
        from pyrust_array import compile

        return compile(self, **options)

    def score(self, X, y):
        return self._apply(X, "score", y)


def make_pipeline(*steps):
    names = [type(step).__name__.lower() for step in steps]
    return Pipeline(
        [
            (name if names.count(name) == 1 else f"{name}-{i}", step)
            for i, (name, step) in enumerate(zip(names, steps))
        ]
    )
