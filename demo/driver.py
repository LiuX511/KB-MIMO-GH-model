import numpy as np


class GM11:
    def __init__(self):
        self.a = self.b = self.first_value = self.train_size = None

    def fit(self, values):
        values = np.asarray(values, dtype=float).reshape(-1)
        accumulated = np.cumsum(values)
        background = 0.5 * (accumulated[:-1] + accumulated[1:])
        design = np.column_stack([-background, np.ones(len(background))])
        self.a, self.b = np.linalg.lstsq(design, values[1:], rcond=None)[0]
        self.first_value, self.train_size = float(values[0]), len(values)
        return self

    def predict(self, horizon):
        horizon = int(horizon)
        total = self.train_size + horizon
        k = np.arange(total, dtype=float)
        accumulated = ((self.first_value - self.b / self.a) *
                       np.exp(-self.a * k) + self.b / self.a)
        restored = np.r_[accumulated[0], np.diff(accumulated)]
        return restored[-horizon:]

    def get_params(self):
        return {"a": float(self.a), "b": float(self.b),"train_size": int(self.train_size)}
