"""Three decoders behind one interface: fit(X, y) then predict_proba(X) -> P(right fist)."""

from __future__ import annotations

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .features import CSP, TangentSpace, covariances


class CSPLDA:
    name = "CSP + LDA"

    def fit(self, x, y, seed=0):
        c = covariances(x)
        self.csp = CSP().fit(c, y)
        self.clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(self.csp.transform(c), y)
        return self

    def predict_proba(self, x):
        return self.clf.predict_proba(self.csp.transform(covariances(x)))[:, 1]


class TangentLR:
    name = "Tangent space + LR"

    def fit(self, x, y, seed=0):
        self.ts = TangentSpace()
        f = self.ts.fit_transform(covariances(x))
        self.scale = StandardScaler().fit(f)
        # 2,080 features for at most ~1,800 trials: strong L2 penalty
        self.clf = LogisticRegression(C=1e-3, max_iter=1000).fit(self.scale.transform(f), y)
        return self

    def predict_proba(self, x):
        return self.clf.predict_proba(self.scale.transform(self.ts.transform(covariances(x))))[:, 1]


class EEGNetDecoder:
    name = "EEGNet"

    def __init__(self, epochs=60):
        self.epochs = epochs

    def fit(self, x, y, seed=0):
        from .eegnet import fit_eegnet

        self.scale = float(np.std(x))
        self.model = fit_eegnet(x / self.scale, y, epochs=self.epochs, seed=seed)
        return self

    def predict_proba(self, x):
        from .eegnet import predict

        return predict(self.model, x / self.scale)[:, 1]
