# Code for: "ALPHA: Active Learning with PAC-Bayesian Theory for Android Malware Detection"
#
# Copyright 2026 by Yaomengxi Han*, Yunru Wang*, Debarghya Ghoshdastidar, Johannes Kinder
#
# This program is free software: you can redistribute it and/or modify it under the terms of the GNU General
# Public License as published by the Free Software Foundation, either version 3 of the License, or (at your
# option) any later version.
#
# This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the
# implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License
# for more details.
#
# You should have received a copy of the GNU General Public License along with this program. If not, see
# https://www.gnu.org/licenses/.
#

import numpy as np
import torch
from scipy.special import erf
from sklearn.base import clone


def clone_torch_module(m: torch.nn.Module) -> torch.nn.Module:
    new_m = type(m)(**m.init_kwargs)
    new_m.load_state_dict(m.state_dict())
    return new_m


class Disagreement:

    def __init__(self, classifier, quota, mode="closed_form", B=20, bootstrap_frac=0.7, random_state=42):
        self.classifier = classifier
        self.CTE_1_SQRT_2 = 1.0 / np.sqrt(2.0)
        self.disagreement_target = None
        self.quota = quota
        self.mode = mode
        self.B = B
        self.bootstrap_frac = bootstrap_frac
        self.random_state = random_state

    def gaussian_disagreement(self, x):
        return 0.5 * (1.0 - (erf(x * self.CTE_1_SQRT_2))**2)

    def _kernel_AB_linear(self, A, B):
        return A @ B.T

    def _kernel_AB_rbf(self, A, B, gamma):
        # dist^2 = ||A||^2 + ||B||^2 - 2 A B^T
        a2 = np.sum(A*A, axis=1)[:, None]
        b2 = np.sum(B*B, axis=1)[None, :]
        dist2 = a2 + b2 - 2.0 * (A @ B.T)
        return np.exp(-gamma * dist2)

    def _kernel_diag_linear(self, X):
        return np.einsum("ij,ij->i", X, X)

    def _kernel_diag_rbf(self, X):
        return np.ones(X.shape[0], dtype=float)  # k(x,x)=1

    def calc_disagreement(self, train_features, test_features, eps=1e-8):
        if self.mode == "closed_form":
            return self._calc_disagreement_closed_form(train_features, test_features, eps=eps)
        elif self.mode == "bootstrap":
            return self._calc_disagreement_bootstrap(train_features, test_features)
        else:
            raise ValueError(f"Unknown disagreement mode: {self.mode}")

    def _safe_proba(self, clf, X):
        if hasattr(clf, "predict_proba"):
            p = clf.predict_proba(X)[:, 1]
            if torch.is_tensor(p):
                p = p.detach().cpu().numpy()
            return np.clip(p, 1e-15, 1-1e-15)
        if hasattr(clf, "decision_function"):
            z = clf.decision_function(X)
            p = 1.0 / (1.0 + np.exp(-z))
            return np.clip(p, 1e-15, 1-1e-15)
        y = clf.predict(X).astype(float)
        return np.clip(y, 1e-15, 1-1e-15)

    def _calc_disagreement_bootstrap(self, train_features, test_features):
        Xs = np.asarray(train_features.X, dtype=float)
        ys = np.asarray(train_features.Y).ravel().astype(int)
        Xt = np.asarray(test_features.X, dtype=float)

        n = Xs.shape[0]
        B = int(self.B)
        rng = np.random.default_rng(self.random_state)

        probs = []

        m = int(round(self.bootstrap_frac * n))
        m = max(2, min(m, n))

        for b in range(B):
            idx = rng.integers(0, n, size=m)
            Xb = Xs[idx]
            yb = ys[idx]
            if np.unique(yb).size < 2:
                continue
            if isinstance(self.classifier, torch.nn.Module):
                clf_b = clone_torch_module(self.classifier)
            else:
                clf_b = clone(self.classifier)
            clf_b.fit(Xb, yb)

            probs.append(self._safe_proba(clf_b, Xt))

        if len(probs) == 0:
            raise RuntimeError("bootstrap failed: all resamples are single-class")
        if len(probs) < 2:
            raise RuntimeError(f"bootstrap failed: only {len(probs)} valid resamples")

        p_bar = np.mean(probs, axis=0)
        dis = 2.0 * p_bar * (1.0 - p_bar)
        self.disagreement_target = dis
        return dis

    def _calc_disagreement_closed_form(self, train_features, test_features, eps=1e-8):
        Xs = np.asarray(train_features.X, dtype=float)
        Xt = np.asarray(test_features.X, dtype=float)
        ys01 = np.asarray(train_features.Y, dtype=float)
        ys = 2.0 * ys01 - 1.0
        yt = np.asarray(test_features.Y, dtype=float)
        kernel = self.classifier.get_params().get("kernel", "rbf")
        if kernel not in ("linear", "rbf"):
            raise ValueError(f"Only 'linear' and 'rbf' are supported, got: {kernel}")

        SV = np.asarray(self.classifier.support_vectors_, dtype=float)
        a_y = np.asarray(self.classifier.dual_coef_, dtype=float).ravel()
        b = float(self.classifier.intercept_.ravel()[0]) if hasattr(self.classifier, "intercept_") else 0.0

        if kernel == "linear":
            KsX = self._kernel_AB_linear(SV, Xs)
            KtX = self._kernel_AB_linear(SV, Xt)
            diag_s = self._kernel_diag_linear(Xs)
            diag_t = self._kernel_diag_linear(Xt)
        else:  # rbf
            gamma = self.classifier._gamma
            KsX = self._kernel_AB_rbf(SV, Xs, gamma)
            KtX = self._kernel_AB_rbf(SV, Xt, gamma)
            diag_s = self._kernel_diag_rbf(Xs)
            diag_t = self._kernel_diag_rbf(Xt)

        f_s = (a_y @ KsX).ravel() + b
        f_t = (a_y @ KtX).ravel() + b

        norm_s = np.sqrt(np.abs(diag_s) + eps)
        norm_t = np.sqrt(np.abs(diag_t) + eps)

        margin_src = (ys * f_s) / norm_s
        margin_tgt = f_t / norm_t

        ns = Xs.shape[0]
        margin_all = np.concatenate([margin_src, margin_tgt], axis=0)
        disagreement_all = self.gaussian_disagreement(margin_all)
        self.disagreement_target = disagreement_all[ns:]
        return self.disagreement_target

    def relabel_by_disagreement(self, val_features, base_train):
        _ = self.calc_disagreement(base_train, val_features)
        assert(self.disagreement_target is not None, "disagreement target should not be None!")
        order = np.argsort(-self.disagreement_target)
        # order = np.argsort(self.disagreement_target)
        kept_idx = order[:self.quota]
        mask = np.zeros(val_features.X.shape[0], dtype=bool)
        mask[kept_idx] = True
        return mask
