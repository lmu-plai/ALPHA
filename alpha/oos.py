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

import gc
import logging

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.neighbors import KernelDensity


class KDE:
    def __init__(self, bandwidth: float = 0.5, d_effective: int = 1, kernel: str = "gaussian"):
        self.bandwidth = bandwidth
        self.d_effective = d_effective
        self.kernel = kernel

    def _laplacian_kde(self, x, train_samples, bandwidth):
        n, m = train_samples.shape
        diffs = (x - train_samples) / bandwidth
        squared_norms = np.sum(diffs**2, axis=1)
        K_values = np.exp(squared_norms * -0.5) / ((2 * np.pi) ** (m/2))
        laplacian_values = (squared_norms - m) * K_values
        result = np.sum(laplacian_values) / (n * bandwidth ** (m+2))

        return result

    def threshold_calculation(
        self,
        train_samples,
        test_samples
    ):
        n = len(train_samples)
        samples = np.concatenate((train_samples, test_samples))

        pca = PCA(n_components=self.d_effective)
        std_k = (4 * np.pi) ** (-self.d_effective / 4)

        samples_new = pca.fit_transform(samples)
        train_x, test_x = samples_new[:n], samples_new[n:]

        kde = KernelDensity(bandwidth=self.bandwidth, algorithm='kd_tree', kernel=self.kernel)
        kde.fit(train_x)
        # emp_probs = np.exp(kde.score_samples(test_x))
        train_probs = np.exp(kde.score_samples(train_x))
        test_probs = np.exp(kde.score_samples(test_x))

        bounds = []
        for i, x in enumerate(test_x):
            fhat_x = test_probs[i]
            var_term = np.sqrt(fhat_x / (n * self.bandwidth ** self.d_effective)) * std_k
            lap_fhat = self._laplacian_kde(x, train_x, self.bandwidth)
            bias_term = 0.5 * lap_fhat * self.d_effective * self.bandwidth**2
            bounds.append(var_term + bias_term)

        bounds = np.array(bounds)
        tau = float(bounds.max())

        train_sorted = np.sort(train_probs)
        counts = np.searchsorted(train_sorted, test_probs, side="right")
        pvals = (counts + 1.0) / (len(train_sorted) + 1.0)

        del pca
        gc.collect()

        return tau, test_probs, train_probs, pvals


class OOSRelabel:
    def __init__(self, algorithm="kmeans", percentage=0, count=0, mode="theory", q=0.05, seed=42, pca_dim=1, kde_bw=0.5):
        self.algorithm = algorithm
        self.percentage = percentage
        self.count = count
        self.mode = mode
        self.q = q
        self.seed = seed
        self.pca_dim = pca_dim
        self.kde_bw = kde_bw

    def __get_budget(self, n):
        if (self.percentage != 0 and self.count != 0):
            raise Exception("Error: percentage and count cannot be used at the same time")
        elif (self.percentage != 0):
            k = int(n * self.percentage / 100)
        elif (self.count != 0):
            k = min(self.count, n)
        else:
            raise Exception("count and percentage cannot be zero both")
        k = max(0, min(k, n))
        return k

    def _get_relabel_idx_kmeans(self, samples, k, seed):

        X = np.asarray(samples, dtype=np.float64)
        n = len(X)
        relabel_mask = np.zeros(n, dtype=bool)
        k = max(0, min(int(k), n))
        if k == 0:
            return relabel_mask
        # if self.algorithm != 'kmeans':
        #     raise Exception("algorithm not implemented")

        km = KMeans(
            n_clusters=k,
            init='k-means++',
            n_init=50,
            random_state=seed,
            algorithm='lloyd',
        )
        labels = km.fit_predict(X)
        centers = km.cluster_centers_

        selected = []

        # cluster_based, first distance order, then idx
        for c in range(k):
            members = np.where(labels == c)[0]
            if members.size == 0:
                continue
            dists = np.linalg.norm(X[members] - centers[c], axis=1)
            order = np.lexsort((members, dists))
            idx = members[order[0]]
            selected.append(idx)

        if len(selected) < k:
            selected_set = set(selected)
            all_dists = np.linalg.norm(X - centers[labels], axis=1)
            candidates = np.array([i for i in range(n) if i not in selected_set])
            cand_order = candidates[np.lexsort((candidates, all_dists[candidates]))]
            need = k - len(selected)
            selected.extend(list(cand_order[:need]))

        selected = np.array(selected[:k], dtype=int)
        relabel_mask[selected] = True
        return relabel_mask

    def relabel(self, source_data, target_data):
        logging.info(f"oos mode: {self.mode}")
        if self.mode not in ("theory", "quantile", "pval"):
            raise ValueError("wrong value for mode")
        n_t = len(target_data.X)
        relabel_mask_full = np.zeros(n_t, dtype=bool)

        # total budget based on full target set size
        k_total = self.__get_budget(n_t)
        if k_total == 0 or n_t == 0:
            return relabel_mask_full

        kde = KDE(bandwidth=self.kde_bw, d_effective=self.pca_dim)
        threshold, test_probs, train_probs, pvals = kde.threshold_calculation(source_data.X, target_data.X)
        if self.mode == "pval":
            order = np.argsort(pvals)
            selected = order[:k_total]
            relabel_mask_full[selected] = True
            logging.info("oos_mode=pval_rank k=%d selected=%d", k_total, relabel_mask_full.sum())
            return relabel_mask_full

        if self.mode == "quantile":
            threshold = float(np.quantile(train_probs, self.q))

        oos_indicator = test_probs < threshold
        if not np.any(oos_indicator):
            return relabel_mask_full
        oos_ratio = oos_indicator.mean()
        logging.info(f"oos_ratio: {oos_ratio}")
        oos_samples = target_data.X[oos_indicator]
        k_real = min(k_total, int(oos_indicator.sum()))
        relabel_mask = self._get_relabel_idx_kmeans(oos_samples, k_real, self.seed)
        relabel_mask_full[oos_indicator] = relabel_mask
        return relabel_mask_full
