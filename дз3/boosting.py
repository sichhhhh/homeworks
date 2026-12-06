from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable

import numpy as np
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import roc_auc_score

from tqdm.auto import tqdm

from sklearn.base import ClassifierMixin

import inspect


class Boosting(ClassifierMixin):

    def __init__(
        self,
        base_model_class = DecisionTreeRegressor,
        base_model_params: dict | None = None,
        n_estimators: int = 20,
        learning_rate: float = 0.05,
        random_state: int | None = None,
        verbose: bool = True,
        early_stopping_rounds: int | None = 0,
        eval_metric: str | None = None,
        cat_features: Iterable | None = None,
        subsample: float = 1.0,
        bagging_temperature: float = 1.0,
        bootstrap_type: str | None = "Bernoulli",
        rsm: float = 1.0,
        goss: bool = False,
        goss_k: float = 0.2,
        quantization_type: str | None = None,
        nbins: int = 255,
        dart: bool = False,
        dropout_rate: float = 0.05,
        loss: str = "BCE",
        focal_gamma: float = 2.0,
    ):
        super().__init__()

        self.base_model_class = base_model_class
        self.base_model_params = {} if base_model_params is None else dict(base_model_params)

        self.n_estimators = n_estimators
        self.learning_rate = learning_rate

        self.models = []
        self.gammas = []

        self.random_state = random_state  # не забудьте вставить его везде, где у вас возникает рандом
        self.verbose = verbose

        self.history = defaultdict(list)  # {"train_roc_auc": [], "train_loss": [], ...}

        self.sigmoid = lambda x: 1 / (1 + np.exp(-x))
       # self.loss_fn = lambda y, z: -np.log(self.sigmoid(y * z)).mean()
       # self.grad_fn = lambda y, z: - y * (1 - self.sigmoid(y * z))  # Исправьте формулу на правильную

        self.early_stopping_rounds = early_stopping_rounds
        self.eval_metric = eval_metric
        self.eval_set = None
        self.best_iteration = None
        self.best_score = None
        self.stopped_early = False

        self.cat_features = cat_features

        self.cat_features = cat_features

        self.subsample = subsample
        self.bagging_temperature = bagging_temperature
        self.bootstrap_type = bootstrap_type

        self.feature_masks = []
        self.rsm = rsm

        self.goss = goss
        self.goss_k = goss_k

        self.quantization_type = quantization_type
        self.nbins = nbins
        self.quant_edges_ = {}

        self.dart = dart
        self.dropout_rate = dropout_rate

        self.loss = loss
        self.focal_gamma = focal_gamma

    def loss_fn(self, y: np.ndarray, z: np.ndarray) -> float:
        bce = np.logaddexp(0.0, -y * z)

        if self.loss.upper() == "BCE":
            return bce.mean()

        p = self.sigmoid(y * z)
        weight = (1.0 - p) ** self.focal_gamma
        return (weight * bce).mean()

    def grad_fn(self, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        p = self.sigmoid(y * z)

        if self.loss.upper() == "BCE":
            return -y * (1.0 - p)

        q = 1.0 - p
        log_p = np.where(
            p > 0.0,
            np.log(np.clip(p, 1e-12, 1.0)),
            0.0,
        )

        return y * (q ** self.focal_gamma) * (
            self.focal_gamma * p * log_p - q
        )

    def _raw_predict(self, X: np.ndarray) -> np.ndarray:
        n = X.shape[0]
        if len(self.models) == 0:
            return np.zeros(n)
        else:
            z = np.zeros(n)
            for model, gamma, mask in zip(self.models, self.gammas, self.feature_masks):
                z += gamma * np.ravel(model.predict(X[:, mask]))
            return self.learning_rate * z

    def partial_fit(self, X: np.ndarray, y: np.ndarray) -> None:
        params = dict(self.base_model_params)
        if (
            self.random_state is not None
            and "random_state" in inspect.signature(self.base_model_class).parameters
        ):
            params.setdefault("random_state", self.random_state)

        seed = None if self.random_state is None else self.random_state + len(self.models)
        rng = np.random.default_rng(seed)

        n_dropped = 0
        drop_idx = np.array([], dtype=int)

        if self.dart and self.models:
            n_models = len(self.models)
            n_dropped = int(self.dropout_rate * n_models)
            n_dropped = min(max(n_dropped, 0), n_models)

            if n_dropped > 0:
                drop_idx = rng.choice(
                    n_models,
                    size=n_dropped,
                    replace=False,
                )
                drop_set = set(drop_idx.tolist())

                z = np.zeros(len(X))
                for i, (model, gamma, mask) in enumerate(
                    zip(self.models, self.gammas, self.feature_masks)
                ):
                    if i in drop_set:
                        continue
                    z += gamma * np.ravel(model.predict(X[:, mask]))

                z *= self.learning_rate
            else:
                z = self._raw_predict(X)
        else:
            z = self._raw_predict(X)

        agrad = -self.grad_fn(y, z)

        if self.goss:
            abs_grad = np.abs(agrad)
            n = len(abs_grad)

            top_n = int(self.goss_k * n)
            top_n = min(max(top_n, 0), n)

            if top_n > 0:
                top_idx = np.argpartition(abs_grad, -top_n)[-top_n:]
            else:
                top_idx = np.array([], dtype=int)

            is_top = np.zeros(n, dtype=bool)
            is_top[top_idx] = True

            sample_weight = np.zeros(n, dtype=float)
            sample_weight[is_top] = 1.0

            small_selected = rng.random(n) < self.subsample
            factor = (1.0 - self.goss_k) / self.subsample
            sample_weight[~is_top & small_selected] = factor

        elif self.bootstrap_type == "Bernoulli" and self.subsample < 1.0:
            sample_weight = (rng.random(len(X)) < self.subsample).astype(float)

        elif self.bootstrap_type == "Bayesian":
            u = np.clip(rng.random(len(X)), 1e-12, 1.0)
            sample_weight = (-np.log(u)) ** self.bagging_temperature

        else:
            sample_weight = None

        n_features = X.shape[1]

        if self.rsm < 1.0:
            feature_mask = rng.random(n_features) < self.rsm
            if not feature_mask.any():
                feature_mask[rng.integers(n_features)] = True
        else:
            feature_mask = np.ones(n_features, dtype=bool)

        X_sub = X[:, feature_mask]

        model = self.base_model_class(**params)
        if sample_weight is None:
            model.fit(X_sub, agrad)
        else:
            model.fit(X_sub, agrad, sample_weight=sample_weight)

        pred = np.ravel(model.predict(X_sub))
        gamma = self._find_optimal_gamma(y, z, pred)

        if self.dart and n_dropped > 0:
            dropped_scale = n_dropped / (n_dropped + 1.0)
            new_scale = 1.0 / (n_dropped + 1.0)

            for i in drop_idx:
                self.gammas[i] *= dropped_scale

            gamma *= new_scale

        self.models.append(model)
        self.gammas.append(gamma)
        self.feature_masks.append(feature_mask)

        if self.dart and n_dropped > 0:
            z_new = self._raw_predict(X)
        else:
            z_new = z + self.learning_rate * gamma * pred

        self.history["train_loss"].append(self.loss_fn(y, z_new))

    def fit(self, X_train: np.ndarray, y_train: np.ndarray, eval_set: tuple[np.ndarray, np.ndarray] | None = None, use_best_model: bool = False) -> None:
        self.models = []
        self.gammas = []
        self.feature_masks = []
        self.history = defaultdict(list) 
        self.best_iteration = None
        self.best_score = None
        self.stopped_early = False

        self.classes_ = np.unique(y_train)  # не рекомендуется убирать, нужно для калибровки

        if eval_set is not None:
            X_valid, y_valid = eval_set
        else:
            X_valid = y_valid = None

        self.classes_ = np.unique(y_train)
        self._train_X_raw = X_train

        self._cat_fit(X_train, y_train)
        X_train = self.cat_train_encoded_
        if eval_set is not None:
            X_valid = self._cat_transform(X_valid)

        self._quant_fit(X_train, y_train)
        X_train = self._quant_transform(X_train)
        if eval_set is not None:
            X_valid = self._quant_transform(X_valid)

        self._train_X_encoded = X_train

        patience = self.early_stopping_rounds or 0

        estimator_range = range(self.n_estimators)
        if self.verbose:
            estimator_range = tqdm(estimator_range)

        bad_rounds = 0

        # ! YOUR CODE HERE !
        for iteration in estimator_range:
            self.partial_fit(X_train, y_train)

            if eval_set is not None:
                z_valid = self._raw_predict(X_valid)
                self.history["valid_loss"].append(self.loss_fn(y_valid, z_valid))

            if self.eval_metric is not None:
                current = self.history[self.eval_metric][-1]

                if self.best_score is None or current < self.best_score:
                    self.best_score = current
                    self.best_iteration = iteration
                    bad_rounds = 0
                else:
                    bad_rounds += 1

                if bad_rounds >= patience and patience > 0:
                    self.stopped_early = True
                    break
                    
        if use_best_model and self.best_iteration is not None:
            self.models = self.models[:self.best_iteration + 1]
            self.gammas = self.gammas[:self.best_iteration + 1]
            self.feature_masks = self.feature_masks[:self.best_iteration + 1]
        
        # чтобы было удобнее смотреть
        for key in self.history:
            self.history[key] = np.array(self.history[key])

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = self._cat_transform(X)
        X = self._quant_transform(X)
        z = self._raw_predict(X)
        proba = self.sigmoid(z)
        return np.column_stack((1.0 - proba, proba))

    def _find_optimal_gamma(
        self,
        y: np.ndarray,
        old_predictions: np.ndarray, 
        new_predictions: np.ndarray
    ) -> float:
        gammas = np.linspace(start=0, stop=1, num=100)
        losses = [
            self.loss_fn(y, old_predictions + gamma * new_predictions)
            for gamma in gammas
        ]
        return gammas[np.argmin(losses)]

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        return roc_auc_score(y == 1, self.predict_proba(X)[:, 1])

    def plot_history(self, keys: str | Iterable[str]):
        import matplotlib.pyplot as plt

        if isinstance(keys, str):
            keys = [keys]
        else:
            keys = list(keys)

        fig, ax = plt.subplots(figsize=(8, 5))

        for key in keys:
            values = np.asarray(self.history[key])
            ax.plot(np.arange(1, len(values) + 1), values, label=key)

        if self.best_iteration is not None:
            ax.axvline(self.best_iteration + 1, color="black", linestyle="--", label="best")

        ax.set_xlabel("Итерация")
        ax.set_ylabel("Значение")
        ax.grid(True)
        ax.legend()

        return fig, ax

    def _cat_fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.cat_features_ = [] if self.cat_features is None else list(self.cat_features)
        self.cat_maps_ = []
        self.cat_prior_ = float(np.mean(y == 1))

        if not self.cat_features_:
            self.cat_train_encoded_ = X
            return

        rng = np.random.default_rng(self.random_state)
        perm = rng.permutation(len(X))
        y_perm = y[perm]

        X_ordered = np.array(X, dtype=object, copy=True)

        for j in self.cat_features_:
            col = X[:, j]
            categories, inverse = np.unique(col, return_inverse=True)

            counts = np.bincount(
                inverse,
                minlength=len(categories),
            ).astype(float)

            positives = np.bincount(
                inverse,
                weights=(y == 1).astype(float),
                minlength=len(categories),
            )

            means = positives / counts
            self.cat_maps_.append((categories, means))

            _, inv_perm = np.unique(X[perm, j], return_inverse=True)
            order = np.argsort(inv_perm, kind="stable")

            inv_sorted = inv_perm[order]
            pos_sorted = (y_perm[order] == 1).astype(float)

            starts = np.r_[0, np.flatnonzero(np.diff(inv_sorted)) + 1]
            group_ids = np.repeat(
                np.arange(len(starts)),
                np.diff(np.r_[starts, len(inv_sorted)]),
            )

            cum_pos = np.r_[0.0, np.cumsum(pos_sorted)]
            pos_before = cum_pos[:-1] - cum_pos[starts][group_ids]
            count_before = np.arange(len(inv_sorted)) - starts[group_ids]

            ordered_perm = np.full(len(inv_sorted), 0.5, dtype=float)
            np.divide(
                pos_before,
                count_before,
                out=ordered_perm,
                where=count_before > 0,
            )

            encoded_perm = np.empty(len(inv_sorted), dtype=float)
            encoded_perm[order] = ordered_perm

            encoded = np.empty(len(X), dtype=float)
            encoded[perm] = encoded_perm

            X_ordered[:, j] = encoded

        self.cat_train_encoded_ = X_ordered.astype(float)

    def _cat_transform(self, X: np.ndarray) -> np.ndarray:
        if not getattr(self, "cat_features_", None):
            return X

        X_out = np.array(X, dtype=object, copy=True)

        for j, (categories, means) in zip(self.cat_features_, self.cat_maps_):
            col = X_out[:, j]

            positions = np.searchsorted(categories, col)
            positions = np.clip(positions, 0, len(categories) - 1)

            known = categories[positions] == col
            X_out[:, j] = np.where(known, means[positions], self.cat_prior_)

        return X_out.astype(float)

    def _quant_fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.quant_edges_ = {}

        if self.quantization_type is None:
            return

        cat_set = set(getattr(self, "cat_features_", []))
        n_features = X.shape[1]

        for j in range(n_features):
            if j in cat_set:
                continue

            col = X[:, j].astype(float)

            if self.quantization_type == "uniform":
                edges = np.linspace(col.min(), col.max(), self.nbins + 1)

            elif self.quantization_type == "quantile":
                edges = np.quantile(col, np.linspace(0.0, 1.0, self.nbins + 1))

            elif self.quantization_type == "piecewise":
                order = np.argsort(col, kind="stable")
                values = col[order]
                labels = (y[order] == 1).astype(float)
                prefix = np.r_[0.0, np.cumsum(labels)]

                def entropy(pos, size):
                    p = pos / size
                    p = np.clip(p, 1e-12, 1.0 - 1e-12)
                    return -p * np.log(p) - (1.0 - p) * np.log(1.0 - p)

                def best_split(left, right):
                    if right - left < 2:
                        return None

                    positions = np.arange(left + 1, right)
                    valid = values[positions - 1] < values[positions]
                    if not valid.any():
                        return None

                    positions = positions[valid]

                    n_left = positions - left
                    n_right = right - positions

                    pos_left = prefix[positions] - prefix[left]
                    pos_right = (prefix[right] - prefix[left]) - pos_left

                    h_parent = entropy(prefix[right] - prefix[left], right - left)
                    h_left = entropy(pos_left, n_left)
                    h_right = entropy(pos_right, n_right)

                    gains = (h_parent - (n_left / (right - left)) * h_left - (n_right / (right - left)) * h_right)

                    idx = np.argmax(gains)
                    if gains[idx] <= 0:
                        return None

                    split_pos = positions[idx]
                    threshold = (values[split_pos - 1] + values[split_pos]) / 2.0
                    return split_pos, threshold

                thresholds = []
                max_edges = self.nbins - 1

                def split(left, right):
                    if len(thresholds) >= max_edges:
                        return

                    result = best_split(left, right)
                    if result is None:
                        return

                    split_pos, threshold = result
                    thresholds.append(threshold)

                    split(left, split_pos)
                    split(split_pos, right)

                split(0, len(values))

                edges = np.r_[-np.inf, np.sort(thresholds), np.inf]

            else:
                raise ValueError(f"Неизвестный quantization_type: {self.quantization_type}")

            self.quant_edges_[j] = edges

    def _quant_transform(self, X: np.ndarray) -> np.ndarray:
        if self.quantization_type is None or not getattr(self, "quant_edges_", None):
            return X

        X_out = np.array(X, dtype=float, copy=True)

        for j, edges in self.quant_edges_.items():
            bins = np.digitize(X_out[:, j], edges[1:-1], right=False)
            X_out[:, j] = np.clip(bins, 0, self.nbins - 1)

        return X_out

    def get_feature_importance(self, X: np.ndarray | None = None, y: np.ndarray | None = None, type: str = "split") -> np.ndarray:
        if not self.models:
            raise ValueError("Сначала вызовите fit")

        n_features = len(self.feature_masks[0])

        if type == "split":
            importances = np.zeros(n_features, dtype=float)

            for model, gamma, mask in zip(self.models, self.gammas, self.feature_masks):
                tree_importance = np.asarray(model.feature_importances_, dtype=float)
                importances[mask] += gamma * tree_importance

            total = importances.sum()
            if total > 0:
                importances /= total

            return importances

        if type != "gain":
            raise ValueError("type должен быть 'split' или 'gain'")

        if X is None or y is None:
            raise ValueError("Для type='gain' нужны X и y")

        X = np.asarray(X)
        y = np.asarray(y)

        if (
            getattr(self, "_train_X_raw", None) is not None
            and X.shape == self._train_X_raw.shape
            and np.array_equal(X, self._train_X_raw)
        ):
            X_enc = self._train_X_encoded
        else:
            X_enc = self._quant_transform(self._cat_transform(X))

        importances = np.zeros(n_features, dtype=float)
        z = np.zeros(len(X_enc))

        for model, gamma, mask in zip(self.models, self.gammas, self.feature_masks):
            X_sub = X_enc[:, mask]
            global_indices = np.flatnonzero(mask)

            tree = model.tree_
            nodes = np.zeros(len(X_sub), dtype=int)

            while True:
                features = tree.feature[nodes]
                is_split = features >= 0

                if not is_split.any():
                    break

                idx = np.flatnonzero(is_split)
                node_idx = nodes[idx]
                feat = features[idx]

                go_left = X_sub[idx, feat] <= tree.threshold[node_idx]
                child = np.where(go_left, tree.children_left[node_idx], tree.children_right[node_idx])

                value_parent = tree.value[node_idx, 0, 0]
                value_child = tree.value[child, 0, 0]

                pred_parent = (z[idx] + self.learning_rate * gamma * value_parent)
                pred_child = (z[idx] + self.learning_rate * gamma * value_child)

                loss_parent = np.logaddexp(0.0, -y[idx] * pred_parent)
                loss_child = np.logaddexp(0.0, -y[idx] * pred_child)

                np.add.at(importances, global_indices[feat], loss_parent - loss_child)

                nodes[idx] = child

            z += self.learning_rate * gamma * np.ravel(model.predict(X_sub))

        importances = np.clip(importances, 0.0, None)

        total = importances.sum()
        if total > 0:
            importances /= total

        return importances


