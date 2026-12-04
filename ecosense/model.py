"""Partial categorical Naive Bayes over train-fitted sensor encodings."""

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax, xlogy
from sklearn.tree import DecisionTreeClassifier

from .data import CLASSES, SENSORS, TARGET

MISSING = -1
EMPTY = (MISSING,) * len(SENSORS)


@dataclass
class PartialModel:
    encoders: tuple
    leaves: tuple
    log_prior: np.ndarray
    likelihoods: tuple
    temperature: float = 1.0

    def encode(self, sensor, values):
        # Match the tree's float32 inputs while traversing one small tree.
        values = np.asarray(values, dtype=np.float32)
        tree = self.encoders[sensor].tree_
        node = 0
        feature, threshold = tree.feature, tree.threshold
        left, right = tree.children_left, tree.children_right
        while left[node] != right[node]:
            node = left[node] if float(values[feature[node]]) <= threshold[node] else right[node]
        return self.leaves[sensor].index(node)

    def encode_frame(self, frame):
        return [
            np.searchsorted(leaves, tree.apply(frame[list(sensor.columns)].to_numpy()))
            for sensor, tree, leaves in zip(SENSORS, self.encoders, self.leaves)
        ]

    def table(self):
        states = list(product(*(range(MISSING, len(leaves)) for leaves in self.leaves)))
        log_joint = np.tile(self.log_prior, (len(states), 1))
        for index, likelihood in enumerate(self.likelihoods):
            observed = np.asarray([state[index] for state in states])
            mask = observed != MISSING
            log_joint[mask] += np.log(likelihood[:, observed[mask]].T)
        raw = softmax(log_joint, axis=1)
        calibrated = softmax(log_joint / self.temperature, axis=1)
        entropy = -xlogy(raw, raw).sum(axis=1)
        indices = {state: index for index, state in enumerate(states)}
        table = {}
        for row, state in enumerate(states):
            gains = []
            for sensor, outcome in enumerate(state):
                if outcome != MISSING:
                    gains.append(0.0)
                    continue
                weights = raw[row] @ self.likelihoods[sensor]
                children = [indices[state[:sensor] + (leaf,) + state[sensor + 1:]]
                            for leaf in range(len(weights))]
                gains.append(max(0.0, entropy[row] - float(weights @ entropy[children])))
            table[state] = (tuple(map(float, calibrated[row])), tuple(gains))
        return table


def fit_model(frame, max_leaves=5):
    y = frame[TARGET].to_numpy()
    prior = np.bincount(y, minlength=len(CLASSES)) + 1.0
    encoders, leaves, likelihoods = [], [], []
    for sensor in SENSORS:
        x = frame[list(sensor.columns)].to_numpy()
        tree = DecisionTreeClassifier(max_leaf_nodes=max_leaves, min_samples_leaf=40, random_state=17)
        tree.fit(x, y)
        codes = tree.apply(x)
        categories = tuple(np.unique(codes))
        counts = np.ones((len(CLASSES), len(categories)))
        np.add.at(counts, (y, np.searchsorted(categories, codes)), 1)
        encoders.append(tree)
        leaves.append(categories)
        likelihoods.append(counts / counts.sum(axis=1, keepdims=True))
    return PartialModel(tuple(encoders), tuple(leaves), np.log(prior / prior.sum()),
                        tuple(likelihoods))


def calibrate(model, frame):
    """Fit a single temperature to all 32 masks with equal mask weight."""
    y = frame[TARGET].to_numpy()
    contributions = [
        np.log(likelihood[:, codes].T)
        for likelihood, codes in zip(model.likelihoods, model.encode_frame(frame))
    ]
    logits = []
    for mask in product((False, True), repeat=len(SENSORS)):
        joint = np.tile(model.log_prior, (len(y), 1))
        for present, contribution in zip(mask, contributions):
            if present:
                joint += contribution
        logits.append(joint)
    logits = np.vstack(logits)
    targets = np.tile(y, 2 ** len(SENSORS))

    def nll(temperature):
        scaled = logits / temperature
        return float(np.mean(logsumexp(scaled, axis=1) - scaled[np.arange(len(targets)), targets]))

    model.temperature = float(np.exp(minimize_scalar(
        lambda log_temperature: nll(np.exp(log_temperature)),
        bounds=(-2.3, 2.3), method="bounded",
    ).x))
    return {"temperature": model.temperature, "calibration_nll_before": nll(1.0),
            "calibration_nll_after": nll(model.temperature)}
