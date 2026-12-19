#!/usr/bin/env python3
"""Fit two small retention policies offline and export a local C++ header.

Use OPENBLAS_NUM_THREADS=1. Inputs to both policies stop at the current
route. Only the training target sees the next three routes.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from jepa_data import training


def features(layer, rank, score, history):
    # Integer inputs, normalized here and in the generated header.
    return [1., layer / 26., (7 - rank) / 6., score / 512.,
            *(float(i != 0) for i in history),
            *((7 - i) / 6. if i else 0. for i in history)]


def examples(traces):
    x, y = [], []
    for _, steps in traces:
        for layer, routes in enumerate(zip(*steps), 1):
            scores = [0] * 64
            history = [[0] * 4 for _ in scores]
            for t, ids in enumerate(routes[:-3]):
                scores = [7 * s // 8 for s in scores]
                now = [0] * 64
                for rank, expert in enumerate(ids, 1):
                    scores[expert] += 64
                    now[expert] = rank
                    x.append(features(layer, rank, scores[expert], history[expert]))
                    # Future representation includes use and which rank, at three horizons.
                    y.append([int(b) for route in routes[t+1:t+4]
                              for b in (expert in route, *(expert == i for i in route))])
                history = [[r, *h[:3]] for r, h in zip(now, history)]
    return np.array(x), np.array(y, dtype=float)


def adam(params, gradients, steps=300):
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    for t in range(1, steps + 1):
        for i, grad in enumerate(gradients()):
            m[i] = .9 * m[i] + .1 * grad
            v[i] = .999 * v[i] + .001 * grad ** 2
            params[i] -= .03 * (m[i] / (1 - .9**t)) / (np.sqrt(v[i] / (1 - .999**t)) + 1e-8)


def fit():
    traces = training()
    x, y = examples(traces)
    n, width = x.shape
    direct = np.zeros(width)

    def logistic():
        diff = 1 / (1 + np.exp(-(x @ direct))) - y[:, 0]
        return [x.T @ diff / n]

    adam([direct], logistic)

    # JEPA-inspired asymmetric encoders. Learn a non-collapsed target
    # embedding by PCA on training futures only, then freeze it.
    centered = y - y.mean(axis=0)
    values, vectors = np.linalg.eigh(centered.T @ centered / n)
    basis = vectors[:, -4:]
    basis *= np.sign(basis[np.argmax(abs(basis), axis=0), np.arange(4)])
    z = centered @ basis
    if values[-4] <= 1e-6:
        raise ValueError("Degenerate target embedding")
    rng = np.random.default_rng(19)
    encoder = rng.normal(0., .25, (width, 12))
    predictor = rng.normal(0., .1, (12, 4))

    def regression():
        h = np.tanh(x @ encoder)
        dz = (h @ predictor - z) / n
        return [x.T @ ((dz @ predictor.T) * (1 - h*h)), h.T @ dz]

    adam([encoder, predictor], regression)
    # Fold the fixed inverse projection into the predictor for inference.
    # Ranking is unaffected by the constant training mean or a sigmoid.
    params = [np.round(a, 10) for a in (direct, encoder, predictor @ basis[0])]
    info = dict(training_steps={name: len(steps) for name, steps in traces},
                examples=n, latent_dims=4, target_variance_fraction=float(sum(values[-4:]) / sum(values)),
                direct_parameter_bytes=params[0].nbytes,
                jepa_parameter_bytes=params[1].nbytes + params[2].nbytes,
                numpy=np.__version__)
    return params, info


def predict(params, x, latent):
    direct, encoder, head = params
    score = np.tanh(x @ encoder) @ head if latent else x @ direct
    return np.rint(score * 100000).astype(int)


def header(params):
    def array(a):
        return '{' + ', '.join(f'{v:.10f}' for v in a.flat) + '}'
    direct, encoder, head = map(array, params)
    return f"""// Generated locally by jepa_train.py. Only for Kimi retention experiments.
#pragma once
#include <cmath>
inline int jepa_score(bool latent, int layer, int rank, int score,
                      int p1, int p2, int p3, int p4) {{
    static constexpr double direct[] = {direct};
    static constexpr double encoder[] = {encoder};
    static constexpr double head[] = {head};
    double x[12] = {{1., layer/26., (7-rank)/6., score/512.}};
    const int prior[] = {{p1,p2,p3,p4}};
    for (int i=0; i<4; ++i) {{
        x[4+i] = prior[i] != 0;
        x[8+i] = prior[i] ? (7-prior[i])/6. : 0.;
    }}
    double value = 0.;
    if (latent) {{
        for (int j=0; j<12; ++j) {{
            double h = 0.;
            for (int k=0; k<12; ++k) h += x[k] * encoder[k*12+j];
            value += std::tanh(h) * head[j];
        }}
    }} else {{
        for (int k=0; k<12; ++k) value += x[k] * direct[k];
    }}
    return static_cast<int>(std::nearbyint(value * 100000.));
}}
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--header", required=True, type=Path)
    args = parser.parse_args()
    params, info = fit()
    data = header(params).encode()
    args.header.write_bytes(data)
    print(json.dumps(dict(info, header_sha256=hashlib.sha256(data).hexdigest()), indent=2))
