#!/usr/bin/env python3
"""Give single-step regression the same inference budget as the frozen JEPA head."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import jepa_train as pilot
from jepa_data import training

PILOT_HEADER = "16b9d4aa88f4544d9574364e210585848ccf3068e25b2068f4148abe167dae4e"


def direct_fit(x, reuse):
    """Fit a scalar target using the pilot's seed, context encoder, MSE and Adam."""
    rng = np.random.default_rng(19)
    encoder = rng.normal(0., .25, (x.shape[1], 12))
    head = rng.normal(0., .1, 12)
    target = reuse - reuse.mean()

    def regression():
        h = np.tanh(x @ encoder)
        error = (h @ head - target) / len(x)
        return [x.T @ ((error[:, None] * head) * (1 - h*h)), h.T @ error]

    pilot.adam([encoder, head], regression)
    return np.round(encoder, 10), np.round(head, 10)


def fit():
    old, info = pilot.fit()
    if hashlib.sha256(pilot.header(old).encode()).hexdigest() != PILOT_HEADER:
        raise ValueError("Frozen JEPA training output changed")
    x, y = pilot.examples(training())
    encoder, head = direct_fit(x, y[:, 0])
    info.update(direct_parameter_bytes=encoder.nbytes + head.nbytes,
                pilot_header_sha256=PILOT_HEADER, hidden_units=12, direct_target="next_use_centered")
    return (encoder, head, old[1], old[2]), info


def predict(params, x, latent):
    encoder, head = params[2:] if latent else params[:2]
    return np.rint((np.tanh(x @ encoder) @ head) * 100000).astype(int)


def header(params):
    def array(a):
        return '{' + ', '.join(f'{v:.10f}' for v in a.flat) + '}'

    de, dh, je, jh = map(array, params)
    return f"""// Generated locally by jepa_equal.py. For research only.
#pragma once
#include <cmath>
inline int jepa_score(bool latent, int layer, int rank, int score,
                      int p1, int p2, int p3, int p4) {{
    static constexpr double direct_encoder[] = {de};
    static constexpr double direct_head[] = {dh};
    static constexpr double jepa_encoder[] = {je};
    static constexpr double jepa_head[] = {jh};
    const double * encoder = latent ? jepa_encoder : direct_encoder;
    const double * head = latent ? jepa_head : direct_head;
    double x[12] = {{1., layer/26., (7-rank)/6., score/512.}};
    const int prior[] = {{p1,p2,p3,p4}};
    for (int i=0; i<4; ++i) {{
        x[4+i] = prior[i] != 0;
        x[8+i] = prior[i] ? (7-prior[i])/6. : 0.;
    }}
    double value = 0.;
    for (int j=0; j<12; ++j) {{
        double h = 0.;
        for (int k=0; k<12; ++k) h += x[k] * encoder[k*12+j];
        value += std::tanh(h) * head[j];
    }}
    return static_cast<int>(std::nearbyint(value * 100000.));
}}
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--header", type=Path, required=True)
    args = parser.parse_args()
    params, info = fit()
    data = header(params).encode()
    args.header.write_bytes(data)
    print(json.dumps(dict(info, header_sha256=hashlib.sha256(data).hexdigest()), indent=2))
