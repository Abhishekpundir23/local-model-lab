#!/usr/bin/env python3
"""Calibrate two fixed retention margins on the original five training traces."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import jepa_equal as equal
import jepa_train as pilot
from jepa_data import training

EQUAL_SHA = "85a10648960c7153a6f33e539ef382997d5ffb63732eadd30875c54531929c86"


def candidates(recent, predicted):
    """Return two pairs of indices and predicted gain, preserving router ties."""
    indices = range(6)
    ranked = sorted(indices, key=lambda j: -recent[j])[:2]
    proposed = sorted(indices, key=lambda j: -predicted[j])[:2]
    gap = sum(int(predicted[j]) for j in proposed) - sum(int(predicted[j]) for j in ranked)
    return ranked, proposed, gap


def threshold(samples):
    """Nearest-rank 75th percentile among strictly positive pair advantages."""
    positive = sorted(s for s in samples if s > 0)
    if not positive:
        raise ValueError("No positive calibration gaps")
    cutoff = positive[(3 * len(positive) - 1) // 4]
    return dict(cutoff=cutoff, positive=len(positive), accepted=sum(s >= cutoff for s in positive))


def fit():
    params, info = equal.fit()
    if hashlib.sha256(equal.header(params).encode()).hexdigest() != EQUAL_SHA:
        raise ValueError("Unexpected equal-size scoring network")
    # Use exactly the complete windows in the training split. The order in
    # each group of six is the actual router order. No outcomes enter the cutoff.
    x, _ = pilot.examples(training())
    recent = np.rint(512 * x[:, 3]).astype(int).reshape(-1, 6)
    details = {}
    for mode in ("direct", "jepa"):
        scores = equal.predict(params, x, mode == "jepa").reshape(-1, 6)
        gaps = [candidates(r, s)[2] for r, s in zip(recent, scores, strict=True)]
        details[mode] = threshold(gaps)
    info.update(calibration=details, equal_header_sha256=EQUAL_SHA, calibration_visits=len(recent))
    return (params, details), info


def header(fitted):
    params, details = fitted
    return equal.header(params) + (
        "// Minimal predicted advantage of the proposed pair over recent use.\n"
        f"static constexpr int direct_margin = {details['direct']['cutoff']};\n"
        f"static constexpr int jepa_margin = {details['jepa']['cutoff']};\n"
    )


def predict(fitted, x, latent):
    params, _ = fitted
    return equal.predict(params, x, latent)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--header", type=Path, required=True)
    args = parser.parse_args()
    fitted, info = fit()
    data = header(fitted).encode()
    args.header.write_bytes(data)
    print(json.dumps(dict(info, header_sha256=hashlib.sha256(data).hexdigest()), indent=2))
