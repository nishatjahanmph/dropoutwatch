"""dropoutwatch - a transparent baseline model for missed follow-up and program drop-out.

Fits a regularised logistic regression that a program manager can read as odds
ratios, tests it on the most recent records, and compares it with the plain
base rate. It is meant to be the baseline every more complex model has to beat.

    dropoutwatch fit visits.csv --outcome missed_next --model model.json
    dropoutwatch score new.csv --model model.json -o scored.csv

Predictors are every column except the outcome and any --ignore columns.
Columns whose values are all numbers are treated as numeric; all others as
categories. Missing values are kept: numeric gaps get the mean plus a
"missing" flag, category gaps become their own level, because in program data
a missing record is often itself a warning sign.

Standard library only. Decision support for program staff; not a diagnosis.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter

__version__ = "0.1.0"
MISSING = {"", "NA", "N/A", "null", "NULL", "."}


# ------------------------------------------------------------------ small numeric helpers
def _sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def _solve(a, b):
    """Solve a x = b by Gaussian elimination with partial pivoting."""
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(m[r][c]))
        if abs(m[piv][c]) < 1e-12:
            raise ValueError("model cannot be fitted: predictors are redundant")
        m[c], m[piv] = m[piv], m[c]
        for r in range(c + 1, n):
            f = m[r][c] / m[c][c]
            if f:
                for k in range(c, n + 1):
                    m[r][k] -= f * m[c][k]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        x[r] = (m[r][n] - sum(m[r][k] * x[k] for k in range(r + 1, n))) / m[r][r]
    return x


def fit_logistic(X, y, l2=1.0, max_iter=50, tol=1e-8):
    """Newton-Raphson logistic regression. X rows start with the intercept 1.0.
    The L2 penalty is not applied to the intercept."""
    n, p = len(X), len(X[0])
    beta = [0.0] * p
    for _ in range(max_iter):
        grad = [0.0] * p
        hess = [[0.0] * p for _ in range(p)]
        for xi, yi in zip(X, y):
            mu = _sigmoid(sum(b * v for b, v in zip(beta, xi)))
            w = mu * (1 - mu)
            d = yi - mu
            for j in range(p):
                if xi[j]:
                    grad[j] += d * xi[j]
                    wj = w * xi[j]
                    row = hess[j]
                    for k in range(j, p):
                        row[k] += wj * xi[k]
        for j in range(p):
            for k in range(j):
                hess[j][k] = hess[k][j]
        for j in range(1, p):
            grad[j] -= l2 * beta[j]
            hess[j][j] += l2
        step = _solve(hess, grad)
        beta = [b + s for b, s in zip(beta, step)]
        if max(abs(s) for s in step) < tol:
            break
    return beta


def auc(y, scores):
    """Area under the ROC curve by ranks (ties share the average rank)."""
    pos = sum(y)
    neg = len(y) - pos
    if pos == 0 or neg == 0:
        return None
    order = sorted(range(len(y)), key=lambda i: scores[i])
    ranks = [0.0] * len(y)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return (sum(r for r, yi in zip(ranks, y) if yi) - pos * (pos + 1) / 2) / (pos * neg)


def brier(y, scores):
    return sum((s - yi) ** 2 for s, yi in zip(scores, y)) / len(y)


# ------------------------------------------------------------------ data handling
def read_rows(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        return list(reader.fieldnames or []), list(reader)


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def build_spec(rows, predictors, min_level=10):
    """Decide how each predictor is encoded, from the training rows only."""
    spec = []
    for name in predictors:
        vals = [(r.get(name) or "").strip() for r in rows]
        present = [v for v in vals if v not in MISSING]
        nums = [_num(v) for v in present]
        if present and all(x is not None for x in nums) and len(set(present)) > 2:
            mean = sum(nums) / len(nums)
            sd = math.sqrt(sum((x - mean) ** 2 for x in nums) / len(nums)) or 1.0
            spec.append({"name": name, "kind": "numeric", "mean": mean, "sd": sd,
                         "has_missing": len(present) < len(vals)})
        else:
            counts = Counter(v if v not in MISSING else "(missing)" for v in vals)
            levels = [lv for lv, c in counts.most_common() if c >= min_level]
            if not levels:
                continue
            spec.append({"name": name, "kind": "category", "reference": levels[0], "levels": levels[1:]})
    return spec


def feature_names(spec):
    names = ["(intercept)"]
    for s in spec:
        if s["kind"] == "numeric":
            names.append(f"{s['name']} (per 1 SD = {s['sd']:.3g})")
            if s["has_missing"]:
                names.append(f"{s['name']} missing")
        else:
            names += [f"{s['name']} = {lv} (vs {s['reference']})" for lv in s["levels"]]
    return names


def encode(row, spec):
    x = [1.0]
    for s in spec:
        raw = (row.get(s["name"]) or "").strip()
        if s["kind"] == "numeric":
            v = _num(raw) if raw not in MISSING else None
            x.append(0.0 if v is None else (v - s["mean"]) / s["sd"])
            if s["has_missing"]:
                x.append(1.0 if v is None else 0.0)
        else:
            lv = raw if raw not in MISSING else "(missing)"
            x += [1.0 if lv == level else 0.0 for level in s["levels"]]
    return x


def parse_outcome(rows, outcome, positive="1"):
    y = []
    for line, r in enumerate(rows, start=2):
        v = (r.get(outcome) or "").strip()
        if v in MISSING:
            raise ValueError(f"line {line}: outcome '{outcome}' is missing")
        y.append(1 if v == positive else 0)
    return y


# ------------------------------------------------------------------ fit / score
def fit(rows, outcome, ignore=(), positive="1", holdout=0.25, l2=1.0, min_level=10):
    """Fit on the first rows, test on the last `holdout` share (file order = time order)."""
    if not rows:
        raise ValueError("no rows")
    predictors = [c for c in rows[0].keys() if c != outcome and c not in ignore]
    y = parse_outcome(rows, outcome, positive)
    cut = len(rows) - int(round(len(rows) * holdout)) if holdout else len(rows)
    train, test = rows[:cut], rows[cut:]
    ytr, yte = y[:cut], y[cut:]
    if sum(ytr) < 10 or len(ytr) - sum(ytr) < 10:
        raise ValueError("need at least 10 records with and 10 without the outcome to fit")
    spec = build_spec(train, predictors, min_level)
    beta = fit_logistic([encode(r, spec) for r in train], ytr, l2=l2)
    model = {"tool": "dropoutwatch", "version": __version__, "outcome": outcome, "positive": positive,
             "l2": l2, "spec": spec, "features": feature_names(spec), "coefficients": beta,
             "n_train": len(train), "base_rate": sum(ytr) / len(ytr)}
    if test:
        p = [predict(model, r) for r in test]
        base = [model["base_rate"]] * len(test)
        model["holdout"] = {
            "n": len(test), "outcome_rate": sum(yte) / len(yte), "mean_predicted": sum(p) / len(p),
            "auc": auc(yte, p), "brier": brier(yte, p), "brier_base_rate": brier(yte, base)}
    return model


def predict(model, row):
    x = encode(row, model["spec"])
    return _sigmoid(sum(b * v for b, v in zip(model["coefficients"], x)))


def reasons(model, row, top=2):
    """The features that push this record's risk up the most, as plain labels."""
    x = encode(row, model["spec"])
    parts = sorted(((b * v, v, name) for b, v, name in
                    zip(model["coefficients"][1:], x[1:], model["features"][1:])), reverse=True)
    out = []
    for contrib, v, name in parts[:top]:
        if contrib <= 0.05:
            break
        base = name.split(" (")[0]
        if "(per 1 SD" in name:
            # a positive contribution comes from a value above the mean (v > 0) or below it (v < 0)
            out.append(f"{base} is {'high' if v > 0 else 'low'} ({(row.get(base) or '').strip()})")
        else:
            out.append(base)
    return out


def summary(model):
    lines = [f"Outcome: {model['outcome']} = {model['positive']}   training records: {model['n_train']}   "
             f"base rate: {100 * model['base_rate']:.1f}%", "",
             f"{'feature':<52}{'odds ratio':>11}"]
    for name, b in zip(model["features"][1:], model["coefficients"][1:]):
        lines.append(f"{name:<52}{math.exp(b):>11.2f}")
    h = model.get("holdout")
    if h:
        lines += ["", f"Tested on the most recent {h['n']} records:",
                  f"  outcome rate {100 * h['outcome_rate']:.1f}%, mean predicted {100 * h['mean_predicted']:.1f}%",
                  f"  AUC {h['auc']:.3f}" if h["auc"] is not None else "  AUC not available (one class only)",
                  f"  Brier score {h['brier']:.4f}  (base rate alone: {h['brier_base_rate']:.4f}; lower is better)"]
        if h["brier"] >= h["brier_base_rate"]:
            lines.append("  WARNING: the model is no better than the base rate on recent records.")
    lines += ["", "An odds ratio above 1 means higher odds of the outcome. These are associations in",
              "this program's records, not causes. Check performance for each group before use."]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="dropoutwatch", description=__doc__.splitlines()[0])
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("fit", help="fit and test the baseline model")
    p.add_argument("data"); p.add_argument("--outcome", required=True)
    p.add_argument("--positive", default="1", help="outcome value that means 'missed' (default 1)")
    p.add_argument("--ignore", default="", help="comma-separated columns to leave out (ids, dates)")
    p.add_argument("--holdout", type=float, default=0.25, help="share of most recent rows used for testing")
    p.add_argument("--l2", type=float, default=1.0); p.add_argument("--model", help="write the model to this JSON file")
    p = sub.add_parser("score", help="add risk and reasons to a CSV file")
    p.add_argument("data"); p.add_argument("--model", required=True); p.add_argument("-o", "--out", required=True)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "fit":
            _, rows = read_rows(a.data)
            model = fit(rows, a.outcome, [c for c in a.ignore.split(",") if c], a.positive, a.holdout, a.l2)
            print(summary(model))
            if a.model:
                with open(a.model, "w", encoding="utf-8") as f:
                    json.dump(model, f, indent=2)
        else:
            with open(a.model, encoding="utf-8") as f:
                model = json.load(f)
            fields, rows = read_rows(a.data)
            with open(a.out, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=fields + ["risk", "reason_1", "reason_2"])
                w.writeheader()
                for r in rows:
                    why = reasons(model, r) + ["", ""]
                    w.writerow({**r, "risk": f"{predict(model, r):.3f}", "reason_1": why[0], "reason_2": why[1]})
            print(f"scored {len(rows)} records -> {a.out}")
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
