"""Evaluation on exported predictions. Detection uses all-point AP at one IoU."""

import numpy as np


def accuracy(y, p):
    return float(np.mean(np.asarray(y) == np.asarray(p)))


def leakage(y, p, error=lambda a, b: (a != b).astype(float), eps=0):
    return float(np.mean(error(np.asarray(p), np.asarray(y)) <= eps))


def map_at(gt, pred, threshold=0.5):
    # gt rows: image, class, xmin, ymin, xmax, ymax. predictions append score.
    gt = np.array(gt, dtype=float).reshape(-1, 6)
    pred = np.array(pred, dtype=float).reshape(-1, 7)
    if not len(gt):
        raise ValueError("missing labels")
    scores = []
    for cls in np.unique(gt[:, 1]):
        g = gt[gt[:, 1] == cls]
        used = set()
        hits = []
        for row in sorted(pred[pred[:, 1] == cls], key=lambda x: -x[-1]):
            a, b = row[2:4], row[4:6]
            area = lambda w: np.maximum(w, 0).prod(axis=-1)
            intersect = area(np.minimum(g[:, 4:], b) - np.maximum(g[:, 2:4], a))
            iou = intersect / np.maximum(
                1e-12, area(g[:, 4:] - g[:, 2:4]) + area(b - a) - intersect
            )
            iou[g[:, 0] != row[0]] = 0
            k = int(iou.argmax())
            ok = iou[k] >= threshold and k not in used
            if ok:
                used.add(k)
            hits.append(ok)
        tp = np.cumsum(hits)
        r = np.r_[0, tp / len(g), 1]
        p = np.r_[0, tp / np.arange(1, len(hits) + 1), 0]
        scores.append(np.diff(r) @ np.maximum.accumulate(p[::-1])[::-1][1:])
    return float(np.mean(scores))


def cost(dfc, protected):
    return np.maximum(0, np.asarray(dfc) - np.asarray(protected))
