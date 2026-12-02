"""Shared crack-segmentation metrics for the COMP11131 group project.

Scores are accumulated over ALL pixels of a set of tiles (not averaged per tile), so tiles with
more crack pixels count more. Strict metrics compare pixels exactly; tolerance metrics (F1_tol)
accept a predicted crack pixel within `tol` px of a true crack (and vice versa), because thin-crack
labels are themselves uncertain by a pixel or two.
"""
import numpy as np
import cv2


def _disk(radius):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))


class Scores:
    def __init__(self, tol=2):
        self.tol = tol
        self.tp = self.fp = self.fn = 0             # strict counts
        self.tp_p = self.n_pred = 0                  # tolerance precision: predicted pixels near a true crack
        self.tp_r = self.n_true = 0                  # tolerance recall: true pixels near a predicted crack

    def add(self, pred, truth):
        """Add one tile. pred and truth: same-shape arrays, crack = 1/True."""
        pred, truth = pred.astype(bool), truth.astype(bool)
        self.tp += int(np.sum(pred & truth))
        self.fp += int(np.sum(pred & ~truth))
        self.fn += int(np.sum(~pred & truth))
        k = _disk(self.tol)
        truth_near = cv2.dilate(truth.astype(np.uint8), k).astype(bool)
        pred_near = cv2.dilate(pred.astype(np.uint8), k).astype(bool)
        self.tp_p += int(np.sum(pred & truth_near)); self.n_pred += int(pred.sum())
        self.tp_r += int(np.sum(truth & pred_near)); self.n_true += int(truth.sum())

    def result(self):
        e = 1e-9
        p = self.tp / (self.tp + self.fp + e)
        r = self.tp / (self.tp + self.fn + e)
        pt = self.tp_p / (self.n_pred + e)
        rt = self.tp_r / (self.n_true + e)
        return {"precision": p, "recall": r, "F1": 2 * p * r / (p + r + e),
                "IoU": self.tp / (self.tp + self.fp + self.fn + e),
                "precision_tol": pt, "recall_tol": rt, "F1_tol": 2 * pt * rt / (pt + rt + e)}
