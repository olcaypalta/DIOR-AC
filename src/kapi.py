# Code produced by Olcay PALTA
import json
import os

import cv2
import numpy as np

from onarim import satir_doldur, serit_gider

LAP = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)


def sifir_satir(y):
    return float(np.all(y == 0, axis=(1, 2)).mean())


def serit_skoru(y):
    g = y.astype(np.float32).mean(axis=2)
    d = np.diff(g.mean(axis=0))
    return float(1.4826 * np.median(np.abs(d - np.median(d))))


def gurultu_sigma(y):
    g = y.astype(np.float32).mean(axis=2)
    r = cv2.filter2D(g, -1, LAP)[1:-1, 1:-1]
    return float(1.4826 * np.median(np.abs(r)) / 6.0)


def istatistik(y):
    z = sifir_satir(y)
    y1 = satir_doldur(y) if z > 0 else y
    s = serit_skoru(y1)
    return z, s, gurultu_sigma(y1), gurultu_sigma(serit_gider(y1))


class Kapi:
    def __init__(self, ayar, h_sabit=None):
        if isinstance(ayar, str):
            ayar = json.load(open(ayar))
        self.tz, self.ts, self.tn, self.a = ayar["tz"], ayar["ts"], ayar["tn"], ayar["a"]
        self.h_sabit = h_sabit

    def __call__(self, y):
        adim = []
        if sifir_satir(y) > self.tz:
            y = satir_doldur(y)
            adim.append("L")
        if serit_skoru(y) > self.ts:
            y = serit_gider(y)
            adim.append("S")
        sg = gurultu_sigma(y)
        if sg > self.tn:
            h = float(self.a * sg) if self.h_sabit is None else self.h_sabit
            y = cv2.fastNlMeansDenoisingColored(y, None, h, h, 7, 21)
            adim.append("N")
        return y, "".join(adim)
