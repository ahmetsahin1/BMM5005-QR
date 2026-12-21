"""Ek ölçek ve işlem sırası kontrollerinin bağımsız denetimi."""
from pathlib import Path
import csv
import unittest
from unittest.mock import patch
import numpy as np
from threadpoolctl import threadpool_limits
from olcek_kontrolu import dengele, toplu_cgs, toplu_mgs
from qr_yontemleri import YONTEMLER

KOK = Path(__file__).resolve().parent


def oku(ad):
    with (KOK/"sonuclar/makale/ek_olcek"/ad).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


class TestOlcek(unittest.TestCase):
    def test_us_ve_ters_donusum(self):
        A = np.diag([0.25, 1., 1.5, 2., 512.])
        B, d = dengele(A)
        np.testing.assert_array_equal(d, [2, 0, 0, -1, -9])
        np.testing.assert_array_equal(B, A @ np.diag(2.**d))
        np.testing.assert_array_equal(np.ldexp(B, -d), A)
        with self.assertRaises(ValueError):
            dengele(np.zeros((3, 2)))

    def test_kucuk_ornekte_toplu_yontemler(self):
        A = np.array([[3., 1., 2.], [4., 3., 1.], [0., 0., 2.]])
        with patch("numpy.linalg.qr", side_effect=AssertionError("Hazır QR")):
            for qr in (toplu_cgs, toplu_mgs):
                Q,R = qr(A)
                np.testing.assert_allclose(Q.T@Q, np.eye(3), atol=1e-13)
                np.testing.assert_allclose(Q@R, A, atol=1e-13)
                np.testing.assert_allclose(R, [[5,3,2],[0,1,-1],[0,0,2]], atol=1e-13)

    def test_pozitif_olcekleme(self):
        A = np.array([[1.,2.,0.],[3.,1.,0.],[0.,1.,2.],[2.,-1.,-3.]])
        B, us = dengele(A)
        with threadpool_limits(limits=1,user_api="blas"):
            for qr in YONTEMLER.values():
                Q, R = qr(A)
                Qb, Rb = qr(B)
                np.testing.assert_allclose(Qb, Q, atol=1e-13)
                np.testing.assert_allclose(Rb, R @ np.diag(2.**us), atol=1e-13)

    def test_kayitli_veri_ve_kararlar(self):
        data, usler, toplu = oku("olcek.csv"), oku("usler.csv"), oku("toplu.csv")
        self.assertEqual([len(x) for x in (data,usler,toplu)],[6,366,16])
        with np.load(KOK/"sonuclar/makale/carpanlar.npz",allow_pickle=False) as z:
            A = z["A"]
        with threadpool_limits(limits=1,user_api="blas"):
            for yon, M in [("A", A),("AT",A.T)]:
                t = [r for r in usler if r["matrix"]==yon]
                self.assertEqual([int(r["j"]) for r in t],list(range(1,184)))
                B = M @ np.diag([2.**int(r["exponent"]) for r in t])
                norms = np.linalg.norm(B,axis=0)
                self.assertTrue(np.all((norms>=1)&(norms<2)))
                k = np.linalg.cond(B)
                for r in data:
                    if r["matrix"] == yon:
                        self.assertAlmostEqual(k/float(r["kappa_after"]),1,delta=1e-4)
                        self.assertEqual(r["q_equal"],"True")
                        self.assertEqual(r["r_scaled_equal"],"True")
                        self.assertEqual(r["orth_before"],r["orth_after"])
                        self.assertLess(float(r["rec_after"]),1e-12)
        for r in toplu:
            oran=float(r["e_orth"])/float(r["approx_paper"])
            self.assertEqual(r["matched"]=="True",.1<=oran<=10)
            self.assertLess(float(r["full_rec"]),1e-12)
