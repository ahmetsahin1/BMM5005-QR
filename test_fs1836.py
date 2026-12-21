"""FS1836 • giriş, grafik referansı, karar ve kaydedilen çıktılar."""
import csv
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_limits

from fs1836 import (MTX, REF, diklik, eslesme, plan_ve_referans, karsilastir,
                    matris_oku, kaynaklar, deney)
from grafik import tablo_oku


class TestFS1836(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kok = Path(__file__).resolve().parent
        cls.veri = kaynaklar(cls.kok)
        cls.plan, cls.ref = plan_ve_referans(cls.veri)
        cls.p = cls.plan["reproduction"]
        cls.A, cls.bilgi = matris_oku(cls.veri,cls.p)

    def test_girdi_ve_yon(self):
        self.assertEqual(self.A.shape, (183,183))
        self.assertEqual(np.count_nonzero(self.A[:,0]),105)
        self.assertEqual(np.count_nonzero(self.A[0,:]),56)
        self.assertEqual(self.bilgi["explicit_zeros"],69)
        self.assertTrue(self.bilgi["mtx_equals_hb"])
        self.assertEqual(np.count_nonzero(self.A),1000)
        self.assertTrue(1.7367e11 < self.bilgi["kappa_2"] < 1.7369e11)

    def test_bozen_degisim(self):
        for ad in (MTX, REF):
            with self.assertRaises(ValueError):
                plan_ve_referans({**self.veri, ad:self.veri[ad]+b"x"})

    def test_piksel_okumalari(self):
        with (self.kok/REF).open(encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                beklenen = (101.5-float(r["y_px"]))/35.47
                self.assertLess(abs(beklenen-np.log10(float(r["approx_e_orth"]))),.05)

    def test_frobenius_on_ek(self):
        Q = np.array([[1.,0.,1.],[0.,1.,0.],[0.,0.,0.]])
        self.assertEqual(diklik(Q,2),0)
        self.assertAlmostEqual(diklik(Q,3),np.sqrt(2))

    def test_esik_ve_sifir(self):
        self.assertEqual(eslesme(0,1,1),(None,False))
        for y, beklenen in [(0.099,False),(0.1,True),(10.,True),(10.01,False)]:
            self.assertEqual(eslesme(y,1,1)[1],beklenen)
        with self.assertRaises(ValueError):
            eslesme(float("nan"),1,1)

    def test_karar_her_iki_yontemi_gerektirir(self):
        e = self.ref.copy()
        e["MGS",100] = 0.
        self.assertTrue(karsilastir(e,self.ref,self.p)[1]["strong"])
        e["MGS",140] = 0.
        self.assertFalse(karsilastir(e,self.ref,self.p)[1]["strong"])
        e = self.ref.copy()
        e["CGS",180] = 0.
        k = karsilastir(e,self.ref,self.p)[1]
        self.assertEqual(k["matches"]["CGS"],3)
        self.assertFalse(k["strong"])

    def test_hazir_qr_yasak(self):
        with patch("numpy.linalg.qr",side_effect=AssertionError("Hazır QR çağrıldı")):
            e, f, o, mats = deney(self.A,self.plan,self.ref,self.bilgi)
        self.assertEqual(len(e),549)
        self.assertEqual(len(f),8)
        for s in o["final"]:
            self.assertLess(s["e_rec"],1e-12)

    def test_arsivden_olcumlerin_denetimi(self):
        for ad, M in (("sonuclar/makale",self.A),("sonuclar/makale/ek_yon",self.A.T)):
            d = self.kok/ad
            egri = tablo_oku(d/"diklik.csv","e_orth")
            o = json.loads((d/"ozet.json").read_text(encoding="utf8"))
            self.assertEqual(len(egri),549)
            self.assertEqual(o["comparison"],karsilastir(egri,self.ref,self.p)[1])
            with np.load(d/"carpanlar.npz",allow_pickle=False) as z, threadpool_limits(limits=1,user_api="blas"):
                np.testing.assert_array_equal(z["A"],M)
                for r in o["final"]:
                    a = r["method"]
                    Q,R=z["Q_"+a],z["R_"+a]
                    self.assertTrue(np.all(np.tril(R,-1)==0))
                    hata=np.linalg.norm(M-Q@R,"fro")/np.linalg.norm(M,"fro")
                    self.assertLess(hata,1e-12)
                    self.assertAlmostEqual(hata,r["e_rec"],delta=2e-15)
                    for j in range(1,184):
                        # Farklı BLAS sürümleri son basamaklarda farklılık gösterebilir.
                        self.assertTrue(np.isclose(diklik(Q,j),egri[a,j],rtol=1e-9,atol=2e-14))


if __name__ == "__main__":
    unittest.main()
