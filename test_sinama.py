"""Koşul sayısı, ölçüm, karar sınırları ve saklanan girdilerin kontrolleri."""
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from threadpoolctl import threadpool_limits
from sinama import (plan_oku,plan_kontrol,yonleri_uret,matris_kur,girdi_bilgisi,
                    tek_olcum,YONTEMLER,SifirPivotHatasi)
from analiz import ham_oku,analiz_et,ayrildi,egim


class TestSinama(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kok=Path(__file__).resolve().parent
        cls.plan=plan_oku(cls.kok)
        cls.ham=ham_oku(cls.kok/"sonuclar/sinama"/"ham.csv")

    def test_plan_korunuyor(self):
        with self.assertRaises(ValueError):
            plan_kontrol({**self.plan,"stress":{}})

    def test_tohum_ve_spektrum(self):
        with threadpool_limits(limits=1,user_api="blas"):
            U,Vt=yonleri_uret(500501,(12,5))
            U2,Vt2=yonleri_uret(500501,(12,5))
            np.testing.assert_array_equal(U,U2)
            np.testing.assert_array_equal(Vt,Vt2)
            for hedef in (10,1000,10**6):
                A=matris_kur(U,Vt,hedef)
                np.testing.assert_allclose(np.linalg.svd(A,compute_uv=False),
                    [1]+[1/hedef]*4,rtol=1e-8,atol=1e-15)

    def test_arsivdeki_tum_matrisler(self):
        if (Path(__file__).resolve().parent/"PDF_EKI.txt").exists():
            self.skipTest("Tam paketteki ikili matris arşivi gerekir.")
        p=self.plan["stress"]
        with np.load(self.kok/"sonuclar/sinama"/"girdiler.npz",allow_pickle=False) as z, \
             threadpool_limits(limits=1,user_api="blas"):
            self.assertEqual(len(z.files),140)
            for s in p["seeds"]:
                U,Vt=z[f"U_{s}"],z[f"Vt_{s}"]
                np.testing.assert_allclose(U.T@U,np.eye(100),atol=1e-13)
                np.testing.assert_allclose(Vt@Vt.T,np.eye(100),atol=1e-13)
                for k in p["log10_kappa_targets"]:
                    A=z[f"A_{s}_{k:02d}"]
                    self.assertEqual(A.shape,(200,100))
                    # Aynı yönlerle, tekil değerleri açık bir köşegen matriste kur.
                    D=np.diag([1.]+[10.**(-k)]*99)
                    np.testing.assert_allclose(A,U@D@Vt,atol=3e-15,rtol=1e-13)
                    olculen=np.linalg.cond(A)
                    self.assertLess(abs(olculen/10**k-1),.01)

    def test_sapma_bayragi(self):
        self.assertTrue(girdi_bilgisi(np.eye(3),1,1,.01)["kappa_mismatch_flag"])
        self.assertFalse(girdi_bilgisi(np.diag([10.,1.]),1,1,.01)["kappa_mismatch_flag"])

    def test_hazir_qr_cagrilmaz(self):
        A=np.array([[1.,2.],[0.,2.],[1.,3.]])
        bilgi=girdi_bilgisi(A,1,1,.01)
        with patch("numpy.linalg.qr",side_effect=AssertionError("Hazır QR kullanıldı")):
            for ad,hesap in YONTEMLER.items():
                self.assertEqual(tek_olcum(A,bilgi,ad,hesap)["status"],"ok")

    def test_hata_kayitlari(self):
        def pivot(A): raise SifirPivotHatasi(0)
        def sonlu_degil(A): return np.full_like(A,np.inf),np.eye(2)
        def hata(A): raise RuntimeError("deneme")
        A=np.eye(2)
        bilgi=girdi_bilgisi(A,1,1,.01)
        for f,durum in [(pivot,"zero_pivot_before_normalization"),(sonlu_degil,"nonfinite"),(hata,"exception")]:
            r=tek_olcum(A,bilgi,"CGS",f)
            self.assertEqual(r["status"],durum)
            self.assertEqual((r["e_orth"],r["e_rec"]),(None,None))
            self.assertTrue(r["message"])

    def test_cift_esikleri(self):
        h=self.plan["stress"]["hypotheses"]["H2"]["separation"]
        ornek=dict(status="ok",e_orth=1e-6,e_rec=1e-12)
        self.assertTrue(ayrildi(ornek,h))
        self.assertFalse(ayrildi({**ornek,"e_rec":1.1e-12},h))
        self.assertFalse(ayrildi({**ornek,"e_orth":.9e-6},h))

    def test_egimler_ve_ozetler_bagimsiz(self):
        self.assertAlmostEqual(egim([1,2,3],[4,6,8]),2.)
        son=analiz_et(self.plan,self.ham)
        for r in son["egimler"]:
            for ad in YONTEMLER:
                ss=sorted((np.log10(v["kappa_target"]),np.log10(v["e_orth"])) for v in self.ham
                          if v["seed"]==r["seed"] and v["method"]==ad and 100<=v["kappa_target"]<=1e6)
                self.assertAlmostEqual(r[ad],np.polyfit(*zip(*ss),1)[0],places=12)
        for r in son["ozet"]:
            s=[v for v in self.ham if v["method"]==r["method"] and v["kappa_target"]==r["kappa_target"]]
            for alan in ("e_orth","e_rec"):
                a=[v[alan] for v in s]
                np.testing.assert_allclose([r[alan+"_mean"],r[alan+"_sd"]],
                    [np.mean(a),np.std(a,ddof=1)],rtol=1e-11,atol=0)
            self.assertEqual(sum(v["e_orth"]>=1e-6 and v["e_rec"]<=1e-12 for v in s),r["n_separated"])

    def test_eksik_ve_mukerrer(self):
        for degisik in (self.ham[:-1],self.ham+[self.ham[0]]):
            with self.assertRaises(ValueError): analiz_et(self.plan,degisik)

    def test_h1_sifir_ve_eksik(self):
        d=[dict(v) for v in self.ham]
        for v in d:
            if v["kappa_target"]==100 and v["method"]=="CGS" and v["seed"]<=500505:
                v["e_orth"]=0.
        s=analiz_et(self.plan,d)
        self.assertEqual(s["karar"]["H1"]["decision"],"belirsiz")
        self.assertEqual(s["karar"]["H1"]["evaluable"],5)
        self.assertEqual(s["ozet"][3]["e_orth_zero"],5)
        self.assertEqual(s["ozet"][3]["n_success"],10)
        for v in d:
            if v["kappa_target"]==100 and v["method"]=="CGS" and v["seed"]<=500506:
                v.update(status="nonfinite",e_orth=None,e_rec=None)
        s=analiz_et(self.plan,d)
        self.assertEqual(s["ozet"][3]["n_failure"],6)
        self.assertIsNone(s["ozet"][3]["e_orth_mean"])

    def test_h2_ayri_duzeyler(self):
        d=[dict(v) for v in self.ham]
        for r in d:
            if r["method"]=="CGS" and r["kappa_target"]>=10**8:
                r["e_orth"]=.1 if r["seed"]<=500505 else 1e-10
                r["e_rec"]=1e-15
        self.assertEqual(analiz_et(self.plan,d)["karar"]["H2"]["decision"],"desteklenmedi")
        for r in d:
            if r["method"]=="CGS" and r["kappa_target"]==10**8 and r["seed"]==500506:
                r["e_orth"]=1e-6
        self.assertEqual(analiz_et(self.plan,d)["karar"]["H2"]["supporting_levels"],[10**8])


if __name__ == "__main__":
    unittest.main()
