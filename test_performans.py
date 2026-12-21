"""Paket içindeki 54 çalıştırmayı denetler. Yeni süreleri ortalamaya katmaz."""
import csv
import itertools
import sys
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from threadpoolctl import threadpool_limits

from uretim import plan_oku
from performans import sira
from tek_olcum import matris_ozeti, sayac_hazirla, sinirli_olcum
from kaynak_analizi import denetle, ham_oku, ozetle, maliyet
from qr_yontemleri import YONTEMLER
from dogrulama import hatalar


class TestOlcum(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        kok=Path(__file__).resolve().parent
        cls.plan=plan_oku(kok)
        cls.yol=kok/"sonuclar/performans"
        cls.ham=ham_oku(cls.yol/"ham.csv")

    def test_yontem_siralari(self):
        beklenen=list(itertools.permutations(self.plan["common"]["methods"]))
        for m,n in self.plan["benchmark"]["shapes"]:
            liste=[x[4] for x in sira(self.plan) if x[:2]==(m,n)]
            self.assertEqual(len(liste),18)
            self.assertCountEqual([tuple(liste[i:i+3]) for i in range(0,18,3)],beklenen)
        denetle(self.plan,self.ham)

    def test_eksik_ve_farkli_girdi(self):
        with self.assertRaises(ValueError):denetle(self.plan,self.ham[:-1])
        for alan,deger in [("input_sha256","degisti"),("threads",2),("peak_B",0),("time_ns",0)]:
            degisik=[dict(r) for r in self.ham]
            degisik[0][alan]=deger
            with self.assertRaises(ValueError):denetle(self.plan,degisik)

    def test_zaman_sinirlari(self):
        sira=[]
        def saat():
            sira.append("saat")
            return len(sira)*10
        def oku():
            sira.append("bellek")
            return (10,20)
        def qr(A):
            sira.append("qr")
            return A,A
        Q,R,b=sinirli_olcum(np.eye(2),qr,oku,saat)
        self.assertEqual(sira,["bellek","saat","qr","saat","bellek"])
        self.assertEqual(b["time_ns"],20)
        self.assertEqual(b["prior_peak_B"],b["peak_B"])

    @unittest.skipUnless(sys.platform=="win32","Windows sayacı")
    def test_windows_sayaci(self):
        import psutil
        oku=sayac_hazirla()
        process=psutil.Process()
        a,b=oku()
        diger=process.memory_info()
        c,d=oku()
        self.assertTrue(0<a<=b<=d and 0<c<=d)
        self.assertLessEqual(b,diger.peak_wset)
        self.assertLessEqual(diger.peak_wset,d)

    def test_on_sekiz_girdi(self):
        if (Path(__file__).resolve().parent/"PDF_EKI.txt").exists():
            self.skipTest("Tam paketteki ikili matris arşivi gerekir.")
        with (self.yol/"matrisler.csv").open(encoding="utf-8-sig") as f:
            girdiler=list(csv.DictReader(f))
        self.assertEqual(len(girdiler),18)
        with threadpool_limits(limits=1,user_api="blas"):
            for g in girdiler:
                A=np.load(self.yol/"girdiler"/g["file"],allow_pickle=False)
                self.assertEqual(matris_ozeti(A),g["input_sha256"])
                m,n=A.shape
                ayni=[r for r in self.ham if (r["m"],r["n"],r["seed"])==(m,n,int(g["seed"]))]
                self.assertEqual(len(ayni),3)
                self.assertTrue(all(r["input_sha256"]==g["input_sha256"] for r in ayni))
                with np.load(self.yol/"girdiler"/("yon_"+g["input_key"]+".npz"),allow_pickle=False) as z:
                    U,Vt=z["U"],z["Vt"]
                    self.assertEqual(U.shape,(m,n))
                    self.assertEqual(Vt.shape,(n,n))
                    S=np.diag([1.]+[.001]*(n-1))
                    np.testing.assert_allclose(A,U@S@Vt,rtol=1e-12,atol=1e-15)
                self.assertAlmostEqual(np.linalg.cond(A),1000.,delta=1e-6)

    def test_ozetlerin_bagimsiz_hesabi(self):
        with (self.yol/"ozet.csv").open(encoding="utf-8-sig") as f:
            kayit=list(csv.DictReader(f))
        self.assertEqual(len(kayit),9)
        for g in kayit:
            rr=[r for r in self.ham if r["method"]==g["method"] and r["n"]==int(g["n"])]
            self.assertEqual(len(rr),6)
            for alan in ("time_ms","peak_MiB","baseline_MiB","prior_peak_MiB","new_peak_MiB"):
                x=[r[alan] for r in rr]
                self.assertAlmostEqual(np.mean(x),float(g[alan+"_mean"]),places=10)
                self.assertAlmostEqual(np.std(x,ddof=1),float(g[alan+"_sample_sd"]),places=10)
        self.assertEqual(len(ozetle(self.plan,self.ham)),9)

    def test_teorik_oranlar(self):
        for ad in YONTEMLER:
            a=maliyet(200,100,ad)
            b=maliyet(800,400,ad)
            self.assertAlmostEqual(b["leading_flops"]/a["leading_flops"],64.)
            self.assertAlmostEqual(b["output_MiB"]/a["output_MiB"],16.)
        sayim=maliyet(800,400,"Householder")
        self.assertEqual(sayim["core_flops"],4*sum((801-i)*(801-2*i) for i in range(1,401)))
        self.assertEqual(sayim["major_arrays_MiB"],8*(4*800*400+400*401//2)/2**20)

    def test_qr_kalite_kontrolu(self):
        self.assertLess(max(r["e_rec"] for r in self.ham),1e-12)
        self.assertLess(max(r["e_orth"] for r in self.ham),1e-6)
        A=np.load(self.yol/"girdiler"/"A_200x100_500601.npy",allow_pickle=False)
        with patch("numpy.linalg.qr",side_effect=AssertionError("Hazır QR")), \
                threadpool_limits(limits=1,user_api="blas"):
            for ad,f in YONTEMLER.items():
                Q,R=f(A.copy())
                e1,e2=hatalar(A,Q,R)
                self.assertLess(e1,1e-6)
                self.assertLess(e2,1e-12)


if __name__=="__main__":
    unittest.main()
