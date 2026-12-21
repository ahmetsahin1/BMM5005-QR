"""Algoritma ve ayar dosyası için yerel birim testleri. Araştırma verisi kullanılmaz."""
import unittest
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from qr_yontemleri import YONTEMLER, SifirPivotHatasi, cgs, mgs, householder
from uygulama import AYAR_ADI, ayar_oku, ornek_calistir, plani_kontrol_et


class TestQR(unittest.TestCase):
    def setUp(self):
        self.ayar = ayar_oku(Path(__file__).with_name(AYAR_ADI))
        kontrol = threadpool_limits(limits=1, user_api="blas")
        self.addCleanup(kontrol.restore_original_limits)

    def qr_ozellikleri(self, A):
        A = np.asarray(A)
        asil = A.copy()
        m, n = A.shape
        for ad, hesapla in YONTEMLER.items():
            with self.subTest(yontem=ad, boyut=A.shape):
                Q, R = hesapla(A)
                self.assertEqual(Q.shape, (m, n))
                self.assertEqual(R.shape, (n, n))
                self.assertEqual(Q.dtype, np.float64)
                self.assertEqual(R.dtype, np.float64)
                np.testing.assert_array_equal(A, asil)
                np.testing.assert_array_equal(np.tril(R, -1), 0)
                np.testing.assert_allclose(Q.T @ Q, np.eye(n), rtol=0, atol=1e-12)
                # Ölçekleme, çok büyük veya çok küçük test girdilerini korur.
                olcek = np.max(np.abs(A))
                np.testing.assert_allclose(Q @ (R / olcek), A / olcek, rtol=0, atol=1e-12)

    def test_kare(self):
        self.qr_ozellikleri([[1, 3, 2], [0, -2, 5], [4, 1, 0]])

    def test_dikdortgen_ve_salt_okunur(self):
        A = np.array([[1, 1, 2], [3, -1, 1], [0, 4, 3], [2, 0, 5], [-1, 2, 2]])
        A.setflags(write=False)
        self.qr_ozellikleri(A)

    def test_tek_sutun(self):
        self.qr_ozellikleri([[-4]])
        self.qr_ozellikleri([[0], [3], [-5]])

    def test_sifir_baslangicli_sutun(self):
        self.qr_ozellikleri([[0, 1], [3, -1], [4, 1]])

    def test_farkli_olcekler(self):
        for k in [1e-200, 1e200]:
            self.qr_ozellikleri(k * np.array([[1, 1], [1, -1], [1, 0]]))
        self.qr_ozellikleri(np.diag([1.0, 1e-20]))

    def test_yansima_atlama(self):
        A = np.array([[-2, 5], [0, 4], [0, 0]])
        Q, R = householder(A)
        np.testing.assert_array_equal(Q, np.eye(3, 2))
        np.testing.assert_array_equal(R, A[:2])

    def test_cgs_ve_mgs_guncelleme_sirasi(self):
        # Bu sütunlarda float64 ilk normu 1'e yuvarlar. Üçüncü sütunda
        # CGS'nin başlangıç vektörüyle iç çarpımı sıfır, MGS'ninki pozitiftir.
        eps = 2.0**-27
        A = np.vstack([np.ones((1, 3)), eps * np.eye(3)])
        _, Rc = cgs(A)
        _, Rm = mgs(A)
        self.assertEqual(Rc[1, 2], 0.0)
        self.assertAlmostEqual(Rm[1, 2] / eps, 1 / np.sqrt(2), places=13)

    def test_sifir_pivot(self):
        for hesapla in YONTEMLER.values():
            for A, sutun in [([[0], [0]], 1), ([[1, 2], [0, 0]], 2)]:
                with self.assertRaises(SifirPivotHatasi) as hata:
                    hesapla(A)
                self.assertEqual(hata.exception.sutun, sutun)

    def test_gecersiz_boyut(self):
        for hesapla in YONTEMLER.values():
            for A in [np.ones(3), np.ones((2, 3)), np.empty((3, 0))]:
                with self.assertRaises(ValueError):
                    hesapla(A)

    def test_sonlu_gercek_sayilar(self):
        for hesapla in YONTEMLER.values():
            for deger in [np.nan, np.inf, -np.inf]:
                with self.assertRaises(FloatingPointError):
                    hesapla([[deger]])
            with self.assertRaises(TypeError):
                hesapla([[1 + 2j]])

    def test_json_sira_ve_girdi(self):
        self.ayar["common"]["methods"].reverse()
        self.ayar["hand_check"]["A"] = [[2], [0]]
        A, sonuclar = ornek_calistir(self.ayar)
        self.assertEqual(list(sonuclar), self.ayar["common"]["methods"])
        self.assertEqual(A.shape, (2, 1))
        for Q, R in sonuclar.values():
            np.testing.assert_allclose(Q @ R, A)

    def test_plan_tutarsizligi(self):
        self.ayar["stress"]["expected_factorizations"] = 1
        with self.assertRaises(ValueError):
            plani_kontrol_et(self.ayar)
        self.ayar["stress"]["expected_factorizations"] = 360
        self.ayar["common"]["reorthogonalization"] = True
        with self.assertRaises(ValueError):
            plani_kontrol_et(self.ayar)


if __name__ == "__main__":
    unittest.main()
