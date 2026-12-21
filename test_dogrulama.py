"""9. adım için bağımsız doğrulama kontrolleri."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from uygulama import AYAR_ADI, ayar_oku, ornek_calistir
from dogrulama import dogrula, el_cozumu, isaret_esle, kaydet, hatalar


class TestDogrulama(unittest.TestCase):
    def setUp(self):
        self.ayar = ayar_oku(Path(__file__).with_name(AYAR_ADI))
        self.A, self.sonuclar = ornek_calistir(self.ayar)

    def test_isaret_esleme_carpimi_korur(self):
        Q, R = el_cozumu(self.ayar)
        D = np.diag([-1, 1, -1])
        Q1, R1, d = isaret_esle(Q @ D, D @ R)
        np.testing.assert_array_equal(d, np.diag(D))
        np.testing.assert_array_equal(Q1, Q)
        np.testing.assert_array_equal(R1, R)
        np.testing.assert_allclose(Q1 @ R1, self.A, atol=1e-14, rtol=0)

    def test_sifir_kosegen(self):
        with self.assertRaises(ValueError):
            isaret_esle(np.eye(2), np.diag([1, 0]))

    def test_hatalar_bagimsizdir(self):
        A = np.array([[1., 1.], [0., 1.]])
        dik, ayr = hatalar(A, A, np.eye(2))
        self.assertAlmostEqual(dik, 3**0.5)
        self.assertEqual(ayr, 0)

    def test_hatali_el_hesabi(self):
        self.ayar["hand_check"]["R"][0][1] += 1
        with self.assertRaises(ValueError):
            el_cozumu(self.ayar)

    def test_hatali_carpan_reddedilir(self):
        self.sonuclar["MGS"][1][0, 2] += 0.01
        rapor = dogrula(self.ayar, self.A, self.sonuclar)
        durum = {s["method"]: s["passed"] for s in rapor["rows"]}
        self.assertFalse(durum["MGS"])
        self.assertTrue(durum["CGS"] and durum["Householder"])

    def test_referans_yalniz_dogrulamada(self):
        with patch.object(np.linalg, "qr", wraps=np.linalg.qr) as qr:
            A, sonuclar = ornek_calistir(self.ayar)
            qr.assert_not_called()
            rapor = dogrula(self.ayar, A, sonuclar)
            qr.assert_called_once()
        self.assertEqual(len(rapor["rows"]), 4)
        self.assertTrue(all(s["passed"] for s in rapor["rows"]))
        for ad, (Q, R) in sonuclar.items():
            np.testing.assert_array_equal(self.sonuclar[ad][0], Q)
            np.testing.assert_array_equal(self.sonuclar[ad][1], R)

    def test_ham_kayitlar(self):
        rapor = dogrula(self.ayar, self.A, self.sonuclar)
        with tempfile.TemporaryDirectory() as dizin:
            yol = Path(dizin)
            kaydet(rapor, yol)
            ham = json.loads((yol / "carpanlar.json").read_text(encoding="utf-8"))
            with (yol / "dogrulama.csv").open(encoding="utf-8-sig", newline="") as f:
                satirlar = list(csv.DictReader(f))
        self.assertEqual(ham, rapor)
        self.assertEqual(len(satirlar), 4)
        for kayit, satir in zip(ham["rows"], satirlar):
            self.assertEqual(kayit["method"], satir["method"])
            for ad in self.ayar["hand_check"]["record"]:
                self.assertEqual(kayit[ad], float(satir[ad]))


if __name__ == "__main__":
    unittest.main()
