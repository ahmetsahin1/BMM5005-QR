"""8. adım için yapılandırma ve küçük matris örneği."""

import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from qr_yontemleri import YONTEMLER


AYAR_ADI = "BMM5005_QR_Deney_Ayarlari.json"


def ayar_oku(yol):
    with Path(yol).open(encoding="utf-8-sig") as dosya:
        return json.load(dosya)


def plani_kontrol_et(ayar):
    """Algoritmanın desteklemediği bir seçenek sessizce uygulanmasın."""
    if ayar["course"] != "BMM5005" or ayar["protocol_version"] != "1.0":
        raise ValueError("BMM5005 deney planı 1.0 bekleniyor.")
    ortak = ayar["common"]
    if sorted(ortak["methods"]) != sorted(YONTEMLER):
        raise ValueError("Üç yöntem de birer kez seçilmelidir.")
    desteklenen = {
        "dtype": "float64", "blas_threads": 1, "main_method": "CGS",
        "thin_qr": True, "explicit_Q": True, "column_pivoting": False,
        "reorthogonalization": False, "same_input_copies": True,
        "reference_qr_for_validation_only": True,
        "R_source": "native_algorithm_coefficients",
    }
    for alan, deger in desteklenen.items():
        if ortak[alan] != deger:
            raise ValueError(f"Desteklenmeyen ayar: {alan} = {ortak[alan]}")
    plan = ayar["stress"]
    tohumlar = plan["seeds"]
    duzeyler = plan["log10_kappa_targets"]
    if len(set(tohumlar)) != len(tohumlar) or len(set(duzeyler)) != len(duzeyler):
        raise ValueError("Tohum ve koşul sayısı düzeyleri tekrarlanmamalı.")
    adet = len(tohumlar) * len(duzeyler)
    if adet != plan["expected_matrices"] or adet * len(YONTEMLER) != plan["expected_factorizations"]:
        raise ValueError("Düzey ve tekrar sayıları kayıtlı planla uyuşmuyor.")


def ornek_calistir(ayar):
    """Yalnızca küçük örneği çalıştır. Yöntemlerin doğal işaretlerini koru."""
    plani_kontrol_et(ayar)
    ortak = ayar["common"]
    A = np.array(ayar["hand_check"]["A"], dtype=ortak["dtype"])
    sonuclar = {}
    with threadpool_limits(limits=ortak["blas_threads"], user_api="blas"):
        for ad in ortak["methods"]:
            sonuclar[ad] = YONTEMLER[ad](A.copy())
    return A, sonuclar


def goster(A, sonuclar):
    """Yuvarlama yalnız yazdırırken yapılır. Hesaplanan değerler korunur."""
    with np.printoptions(precision=6, suppress=True):
        print("Başlangıç matrisi A")
        print(A)
        for ad, (Q, R) in sonuclar.items():
            print()
            print(ad)
            print("Q =")
            print(Q)
            print("R =")
            print(R)


if __name__ == "__main__":
    ayar = ayar_oku(Path(__file__).with_name(AYAR_ADI))
    A, sonuclar = ornek_calistir(ayar)
    goster(A, sonuclar)
