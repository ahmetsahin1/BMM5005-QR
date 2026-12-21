"""FS1836 için ana deney sonrasında yapılan iki bağımsız tanı kontrolü.

İlk kontrolde sabit algoritmalarla sütun ölçeği incelenir. İkinci kontrolde
ölçeklenmemiş girdilerde aynı izdüşümler farklı işlem sırasıyla hesaplanır.
Giraud, Langou ve Rozložník (2005), Tablo 1. Karar ölçütleri değişmez.
"""
from pathlib import Path
import csv
import numpy as np
from threadpoolctl import threadpool_limits
from fs1836 import kaynaklar, plan_ve_referans, matris_oku, diklik, eslesme
from qr_yontemleri import YONTEMLER, _uzunluk
from dogrulama import hatalar

KOK = Path(__file__).resolve().parent


def dengele(A):
    """Her sütun normunu [1, 2) aralığına bir kez getirir."""
    boy = np.linalg.norm(A, axis=0)
    if not np.isfinite(boy).all() or (boy == 0).any():
        raise ValueError("Sonlu ve sıfırdan farklı sütunlar gerekir.")
    us = 1 - np.frexp(boy)[1]
    B = np.ldexp(A, us)
    if not np.array_equal(A, np.ldexp(B, -us)):
        raise ArithmeticError("Ölçekleme bu girdide kayıpsız değil.")
    return B, us


def toplu_cgs(A):
    """Önceki sütunlara ait tüm katsayıları aynı çarpımda hesapla."""
    m, n = A.shape
    Q = np.zeros((m, n), order="F")
    R = np.zeros((n, n))
    for j in range(n):
        eski = Q[:, :j]
        R[:j, j] = eski.T @ A[:, j]
        v = A[:, j] - eski @ R[:j, j]
        R[j, j] = _uzunluk(v, j)
        Q[:, j] = v / R[j, j]
    return Q, R


def toplu_mgs(A):
    """Her yeni q ile kalan bütün sütunları tek seferde güncelle."""
    V = A.copy(order="F")
    m, n = V.shape
    Q = np.zeros_like(V)
    R = np.zeros((n, n))
    for i in range(n):
        R[i, i] = _uzunluk(V[:, i], i)
        Q[:, i] = V[:, i] / R[i, i]
        kalan = V[:, i+1:]
        R[i, i+1:] = Q[:, i] @ kalan
        kalan -= np.outer(Q[:, i], R[i, i+1:])
    return Q, R


def olc(ana, plan, ref):
    p = plan["reproduction"]
    olcek, usler, toplu = [], [], []
    with threadpool_limits(limits=1, user_api="blas"):
        for yon, M in (("A", ana), ("AT", ana.T)):
            A = M.copy(order="C")
            B, us = dengele(A)
            boy_a = np.linalg.norm(A, axis=0)
            boy_b = np.linalg.norm(B, axis=0)
            for j in range(A.shape[1]):
                usler.append(dict(matrix=yon, j=j+1, exponent=int(us[j]),
                                  col_norm_before=float(boy_a[j]), col_norm_after=float(boy_b[j])))
            k1, k2 = float(np.linalg.cond(A)), float(np.linalg.cond(B))
            for ad, qr in YONTEMLER.items():
                Q, R = qr(A.copy(order="C"))
                Qb, Rb = qr(B.copy(order="C"))
                Rd = np.ldexp(R, us)
                if not (np.isfinite(Qb).all() and np.isfinite(Rb).all()):
                    raise ArithmeticError("Sonlu olmayan QR sonucu.")
                e1, r1 = hatalar(A, Q, R)
                e2, r2 = hatalar(B, Qb, Rb)
                olcek.append(dict(matrix=yon, method=ad, kappa_before=k1, kappa_after=k2,
                    q_equal=bool(np.array_equal(Q, Qb)), r_scaled_equal=bool(np.array_equal(Rd, Rb)),
                    q_fro_diff=float(np.linalg.norm(Q-Qb, "fro")),
                    r_scaled_fro_diff=float(np.linalg.norm(Rd-Rb, "fro")),
                    orth_180_before=diklik(Q, 180), orth_180_after=diklik(Qb, 180),
                    orth_before=e1, orth_after=e2, rec_before=r1, rec_after=r2))
            for ad, qr in (("CGS", toplu_cgs), ("MGS", toplu_mgs)):
                Q, R = qr(A.copy(order="C"))
                tam, ayr = hatalar(A, Q, R)
                for j in p["reference_j"]:
                    kayip = diklik(Q, j)
                    hedef = ref[ad, j]
                    fark, uyum = eslesme(kayip, hedef, p["order_of_magnitude_tolerance_decades"])
                    toplu.append(dict(matrix=yon, method=ad, j=j, approx_paper=hedef,
                        e_orth=kayip, abs_log10_ratio=fark, matched=uyum, full_orth=tam, full_rec=ayr))
    return olcek, usler, toplu


def kaydet(yol, ad, tablo):
    with (yol/ad).open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(tablo[0]))
        w.writeheader()
        w.writerows(tablo)


def main():
    veri = kaynaklar(KOK)
    plan, ref = plan_ve_referans(veri)
    A, _ = matris_oku(veri, plan["reproduction"])
    olcek, usler, toplu = olc(A, plan, ref)
    yol = KOK / "yeniden_uretim/makale/ek_olcek"
    yol.mkdir(exist_ok=True, parents=True)
    kaydet(yol, "olcek.csv", olcek)
    kaydet(yol, "usler.csv", usler)
    kaydet(yol, "toplu.csv", toplu)
    print("Ek kontrol. Ana deneyin kararına katılmaz.")
    for t in olcek:
        print(t["matrix"], t["method"], "koşul", t["kappa_before"], "→", t["kappa_after"],
              "Q farkı", t["q_fro_diff"], "ölçeklenmiş R farkı", t["r_scaled_fro_diff"])
    for m in ("A", "AT"):
        sec = [r for r in toplu if r["matrix"] == m]
        print("Toplu işlemler", m, "eşleşme", sum(r["matched"] for r in sec), "/", len(sec))


if __name__ == "__main__":
    main()
