"""İlk başarısız yeniden üretimden SONRA eklenen yön kontrolü.

7. adımın kararını değiştirmez. Ölçekleme yalnız koşul sayısı hesabındadır.
"""
from pathlib import Path
import csv
import numpy as np
from threadpoolctl import threadpool_limits
from fs1836 import kaynaklar, plan_ve_referans, matris_oku, deney, kaydet, yazdir, diklik


def dogrudan_norm_kontrolu(A, plan):
    """Tablo 1'in bağımsız yazımı. Normu ölçeklemeden hesapla.

    Her iki yönde de aynı kural uygulanır. Yalnız bu matrisin değer
    aralığında güvenlidir. Asıl QR koduna ve karar ölçütüne dokunulmaz.
    """
    sonuc = []
    with threadpool_limits(limits=1, user_api="blas"):
        for ad, M in (("A", A.copy()), ("AT", A.T.copy())):
            for yontem in plan["reproduction"]["paper_methods_to_compare"]:
                Q = np.zeros_like(M, order="F")
                for k in range(M.shape[1]):
                    a = M[:, k]
                    v = a.copy()
                    for i in range(k):
                        q = Q[:, i]
                        katsayi = q @ (a if yontem == "CGS" else v)
                        v -= katsayi * q
                    Q[:, k] = v / np.linalg.norm(v)
                for j in plan["reproduction"]["reference_j"] + [M.shape[1]]:
                    sonuc.append(dict(matrix=ad, method=yontem, j=j, e_orth=diklik(Q,j)))
    return sonuc


def yon_incele(A, plan, referans):
    # Sütunların büyüklüğü ve açılarını ayırmak için sadece ölçümde normalleştir.
    kosullar = []
    with threadpool_limits(limits=1, user_api="blas"):
        for ad, M in (("A", A), ("AT", A.T.copy(order="C"))):
            boy = np.linalg.norm(M, axis=0)
            N = M / boy
            for j in range(1, M.shape[1]+1):
                kosullar.append(dict(matrix=ad, j=j,
                    kappa_2=float(np.linalg.cond(M[:, :j])),
                    kappa_unit_columns=float(np.linalg.cond(N[:, :j])),
                    min_col_norm=float(boy[:j].min()), max_col_norm=float(boy[:j].max())))
    B = A.T.copy(order="C")
    bilgi = dict(shape=list(B.shape), transform="A.T", source="NIST FS 183 6",
                 kappa_2=kosullar[-1]["kappa_2"], post_hoc=True,
                 note="İlk deneyden sonra eklenen yön kontrolü. Ana karar değişmez.")
    return kosullar, deney(B, plan, referans, bilgi)


def tani_kaydet(klasor, kosullar, ek, kontrol):
    klasor = Path(klasor)
    kaydet(klasor, *ek)
    for dosya, veri in [("kosul_sayilari.csv", kosullar), ("dogrudan_norm.csv", kontrol)]:
        with (klasor/dosya).open("w", newline="", encoding="utf-8-sig") as f:
            tablo = csv.DictWriter(f, fieldnames=list(veri[0]))
            tablo.writeheader()
            tablo.writerows(veri)


if __name__ == "__main__":
    import argparse
    from grafik import yon_grafigi
    kok = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ana", type=Path, default=kok/"yeniden_uretim/makale")
    ana = parser.parse_args().ana
    veri = kaynaklar(kok)
    plan, referans = plan_ve_referans(veri)
    A, bilgi = matris_oku(veri, plan["reproduction"])
    if not (ana/"diklik.csv").is_file():
        raise SystemExit("Önce python fs1836.py komutunu çalıştırın.")
    with (ana/"diklik.csv").open(encoding="utf-8-sig") as f:
        ana_egri = {(r["method"], int(r["j"])): float(r["e_orth"]) for r in csv.DictReader(f)}
    kosullar, ek = yon_incele(A, plan, referans)
    print("Ek yön kontrolü • Aᵀ • deney sonrasında seçildi")
    yazdir(ek[1], ek[2])
    kontrol = dogrudan_norm_kontrolu(A, plan)
    tani_kaydet(ana/"ek_yon", kosullar, ek, kontrol)
    yon_grafigi(ana/"ek_yon", ana_egri, ek[0], referans)
