"""BMM5005, 9. adım. Elle çözüm ve NumPy ile 3 × 3 QR kontrolü."""
import csv
import json
import platform
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

from uygulama import AYAR_ADI, ayar_oku, ornek_calistir


def el_cozumu(ayar):
    """Elle bulunan Q = B / d ve R için kesirleri bozmadan özdeşlikleri sına."""
    el = ayar["hand_check"]
    if not el["canonicalize_R_diagonal_positive"]:
        raise ValueError("Bu kontrol R köşegenini pozitif yapmayı gerektirir.")
    # Küçük tamsayılarla BᵀB = d²I ve BR = dA denetlenir.
    A = np.array(el["A"])
    B = np.array(el["Q_numerator"])
    d = el["Q_denominator"]
    R = np.array(el["R"])
    if not (isinstance(d, int) and d > 0 and all(
        M.shape == (3, 3) and M.dtype.kind in "iu" for M in (A, B, R)
    )):
        raise ValueError("3 × 3 tamsayı matrisleri ve pozitif payda bekleniyor.")
    if not np.array_equal(B.T @ B, d*d*np.eye(3, dtype=int)):
        raise ValueError("Elle çözümde Q ortonormal değil.")
    if not np.array_equal(B @ R, d*A) or np.any(np.tril(R, -1)) or np.any(np.diag(R) <= 0):
        raise ValueError("Elle çözümde R veya QR çarpımı tutarsız.")
    return B / d, R.astype(np.float64)


def isaret_esle(Q, R):
    """Köşegen işaretlerini Q'nun sütunlarına ve R'nin satırlarına uygula."""
    d = np.sign(np.diag(R))
    if not np.isfinite(d).all() or np.any(d == 0):
        raise ValueError("İşaret eşleme için köşegen sonlu ve sıfırdan farklı olmalı.")
    # Boyut yayılımı ile QD ve DR. Ham çarpanlar değişmez.
    return Q * d[None, :], d[:, None] * R, d


def fro(M):
    return float(np.linalg.norm(M, ord="fro"))


def hatalar(A, Q, R):
    """Hataları algoritmanın doğal işaretli çarpanlarından hesapla."""
    n = A.shape[1]
    e_orth = fro(np.eye(n) - Q.T @ Q)
    e_rec = fro(A - Q @ R) / fro(A)
    return e_orth, e_rec


def dogrula(ayar, A, sonuclar, tolerans=1e-12):
    """Bu küçük örneğe ait farkları ölç. Tolerans ana deneylere uygulanmaz."""
    Q_el, R_el = el_cozumu(ayar)
    if not np.array_equal(A, ayar["hand_check"]["A"]):
        raise ValueError("A, el hesabında kullanılan matrisle aynı olmalıdır.")
    if set(sonuclar) != set(ayar["common"]["methods"]):
        raise ValueError("Üç yöntemin de sonuçları gereklidir.")

    satirlar, carpanlar = [], {}
    with threadpool_limits(limits=ayar["common"]["blas_threads"], user_api="blas"):
        # Hazır QR çağrısı yalnızca bu bağımsız kontrol için kullanılıyor.
        Q_np, R_np = np.linalg.qr(A.copy(), mode="reduced")
        Q_ref, R_ref, _ = isaret_esle(Q_np, R_np)
        for ad, (Q, R) in {**sonuclar, "NumPy": (Q_np, R_np)}.items():
            if Q.shape != Q_el.shape or R.shape != R_el.shape:
                raise ValueError(f"{ad} için çarpan boyutu yanlış.")
            if not (np.isfinite(Q).all() and np.isfinite(R).all()):
                raise FloatingPointError(f"{ad} sonlu olmayan değer üretti.")
            Q_arti, R_arti, d = isaret_esle(Q, R)
            ort, ayr = hatalar(A, Q, R)
            farklar = {
                "norm_Q_diff_fro": fro(Q_arti - Q_el),
                "norm_R_diff_fro": fro(R_arti - R_el),
                "e_orth": ort,
                "e_rec": ayr,
            }
            if ad != "NumPy":
                farklar["Q_vs_numpy_fro"] = fro(Q_arti - Q_ref)
                farklar["R_vs_numpy_fro"] = fro(R_arti - R_ref)
            uygun = bool(np.all(np.tril(R, -1) == 0) and
                         all(0 <= x <= tolerans for x in farklar.values()))
            satirlar.append({
                "method": ad, **farklar,
                "Q_raw_vs_hand_fro": fro(Q - Q_el),
                "R_raw_vs_hand_fro": fro(R - R_el),
                "passed": uygun,
            })
            carpanlar[ad] = {
                "Q": Q.tolist(), "R": R.tolist(), "D_diag": d.tolist(),
                "Q_positive": Q_arti.tolist(), "R_positive": R_arti.tolist()
            }
        blas = [{k:p.get(k) for k in ("internal_api", "version", "num_threads")}
                for p in threadpool_info() if p["user_api"] == "blas"]
    return {
        "scope": "hand_check", "tolerance": tolerans,
        "protocol_version": ayar["protocol_version"],
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "system": platform.system(), "dtype": str(A.dtype), "blas": blas},
        "hand_check": ayar["hand_check"], "rows": satirlar, "factors": carpanlar
    }


def tablo_yaz(kayit):
    """Bilimsel gösterim yalnız ekrandadır. Dosyalarda tam float değerleri tutulur."""
    print(f"{'Yöntem':13} {'ΔQ (el)':>11} {'ΔR (el)':>11} {'E_dik':>11} {'E_ayr':>11}")
    for s in kayit["rows"]:
        print(f"{s['method']:13} {s['norm_Q_diff_fro']:11.4e} "
              f"{s['norm_R_diff_fro']:11.4e} {s['e_orth']:11.4e} {s['e_rec']:11.4e}")
    print()
    print(f"{'Yöntem':13} {'ΔQ (NumPy)':>12} {'ΔR (NumPy)':>12} {'Kontrol':>10}")
    for s in kayit["rows"]:
        if s["method"] != "NumPy":
            durum = "Geçti" if s["passed"] else "İncele"
            print(f"{s['method']:13} {s['Q_vs_numpy_fro']:12.4e} "
                  f"{s['R_vs_numpy_fro']:12.4e} {durum:>10}")


def kaydet(kayit, klasor):
    klasor = Path(klasor)
    klasor.mkdir(parents=True, exist_ok=True)
    (klasor / "carpanlar.json").write_text(
        json.dumps(kayit, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8"
    )
    with (klasor / "dogrulama.csv").open("w", newline="", encoding="utf-8-sig") as f:
        yazar = csv.DictWriter(f, fieldnames=list(kayit["rows"][0]))
        yazar.writeheader()
        yazar.writerows(kayit["rows"])


if __name__ == "__main__":
    kok = Path(__file__).resolve().parent
    ayar = ayar_oku(kok / AYAR_ADI)
    A, sonuclar = ornek_calistir(ayar)
    kayit = dogrula(ayar, A, sonuclar)
    tablo_yaz(kayit)
    kaydet(kayit, kok / "yeniden_uretim" / "dogrulama")
    if not all(s["passed"] for s in kayit["rows"]):
        raise SystemExit("En az bir kontrol başarısız. Ham sonuçları inceleyin.")
