"""BMM5005 / 11. adım. Deney planı 1.0'a göre 120 girdi ve 360 QR ayrışımı."""
import csv
import json
import hashlib
import platform
from pathlib import Path

import numpy as np
import threadpoolctl
from threadpoolctl import threadpool_limits, threadpool_info
from qr_yontemleri import YONTEMLER, SifirPivotHatasi
from dogrulama import hatalar

PLAN_ADI = "BMM5005_QR_Deney_Ayarlari.json"
PLAN_OZETI = "7385b2a39cbd99f154890f4dc42d1eeaaa3117b464ad39e7812aaa43840aeedc"


def plan_kontrol(plan):
    icerik = json.dumps(plan, sort_keys=True, ensure_ascii=False).encode("utf8")
    if hashlib.sha256(icerik).hexdigest() != PLAN_OZETI:
        raise ValueError("7. adımın deney planı değişmiş. Özgün JSON dosyasını kullanın.")
    if list(YONTEMLER) != plan["common"]["methods"]:
        raise ValueError("Plan ile yöntemler uyuşmuyor.")


def plan_oku(klasor):
    plan = json.loads((Path(klasor)/PLAN_ADI).read_text(encoding="utf-8-sig"))
    plan_kontrol(plan)
    return plan


def csv_yaz(yol, satirlar, alanlar=None):
    with Path(yol).open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=alanlar or list(satirlar[0]))
        w.writeheader()
        w.writerows(satirlar)


def ortam_bilgisi(plan):
    havuz = [{k: b.get(k) for k in ("internal_api","version","num_threads")}
             for b in threadpool_info() if b["user_api"] == "blas"]
    if not havuz or any(b["num_threads"] != plan["common"]["blas_threads"] for b in havuz):
        raise RuntimeError("BLAS iş parçacığı sayısı doğrulanamadı.")
    return dict(system=platform.system(), python=platform.python_version(),
                numpy=np.__version__, threadpoolctl=threadpoolctl.__version__,
                blas=havuz, dtype=plan["common"]["dtype"], rng="PCG64",
                protocol=plan["protocol_version"], plan_sha256=PLAN_OZETI)


def yonleri_uret(seed, boyut):
    """Her tohum için tek rastgele çekiliş ve tek ince SVD."""
    rng = np.random.Generator(np.random.PCG64(seed))
    G = rng.standard_normal(tuple(boyut))
    U, _, Vt = np.linalg.svd(G, full_matrices=False)
    return U, Vt


def matris_kur(U, Vt, hedef):
    """En büyük tekil değer 1, diğerlerinin tamamı 1/hedef."""
    sigma = np.full(U.shape[1], 1.0 / hedef, dtype=np.float64)
    sigma[0] = 1.0
    return (U * sigma) @ Vt


def girdi_bilgisi(A, seed, k, sinir):
    s = np.linalg.svd(A, compute_uv=False)
    hedef = 10**k
    olculen = float(s[0]/s[-1])
    if not np.isfinite(olculen):
        raise FloatingPointError("Koşul sayısı hesaplanamadı.")
    sapma = abs(olculen - hedef) / hedef
    return dict(seed=seed, k=k, kappa_target=hedef, kappa_measured=olculen,
                relative_error=sapma, kappa_mismatch_flag=sapma > sinir,
                sigma_max=float(s[0]), sigma_min=float(s[-1]),
                input_key=f"A_{seed}_{k:02d}")


def girdi_hazirla(plan):
    plan_kontrol(plan)
    p = plan["stress"]
    esik = plan["generator"]["flag_relative_kappa_mismatch_above"]
    diziler, bilgiler = {}, []
    with threadpool_limits(limits=plan["common"]["blas_threads"], user_api="blas"):
        ortam = ortam_bilgisi(plan)
        for seed in p["seeds"]:
            U, Vt = yonleri_uret(seed, p["shape"])
            diziler[f"U_{seed}"], diziler[f"Vt_{seed}"] = U, Vt
            for k in p["log10_kappa_targets"]:
                A = matris_kur(U, Vt, 10**k)
                bilgi = girdi_bilgisi(A, seed, k, esik)
                diziler[bilgi["input_key"]] = A
                bilgiler.append(bilgi)
    return diziler, bilgiler, ortam


def arsiv_oku(klasor, plan):
    """SVD tabanını başka bir makinede yeniden seçmeden kayıtlı girdileri kullan."""
    plan_kontrol(plan)
    bilgiler = []
    with np.load(Path(klasor)/"girdiler.npz", allow_pickle=False) as z:
        diziler = {key:z[key] for key in z.files}
    with threadpool_limits(limits=plan["common"]["blas_threads"], user_api="blas"):
        ortam = ortam_bilgisi(plan)
        for seed in plan["stress"]["seeds"]:
            for k in plan["stress"]["log10_kappa_targets"]:
                A = diziler[f"A_{seed}_{k:02d}"]
                if list(A.shape) != plan["stress"]["shape"] or A.dtype != np.float64:
                    raise ValueError("Arşivde beklenmeyen boyut veya tür.")
                bilgiler.append(girdi_bilgisi(A, seed, k,
                    plan["generator"]["flag_relative_kappa_mismatch_above"]))
    return diziler, bilgiler, ortam


def tek_olcum(A, bilgi, ad, algoritma):
    m, n = A.shape
    satir = dict(method=ad, m=m, n=n, seed=bilgi["seed"],
                 kappa_target=bilgi["kappa_target"], kappa_measured=bilgi["kappa_measured"],
                 kappa_mismatch_flag=bilgi["kappa_mismatch_flag"],
                 e_orth=None, e_rec=None, status="ok", message="")
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            girdi = A.copy(order="C")
            Q, R = algoritma(girdi)
            if not np.array_equal(girdi,A):
                raise ValueError("Yöntem giriş matrisini değiştirdi.")
            if Q.shape != (m,n) or R.shape != (n,n):
                raise ValueError("İnce QR boyutları yanlış.")
            if not np.isfinite(Q).all() or not np.isfinite(R).all():
                raise FloatingPointError("Sonlu olmayan çarpan.")
            if np.any(np.tril(R,-1)):
                raise ValueError("R üst üçgensel değil.")
            dik, ayr = hatalar(A, Q, R)
            if not (np.isfinite(dik) and np.isfinite(ayr)):
                raise FloatingPointError("Sonlu olmayan hata.")
            satir.update(e_orth=dik, e_rec=ayr)
    except SifirPivotHatasi as e:
        satir.update(status="zero_pivot_before_normalization", message=str(e))
    except FloatingPointError as e:
        satir.update(status="nonfinite", message=str(e))
    except Exception as e:
        satir.update(status="exception", message=f"{type(e).__name__} {e}")
    return satir


def olcumleri_yap(plan, diziler, bilgiler):
    plan_kontrol(plan)
    ham = []
    with threadpool_limits(limits=plan["common"]["blas_threads"], user_api="blas"):
        ortam_bilgisi(plan)
        for bilgi in bilgiler:
            A = diziler[bilgi["input_key"]]
            for ad in plan["common"]["methods"]:
                ham.append(tek_olcum(A, bilgi, ad, YONTEMLER[ad]))
    return ham


def ham_kaydet(yol, plan, diziler, bilgiler, ortam, ham):
    yol = Path(yol)
    yol.mkdir(parents=True, exist_ok=True)
    csv_yaz(yol/"ham.csv", ham, plan["stress"]["raw_columns"])
    csv_yaz(yol/"matrisler.csv", bilgiler)
    np.savez_compressed(yol/"girdiler.npz", **diziler)
    (yol/"ortam.json").write_text(json.dumps(ortam, ensure_ascii=False, indent=2,
                                            allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    import argparse
    from analiz import analiz_et, analiz_kaydet, sonuc_yaz
    from sinama_grafik import grafik_kaydet
    kok = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cikti", type=Path, default=kok/"yeniden_uretim/sinama")
    parser.add_argument("--arsiv", action="store_true", help="Paketin kayıtlı A matrislerini kullan.")
    args = parser.parse_args()
    plan = plan_oku(kok)
    if args.arsiv:
        diziler, bilgiler, ortam = arsiv_oku(kok/"sonuclar/sinama", plan)
    else:
        diziler, bilgiler, ortam = girdi_hazirla(plan)
    ortam["input_mode"] = "archive" if args.arsiv else "generate"
    print(len(bilgiler), "matris. En büyük bağıl sapma",
          max(b["relative_error"] for b in bilgiler), flush=True)
    ham = olcumleri_yap(plan, diziler, bilgiler)
    ham_kaydet(args.cikti, plan, diziler, bilgiler, ortam, ham)
    sonuc = analiz_et(plan, ham)
    analiz_kaydet(args.cikti, sonuc)
    sonuc_yaz(sonuc)
    grafik_kaydet(args.cikti, plan, ham, sonuc)
