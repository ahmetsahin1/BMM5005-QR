"""Önceki deneyin değişmeden kullanılan plan denetimi ve veri üretimi."""
import csv
import json
import hashlib
import platform
from pathlib import Path

import numpy as np
import threadpoolctl
from threadpoolctl import threadpool_limits, threadpool_info
from qr_yontemleri import YONTEMLER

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


