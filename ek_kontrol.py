"""Sonuç görüldükten sonra yapılan açıklayıcı kontrol. H1 ve H2'yi etkilemez."""
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from sinama import plan_oku, csv_yaz, YONTEMLER, hatalar


def yon_kontrolu(plan, diziler):
    """En yüksek düzeydeki aynı 10 CGS çalıştırmasını yeniden incele."""
    p = plan["stress"]
    son = max(p["log10_kappa_targets"])
    satirlar = []
    gramlar = {}
    with threadpool_limits(limits=plan["common"]["blas_threads"], user_api="blas"):
        for seed in p["seeds"]:
            A = diziler[f"A_{seed}_{son:02d}"]
            Q,R = YONTEMLER["CGS"](A.copy(order="C"))
            G = Q.T @ Q
            n = Q.shape[1]
            # 2–100 arasındaki farklı sütun çiftlerinin mutlak iç çarpımları.
            alt = np.abs(G[1:,1:][np.triu_indices(n-1,1)])
            dik, ayr = hatalar(A,Q,R)
            satirlar.append(dict(seed=seed,kappa_target=10**son,
                e_orth=dik,e_rec=ayr, n_unique_pairs=len(alt),
                min_abs_dot_2_to_n=float(alt.min()),max_abs_dot_first=float(np.abs(G[0,1:]).max()),
                max_diag_error=float(np.abs(np.diag(G)-1).max()),dot_2_3=float(G[1,2]),
                ideal_collinear_value=float(np.sqrt((n-1)*(n-2)))))
            gramlar[f"G_{seed}"] = G
    return satirlar, gramlar


def kontrol_kaydet(yol, satirlar, gramlar):
    yol = Path(yol)/"ek_kontrol"
    yol.mkdir(parents=True, exist_ok=True)
    csv_yaz(yol/"sutun_ciftleri.csv",satirlar)
    np.savez_compressed(yol/"gram.npz",**gramlar)


if __name__ == "__main__":
    import argparse
    kok = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--klasor",type=Path,default=kok/"yeniden_uretim/sinama")
    yol = parser.parse_args().klasor
    with np.load(yol/"girdiler.npz",allow_pickle=False) as diziler:
        satirlar, gramlar = yon_kontrolu(plan_oku(kok),diziler)
    kontrol_kaydet(yol,satirlar,gramlar)
    print("Son 99 sütun arasındaki en küçük mutlak iç çarpım",
          min(r["min_abs_dot_2_to_n"] for r in satirlar))
