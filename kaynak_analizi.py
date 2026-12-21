"""BMM5005 • Kayıtlı 54 satırın denetimi, örnek istatistikleri ve grafikler."""
from pathlib import Path
from statistics import mean, stdev, median
import math
import csv
import json
import numpy as np
from uretim import csv_yaz, plan_oku
from performans import sira


def ham_oku(dosya):
    with Path(dosya).open(encoding="utf-8-sig") as f:
        satirlar=list(csv.DictReader(f))
    for r in satirlar:
        for k in r:
            if k in ("method","input_sha256","blas","blas_version"):
                continue
            if k.endswith("_MiB") or k in ("time_ms","kappa_measured","e_orth","e_rec"):
                r[k]=float(r[k])
            else:
                r[k]=int(r[k])
    return satirlar


def denetle(plan,ham):
    b=plan["benchmark"]
    if len(ham)!=b["expected_factorizations_excluding_warmup"]:
        raise ValueError("54 ölçüm gerekli.")
    girdiler={}
    for no,(r,beklenen) in enumerate(zip(ham,sira(plan),strict=True),1):
        anahtar=(r["m"],r["n"],r["seed"])
        if r["run"]!=no or anahtar+(r["position"],r["method"])!=beklenen:
            raise ValueError("Çalıştırma sırası plana uymuyor.")
        g=(r["input_sha256"],r["kappa_measured"])
        if girdiler.setdefault(anahtar,g)!=g:
            raise ValueError("Aynı üçlüde farklı girdiler.")
        if r["threads"]!=1 or r["kappa_target"]!=b["kappa_target"]:
            raise ValueError("İş parçacığı sayısı veya koşul sayısı yanlış.")
        if not all(math.isfinite(r[a]) and r[a]>=0 for a in ("e_orth","e_rec","kappa_measured")):
            raise ValueError("Sonlu olmayan ölçüm.")
        if r["time_ns"]<=0 or r["time_ms"]!=r["time_ns"]/1e6:
            raise ValueError("Süre veya birim tutarsız.")
        if not (0<r["baseline_B"]<=r["prior_peak_B"]<=r["peak_B"] and
                0<r["after_B"]<=r["peak_B"]):
            raise ValueError("Bellek sayaçları tutarsız.")
        for alan in ("baseline","prior_peak","after","peak"):
            if r[alan+"_MiB"]!=r[alan+"_B"]/2**20:
                raise ValueError("Bayt ve MiB dönüşümü tutarsız.")
        if r["new_peak_MiB"]!=(r["peak_B"]-r["prior_peak_B"])/2**20:
            raise ValueError("Yeni tepe hesabı hatalı.")
    if len(set(g[0] for g in girdiler.values()))!=len(girdiler):
        raise ValueError("Farklı koşullarda aynı matris tekrarlanmış.")


def maliyet(m,n,ad):
    """Baskın işlem sayısı ve girdi hariç başlıca dizi büyüklükleri."""
    if ad in ("CGS","MGS"):
        flop=2*m*n*n
        ana= m*n+n*n
        cekirdek=(4*m-1)*n*(n-1)//2
    elif ad=="Householder":
        flop=4*m*n*n-4*n**3/3
        # B, Q, R, tüm yansımalar ve en geniş np.outer geçicisi.
        ana=3*m*n+n*n+sum(m-k for k in range(n))
        cekirdek=4*sum((m-k)*(2*(n-k)-1) for k in range(n))
    else:
        raise ValueError("Bilinmeyen yöntem.")
    return dict(leading_flops=flop,core_flops=cekirdek,input_MiB=8*m*n/2**20,
                output_MiB=8*(m*n+n*n)/2**20,major_arrays_MiB=8*ana/2**20)


def ozetle(plan,ham):
    denetle(plan,ham)
    ilk={}
    ozet=[]
    for m,n in plan["benchmark"]["shapes"]:
        for ad in plan["common"]["methods"]:
            grup=[r for r in ham if (r["m"],r["n"],r["method"])==(m,n,ad)]
            g=dict(m=m,n=n,method=ad,count=len(grup))
            for adim in ("time_ms","baseline_MiB","prior_peak_MiB","peak_MiB","new_peak_MiB"):
                deger=[r[adim] for r in grup]
                g[adim+"_mean"]=mean(deger)
                g[adim+"_sample_sd"]=stdev(deger)
            g["time_ms_median"]=median(r["time_ms"] for r in grup)
            g["max_e_orth"]=max(r["e_orth"] for r in grup)
            g["max_e_rec"]=max(r["e_rec"] for r in grup)
            g["runs_with_new_peak"]=sum(r["new_peak_MiB"]>0 for r in grup)
            g.update(maliyet(m,n,ad))
            once=ilk.setdefault(ad,g.copy())
            for alan in ("time_ms_mean","peak_MiB_mean","leading_flops","major_arrays_MiB"):
                g[alan+"_ratio"]=g[alan]/once[alan]
            ozet.append(g)
    return ozet


def tablo_yaz(ozet):
    print("Boyut       Yöntem          Süre (ms)       Önce     Tepe (MiB)       Süre katı")
    for r in ozet:
        boy=f"{r['m']}×{r['n']}"
        print(f"{boy:10}  {r['method']:11}  {r['time_ms_mean']:7.2f} ± {r['time_ms_sample_sd']:5.2f}"
              f"    {r['baseline_MiB_mean']:5.2f}   {r['peak_MiB_mean']:5.2f} ± "
              f"{r['peak_MiB_sample_sd']:4.2f}       {r['time_ms_mean_ratio']:5.2f}")


def raporla(klasor,plan,ham):
    from kaynak_grafik import grafik_yaz
    klasor=Path(klasor)
    klasor.mkdir(parents=True,exist_ok=True)
    ozet=ozetle(plan,ham)
    csv_yaz(klasor/"ozet.csv",ozet)
    tablo_yaz(ozet)
    grafik_yaz(klasor,plan,ham,ozet)


if __name__=="__main__":
    import argparse
    kok=Path(__file__).resolve().parent
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--veri",type=Path,default=kok/"sonuclar/performans"/"ham.csv")
    parser.add_argument("--cikti",type=Path,default=kok/"yeniden_analiz/performans")
    args=parser.parse_args()
    raporla(args.cikti,plan_oku(kok),ham_oku(args.veri))
