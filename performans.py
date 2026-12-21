"""BMM5005 • Adım 12. 18 girdi, 6 sıra, 54 ayrı Windows süreci."""
from pathlib import Path
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import numpy as np
from threadpoolctl import threadpool_limits
from uretim import (plan_oku, ortam_bilgisi, yonleri_uret, matris_kur,
                    girdi_bilgisi, csv_yaz)
from tek_olcum import matris_ozeti, ISINMA_TOHUMU

KOK = Path(__file__).resolve().parent


def donanim(plan):
    import winreg
    import psutil
    import matplotlib
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                        r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
        cpu = winreg.QueryValueEx(k,"ProcessorNameString")[0].strip()
    with threadpool_limits(limits=1,user_api="blas"):
        kayit = ortam_bilgisi(plan)
    kayit.update(cpu=cpu,physical_cores=psutil.cpu_count(logical=False),
        logical_processors=psutil.cpu_count(),os_usable_ram_B=psutil.virtual_memory().total,
        windows_version=platform.version(),windows_release=platform.release(),
        architecture=platform.machine(),psutil=psutil.__version__,matplotlib=matplotlib.__version__,
        clock="time.perf_counter_ns",clock_source=time.get_clock_info("perf_counter").implementation,
        memory_counter="K32GetProcessMemoryInfo / PROCESS_MEMORY_COUNTERS",
        warmup_seed=ISINMA_TOHUMU,warmup_shape=plan["benchmark"]["warmup_shape"],
        qr_sha256=hashlib.sha256((KOK/"qr_yontemleri.py").read_bytes()).hexdigest())
    return kayit


def hazirla(plan, yol, arsiv=False):
    """Üretim ve SVD ölçüm sürecinden ayrıdır. A, U, Vᵀ disk üzerinde saklanır."""
    b = plan["benchmark"]
    sinir = plan["generator"]["flag_relative_kappa_mismatch_above"]
    hedef = b["kappa_target"]
    k = int(np.log10(hedef))
    if 10**k != hedef:
        raise ValueError("Bu plan onluk koşul sayısı gerektirir.")
    klasor = (KOK/"sonuclar/performans" if arsiv else yol)/"girdiler"
    if not arsiv: klasor.mkdir(parents=True,exist_ok=True)
    liste = []
    onceki = {}
    if arsiv:
        with (KOK/"sonuclar/performans/matrisler.csv").open(encoding="utf-8-sig") as f:
            onceki = {r["file"]:r["input_sha256"] for r in csv.DictReader(f)}
    with threadpool_limits(limits=plan["common"]["blas_threads"],user_api="blas"):
        for m,n in b["shapes"]:
            for seed in b["seeds"]:
                anahtar = f"{m}x{n}_{seed}"
                dosya = klasor/f"A_{anahtar}.npy"
                if arsiv:
                    A = np.load(dosya,allow_pickle=False)
                    if matris_ozeti(A)!=onceki[dosya.name]:
                        raise ValueError("Kayıtlı matris değişmiş.")
                else:
                    U,Vt = yonleri_uret(seed,(m,n))
                    A = np.ascontiguousarray(matris_kur(U,Vt,hedef))
                    np.save(dosya,A,allow_pickle=False)
                    np.savez_compressed(klasor/f"yon_{anahtar}.npz", U=U,Vt=Vt)
                if A.shape!=(m,n): raise ValueError("Hatalı boyut.")
                g = girdi_bilgisi(A,seed,k,sinir)
                g.update(m=m,n=n,input_key=anahtar,file=dosya.name,input_sha256=matris_ozeti(A))
                liste.append(g)
    csv_yaz(yol/"matrisler.csv",liste)
    return klasor,liste


def sira(plan):
    b = plan["benchmark"]
    for m,n in b["shapes"]:
        for seed,sirasi in zip(b["seeds"],b["order_for_seeds"],strict=True):
            for pozisyon,yontem in enumerate(sirasi,start=1):
                yield m,n,seed,pozisyon,yontem


def topla(plan,yol,arsiv=False):
    if sys.platform!="win32":
        raise RuntimeError("Yeni tepe bellek ölçümü için Windows gereklidir. Analiz tüm sistemlerde açılır.")
    yol=Path(yol).resolve()
    yol.mkdir(parents=True,exist_ok=True)
    if (yol/"ham.csv").exists() or yol==(KOK/"sonuclar/performans").resolve():
        raise FileExistsError("Eski ölçümler korundu. --cikti ile yeni bir klasör adı verin.")
    bilgi=donanim(plan)
    bilgi["input_mode"]="archive" if arsiv else "generate"
    (yol/"ortam.json").write_text(json.dumps(bilgi,indent=2,ensure_ascii=False),encoding="utf8")
    klasor,girdiler=hazirla(plan,yol,arsiv)
    kayit={(r["m"],r["n"],r["seed"]):r for r in girdiler}
    print(bilgi["cpu"],len(girdiler),"matris. En yüksek bağıl sapma",
          max(g["relative_error"] for g in girdiler),flush=True)
    # Sadece alt süreçte geçerli. Tüm yöntemlerde BLAS yüklenmeden önce de sınırla.
    env=os.environ.copy()
    env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               BLIS_NUM_THREADS="1", PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    satirlar=[]
    with (yol/"ham.csv").open("x",encoding="utf-8-sig",newline="") as f:
        for no,(m,n,seed,pos,ad) in enumerate(sira(plan),start=1):
            g=kayit[m,n,seed]
            komut=[sys.executable,str(KOK/"tek_olcum.py"),ad,str(klasor/g["file"]),g["input_sha256"]]
            yanit=subprocess.check_output(komut,cwd=KOK,env=env,text=True,encoding="utf8")
            r=json.loads(yanit)
            if (r["m"],r["n"],r["method"],r["threads"])!=(m,n,ad,1):
                raise ValueError("Alt süreç beklenen yöntemi veya kaynağı kullanmadı.")
            satir=dict(run=no,seed=seed,position=pos,kappa_target=g["kappa_target"],
                       kappa_measured=g["kappa_measured"],**r)
            satir["time_ms"]=r["time_ns"]/1e6
            for ana in ("baseline","prior_peak","after","peak"):
                satir[ana+"_MiB"]=r[ana+"_B"]/2**20
            satir["new_peak_MiB"]=(r["peak_B"]-r["prior_peak_B"])/2**20
            if no==1:
                w=csv.DictWriter(f,fieldnames=list(satir))
                w.writeheader()
            w.writerow(satir)
            f.flush()
            satirlar.append(satir)
            if pos==3:
                print(f"{no:2}/54  {m} × {n}  tohum {seed}",flush=True)
    if len(satirlar)!=plan["benchmark"]["expected_factorizations_excluding_warmup"]:
        raise ValueError("Eksik gözlem.")
    return satirlar


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arsiv",action="store_true",help="Kayıtlı 18 A matrisini kullan.")
    parser.add_argument("--cikti",type=Path,default=KOK/"yeniden_uretim/performans")
    args=parser.parse_args()
    plan=plan_oku(KOK)
    ham=topla(plan,args.cikti,args.arsiv)
    from kaynak_analizi import raporla
    raporla(args.cikti,plan,ham)
