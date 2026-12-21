"""Windows'ta tek ve bağımsız bir QR çalıştırması. Süreci performans.py başlatır."""
import ctypes as ct
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
from threadpoolctl import threadpool_limits
from uretim import plan_oku, ortam_bilgisi
from qr_yontemleri import YONTEMLER
from dogrulama import hatalar

ISINMA_TOHUMU = 500600


class Sayaclar(ct.Structure):
    # Microsoft PROCESS_MEMORY_COUNTERS, psapi.h
    _fields_ = [("cb",ct.c_uint32),("PageFaultCount",ct.c_uint32)] + [
        (alan,ct.c_size_t) for alan in (
            "PeakWorkingSetSize","WorkingSetSize","QuotaPeakPagedPoolUsage",
            "QuotaPagedPoolUsage","QuotaPeakNonPagedPoolUsage","QuotaNonPagedPoolUsage",
            "PagefileUsage","PeakPagefileUsage")]


def sayac_hazirla():
    if sys.platform != "win32":
        raise RuntimeError("Bu bellek ölçümü Windows gerektirir.")
    kutuphane = ct.WinDLL("kernel32",use_last_error=True)
    kutuphane.GetCurrentProcess.argtypes = []
    kutuphane.GetCurrentProcess.restype = ct.c_void_p
    surec = kutuphane.GetCurrentProcess()
    getir = kutuphane.K32GetProcessMemoryInfo
    getir.argtypes = [ct.c_void_p,ct.POINTER(Sayaclar),ct.c_uint32]
    getir.restype = ct.c_int
    s = Sayaclar()
    s.cb = ct.sizeof(s)

    def oku():
        if not getir(surec,ct.byref(s),s.cb):
            raise ct.WinError(ct.get_last_error())
        return int(s.WorkingSetSize),int(s.PeakWorkingSetSize)
    return oku


def matris_ozeti(A):
    if A.dtype != np.float64 or A.ndim != 2 or not A.flags.c_contiguous:
        raise ValueError("Yoğun, C sırasında float64 matris bekleniyor.")
    return hashlib.sha256(memoryview(A)).hexdigest()


def sinirli_olcum(A, hesapla, oku, saat=time.perf_counter_ns):
    """Zaman yalnız QR çağrısını kapsar. Sonraki ilk işlem bellek okuması."""
    once, once_tepe = oku()
    t0 = saat()
    Q, R = hesapla(A)
    t1 = saat()
    sonra, tepe = oku()
    return Q,R,dict(time_ns=t1-t0,baseline_B=once,prior_peak_B=once_tepe,
                    after_B=sonra,peak_B=tepe)


def calistir(ad, dosya, beklenen):
    plan = plan_oku(Path(__file__).resolve().parent)
    b = plan["benchmark"]
    A = np.load(dosya,allow_pickle=False)
    if list(A.shape) not in b["shapes"] or matris_ozeti(A) != beklenen:
        raise ValueError("Yanlış girdi veya dosya değişmiş.")
    oku = sayac_hazirla()
    hesapla = YONTEMLER[ad]
    with threadpool_limits(limits=plan["common"]["blas_threads"], user_api="blas"):
        sistem = ortam_bilgisi(plan)
        # Aynı küçük matris her yeni süreçte yalnızca o sürecin yöntemini ısıtır.
        ornek = np.random.Generator(np.random.PCG64(ISINMA_TOHUMU)).standard_normal(b["warmup_shape"])
        hesapla(ornek)
        del ornek
        oku()
        time.perf_counter_ns()
        gc.collect()
        Q,R,bilgi = sinirli_olcum(A,hesapla,oku)
        # Zaman ve bellek kaydından sonra doğrulama.
        if matris_ozeti(A)!=beklenen or Q.shape!=A.shape or R.shape!=(A.shape[1],)*2:
            raise ValueError("QR boyutları veya girdi yanlış.")
        dik,ayr = hatalar(A,Q,R)
        if not np.isfinite([dik,ayr]).all() or np.any(np.tril(R,-1)):
            raise ArithmeticError("QR çıktıları geçersiz.")
        havuz = sistem["blas"][0]
        bilgi.update(pid=os.getpid(),method=ad,m=A.shape[0],n=A.shape[1],
            input_sha256=beklenen, blas=havuz["internal_api"], blas_version=havuz["version"],
            threads=havuz["num_threads"],e_orth=dik,e_rec=ayr)
    return bilgi


if __name__ == "__main__":
    print(json.dumps(calistir(*sys.argv[1:]), allow_nan=False))
