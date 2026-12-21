"""BMM5005 • Giraud, Langou ve Rozložník (2005), Şekil 1, s. 1072.

python fs1836.py               -> yeniden_uretim/makale/ altında veriler ve grafik
python fs1836.py --cikti yol   -> çıktıları belirtilen klasöre yaz
"""
from pathlib import Path
import csv
import gzip
import hashlib
import io
import json
import math
import platform

import numpy as np
import threadpoolctl
from threadpoolctl import threadpool_limits, threadpool_info
from qr_yontemleri import YONTEMLER

PLAN = "BMM5005_QR_Deney_Ayarlari.json"
REF = "veri/sekil1_referans.csv"
MTX = "veri/fs_183_6.mtx.gz"
RUA = "veri/fs_183_6.rua.gz"
OZETLER = {
    PLAN: "7118cd4622af1c6d5f999341661007f271718a4c69566189987bd6fa5711b063",
    REF: "1f861340a83b21533c3e21beb4f5f3df0b950039c548abbef1efa6a66408980a",
    MTX: "647180f153cba0610a7cf29158dde8b81e186cddcae53c5b19862eb9962594a0",
    RUA: "571dc4d66b29820041046df64fa4a10042ea30573363457164d7207d42168627",
}


def kaynaklar(kok):
    """Kayıtlı veriyi bayt olarak oku. Eksik dosyayı sessizce değiştirme."""
    return {ad: (Path(kok) / ad).read_bytes() for ad in OZETLER}


def plan_ve_referans(veri):
    for ad, ozet in OZETLER.items():
        if hashlib.sha256(veri[ad]).hexdigest() != ozet:
            raise ValueError(f"{ad} özgün dosyadan farklı. Arşivdeki dosyayı kontrol edin.")
    plan = json.loads(veri[PLAN].decode("utf-8-sig"))
    p = plan["reproduction"]
    satirlar = csv.DictReader(io.StringIO(veri[REF].decode("utf-8-sig")))
    ref = {(r["method"], int(r["j"])): float(r["approx_e_orth"]) for r in satirlar}
    beklenen = {(ad, j) for ad in p["paper_methods_to_compare"] for j in p["reference_j"]}
    if set(ref) != beklenen or not all(math.isfinite(v) and v > 0 for v in ref.values()):
        raise ValueError("Referans noktaları planla uyuşmuyor.")
    return plan, ref


def hb_matrisi(arsiv):
    """NIST FS 183 6'nın sütun tabanlı sabit genişlikli Harwell–Boeing kaydı."""
    satir = gzip.decompress(arsiv).decode("ascii").splitlines()
    if not satir[0].endswith("FS 183 6") or satir[3].split() != ["(11I7)", "(15I5)", "(4D20.12)"]:
        raise ValueError("Beklenmeyen Harwell–Boeing biçimi.")
    m, n, nz = map(int, satir[2].split()[1:4])
    nptr, nind, nval = map(int, satir[1].split()[1:4])

    def oku(satirlar, genislik, tip):
        return np.array([tip(s[i:i+genislik].replace("D", "E")) for s in satirlar
                         for i in range(0, len(s.rstrip()), genislik)])

    a, b = 4 + nptr, 4 + nptr + nind
    bas = oku(satir[4:a], 7, int) - 1
    sat = oku(satir[a:b], 5, int) - 1
    deger = oku(satir[b:b+nval], 20, float)
    if not (bas.size == n+1 and bas[0] == 0 and bas[-1] == sat.size == deger.size == nz):
        raise ValueError("Harwell–Boeing dizileri tutarsız.")
    B = np.zeros((m, n), dtype=np.float64)
    B[sat, np.repeat(np.arange(n), np.diff(bas))] = deger
    return B


def matris_oku(veri, p):
    """Özgün Matrix Market satır ve sütun numaralarından yoğun A üret."""
    f = io.BytesIO(gzip.decompress(veri[MTX]))
    if f.readline().strip() != b"%%MatrixMarket matrix coordinate real general":
        raise ValueError("Beklenmeyen Matrix Market biçimi.")
    m, n, nz = map(int, f.readline().split())
    x = np.loadtxt(f, dtype=np.float64)
    if [m, n] != p["shape"] or x.shape != (nz, 3) or nz != 1069:
        raise ValueError("Matris boyutları veya kayıt sayısı hatalı.")
    i, j = x[:, :2].astype(int).T - 1
    if (np.unique(i*n+j).size != nz or np.any(i < 0) or np.any(j < 0)
            or np.any(i >= m) or np.any(j >= n)):
        raise ValueError("Tekrarlanan veya sınır dışı indis.")
    A = np.zeros((m, n), dtype=np.float64)
    A[i, j] = x[:, 2]
    nnz = int(np.count_nonzero(A))
    if nnz != p["nonzeros_excluding_explicit_zeros"] or not np.array_equal(A, hb_matrisi(veri[RUA])):
        raise ValueError("İki biçim uyuşmadı veya sıfır olmayan eleman sayısı yanlış.")
    with threadpool_limits(limits=1, user_api="blas"):
        s = np.linalg.svd(A, compute_uv=False)
    kappa = float(s[0] / s[-1])
    if not np.isclose(kappa, p["approx_condition_number"], rtol=1e-5):
        raise ValueError("Koşul sayısı katalog değeriyle uyuşmuyor.")
    return A, dict(shape=[m,n], stored=nz, nonzeros=nnz, explicit_zeros=nz-nnz,
                   mtx_equals_hb=True, kappa_2=kappa, largest_sv=float(s[0]),
                   smallest_sv=float(s[-1]), source="NIST Matrix Market / FS 183 6")


def diklik(Q, j):
    """İlk j sütunu bir arada ölç. Her j için yeniden QR hesaplanmaz."""
    Qj = Q[:, :j]
    return float(np.linalg.norm(np.eye(j) - Qj.T @ Qj, ord="fro"))


def eslesme(olcum, kaynak, tolerans):
    if not (math.isfinite(olcum) and olcum >= 0 and math.isfinite(kaynak) and kaynak > 0):
        raise ValueError("Geçersiz karşılaştırma.")
    if olcum == 0:
        return None, False
    oran = olcum / kaynak
    return abs(math.log10(oran)), 10.0**(-tolerans) <= oran <= 10.0**tolerans


def karsilastir(egri, ref, p):
    farklar = []
    adet = {}
    for ad in p["paper_methods_to_compare"]:
        adet[ad] = 0
        for j in p["reference_j"]:
            y, x = egri[ad, j], ref[ad, j]
            d, uyum = eslesme(y, x, p["order_of_magnitude_tolerance_decades"])
            adet[ad] += int(uyum)
            farklar.append(dict(method=ad, j=j, approx_paper=x, measured=y, ratio=y/x,
                                abs_log10_ratio=d, matched=uyum))
    sira = egri["CGS", 180] > egri["MGS", 180]
    guclu = (all(k >= p["strong_agreement_min_matched_points_per_method"] for k in adet.values())
             and (not p["require_CGS_gt_MGS_at_180"] or sira))
    return farklar, dict(matches=adet, cgs_gt_mgs_180=bool(sira), strong=bool(guclu))


def deney(A, plan, ref, bilgi):
    p, ayar = plan["reproduction"], plan["common"]
    ilk, son = p["prefix_j_inclusive"]
    if list(A.shape) != p["shape"] or A.dtype != np.float64 or not np.isfinite(A).all():
        raise ValueError("Girdi yapılandırmaya uymuyor.")
    egri, sonuclar, matrisler = {}, [], {"A": A}
    with threadpool_limits(limits=ayar["blas_threads"], user_api="blas"):
        blas = [{k:t.get(k) for k in ("internal_api","version","num_threads")}
                for t in threadpool_info() if t["user_api"] == "blas"]
        if not blas or any(b["num_threads"] != ayar["blas_threads"] for b in blas):
            raise RuntimeError("BLAS iş parçacığı sayısı doğrulanamadı.")
        for ad in ayar["methods"]:
            kopya = A.copy(order="C")
            Q, R = YONTEMLER[ad](kopya)
            if not np.array_equal(A, kopya) or np.any(np.tril(R, -1)):
                raise ValueError(f"{ad} girdiyi değiştirdi veya R üst üçgensel çıkmadı.")
            matrisler["Q_"+ad], matrisler["R_"+ad] = Q, R
            for j in range(ilk, son+1):
                egri[ad, j] = diklik(Q, j)
            ayr = float(np.linalg.norm(A - Q @ R, "fro") / np.linalg.norm(A, "fro"))
            if not (np.isfinite(ayr) and np.isfinite(egri[ad,son])):
                raise FloatingPointError(f"{ad} sonlu olmayan sonuç verdi.")
            sonuclar.append(dict(method=ad, j=son, e_orth=egri[ad, son], e_rec=ayr))
    farklar, karar = karsilastir(egri, ref, p)
    ortam = dict(python=platform.python_version(), system=platform.system(),
                 numpy=np.__version__, threadpoolctl=threadpoolctl.__version__,
                 dtype=str(A.dtype), blas=blas)
    ozet = dict(matrix=bilgi, protocol=plan["protocol_version"], comparison=karar,
                environment=ortam, files_sha256=OZETLER, final=sonuclar)
    return egri, farklar, ozet, matrisler


def yazdir(farklar, ozet):
    print("Yöntem   j    Şekil 1 (≈)     Ölçülen       |log10 oran|   Uyum")
    for f in farklar:
        d = f["abs_log10_ratio"]
        rakam = "tanımsız" if d is None else f"{d:.3f}"
        print(f"{f['method']:6} {f['j']:3}   {f['approx_paper']:10.2e}    "
              f"{f['measured']:11.4e}        {rakam:>6}      {'Evet' if f['matched'] else 'Hayır'}")
    print("Eşleşen nokta sayıları", ozet["comparison"]["matches"])
    print("Güçlü uyum koşulu", "sağlandı" if ozet["comparison"]["strong"] else "sağlanmadı")
    print("\nTüm matris           Diklik kaybı    Bağıl ayrışım hatası")
    for r in ozet["final"]:
        print(f"{r['method']:18}  {r['e_orth']:12.5e}       {r['e_rec']:12.5e}")


def kaydet(klasor, egri, farklar, ozet, matrisler):
    klasor = Path(klasor)
    klasor.mkdir(parents=True, exist_ok=True)
    ham = [dict(method=ad, j=j, e_orth=y) for (ad,j),y in egri.items()]
    for isim, veri in [("diklik", ham), ("karsilastirma", farklar), ("tam_matris", ozet["final"])]:
        with (klasor / (isim + ".csv")).open("w", newline="", encoding="utf-8-sig") as f:
            tablo = csv.DictWriter(f, fieldnames=list(veri[0]))
            tablo.writeheader()
            tablo.writerows(veri)
    (klasor/"ozet.json").write_text(json.dumps(ozet, indent=2, ensure_ascii=False,
                                              allow_nan=False), encoding="utf-8")
    np.savez_compressed(klasor/"carpanlar.npz", **matrisler)


if __name__ == "__main__":
    import argparse
    from grafik import grafik_kaydet
    kok = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cikti", type=Path, default=kok/"yeniden_uretim/makale")
    yol = parser.parse_args().cikti
    kaynak = kaynaklar(kok)
    plan, referans = plan_ve_referans(kaynak)
    A, bilgi = matris_oku(kaynak, plan["reproduction"])
    egri, farklar, ozet, matrisler = deney(A, plan, referans, bilgi)
    yazdir(farklar, ozet)
    kaydet(yol, egri, farklar, ozet, matrisler)
    grafik_kaydet(yol, egri, referans)
