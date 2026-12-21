"""BMM5005. Varsayılan işlem, saklanan ham ölçümlerden grafik üretmektir."""
from pathlib import Path
import argparse
import os
import subprocess
import sys

KOK = Path(__file__).resolve().parent


def calistir(*args):
    print("python", *args, flush=True)
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    subprocess.run([sys.executable, *args], cwd=KOK, env=env, check=True)


def verileri_hazirla():
    """Depo kopyasında eksik veri ve sonuçları doğrulanmış arşivden aç."""
    from hashlib import sha256
    from zipfile import ZipFile
    paket = KOK / "BMM5005_QR.zip"
    if sha256(paket.read_bytes()).hexdigest() != "3bf8aa0abb033c4c9ca4777a154b0f3f7b20a2a089529344e6e24e7226818837":
        raise ValueError("BMM5005_QR.zip sağlama değeri beklenenle uyuşmuyor.")
    with ZipFile(paket) as z:
        for ad in z.namelist():
            if not ad.startswith(("BMM5005_QR/veri/", "BMM5005_QR/sonuclar/")):
                continue
            hedef = KOK / ad.split("/", 1)[1]
            if not hedef.resolve().is_relative_to(KOK):
                raise ValueError("Geçersiz arşiv yolu.")
            if not hedef.exists():
                hedef.parent.mkdir(parents=True, exist_ok=True)
                with hedef.open("xb") as f:
                    f.write(z.read(ad))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("islem", nargs="?", default="grafik",
                        choices=["grafik", "test", "deney", "performans"])
    parser.add_argument("--arsiv", action="store_true",
                        help="Tam pakette bulunan sentetik matrisleri kullan.")
    args = parser.parse_args()
    verileri_hazirla()
    if args.arsiv:
        if args.islem not in ("deney", "performans"):
            parser.error("--arsiv yalnız deney ve performans ile kullanılabilir.")
        if not (KOK / "sonuclar/sinama/girdiler.npz").is_file():
            parser.error("Bu seçenek tam paketi gerektirir. Tohumlardan üretmek için --arsiv seçeneğini kaldırın.")
    secenek = ["--arsiv"] if args.arsiv else []
    if args.islem == "grafik":
        for modul in ("grafik.py", "analiz.py", "kaynak_analizi.py"):
            calistir(modul)
        print("Ana grafik yeniden_analiz/sinama/kosul_sayisi.png")
    elif args.islem == "test":
        calistir("-m", "unittest", "discover", "-v")
    elif args.islem == "deney":
        for modul in ("dogrulama.py", "fs1836.py", "tani.py", "olcek_kontrolu.py"):
            calistir(modul)
        calistir("sinama.py", *secenek)
        calistir("ek_kontrol.py")
    else:
        if sys.platform != "win32":
            parser.error("Süre ve süreç tepe belleğinin yeniden ölçümü Windows gerektirir.")
        from datetime import datetime
        yeni = Path("yeniden_uretim") / ("performans_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
        calistir("performans.py", "--cikti", str(yeni), *secenek)
        print("Yeni ölçümler", yeni)


if __name__ == "__main__":
    main()
