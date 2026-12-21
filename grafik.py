"""FS1836 • Kaydedilmiş diklik ölçümlerinden şekilleri oluşturur."""
import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator


RENK = {"CGS": "#AC4712", "MGS": "#2258A4", "Householder": "#007667"}
CIZGI = {"CGS": "-", "MGS": (0,(5, 2.2)), "Householder": (0,(2.1, 1.5))}
KOYU = "#172F45"


def panel(ax, egri, ref, baslik, sinir, yakin=False):
    ax.set_title(baslik, loc="left", color=KOYU, fontsize=13, fontweight="bold", pad=10)
    ax.set_yscale("log")
    ax.set_xlim(0, 187)
    ax.set_xticks([3 if yakin else 0, 40, 80, 100, 140, 160, 180])
    alt, ust, aralik = sinir
    ax.set_ylim(0.5*10.0**alt, 1.3*10.0**ust)
    ax.set_yticks([10.0**k for k in range(alt,ust+1,aralik)])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.grid(axis="y", color="#D8E2E8", linewidth=.85)
    ax.set_axisbelow(True)
    for sp in ("left", "bottom", "top", "right"):
        ax.spines[sp].set_color("#B5C7D2")
    ax.tick_params(labelsize=10.5, colors=KOYU, length=3, pad=5)
    ax.set_xlabel("İşlenen sütun sayısı, j", fontsize=11.5, color=KOYU, labelpad=6)
    for ad in RENK:
        s = sorted((j,y) for (isim,j),y in egri.items() if isim == ad and (not yakin or j>=3))
        x, y = np.array(s, dtype=float).T
        # Sıfırları log eksenine taşımak için yapay alt sınır kullanma.
        ax.plot(x, np.where(y > 0, y, np.nan), color=RENK[ad], lw=2.0, ls=CIZGI[ad])
    if not yakin:
        for isim, sekil in [("CGS", "o"), ("MGS", "s")]:
            okuma = [(j,y) for (ad,j),y in ref.items() if ad == isim]
            x, y = zip(*okuma)
            ax.scatter(x,y,marker=sekil,s=55,zorder=6,facecolor="white",
                       edgecolor=RENK[isim],linewidth=1.8)


def sekil(egri, ref, ek=None):
    with plt.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42}):
        fig, axs = plt.subplots(1,2,figsize=(11.4,5.7),facecolor="white")
        fig.subplots_adjust(left=.10, right=.983, bottom=.19, top=.79, wspace=.23)
        def aralik(ys, detay=False):
            deger = [y for y in ys if y>0]
            alt = int(np.floor(np.log10(min(deger))))
            ust = int(np.ceil(np.log10(max(deger))))
            return alt, ust, max(1,int(np.ceil((ust-alt)/7))) if detay else 3
        sinir = aralik([*egri.values(),*ref.values(),*(ek or {}).values()])
        panel(axs[0],egri,ref,"A  /  FS1836 ve Şekil 1",sinir)
        if ek is None:
            boy = aralik([y for (ad,j),y in egri.items() if j>=3],True)
            panel(axs[1],egri,ref,"B  /  Ölçümlerin yakın görünümü",boy,True)
        else:
            panel(axs[1],ek,ref,"B  /  Transpoz ile ek kontrol",sinir)
        axs[0].set_ylabel(r"Diklik kaybı, $\|I_j-Q_j^{\mathsf{T}} Q_j\|_F$",
                          color=KOYU, fontsize=12, labelpad=6)
        aciklama = [Line2D([],[],color=RENK[a],lw=2.5,ls=CIZGI[a],label=a) for a in RENK]
        aciklama += [Line2D([],[],ls="none",marker=sekil,markeredgecolor=RENK[a],
                            markerfacecolor="white",markeredgewidth=1.8,markersize=7,
                            label="Şekil 1 · "+a+" (≈)") for a,sekil in [("CGS","o"),("MGS","s")]]
        fig.legend(handles=aciklama,loc="upper center",ncol=5,frameon=False,fontsize=11,
                   labelcolor=KOYU,columnspacing=1.65,handletextpad=.6,bbox_to_anchor=(.524,1))
        if ek is None:
            notum = "Çizgiler ölçümlerimizi, boş işaretler makaledeki yaklaşık değerleri gösterir. Sağ panel 3. sütundan başlar."
        else:
            notum = "İki panel aynı ölçeği kullanır. Sağ panel, ilk sonuçlar incelendikten sonra eklenen yön kontrolüdür."
        sifirlar = [(etiket,ad,j) for etiket,veri in [("A",egri),("Aᵀ",ek or {})]
                    for (ad,j),y in veri.items() if y == 0]
        fig.text(.10,.052,notum,fontsize=10.2,color="#405B70")
        if sifirlar:
            fig.text(.10,.011,"Logaritmik eksende gösterilemeyen sıfırlar  •  " +
                     ", ".join(f"{s} {ad} (j = {j})" for s,ad,j in sifirlar[:5]) +
                     (" …" if len(sifirlar)>5 else ""),fontsize=9.6,color="#405B70")
        return fig


def cizim_yaz(klasor, ad, fig):
    klasor = Path(klasor)
    klasor.mkdir(parents=True, exist_ok=True)
    fig.savefig(klasor/(ad+".png"), dpi=240)
    fig.savefig(klasor/(ad+".pdf"), metadata={"Title":"FS1836 • Diklik kaybı",
                                            "Author":"Ahmet Şahin"})
    plt.close(fig)


def grafik_kaydet(klasor, egri, referans):
    cizim_yaz(klasor, "FS1836_diklik", sekil(egri, referans))


def yon_grafigi(klasor, ana, ek, referans):
    cizim_yaz(klasor, "FS1836_yon_kontrolu", sekil(ana, referans, ek))


def tablo_oku(dosya, sutun):
    with Path(dosya).open(encoding="utf-8-sig") as f:
        return {(r["method"], int(r["j"])): float(r[sutun]) for r in csv.DictReader(f)}


if __name__ == "__main__":
    import argparse
    kok = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--veri", type=Path, default=kok/"sonuclar/makale")
    parser.add_argument("--cikti", type=Path, default=kok/"yeniden_analiz/makale")
    args = parser.parse_args()
    egri = tablo_oku(args.veri/"diklik.csv", "e_orth")
    ref = tablo_oku(kok/"veri/sekil1_referans.csv", "approx_e_orth")
    grafik_kaydet(args.cikti, egri, ref)
    ek = args.veri/"ek_yon/diklik.csv"
    if ek.is_file():
        yon_grafigi(args.cikti/"ek_yon", egri, tablo_oku(ek,"e_orth"), ref)
