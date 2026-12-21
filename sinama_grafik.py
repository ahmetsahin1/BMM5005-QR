"""Ham gözlemler ve aritmetik ortalamalar. İki panelde de aynı koşul sayıları."""
from pathlib import Path
import math

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator, FixedLocator, FuncFormatter


STIL = {"CGS": ("#AF471A","o","-"), "MGS": ("#2256AB","x",(0,(5,2.5))),
        "Householder": ("#007567","s",(0,(2,1.4)))}
LACIVERT = "#122F48"


def eksen_yazisi(x, pos):
    k = int(np.floor(np.log10(x)))
    v = x / 10**k
    bas = "" if abs(v-1)<1e-8 else f"{v:g}".replace(".", "{,}")+r"\!\times\!"
    return "$"+bas+r"10^{"+str(k)+"}$"


def sinama_grafigi(plan, ham, sonuc):
    p = plan["stress"]
    kler = p["log10_kappa_targets"]
    hedef = [10**k for k in kler]
    ozet = {(r["method"],r["k"]):r for r in sonuc["ozet"]}
    with plt.rc_context({"font.family":"DejaVu Sans","pdf.fonttype":42}):
        fig, eksen = plt.subplots(1,2,figsize=(13.4,6.45),sharex=True)
        fig.subplots_adjust(left=.069,right=.985,top=.794,bottom=.195,wspace=.245)
        baslik = ["A   /   Diklik kaybı","B   /   Bağıl ayrışım hatası"]
        notlar = []
        for no,(ax, alan) in enumerate(zip(eksen,("e_orth","e_rec"))):
            ax.set_title(baslik[no],loc="left",fontsize=15,color=LACIVERT,fontweight="bold",pad=15)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlim(10**(min(kler)-.38),10**(max(kler)+.38))
            ax.xaxis.set_major_locator(FixedLocator(hedef))
            ax.xaxis.set_major_formatter(FuncFormatter(eksen_yazisi))
            ax.yaxis.set_major_formatter(FuncFormatter(eksen_yazisi))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.yaxis.set_minor_locator(NullLocator())
            ax.tick_params(axis="both",labelsize=11.6,colors=LACIVERT,length=3,pad=5)
            ax.set_xlabel(r"Hedef koşul sayısı, $\kappa_2$",fontsize=12.6,color=LACIVERT,labelpad=7)
            ax.grid(axis="y",lw=.72,color="#CCD8E2")
            ax.set_axisbelow(True)
            for sp in ax.spines.values():
                sp.set_color("#BED0D8")
            olcumler = []
            for ad in plan["common"]["methods"]:
                renk,isaret,cizgi = STIL[ad]
                iyi = [r for r in ham if r["status"]=="ok" and r["method"]==ad]
                noktalar = [(r["kappa_target"],r[alan]) for r in iyi if r[alan]>0]
                olcumler.extend(y for _,y in noktalar)
                sifir = len(iyi)-len(noktalar)
                if sifir:
                    notlar.append(f"{'AB'[no]} {ad} ({sifir})")
                # Gözlemler gerçek hedefte durur, yatay kaydırma yapılmaz.
                if noktalar:
                    xx, yy = zip(*noktalar)
                    renkler = (dict(color=renk) if isaret=="x" else
                               dict(edgecolors=renk,facecolors="none"))
                    ax.scatter(xx,yy,marker=isaret,s=29 if ad=="CGS" else 21,
                               linewidths=1.05,alpha=.53,zorder=3,**renkler)
                y = [ozet[ad,k][alan+"_mean"] for k in kler]
                ax.plot(hedef,[a if a is not None and a>0 else np.nan for a in y],
                        color=renk,ls=cizgi,lw=2.25,zorder=4)
            if olcumler:
                lo,hi=min(olcumler),max(olcumler)
                if no==1 and lo>2.1e-16 and hi<1.95e-15:
                    ax.set_ylim(2.25e-16 if lo>=2.5e-16 else lo*.9,2.1e-15)
                    ticks=[3e-16,4e-16,6e-16,8e-16,1e-15,1.5e-15,2e-15]
                else:
                    k0,k1=math.floor(math.log10(lo)),math.ceil(math.log10(hi))
                    adim=max(1,math.ceil((k1-k0)/8))
                    usler = list(range(k0,k1+1,adim))
                    if k1-usler[-1] >= 2:
                        usler.append(k1)
                    ticks=[10.0**k for k in usler]
                    ax.set_ylim(10.0**(k0-.50),10.0**(k1+.65))
                ax.yaxis.set_major_locator(FixedLocator(ticks))
        legend=[Line2D([],[],label=ad,color=c,ls=l,lw=2.3,marker=m,markersize=7.2,
                      markerfacecolor="white",markeredgewidth=1.6) for ad,(c,m,l) in STIL.items()]
        fig.legend(handles=legend,loc="upper center",ncol=3,frameon=False,
                   handlelength=3.3,columnspacing=2.7,fontsize=13.3,
                   labelcolor=LACIVERT,bbox_to_anchor=(.51,1.005))
        fig.text(.069,.048,"İşaretler tekil ölçümleri, çizgiler aritmetik ortalamaları gösterir. Eksenler logaritmiktir. Düşey ölçekler farklıdır.",
                 fontsize=11.45,color="#405C70")
        if notlar:
            fig.text(.069,.006,"Logaritmik eksende gösterilemeyen sıfırlar  •  "+", ".join(notlar),
                     fontsize=10.3,color="#405C70")
        return fig


def grafik_kaydet(yol, plan, ham, sonuc):
    fig = sinama_grafigi(plan,ham,sonuc)
    yol = Path(yol)
    yol.mkdir(parents=True,exist_ok=True)
    fig.savefig(yol/"kosul_sayisi.png",dpi=235)
    fig.savefig(yol/"kosul_sayisi.pdf",metadata={"Author":"Ahmet Şahin",
                    "Title":"Koşul sayısına göre diklik kaybı ve bağıl ayrışım hatası"})
    plt.close(fig)
