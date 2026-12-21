"""İki panelli kaynak karşılaştırması. Altı ölçüm ve aritmetik ortalamaları."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import ScalarFormatter, NullLocator

STIL = {"CGS": ("#AA4516","o","-"), "MGS": ("#2157A2","D",(0,(5,2.4))),
        "Householder": ("#007463","s",(0,(2.5,1.5)))}


def kaynak_grafigi(plan,ham,ozet):
    boyutlar=plan["benchmark"]["shapes"]
    etiket=[f"{m} × {n}" for m,n in boyutlar]
    renk_yazi="#183148"
    with plt.rc_context({"font.family":"DejaVu Sans","pdf.fonttype":42}):
        fig,axes=plt.subplots(1,2,figsize=(12,5.5))
        fig.subplots_adjust(left=.061,right=.979,bottom=.19,top=.77,wspace=.18)
        for i,(alan,baslik,ax) in enumerate(zip(["time_ms","peak_MiB"],
                ["A  /  QR süresi (ms)","B  /  Süreç tepe belleği (MiB)"],axes)):
            ax.set_title(baslik,loc="left",fontweight="bold",color=renk_yazi,fontsize=14,pad=11)
            ax.set_xlim(-.33,2.33)
            ax.set_xticks([0,1,2],etiket)
            ax.tick_params(axis="both",labelsize=11.5,colors=renk_yazi,length=3,pad=6)
            vals=[r[alan] for r in ham]
            lo,hi=min(vals),max(vals)
            if i==0:
                ax.set_yscale("log")
                k1,k2=int(np.floor(np.log10(lo))),int(np.ceil(np.log10(hi)))
                ticks=[z*10.**k for k in range(k1-1,k2+1) for z in (1,2,5)
                       if .70*lo<=z*10.**k<=hi*1.34]
                ax.set_yticks(ticks)
                ax.yaxis.set_major_formatter(ScalarFormatter())
                ax.yaxis.set_minor_locator(NullLocator())
                ax.set_ylim(.72*lo,1.34*hi)
            else:
                pad=max(1.,.13*(hi-lo))
                ax.set_ylim(lo-pad,hi+pad)
            for sp in ax.spines.values():
                sp.set_color("#B6C9D4")
            ax.grid(axis="y",color="#D3DFE6",lw=.8)
            ax.set_axisbelow(True)
            for j,ad in enumerate(plan["common"]["methods"]):
                renk,sem,cizgi=STIL[ad]
                x=np.arange(3)+(j-1)*.137
                y=[]
                for k,(m,n) in enumerate(boyutlar):
                    grup=[r[alan] for r in ham if r["m"]==m and r["n"]==n and r["method"]==ad]
                    y.append(next(s[alan+"_mean"] for s in ozet if s["m"]==m and
                                  s["n"]==n and s["method"]==ad))
                    # Küçük yatay kaydırmalar yalnızca aynı boyuttaki noktaları ayırır.
                    xx=x[k]+np.linspace(-.048,.048,len(grup))
                    ax.scatter(xx,grup,s=20,marker=sem,edgecolors=renk,facecolors="white",
                               alpha=.83,linewidth=1.0,zorder=3)
                ax.plot(x,y,ls=cizgi,color=renk,marker=sem,lw=2.2,ms=7.5,
                        markeredgecolor="white",markeredgewidth=.8,zorder=4)
        bas=[Line2D([],[],color=c,label=a,ls=l,lw=2.3,marker=m,markersize=7.2)
             for a,(c,m,l) in STIL.items()]
        fig.legend(handles=bas,loc="upper center",frameon=False,ncol=3,columnspacing=2.6,
                   fontsize=13,bbox_to_anchor=(.51,1),labelcolor=renk_yazi)
        fig.text(.061,.047,"Dolu işaretler ortalamaları, boş işaretler altı tekrarı gösterir. Süre ekseni logaritmik, bellek ekseni doğrusaldır.",
                 fontsize=10.55,color="#40596E")
        return fig


def grafik_yaz(yol,plan,ham,ozet):
    fig=kaynak_grafigi(plan,ham,ozet)
    fig.savefig(Path(yol)/"sure_bellek.png",dpi=240)
    fig.savefig(Path(yol)/"sure_bellek.pdf",metadata={"Title":"QR süre ve tepe bellek karşılaştırması",
                                                      "Author":"Ahmet Şahin"})
    plt.close(fig)
