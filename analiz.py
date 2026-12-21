"""Kayıtlı ham ölçümlerden 36 özet ve önceden seçilmiş iki karar üret."""
import math
from statistics import mean, stdev
import json
import csv
from pathlib import Path
from sinama import csv_yaz, plan_oku


def ham_oku(dosya):
    with Path(dosya).open(encoding="utf-8-sig") as f:
        ham = list(csv.DictReader(f))
    for r in ham:
        for alan in ("seed", "m", "n", "kappa_target"):
            r[alan] = int(r[alan])
        for alan in ("kappa_measured","e_orth","e_rec"):
            r[alan] = float(r[alan]) if r[alan] else None
        r["kappa_mismatch_flag"] = {"True":True, "False":False}[r["kappa_mismatch_flag"]]
    return ham


def eslestir(plan, ham):
    """Her tohum × hedef × yöntem üçlüsü için bir satır bulunmalıdır."""
    p, adlar = plan["stress"], plan["common"]["methods"]
    aranacak = {(s, 10**k, a) for s in p["seeds"] for k in p["log10_kappa_targets"] for a in adlar}
    veri = {(r["seed"], r["kappa_target"], r["method"]):r for r in ham}
    if set(veri) != aranacak or len(veri) != len(ham):
        raise ValueError("Eksik, ek veya yinelenen gözlem.")
    for r in ham:
        if [r["m"], r["n"]] != p["shape"]:
            raise ValueError("Boyut hatası.")
        diger = veri[r["seed"], r["kappa_target"], adlar[0]]
        olcum = r["kappa_measured"]
        if not (olcum > 0 and math.isfinite(olcum) and olcum == diger["kappa_measured"]):
            raise ValueError("Eşleşen girdilerin koşul sayıları tutarsız.")
        hata = abs(olcum-r["kappa_target"])/r["kappa_target"]
        if (hata > plan["generator"]["flag_relative_kappa_mismatch_above"]) != r["kappa_mismatch_flag"]:
            raise ValueError("Koşul sayısı uyarısı tutarsız.")
        cift = (r["e_orth"],r["e_rec"])
        if r["status"] == "ok":
            if not all(v is not None and math.isfinite(v) and v >= 0 for v in cift):
                raise ValueError("Başarılı kayıtta ölçüm hatası.")
        elif r["status"] not in p["failure_status"] or cift != (None,None):
            raise ValueError("Başarısız kayıt biçimi yanlış.")
    return veri


def ayrildi(r, esikler):
    return (r["status"] == "ok" and r["e_orth"] >= esikler["e_orth_gte"]
            and r["e_rec"] <= esikler["e_rec_lte"])


def ozetle(plan, veri):
    p = plan["stress"]
    esikler = p["hypotheses"]["H2"]["separation"]
    sonuc = []
    for k in p["log10_kappa_targets"]:
        for ad in plan["common"]["methods"]:
            sat = [veri[s,10**k,ad] for s in p["seeds"]]
            iyi = [r for r in sat if r["status"]=="ok"]
            yeterli = len(iyi) >= p["minimum_valid_runs_for_summary"]
            bilgi = dict(k=k, kappa_target=10**k, method=ad, n_success=len(iyi),
                         n_failure=len(sat)-len(iyi), n_separated=sum(ayrildi(r,esikler) for r in iyi),
                         sufficient=yeterli)
            for alan in ("e_orth","e_rec"):
                deger = [r[alan] for r in iyi]
                bilgi[alan+"_mean"] = mean(deger) if yeterli else None
                # statistics.stdev örnek varyansında n - 1 paydasını kullanır.
                bilgi[alan+"_sd"] = stdev(deger) if yeterli else None
                bilgi[alan+"_zero"] = deger.count(0)
            sonuc.append(bilgi)
    return sonuc


def egim(x, y):
    """Sabit terimli en küçük kareler doğrusunun eğimi."""
    xm, ym = mean(x), mean(y)
    return sum((xi-xm)*(yi-ym) for xi,yi in zip(x,y))/sum((xi-xm)**2 for xi in x)


def h1_hesapla(plan, veri):
    p = plan["stress"]
    h = p["hypotheses"]["H1"]
    x = h["log10_kappa_window"]
    satirlar = []
    for s in p["seeds"]:
        e = {}
        for ad in plan["common"]["methods"]:
            rr = [veri[s,10**k,ad] for k in x]
            tamam = all(r["status"]=="ok" and r["e_orth"] > 0 for r in rr)
            e[ad] = egim(x, [math.log10(r["e_orth"]) for r in rr]) if tamam else None
        tam = all(b is not None for b in e.values())
        sira = e["CGS"] > e["MGS"] > e["Householder"] if tam else None
        satirlar.append(dict(seed=s,**e,evaluable=tam,supports=sira))
    gecerli = [r for r in satirlar if r["evaluable"]]
    destek = sum(r["supports"] for r in gecerli)
    karar = "belirsiz" if len(gecerli)<h["minimum_evaluable_seeds"] else (
        "desteklendi" if destek >= h["minimum_supporting_seeds"] else "desteklenmedi")
    ort = {a:mean(r[a] for r in gecerli) if gecerli else None for a in plan["common"]["methods"]}
    return satirlar, dict(evaluable=len(gecerli),supporting=destek,mean_slopes=ort,decision=karar)


def h2_hesapla(plan, ozet):
    h = plan["stress"]["hypotheses"]["H2"]
    satirlar = []
    for r in ozet:
        uygun = r["method"] == h["method"] and r["k"] in h["log10_kappa_window"]
        tam = r["n_success"] >= h["minimum_evaluable_pairs_per_level"]
        karar = r["n_separated"] >= h["minimum_pairs_at_a_single_level"] if uygun and tam else None
        satirlar.append(dict(method=r["method"], k=r["k"], kappa_target=r["kappa_target"],
            valid_pairs=r["n_success"], separated=r["n_separated"], in_H2=uygun,
            sufficient_pairs=tam, supports=karar))
    pencere = [r for r in satirlar if r["in_H2"]]
    destek = [r["kappa_target"] for r in pencere if r["supports"]]
    degerlenen = [r for r in pencere if r["sufficient_pairs"]]
    karar = "desteklendi" if destek else (
        "belirsiz" if len(degerlenen)<len(pencere) else "desteklenmedi")
    return satirlar, dict(evaluable_levels=len(degerlenen),supporting_levels=destek,decision=karar)


def analiz_et(plan, ham):
    veri = eslestir(plan, ham)
    ozet = ozetle(plan, veri)
    egimler, h1 = h1_hesapla(plan, veri)
    ciftler, h2 = h2_hesapla(plan, ozet)
    m = [r for r in ham if r["method"] == plan["common"]["main_method"]]
    karar = dict(n_matrices=len(m),n_runs=len(ham),n_success=sum(r["status"]=="ok" for r in ham),
        n_mismatch=sum(r["kappa_mismatch_flag"] for r in m),
        max_relative_error=max(abs(r["kappa_measured"]-r["kappa_target"])/r["kappa_target"] for r in m),
        H1=h1, H2=h2)
    return dict(ozet=ozet,egimler=egimler,ciftler=ciftler,karar=karar)


def analiz_kaydet(yol, sonuc):
    yol = Path(yol)
    yol.mkdir(parents=True, exist_ok=True)
    for alan,ad in (("ozet","ozet.csv"),("egimler","h1_egimler.csv"),("ciftler","h2_ciftler.csv")):
        csv_yaz(yol/ad,sonuc[alan])
    (yol/"karar.json").write_text(json.dumps(sonuc["karar"],ensure_ascii=False,
                                           allow_nan=False,indent=2),encoding="utf8")


def sonuc_yaz(sonuc):
    r = sonuc["karar"]
    h1,h2 = r["H1"],r["H2"]
    print(f"{r['n_matrices']} matris • {r['n_success']}/{r['n_runs']} geçerli ayrışım.")
    print(f"H1 {h1['decision']} • {h1['supporting']}/{h1['evaluable']} geçerli tohum.")
    for a,b in h1["mean_slopes"].items():
        print(f"{a:12} ortalama eğim   {b:.5f}" if b is not None else a+"   yetersiz veri")
    print(f"H2 {h2['decision']} • {len(h2['supporting_levels'])}/{h2['evaluable_levels']} geçerli düzey.")


if __name__ == "__main__":
    import argparse
    from sinama_grafik import grafik_kaydet
    kok = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--veri", type=Path, default=kok/"sonuclar/sinama"/"ham.csv")
    parser.add_argument("--cikti", type=Path, default=kok/"yeniden_analiz/sinama")
    args = parser.parse_args()
    plan = plan_oku(kok)
    ham = ham_oku(args.veri)
    sonuc = analiz_et(plan,ham)
    analiz_kaydet(args.cikti,sonuc)
    sonuc_yaz(sonuc)
    grafik_kaydet(args.cikti,plan,ham,sonuc)
