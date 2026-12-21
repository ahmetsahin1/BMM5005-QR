# BMM5005 · Gram–Schmidt ve Householder QR

Ahmet Şahin · Kahramanmaraş Sütçü İmam Üniversitesi · 2026–2027 Güz

Koşul sayısı büyüdükçe diklik kaybı ve bağıl ayrışım hatası birlikte mi büyür?
Bu pakette tek bir deney planı ve üç QR algoritmasının ortak bir uygulaması bulunur.
Tüm ham ölçümler CSV dosyalarındadır. Deneyler için ek veri indirmeniz gerekmez.

## Deney dosyaları

- [Tam paket · v1.0.0](https://github.com/ahmetsahin1/BMM5005-QR/releases/download/v1.0.0/BMM5005_QR_Teslim_Kodu.zip) içinde kaynak kod, 22 CSV, grafikler, iki NIST dosyası ve 138 sentetik matris bulunur.
- [Küçük paket](BMM5005_QR.zip) aynı kodu ve deney çıktılarını içerir. Sentetik matrisler kayıtlı tohumlardan üretilebilir.
- [QR algoritmaları](qr_yontemleri.py) · [Deney planı](BMM5005_QR_Deney_Ayarlari.json) · [Koşul deneyi](sinama.py) · [Ölçek denetimi](olcek_kontrolu.py)

| Deney | Ölçümler | Grafik |
|---|---|---|
| Makaledeki FS1836 örneği | [Sekiz karşılaştırma](FS1836_karsilastirma.csv) · [Sütun ölçekleri](FS1836_olcek.csv) | [Diklik kaybı](FS1836_diklik.png) |
| Koşul sayısı | [360 ölçüm](sinama_ham.csv) | [Diklik ve ayrışım](kosul_sayisi.png) |
| Zaman ve bellek | [54 ölçüm](performans_ham.csv) | [Kaynak kullanımı](sure_bellek.png) |

FS1836 için makalenin Şekil 1 grafiğinden okunan sekiz değerin hiçbiri
önceden tanımlanan bir mertebelik aralığa girmedi. Sütun ölçeği ve işlem
sırası kontrolleri bu farkı araştırır. Bağımsız koşul deneyinde CGS'nin
diklik kaybı büyürken bağıl ayrışım hatası küçük kaldı.

![Koşul sayısına göre üç QR yönteminin hataları](kosul_sayisi.png)

**Depoyu doğrudan klonlayanlar** ilk olarak bağımlılıkları kurup depo klasöründe
`python calistir.py` çalıştırabilir. Bu sürüm küçük paketin SHA-256 değerini
denetler ve eksik `veri` ile `sonuclar` dosyalarını açar. Depodaki `PDF_EKI.txt` küçük paket işaretidir. Arşivlere özgü iki test bu sürümde atlanır. Üst dizindeki
CSV ve PNG dosyaları hızlı inceleme için kopyadır. İki büyük girdi arşivini
kullanmak için tam paketi indirin. Aşağıdaki kurulum her iki pakette de geçerlidir.

## Kurulum ve ana grafik

ZIP'i çıkarın. Terminalde `BMM5005_QR` klasörünü açın. Kullanılan Python sürümü
3.14.6'dır. NumPy 2.4.6, Matplotlib 3.11.0, threadpoolctl 3.5.0 ve psutil 7.2.2
kuruluysa doğrudan son komutu çalıştırabilirsiniz. Yeni bir Windows ortamı için
Anaconda Prompt veya Komut İstemi'nde şu adımlar yeterlidir.

```bat
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
python calistir.py
```

PowerShell'de etkinleştirme yerine `.\.venv\Scripts\python.exe` kullanabilirsiniz.
Diğer sistemlerde sanal ortamı `source .venv/bin/activate` ile etkinleştirin.
Kayıtlı ham verileri analiz eden son komut makale karşılaştırmasını, koşul deneyi
grafiğini ve kaynak ölçümlerini `yeniden_analiz` klasöründe oluşturur.
Yalnız ana grafik ve hipotez özetleri için `python analiz.py` yeterlidir.
Ana grafik `yeniden_analiz/sinama/kosul_sayisi.png` ve PDF eşidir.

## Yeniden çalıştırma

| Komut | İşlem |
|---|---|
| `python calistir.py test` | Elle çözüm, algoritmalar, girdiler, ölçüm sınırları ve hipotez kararlarına ilişkin testler. |
| `python calistir.py deney` | Elle karşılaştırma, FS1836, yön, norm, ölçek ve işlem sırası denetimleri, 120 matrisli sınama ve CGS sütun analizi. |
| `python olcek_kontrolu.py` | Yalnızca makale sonucunu yorumlamak için eklenen ölçek ve toplu işlem denetimlerini üretir. |
| `python calistir.py performans` | Windows'ta yeni bir zaman damgalı klasöre 54 ölçüm. Her biri yeni bir süreçte yapılır. |
| `python calistir.py deney --arsiv` | Tam pakette kayıtlı 120 A matrisiyle koşul deneyini ve diğer doğruluk kontrollerini çalıştırır. |
| `python calistir.py performans --arsiv` | Tam pakette kayıtlı 18 girdiyle Windows'ta 54 yeni ölçüm yapar. |

Komutlar `sonuclar` altında saklanan ilk sonuçları korur. Yeniden analiz ve deney
komutları kendi çıktı klasörlerindeki aynı adlı dosyaları günceller. Farklı BLAS ve
SVD uygulamaları aynı tohumda bile yönleri veya son basamakları değiştirebilir.
Süre ve tepe belleğin birebir tekrarlanması beklenmez. İlk çalıştırma Windows 11,
Intel Core i5-10300H, 4 fiziksel çekirdek, 8 mantıksal işlemci, 15,84 GiB RAM,
Intel MKL 2025.0, tek BLAS iş parçacığı ve float64 kullanır.

**Paketler.** PDF eki ve tam pakette kod, iki NIST arşivi, CSV ölçümleri, grafikler,
deney ayarları ve ortam bilgileri aynıdır. PDF eki boyutu azaltmak için
120 sentetik sınama girdisinin ve 18 performans girdisinin toplu ikili arşivlerini
içermez. Bir küçük test girdisi dahildir. Bu ekte tohumlardan üretim çalışır.
İki büyük arşivi denetleyen testler yalnız tam pakette, Windows sayacı testi yalnız
Windows'ta çalışır. `--arsiv` seçeneği de tam paket içindir.

## Kod ve çıktı dizini

`BMM5005_QR_Deney_Ayarlari.json` 18 Aralık 2026 tarihli ön plandır. Planın
ve `qr_yontemleri.py` dosyasının içeriği korunmuştur. `uygulama.py` ve
`dogrulama.py` küçük örnek içindir. Hesaplanan QR ile hazır NumPy QR yalnız
doğrulamada karşılaştırılır. CGS ve MGS tek geçişlidir. Sütun pivotlaması yoktur.

| Alt klasör | Kayıt ve kaynak |
|---|---|
| `veri` | FS 183 6'nın Matrix Market ve Harwell–Boeing kopyaları, grafikten önceden okunan sekiz değer, veri bağlantıları ve sayısallaştırma işlemi. |
| `sonuclar/dogrulama` | Elle referans ve NumPy farkları, ham çarpanlar ile işaretleri eşlenmiş çarpanlar. |
| `sonuclar/makale` | `fs1836.py` ile 549 sütun ölçümü, karsilastirma.csv, tam_matris.csv ve çarpanlar. `tani.py` ile sonradan yapılan ek kontroller ek_yon altındadır. |
| `sonuclar/sinama` | `sinama.py` ile 360 satırlık ham.csv, ölçülen koşullar, özetler, H1 eğimleri, H2 sayıları ve karar.json. `ek_kontrol.py` ile son düzeydeki sütun iç çarpımları ek_kontrol altındadır. |
| `sonuclar/performans` | `performans.py` ve `tek_olcum.py` ile 54 satırlık ham.csv, matrisler.csv, ortam.json ve ozet.csv. |

**FS1836.** [Giraud, Langou ve Rozložník (2005)](https://doi.org/10.1016/j.camwa.2005.08.009),
Şekil 1, s. 1072 ve Tablo 1. [NIST](https://math.nist.gov/MatrixMarket/data/Harwell-Boeing/facsimile/fs_183_6.html)
ile [SuiteSparse, 144](https://sparse.tamu.edu/HB/fs_183_6) aynı matrisin kaydını verir.
Özgün sıra korunmuştur. CGS ve MGS için j = 100, 140, 160, 180'de bir onluk
mertebe toleransla sıfır eşleşme bulundu. 180. adımda sıralama aynıdır.
Transpoz, norm, sütun ölçeği ve işlem sırası kontrolleri önceden seçilen karar kuralına katılmadı.

**Sonradan eklenen kontroller.** `sonuclar/makale/ek_olcek` altındaki
`usler.csv`, A ve Aᵀ için her sütunun başlangıç normunu, ikinin hangi
kuvvetiyle çarpıldığını ve son normunu verir. Her sütunun normu [1, 2)
aralığına gelir. `olcek.csv` dosyasında dengelenmiş girdiyle elde edilen
Q ve R, ilk Q ve sütunları aynı çarpanlarla ölçeklenmiş R ile karşılaştırılır.
`q_equal` ile `r_scaled_equal` eleman düzeyinde tam sayısal eşitliği sınar.
Bu eşitlik belirli ortamda gözlenmiştir. Kütüphane değiştiğinde kısa yuvarlama
farkları oluşabilir. `toplu.csv` CGS'de birden fazla iç çarpımın, MGS'de
birden fazla kalan sütun güncellemesinin topluca hesaplandığı denetimdir.
Bu ikinci kontrolde özgün A ve onun transpozu ölçeklenmeden kullanılır.
Her iki kontrolde aynı matris iki yönde ele alınır. Bu veriler yeni bağımsız
tekrar sayılmaz. Yeniden çalıştırmada çıktılar `yeniden_uretim/makale/ek_olcek` altındadır.

**Sınama.** PCG64 tohumları 500501–500510. Her tohumda 200 × 100 standart
normal matrisin ince SVD'sinden elde edilen U ve V yönleri 12 düzeyde sabit
tutuldu. İlk tekil değer 1, diğerleri 10⁻ᵏ, k = 1…12. Her yönteme aynı girdinin
kopyası verildi. `e_orth` diklik kaybıdır. `e_rec` bağıl ayrışım hatasıdır.
İkisinde de Frobenius normu kullanıldı. Standart sapmalar örnek standart sapmasıdır.
`analiz.py` eğimleri ve eşik çiftlerini plandaki kurallarla hesaplar. Bu kurallar
anlamlılık testi değildir. Hiçbir ayrışım dışarıda bırakılmadı.

**Performans.** PCG64 tohumları 500601–500606. Her boyutta altı yöntem
sırası birer kez kullanıldı. Isınma tohumu 500600'dür. `time_ms` yalnız açık
ince Q ve R hesabını ölçer. `baseline_MiB` ve `after_MiB` çalışma kümesidir.
`prior_peak_MiB` ve `peak_MiB` süreç tepeleridir. `new_peak_MiB` iki tepenin
farkıdır. Sıfır artış, önceki tepenin aşılmadığını gösterir. `major_arrays_MiB`
girdi hariç başlıca dizilerin kuramsal alanıdır. 1 MiB = 2²⁰ bayt.

## Diğer kaynaklar ve araç beyanı

- [Giraud ve diğerleri (2005), CGS hata analizi](https://doi.org/10.1007/s00211-005-0615-4)
- [Coulaud, Giraud ve Iannacito (2025), Householder, Denklem (3.3)](https://doi.org/10.1007/s10543-025-01086-5)
- [Python zaman sayacı](https://docs.python.org/3/library/time.html#time.perf_counter_ns)
- [Microsoft bellek sayaçları](https://learn.microsoft.com/en-us/windows/win32/api/psapi/ns-psapi-process_memory_counters)

ChatGPT kaynak taramasında, türetimlerde, deney planında, kod ve test yazımında,
makale grafiğinden değer okumada, deneyleri yürütmede, grafiklerde ve raporda
kullanıldı. Denetimler tamsayı özdeşlikleri, iki NIST biçimi, bağımsız NumPy
karşılaştırmaları, kaydedilmiş çarpanlar, tohum ve sayaç kontrolleri ile ham
veriden grafiklerin ve özetlerin tekrar üretilmesini kapsar.
