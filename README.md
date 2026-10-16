# CMPE491 Endüstriyel arıza tespiti

Asutkar ve arkadaşlarının **TinyML-enabled edge implementation of transfer learning framework for domain generalization in machine fault diagnosis** (ESWA 213, 2023, 119016, DOI 10.1016/j.eswa.2022.119016) makalesinin ilk kod uygulaması ve güncelleme-seçimi deneyi.

Bu çalışma yazarların kodu değildir. Henüz birebir tablo replikasyonu veya doğrulanmış yeni bir yöntem değildir. Gerçek sonuçlar yalnızca `runs` ve bu koşulardan üretilen `reports` dosyalarında bulunur.

## Tamamlanan ilk sonuçlar

**[Önce bu Türkçe sonuç raporunu oku](reports/ILK_SONUCLAR.md).** Kod, gerçek CWRU ve IMS verileriyle çalıştırıldı. Üç seed, yedi yöntem ve iki hedef eğitim bütçesi için hem eşit 100 epoch hem de bias-only 300 epoch düzeni tamamlandı. Kurulumda bekleyen indirme veya onay yok.

150 hedef eğitim penceresi/sınıf koşulunda ortalama doğruluk: uyarlamasız model %59,26; Conv W+B %81,30; rastgele dört filtre %69,07; seçici aday %70,56. Seçici aday 432 parametre güncelliyor; Conv W+B 1.680. **Daha az parametre güncellemek bu deneyde daha iyi doğruluk veya kanıtlanmış toplam RAM tasarrufu sağlamadı.**

- [Eşit 100 epoch sonuçları](reports/ims_equal100_v1/SONUCLAR.md)
- [Makaledeki epoch düzeni sonuçları](reports/ims_paper_schedule_v1/SONUCLAR.md)
- [Kısa CWRU yük aktarımı kontrolü](reports/cwru_load_v1/SONUCLAR.md)

IMS etiketleri MAD eşiğinden türetilmiştir; MAD aynı zamanda bir girdidir. Sonuçlar bağımsız fiziksel arıza doğrulaması veya cihaz ölçümü olarak sunulmamalıdır.

## Kurulum ve ilk çalıştırma

Python 3.12 ortamında:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install --timeout 180 -r requirements.txt
.venv/bin/python scripts/download_cwru.py --quick
.venv/bin/python scripts/prepare_data.py --target cwru-load --out data/processed/cwru_load_20k.npz
.venv/bin/python -m pytest -q
.venv/bin/python scripts/run_experiment.py --data data/processed/cwru_load_20k.npz --out runs/cwru_load_v1
.venv/bin/python scripts/summarize_results.py runs/cwru_load_v1 --out reports/cwru_load_v1
```

Bu ortamda doğrulanan paket sürümleri `requirements.lock.txt` içindedir. Aynı sürümler için `pip install -r requirements.lock.txt` kullanılabilir. `download_torch_wheel.py` yalnızca bu Mac'te kesilen PyTorch indirmesini kurtarmak için yazılmış yardımcıdır; normal kurulum için gerekli değildir.

İlk kısa veri seçimi: sağlam kayıtlar ve 0.007 inç dış bilezik arızası, saat 6 konumu, dört yük. Kaynak 0/1 HP, hedef 2/3 HP. Drive-end kanalı, 20.000 örneklik örtüşmeyen pencereler. **Bu, CWRU'dan IMS'ye aktarım deneyinin yerine geçmez.** Aynı test düzeneğindeki yük aktarımıyla kod hattını kontrol eder.

Yukarıdaki `v1` çıktıları bu bilgisayarda zaten mevcut; yeniden çalıştırırken yeni bir çıktı adı seç. IMS için tam dış bilezik manifesti kullanıldı. Hazır `data/processed/cwru_ims.npz` ile yeniden deneye başlamak için tekrar indirme veya veri hazırlama gerekmez.

`--quick` olmadan resmi 48 kHz tablosundaki tüm dış bilezik kayıtları indirilir. Ham veri, indirme linkleri ve SHA256 özeti `data/raw/cwru/manifest.json` içinde kayıtlıdır. Yeniden deneyde aynı NPZ dosyası ve hash kullanılmalıdır.

## Makaleden uygulananlar

- Tablo 1'deki on zaman-alanı özelliği. Basıklık Pearson kurtosis, çarpıklık `3*(mean-median)/std`; kütüphanelerin varsayılan skew/kurtosis davranışlarıyla karıştırılmamıştır.
- 2 Conv1D (32/16 filtre, kernel 3), max pooling, spatial dropout .2, dense 16/2, ReLU/softmax. 2.498 parametre. Channels-last flatten sırası korunur.
- Adam .001, batch 128, kaynak 100 epoch; Keras Glorot başlangıcı ve sıfır bias. PyTorch uygulaması, Keras ile bit düzeyinde aynı değildir.
- Dengeli sınıf alt örneklemesi ve random 50/20/30 eğitim/doğrulama/test pencereleri. Aynı seed içindeki bütün yöntemler aynı kaynak modelinden, aynı hedef eğitim örneklerinden başlar.
- Dense W+B, Conv W+B, Dense bias, Conv bias, uyarlamasız model.
- Baseline'da kullanılan 2-softmax/one-hot BCE, ikili durumda matematiksel olarak kullanılan cross-entropy'ye eşdeğerdir.

## İlk katkı adayı

İkinci Conv katmanındaki 16 çıktı filtresinin 4'ünü hedef **eğitim** verisindeki sınıf başına loss gradyanlarının kare ortalamasıyla seçer. Seçilen filtrelerin ağırlıkları ve her iki Conv katmanının bias değerleri güncellenir: **432 parametre**. Aynı parametre sayısına sahip rastgele seçim kontrolü vardır. Dense katmanlar sabittir.

Bu henüz bir **RAM bütçesi seçicisi değildir**. Filtre seçimi doğrulama veya test sonuçlarına göre ayarlanmaz. İlk adayın özgünlüğü iddia edilmez: [TinyTrain](https://arxiv.org/abs/2307.09988), [TinyTL](https://arxiv.org/abs/2007.11622) ve [Sparse Update](https://arxiv.org/abs/2206.15472) yakın çalışmalardır.

Seçilen ağırlıklar ayrı optimizer parametreleridir, dondurulan ağırlıklar buffer olarak saklanır. Ancak ileri geçişte tam kernel oluşturulur, geri yayılım için ara veriler gerekebilir. Parametre/Adam-state azalması **gerçek peak-RAM azalması garantilemez**. GPU veya MCU sparse-kernel geliştirmesi yapılmamıştır.

## Adil kıyas ve ölçüm

Varsayılan 100 epoch bütün uyarlama yöntemleri için aynı eğitim turu bütçesidir. `--paper-bias-epochs` bias-only yöntemlerini makaledeki gibi 300 epoch çalıştırır. Son checkpoint kullanılır, testte en iyi checkpoint aranmaz. Aynı yöntemleri farklı epoch düzenlerinde karşılaştırırken süre farkının nedeni açıklanmalıdır.

Üç seed (11,22,33), sınıf başına 10 hedef eğitim örneği ve mevcut eğitim örneklerinin tamamı varsayılandır. Sınıf başına örnek sayısı sadece hedef eğitim verisinden gelir; validation/test etiketleri buna dahil değildir. 0 örnek ayarı 'tüm eğitim örnekleri' anlamındadır, sıfır örnekle öğrenme değildir.

Her uyarlama ayrı CPU işleminde ölçülür. `process_rss_peak_mib` 2 ms aralıklarla örneklenen **bütün Python/PyTorch işleminin RSS** değeridir. Kısa tepe kullanımları kaçabilir; bellek ayırıcı ve framework etkileri vardır. Önce/sonra farkı da kesin tensor belleği değildir. Adam durum byte sayısı ayrıca verilir. Seçim süresi toplam uyarlama süresine dahildir. Raspberry Pi/ESP32 ölçümü yoktur.

Ölçekleyici yalnızca kaynak eğitim verisinde fit edilir, hedef veri için sabit tutulur. Makale scaler'ın fit kapsamını ayrıntılandırmadığı için bu açık bir uygulama tercihidir. Non-overlap pencereler aynı kayıttan gelebilir: random split, kayıtlar arası bağımsızlık sağlamaz. Yükler arası ilk deney fabrikalar veya motorlar arası başarı iddiası desteklemez.

## IMS hedefi

[NASA'nın veri sayfası](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/) aşağıdaki açık arşive yönlendirir. Yaklaşık 1.08 GB; içinde 7z ve RAR katmanları olabilir. Yarım indirmeler korunur.

```sh
curl -L --fail --retry 3 --continue-at - 'https://phm-datasets.s3.amazonaws.com/NASA/4.+Bearings.zip' -o data/raw/ims/IMS.zip
```

Alternatif olarak `scripts/download_ims.py` kesilen indirmeyi parçalardan sürdürür, `scripts/extract_ims.py` yalnızca üçüncü deneyi açar. Bu Mac'te sistemin `tar` aracı RAR okuma için kullanılır; diğer sistemlerde bir RAR açıcı gerekebilir.

Arşivden **üçüncü test** çıkarıldıktan sonra (bazı paketlerde `3rd_test/4th_test/txt`):

```sh
.venv/bin/python scripts/extract_ims.py
.venv/bin/python scripts/prepare_data.py --target ims --ims-dir data/raw/ims/test3 --out data/processed/cwru_ims.npz
.venv/bin/python scripts/run_experiment.py --data data/processed/cwru_ims.npz --out runs/ims_v1
.venv/bin/python scripts/summarize_results.py runs/ims_v1 --out reports/ims_v1
```

IMS: test 3, kanal 3, pencere 20.480. Etiket MAD > .06, aynı MAD girdi olarak da kullanılır. Bu nedenle yüksek başarı bağımsız fiziksel arıza doğruluğu olarak sunulamaz. Eğitim öncesi sınıf başına en fazla 300 gerçek pencere alt örneklenir; az örnek varsa kopyalama/uydurma yapılmaz.

Makaledeki 1.600 CWRU pencere/sınıf sayısına hangi ham dosyalarla ulaşıldığı belirtilmemiştir. Bu uygulama dosya listesini ve gerçek pencere sayılarını korur. LPS özel veri seti mevcut değildir. Tam makale sonuçlarının birebir tekrarlandığı iddia edilmez.

Resmi `99.mat` içinde hem `X098_DE_time` hem `X099_DE_time` vardır. Dosya numarasıyla eşleşen kanal seçilir; böylece önceki yükün kaydı hedefe tekrar eklenmez. Bu durum ayrı bir otomatik testle korunur.

## Dosyalar

- `src/bearing_tl/features.py`: özellikler.
- `src/bearing_tl/model.py`: CNN, baseline seçenekleri, filtre seçimi.
- `src/bearing_tl/experiment.py`: bölmeler, eğitim, değerlendirme ve ölçümler.
- `scripts`: indirme, hazırlama, deney ve raporlama.
- `tests`: formüller, mimari, donmuş ağırlıklar ve veri bölmelerinin kontrolleri.

## Veri kaynakları

CWRU Bearing Data Center: https://engineering.case.edu/bearingdatacenter/download-data-file

IMS: J. Lee, H. Qiu, G. Yu, J. Lin, Rexnord Technical Services (2007), IMS, University of Cincinnati, NASA Prognostics Data Repository. Kaynak üreticilere ve NASA/PHM dağıtımına atıf verilmelidir.
