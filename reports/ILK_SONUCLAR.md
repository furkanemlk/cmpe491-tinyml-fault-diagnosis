# CMPE491 — ilk kod ve karşılaştırma sonuçları

**Makalenin CNN modeli, dört uyarlama seçeneği ve seçici filtre güncelleme adayımız çalışıyor. İlk CWRU → IMS deneyinde en başarılı seçenek tüm evrişim ağırlıklarını ve bias değerlerini güncellemek oldu. Adayımızın üstünlüğü henüz gösterilmedi.**

Bu rapor gerçek yerel CPU çalıştırmalarına dayanır. Makalenin yayımlanmış sonuçlarının birebir tekrarı değildir. Önceki sunumlardaki novelty ve bellek kazanımı fikirleri, bu deneylerle doğrulanmış sonuçlar olarak anlatılmamalıdır.

## Ne kodladık?

Titreşim kaydını 10 sayıyla özetliyoruz: ortalama, medyan, MAD, varyans, standart sapma, basıklık, çarpıklık, crest, impulse ve shape factor. Bu özellikleri makaledeki 2.498 parametreli küçük CNN'e veriyoruz. Modelin görevi mevcut pencereyi sağlam veya arızalı sınıfına ayırmak; gelecekteki arıza zamanını tahmin etmek değil.

Önce CWRU verisiyle kaynak modeli eğitiyoruz. Ardından farklı bir deney düzeneğinin IMS verisine geçiyoruz. Kaynak modelin hangi bölümlerini yeniden eğitirsek yeni veriye daha iyi uyum sağladığını ölçüyoruz. Bu, etiketli hedef verisi kullanan transfer öğrenmesi deneyidir.

Yedi seçenek aynı veri bölmeleri ve aynı başlangıç modeliyle kıyaslandı:

- **Uyarlama yok:** kaynak modeli değiştirmeden kullanmak.
- **Dense W+B:** son sınıflandırıcı katmanların 818 parametresini güncellemek.
- **Conv W+B:** iki evrişim katmanının 1.680 parametresini güncellemek.
- **Dense bias:** yalnızca sınıflandırıcının 18 bias değerini güncellemek.
- **Conv bias:** yalnızca evrişim katmanlarının 48 bias değerini güncellemek.
- **Rastgele dört filtre:** ikinci evrişim katmanından rastgele dört filtre ve tüm evrişim bias değerlerini güncellemek: 432 parametre.
- **Seçilen dört filtre — katkı adayı:** hedef eğitim verisindeki hata gradyanlarına göre dört filtre seçip aynı 432 parametreyi güncellemek.

Son iki seçeneğin farkı seçim kuralıdır. Rastgele kontrol, kazanımın gerçekten önerdiğimiz seçimden gelip gelmediğini anlamak için vardır. Test etiketleri filtre seçiminde veya eğitimde kullanılmadı.

## Deney düzeni

Her düzen üç seed ile tekrarlandı: 11, 22, 33. Seed değişince veri seçimi, bölmeler ve model başlangıcı değişir. Bunlar üç farklı fabrika veya üç bağımsız makine deneyi değildir.

CWRU'nun resmi dosyalarından 20.000 örneklik örtüşmeyen pencerelerle 84 sağlam ve 564 dış bilezik arızalı pencere elde edildi. Sınıflar 84'er pencereye dengelendi. Her tekrarda kaynak eğitim/doğrulama/test sayıları **84 / 33 / 51** oldu. Makaledeki 1.600 pencere/sınıf sayısına hangi ham kayıtlarla ulaşıldığı bu uygulama için netleşmedi; gözlemler kopyalanarak bu sayıya tamamlanmadı.

IMS üçüncü deney, üçüncü kanal kullanıldı. 6.324 kaydın 5.967'si sağlam, 357'si arızalı olarak etiketlendi. Her sınıftan 300 pencere seçildi; hedef eğitim/doğrulama/test sayıları **300 / 120 / 180**. Hedef eğitiminde iki bütçe denendi: sınıf başına 10 veya 150 pencere. Aynı seed içindeki bütün yöntemler aynı 180 test penceresiyle değerlendirildi.

İki eğitim düzeni tamamlandı:

1. **Eşit eğitim turu:** bütün uyarlamalar 100 epoch.
2. **Makaledeki epoch düzeni:** bias-only seçenekleri 300, diğer uyarlamalar 100 epoch. Bu isim yalnızca epoch ayarını anlatır; bütün deneyin birebir replikasyonu anlamına gelmez.

Her düzen 7 yöntem × 2 eğitim bütçesi × 3 seed = 42 değerlendirme içeriyor. İki düzenin değişmeyen yöntemleri aynı tahminleri üretti; bunlar fazladan bağımsız tekrar olarak sayılmamalı.

## Asıl sonuç: sınıf başına 150 hedef eğitim penceresi

Aşağıdaki değerler üç seed'in ortalamasıdır. ± işareti seed'ler arası örnek standart sapmayı gösterir; güven aralığı değildir. Doğruluk bütün test kararlarını, arıza F1 ise arızalı sınıfındaki precision ve recall dengesini özetler.

- **Uyarlama yok:** doğruluk **%59,26 ± 4,63**; arıza F1 **%38,22**.
- **Dense W+B:** doğruluk **%74,81 ± 4,10**; arıza F1 **%69,47**.
- **Conv W+B:** doğruluk **%81,30 ± 4,72**; arıza F1 **%77,87**.
- **Dense bias, 100 epoch:** doğruluk **%52,22 ± 1,92**; arıza F1 **%48,06**.
- **Conv bias, 100 epoch:** doğruluk **%60,37 ± 3,70**; arıza F1 **%56,46**.
- **Rastgele dört filtre:** doğruluk **%69,07 ± 3,94**; arıza F1 **%61,90**.
- **Seçilen dört filtre:** doğruluk **%70,56 ± 3,64**; arıza F1 **%63,16**.

Bias-only yöntemlerini 300 epoch çalıştırınca **Conv bias %65,93 doğruluk ve %59,34 F1** değerine çıktı. Dense bias %51,11 doğruluk ve %51,07 F1 verdi. Yalnızca daha uzun eğitim, en iyi yöntemi değiştirmedi.

Seçici adayın, tüm Conv güncellemesine göre güncellediği parametre sayısı **1.680'den 432'ye, yaklaşık %74,3 azalıyor**. Bunun karşılığında doğruluk **10,74 yüzde puan**, arıza F1 **14,71 yüzde puan** düşüyor. Rastgele dört filtreye göre doğruluk farkı yalnızca **+1,48 yüzde puan**. Üç seed'lik bu ilk deney güçlü bir üstünlük veya istatistiksel anlamlılık iddiasını desteklemiyor.

Arıza yakalama oranı da önemli: Conv W+B ortalama **%66,30**, seçici aday **%50,74** recall elde etti. Dolayısıyla toplam doğruluğa bakıp fabrikada güvenilir arıza yakalama başarısına ulaşıldığını söyleyemeyiz.

Az veri koşulunda, yani sınıf başına 10 eğitim penceresinde, Conv W+B **%70,19**, seçici aday **%57,22**, uyarlamasız model **%59,26** doğruluk verdi. Seçici adayın az veriyle uyarlamaya da henüz bir üstünlüğü yok.

## Bellek ve süre ne gösteriyor?

Seçici adayın Adam optimizer durumları **3.468 byte**, Conv W+B'nin **13.456 byte**. Bu belirli durum tensörleri için ölçülmüş bir azalmadır; toplam eğitim belleğinin aynı oranda azaldığı anlamına gelmez. Bias-only yöntemlerinin optimizer durumları zaten daha küçüktür.

Eşit 100 epoch ve 150 örnek/sınıf koşulunda toplam yerel uyarlama süresi Conv W+B için ortalama **0,495 saniye**, seçici aday için **0,550 saniye** oldu. Adayın süresine filtre seçimi de dahil. İkinci çalıştırmada sırasıyla 0,487 ve 0,472 saniye ölçüldü. Bu kısa CPU süreleriyle tutarlı bir hızlanma sonucuna varılmamalı. Veri indirme, özellik çıkarma, kaynak eğitimi ve işlem başlatma bu uyarlama sürelerine dahil değil.

Python/PyTorch işleminin tepe RSS belleği de kaydedildi. Ancak framework, bellek ayırıcı ve işletim sistemi etkileri büyük; aday için tutarlı bir toplam RAM avantajı gösterilmedi. Seçim aşaması tüm kaynak modeli kopyalıyor, ileri geçiş tam evrişim kernel'ını oluşturuyor. Bu uygulama özel bir seyrek geri yayılım motoru değil.

**Raspberry Pi veya ESP32 üzerinde çalıştırma yapılmadı.** Edge bağlantısı, küçük modelin ve sınırlı güncellemenin bu cihazlara uygunluğunu araştırmak; mevcut sonuçlar cihaz üzerinde başarım kanıtı değil.

## Sonuçları doğru yorumlamak için

**IMS etiketleri MAD > 0,06 kuralından üretiliyor ve MAD aynı zamanda modelin girdilerinden biri.** Aynı eşik kuralını uygulamak bu etiketleri tanım gereği yeniden üretir. Bu yüzden deney, bağımsız fiziksel arıza etiketleriyle bir tahmin yarışması gibi sunulamaz. Bu sınırlama bütün yöntemler için geçerli.

Ölçekleyici yalnızca kaynak eğitim verisinde öğrenilip hedefte sabit tutuldu. Makaledeki ölçekleme kapsamı ve ham veri seçimi tam olarak belirlenemediği için bu sonuçları makalenin oranlarına doğrudan eşitlemek doğru olmaz. Özel LPS verisi de kullanılmadı.

Pencereler rastgele bölündü. Aynı kayıt veya zaman bakımından yakın ölçümler eğitim ve testte bulunabilir; örtüşmeyen pencereler bu bağımlılığı tamamen çözmez. Gerçek saha genellemesi için kayıt/makine/zaman ayrımıyla ek değerlendirme gerekir.

Önceki CWRU yükler arası küçük kontrol deneyinde bütün yöntemler, uyarlamasız model dahil, %100 doğruluk verdi. Bu kolay deney kod hattının çalıştığını gösterdi; katkı adayı lehine kanıt oluşturmadı.

## Buradan sonraki araştırma kararı

Önce kaynak dosya listesi, pencereleme ve ölçekleme ayrıntılarını hocayla/yazarlarla netleştirmek en anlamlı adım. Mevcut düşük kaynak veri miktarı nedeniyle hatanın ne kadarının uyarlama seçeneğinden geldiği belirsiz.

Katkı adayını sürdürürsek 1/2/4/8/16 filtre bütçelerini, katman seçimini ve rastgele kontrolü önceden belirlenmiş bir doğrulama protokolüyle karşılaştırmalıyız. Mevcut test sonuçlarına bakarak sürekli seçim kuralı değiştirip aynı testte başarı aramamalıyız. Yeni yöntem kararı doğrulama verisine dayanmalı ve sonraki değerlendirme ayrı tutulmalı.

Filtre seçimi literatürde zaten çalışılmış bir fikir. Bu ilk kodun tek başına özgünlük veya Q1 yayın yeterliliği iddiası yok. Somut katkı ancak açık bir yöntem farkı ve doğrulanmış doğruluk/bellek kazanımıyla kurulabilir.

## Dosyalar ve yeniden çalıştırma

- [Kod ve kullanım kılavuzu](../README.md)
- [Eşit 100 epoch: ayrıntılı sonuçlar](ims_equal100_v1/SONUCLAR.md)
- [Eşit 100 epoch: grafik](ims_equal100_v1/comparison.png)
- [Makaledeki epoch düzeni: ayrıntılı sonuçlar](ims_paper_schedule_v1/SONUCLAR.md)
- [Makaledeki epoch düzeni: grafik](ims_paper_schedule_v1/comparison.png)
- Her rapor klasöründeki `observed_results.csv` bütün seed ölçümlerini, `summary.json` ortalamaları ve deney yapılandırmasını içerir.
- `runs` klasöründe kaynak/uyarlanmış model ağırlıkları, örnek kimlikleri, test tahminleri ve kayıp değerleri korunur.

Veriler ve ortam bu bilgisayarda hazır. Proje klasöründe, eski sonuçları korumak için yeni bir çıktı adıyla:

```sh
.venv/bin/python scripts/run_experiment.py --data data/processed/cwru_ims.npz --out runs/ims_equal100_v2
MPLCONFIGDIR=.cache/matplotlib .venv/bin/python scripts/summarize_results.py runs/ims_equal100_v2 --out reports/ims_equal100_v2
```

Makaledeki epoch düzeni için ilk komuta `--paper-bias-epochs` eklenir ve ayrı bir çıktı klasörü kullanılır. Kurulum doğrulamasında 10 otomatik test geçti; formüller, mimari, donmuş ağırlıklar, bölmeler ve CWRU kanal seçimi kontrol edildi.
