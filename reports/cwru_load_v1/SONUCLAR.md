# İlk kodlama sonuçları

Deney: CWRU load-transfer pilot.
Bu dosyadaki sayılar gerçek çalıştırmalardan üretilmiştir. Makaledeki tablo değerleri değildir.

## Kapsam ve sınırlamalar

- Kod, 10 özellik ve 2.498 parametreli CNN mimarisini yeniden uygular.
- Seçim adayı: hedef eğitim etiketlerinden hesaplanan gradyan büyüklüğüyle ikinci evrişim katmanından 4 filtre seçimi; tüm evrişim bias değerleri de güncellenir.
- Bu bir ilk deney adayıdır. Özgünlük, gerçek RAM bütçesi altında çalışabilme veya donanım başarısı iddiası yoktur.
- Test etiketleri seçim/eğitim için kullanılmaz. Ölçekleyici yalnızca kaynak eğitim verisinde öğrenilir.
- Her koşunun test örnek sayısı: [29]. Seed sayısı: 3.
- Random window split aynı kayıt içindeki benzerlikleri koruyabilir. Yeni makineye genelleme kanıtı sayılmaz.
- Peak RSS bütün Python/PyTorch sürecini kapsar; makalenin profiler değerleriyle doğrudan kıyaslanmaz.
- 100 epoch eşit eğitim turu karşılaştırmasıdır. Makaledeki bias-only 300 epoch düzeninden farklıdır.

## Gözlenen karşılaştırmalar

### Hedef eğitim sınıf başına 10 pencere

- No adaptation: doğruluk %100.00, arıza F1 %100.00 ± 0.00, arıza recall %100.00, toplam uyarlama 0.000 s, güncellenen parametre 0.
- Dense W+B: doğruluk %100.00, arıza F1 %100.00 ± 0.00, arıza recall %100.00, toplam uyarlama 0.056 s, güncellenen parametre 818.
- Conv W+B: doğruluk %100.00, arıza F1 %100.00 ± 0.00, arıza recall %100.00, toplam uyarlama 0.061 s, güncellenen parametre 1680.
- Dense bias: doğruluk %100.00, arıza F1 %100.00 ± 0.00, arıza recall %100.00, toplam uyarlama 0.035 s, güncellenen parametre 18.
- Conv bias: doğruluk %100.00, arıza F1 %100.00 ± 0.00, arıza recall %100.00, toplam uyarlama 0.066 s, güncellenen parametre 48.
- Random 4 filters: doğruluk %100.00, arıza F1 %100.00 ± 0.00, arıza recall %100.00, toplam uyarlama 0.060 s, güncellenen parametre 432.
- Ranked 4 filters: doğruluk %100.00, arıza F1 %100.00 ± 0.00, arıza recall %100.00, toplam uyarlama 0.060 s, güncellenen parametre 432.

### Hedef eğitim sınıf başına 24 pencere

- No adaptation: doğruluk %100.00, arıza F1 %100.00 ± 0.00, arıza recall %100.00, toplam uyarlama 0.000 s, güncellenen parametre 0.
- Dense W+B: doğruluk %100.00, arıza F1 %100.00 ± 0.00, arıza recall %100.00, toplam uyarlama 0.059 s, güncellenen parametre 818.
- Conv W+B: doğruluk %100.00, arıza F1 %100.00 ± 0.00, arıza recall %100.00, toplam uyarlama 0.097 s, güncellenen parametre 1680.
- Dense bias: doğruluk %100.00, arıza F1 %100.00 ± 0.00, arıza recall %100.00, toplam uyarlama 0.054 s, güncellenen parametre 18.
- Conv bias: doğruluk %100.00, arıza F1 %100.00 ± 0.00, arıza recall %100.00, toplam uyarlama 0.086 s, güncellenen parametre 48.
- Random 4 filters: doğruluk %100.00, arıza F1 %100.00 ± 0.00, arıza recall %100.00, toplam uyarlama 0.095 s, güncellenen parametre 432.
- Ranked 4 filters: doğruluk %100.00, arıza F1 %100.00 ± 0.00, arıza recall %100.00, toplam uyarlama 0.098 s, güncellenen parametre 432.

## Sonuçların dosyaları

- observed_results.csv: her koşul ve seed için ham ölçümler.
- summary.json: ortalama, standart sapma ve deney yapılandırması.
- comparison.png: F1 ve süre karşılaştırması.
- runs klasörü: veri kimlikleri, model ağırlıkları, kayıp değerleri ve test tahminleri.