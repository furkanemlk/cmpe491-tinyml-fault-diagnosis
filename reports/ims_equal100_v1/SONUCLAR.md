# İlk kodlama sonuçları

Deney: CWRU to IMS pseudo-label experiment.
Bu dosyadaki sayılar gerçek çalıştırmalardan üretilmiştir. Makaledeki tablo değerleri değildir.

## Kapsam ve sınırlamalar

- Kod, 10 özellik ve 2.498 parametreli CNN mimarisini yeniden uygular.
- Seçim adayı: hedef eğitim etiketlerinden hesaplanan gradyan büyüklüğüyle ikinci evrişim katmanından 4 filtre seçimi; tüm evrişim bias değerleri de güncellenir.
- Bu bir ilk deney adayıdır. Özgünlük, gerçek RAM bütçesi altında çalışabilme veya donanım başarısı iddiası yoktur.
- Test etiketleri seçim/eğitim için kullanılmaz. Ölçekleyici yalnızca kaynak eğitim verisinde öğrenilir.
- Her koşunun test örnek sayısı: [180]. Seed sayısı: 3.
- Random window split aynı kayıt içindeki benzerlikleri koruyabilir. Yeni makineye genelleme kanıtı sayılmaz.
- Peak RSS bütün Python/PyTorch sürecini kapsar; makalenin profiler değerleriyle doğrudan kıyaslanmaz.
- 100 epoch eşit eğitim turu karşılaştırmasıdır. Makaledeki bias-only 300 epoch düzeninden farklıdır.

**IMS etiketleri MAD > 0,06 kuralından üretilmiştir; MAD aynı zamanda bir girdi özelliğidir. Bu sonuçlar bağımsız fiziksel arıza etiketleriyle doğrulama veya arızayı önceden tahmin etme başarısı değildir.**

Ham CWRU pencere sayıları (sağlam/arıza): [84, 564]. Kaynak sınıfları küçük sınıfa göre dengelenmiştir. Makaledeki veri miktarı ve özel LPS deneyi birebir tekrarlanmamıştır.

## Gözlenen karşılaştırmalar

### Hedef eğitim sınıf başına 10 pencere

- No adaptation: doğruluk %59.26, arıza F1 %38.22 ± 6.53, arıza recall %25.19, toplam uyarlama 0.000 s, güncellenen parametre 0, epoch [0].
- Dense W+B: doğruluk %59.26, arıza F1 %49.86 ± 1.93, arıza recall %40.37, toplam uyarlama 0.044 s, güncellenen parametre 818, epoch [100].
- Conv W+B: doğruluk %70.19, arıza F1 %62.99 ± 10.58, arıza recall %53.70, toplam uyarlama 0.060 s, güncellenen parametre 1680, epoch [100].
- Dense bias: doğruluk %57.96, arıza F1 %44.47 ± 3.93, arıza recall %33.70, toplam uyarlama 0.035 s, güncellenen parametre 18, epoch [100].
- Conv bias: doğruluk %54.63, arıza F1 %51.51 ± 2.53, arıza recall %48.15, toplam uyarlama 0.049 s, güncellenen parametre 48, epoch [100].
- Random 4 filters: doğruluk %57.22, arıza F1 %51.32 ± 2.25, arıza recall %45.19, toplam uyarlama 0.058 s, güncellenen parametre 432, epoch [100].
- Ranked 4 filters: doğruluk %57.22, arıza F1 %52.16 ± 2.85, arıza recall %46.67, toplam uyarlama 0.063 s, güncellenen parametre 432, epoch [100].

### Hedef eğitim sınıf başına 150 pencere

- No adaptation: doğruluk %59.26, arıza F1 %38.22 ± 6.53, arıza recall %25.19, toplam uyarlama 0.000 s, güncellenen parametre 0, epoch [0].
- Dense W+B: doğruluk %74.81, arıza F1 %69.47 ± 6.07, arıza recall %57.78, toplam uyarlama 0.258 s, güncellenen parametre 818, epoch [100].
- Conv W+B: doğruluk %81.30, arıza F1 %77.87 ± 6.23, arıza recall %66.30, toplam uyarlama 0.495 s, güncellenen parametre 1680, epoch [100].
- Dense bias: doğruluk %52.22, arıza F1 %48.06 ± 4.14, arıza recall %44.44, toplam uyarlama 0.250 s, güncellenen parametre 18, epoch [100].
- Conv bias: doğruluk %60.37, arıza F1 %56.46 ± 4.50, arıza recall %51.48, toplam uyarlama 0.408 s, güncellenen parametre 48, epoch [100].
- Random 4 filters: doğruluk %69.07, arıza F1 %61.90 ± 4.95, arıza recall %50.37, toplam uyarlama 0.497 s, güncellenen parametre 432, epoch [100].
- Ranked 4 filters: doğruluk %70.56, arıza F1 %63.16 ± 5.35, arıza recall %50.74, toplam uyarlama 0.550 s, güncellenen parametre 432, epoch [100].

## Sonuçların dosyaları

- observed_results.csv: her koşul ve seed için ham ölçümler.
- summary.json: ortalama, standart sapma ve deney yapılandırması.
- comparison.png: F1 ve süre karşılaştırması.
- runs klasörü: veri kimlikleri, model ağırlıkları, kayıp değerleri ve test tahminleri.