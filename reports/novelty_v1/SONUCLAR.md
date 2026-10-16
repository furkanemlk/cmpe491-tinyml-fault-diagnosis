# Baseline ve novelty karşılaştırması — Sağlam Referans Kalibrasyonu (SRK)

## Kısa ve dürüst özet

1. **Makaleyi geçtiğimizi iddia etmiyoruz.** Makale CWRU → IMS'de Conv W+B için %99,44 raporluyor (Tablo 5). Şekil 6'da da sınıf başına 10 örnekle "%100'e yakın" doğruluk bildiriyor. Bizim baseline'ın %70–80 vermesi, makalenin belirtmediği bir ayrıntıdan geliyor: ölçekleyicinin hangi veriyle kurulduğu.
2. **Büyük sıçramanın kaynağı ölçekleme.** Baseline uygulamamız 10 özelliği **kaynak makinenin (CWRU)** istatistikleriyle ölçekliyor. Ölçeklemeyi **hedef makinenin (IMS)** verisiyle yapınca doğruluk, koşula göre 16–28 puan artıyor. Bu, novelty'den çok bir **replikasyon bulgusu**.
3. **SRK'nın katkısı:** hedef makineye göre ölçeklemeyi **arızalı pencere gerektirmeden**, kurulumdan sonraki **ilk 24 saatin sağlam verisiyle** yapmak.
   - **Makalenin protokolünde (rastgele bölme):** SRK en iyi sonucu veriyor. Arızalı veriyle ölçeklemeden 10 örnek/sınıfta +11,9, 150 örnek/sınıfta +0,8 puan daha iyi.
   - **Katı testte (eğitim erken, test geç dönemden):** SRK, arızalı veriyle ölçeklemenin **1,6–2,9 puan gerisinde**. Sebep: 1. günün sağlam referansı zamanla eskiyor ve SRK arızaya yakın günlerde daha çok alarm veriyor.

Sayıların hepsi gerçek çalıştırmalardan geliyor ve ayrı yazılmış bir doğrulama betiğiyle yeniden hesaplandı (aşağıda "Son kontrol").

## SRK nedir?

Model sayılarla çalışır. 10 titreşim özelliği önce ölçeklenir:

    z = (x − ortalama) / standart sapma

Soru şu: "ortalama" ve "standart sapma" hangi veriden alınacak?

| | Ölçekleyici hangi veriyle kuruluyor? | Hedeften arızalı pencere gerekir mi? |
|---|---|---|
| Baseline uygulamamız | Kaynak makine (CWRU) eğitim verisi | Hayır |
| Hedef veriyle ölçekleme | Hedef makinenin pencereleri (sağlam + arızalı) | **Evet** |
| **SRK (bizim)** | Hedef makinenin **ilk 24 saatlik sağlam** verisi (139–142 pencere) | **Hayır** |

SRK'da referans 24 saatten sonra sabit kalıyor; kalibrasyon pencereleri doğrulama ve test pencerelerinden ayrı. Model, ince ayar, bölmeler ve seed'ler baseline ile aynı.

**Somut örnek: MAD özelliği.** Bu özellik titreşimin ortalamadan ne kadar saptığını ölçüyor.

| | MAD ortalaması |
|---|---|
| CWRU sağlam | 0,053 |
| CWRU arızalı | 0,334 |
| IMS sağlam (ilk 24 saat) | 0,054 ± 0,001 |
| IMS arızalı | 0,117 |

- **CWRU ölçekleyicisiyle** IMS'nin arızalı pencereleri z = −0,43'e düşüyor. Bu değer CWRU'nun sağlam tarafına (−0,76) arızalı tarafından (+0,70) daha yakın. Yani CWRU'da eğitilmiş model, IMS arızalarını "sağlam gibi" görüyor; CWRU'daki arızalar çok daha şiddetli olduğu için. Arıza yakalama bu yüzden %49'da kalıyor.
- **SRK ile** IMS sağlam pencereleri z ≈ −0,3'e, arızalı pencereler z ≈ +47'ye düşüyor. Yani arızalar "bu makinenin normalinden 47 standart sapma uzakta". Birkaç etiketli örnekle bile ayırt etmek kolaylaşıyor.

**Not:** IMS etiketleri MAD > 0,06 kuralından türetiliyor. SRK ölçeğinde bu eşik MAD için z ≈ 4,4'e denk geliyor. Bu yüzden bağımsız etiketlerle doğrulama şart (aşağıda zaman etiketleri ve "Sınırlamalar").

## Deney düzeni

- **Ölçekleme:** üç seçenek.
- **Model:** aynı kaynak model ve aynı Conv W+B ince ayarı (makalenin en iyi stratejisi).
- **Tekrar:** 10 seed (11, 22, …, 110). İlk üç seed'de baseline sayıları önceki raporla (`ILK_SONUCLAR.md`) birebir aynı: %59,26, %70,19, %81,30.
- **Test:** her koşuda 90 sağlam + 90 arızalı pencere.
- **Doğruluk:** doğru sınıflanan test penceresi oranı.
- **Arıza yakalama:** arızalı pencerelerin yakalanan kısmı.
- **Yanlış alarm:** sağlam pencerelerin yanlışlıkla "arızalı" denen kısmı.
- **İki test protokolü:**
  - **A. Rastgele bölme (makalenin protokolü):** pencereler rastgele eğitim ve teste ayrılıyor.
  - **B. Zamana göre bölme (katı test):** ince ayar örnekleri ve ölçekleme verisi erken dönemden, test pencereleri geç dönemden alınıyor. Sağlam test pencereleri 25,7–42,2. günlerden; ilk arızalı pencere 40,7. günde.

## Sonuçlar (`comparison.png`)

**A. Rastgele bölme**

| Ölçekleme | 10 örnek/sınıf | 150 örnek/sınıf | Arıza yakalama / yanlış alarm (10 örnek) |
|---|---|---|---|
| CWRU ölçekleyici (baseline) | %70,1 ± 4,7 | %79,6 ± 4,1 | %49,4 / %9,3 |
| Hedef veriyle (sağlam + arızalı) | %86,5 ± 8,6 | %98,7 ± 0,8 | %77,4 / %4,4 |
| **SRK** | **%98,4 ± 1,1** | **%99,4 ± 0,6** | **%100 / %3,2** |
| *Makalenin raporladığı* | *"%100'e yakın" (Şekil 6)* | *%99,44 (Tablo 5)* | |

**B. Zamana göre bölme (katı test)**

| Ölçekleme | 10 örnek/sınıf | 150 örnek/sınıf | Arıza yakalama / yanlış alarm (10 örnek) |
|---|---|---|---|
| CWRU ölçekleyici (baseline) | %72,6 ± 11,3 | %78,1 ± 6,5 | %85,1 / %39,9 |
| **Hedef veriyle (sağlam + arızalı)** | **%93,1 ± 6,0** | **%98,8 ± 1,2** | %100 / **%13,9** |
| SRK | %90,2 ± 4,1 | %97,1 ± 1,5 | %100 / %19,7 |

Zamana dayalı etiketlerle yapılan katı testte (10 örnek/sınıf; kaydın ilk %80'i sağlam, son %5'i arızalı) sıralama aynı:

| | Doğruluk | Yanlış alarm |
|---|---|---|
| CWRU ölçekleyici | %70,8 | %43,4 |
| Hedef veriyle ölçekleme | %96,7 | %5,9 |
| SRK | %95,1 | %9,1 |

**Katı testte yanlış alarmlar ne zaman oluyor?** (10 örnek/sınıf, 10 seed toplamı)

| Gün aralığı | 0–30 | 30–35 | 35–38 | 38–40 | 40–45 |
|---|---|---|---|---|---|
| SRK | %4,0 | %10,3 | %19,8 | %47,8 | %45,5 |
| Hedef veriyle ölçekleme | %5,4 | %9,2 | %13,7 | %31,9 | %24,5 |

SRK'nın yanlış alarmları arızaya yaklaştıkça artıyor (ilk arıza 40,7. günde). Bu pencereleri MAD etiketi "sağlam" sayıyor, ama erken bozulma başlamış olabilir. Ancak arızadan uzak günlerde (30–35) de SRK'nın alarmı biraz daha fazla. 1. gün referansının zamanla eskimesi gerçek bir zayıflık.

## Diğer kontroller

- **Hiç ince ayar yapmadan** (rastgele bölme):

  | | Doğruluk |
  |---|---|
  | CWRU ölçekleyici | %52,6 |
  | Hedef veriyle ölçekleme | %60,0 |
  | SRK | %85,6 (arıza yakalama %100, yanlış alarm %28,8) |

  Makale uyarlamasız durumda %75,55 raporluyor. Bu değeri iki ölçekleme seçeneğimiz de açıklamıyor. Yani makale ile aradaki fark sadece ölçeklemeden gelmiyor; kaynak veri miktarı da farklı (bizde sınıf başına 84 CWRU penceresi var, makalede 1.600). Yazarların ölçeklemeyi nasıl yaptığını bilmiyoruz.
- **Zaman etiketleri, rastgele bölme:** SRK + Conv W+B %98,2 (10 örnek/sınıf) ve %99,8 (150 örnek/sınıf). Aynı koşulda CWRU ölçekleyicisiyle %71,5 ve %80,7.
- **Kalibrasyon süresi** (3 seed, rastgele bölme, 10 örnek/sınıf):

  | | 5 sa | 12 sa | 24 sa | 48 sa | 96 sa |
  |---|---|---|---|---|---|
  | Doğruluk | %98,1 | %98,0 | %97,8 | %96,3 | %93,0 |

  Uzun kalibrasyonda yanlış alarm artıyor.
- **Genlik özellikleri çıkarılınca** (mean, median, MAD, varyans, std): Conv W+B %53,5, SRK + Conv W+B %60,4. Kazancın kaynağı, genliği makinenin kendi normaline göre ölçeklemek.
- **SRK-eşleme varyantı:** hedefin sağlam dağılımını kaynağınkine eşliyor. Doğrulama setinde %72,8 aldı (SRK %97,8). Bu yüzden ana yöntem olarak seçilmedi; seçim test setine bakılarak yapılmadı.

## Son kontrol (`novelty/verify_results.py` → `dogrulama.json`)

SRK kodunu kullanmayan, ayrı yazılmış bir betik **85 kontrolü** çalıştırdı; hepsi geçti:

- IMS pencereleri kronolojik; etiketler MAD > 0,06 ile birebir aynı; sınıf sayıları doğru.
- Her seed'de bölmeler baseline'ın bölmesiyle aynı. Eğitim, doğrulama ve test birbirine karışmıyor. Test 90 sağlam + 90 arızalı.
- Kalibrasyon pencereleri yalnızca ilk 24 saatten. Hiçbiri doğrulama veya testte değil, hiçbiri arızalı değil.
- İnce ayar örnekleri eğitim bölmesinden, dengeli ve testle kesişmiyor.
- Grafikteki ve `summary.json`'daki sayılar bağımsız hesapla aynı çıkıyor.
- Zamana göre bölmede eğitim pencereleri test pencerelerinden önce.

## Sınırlamalar

- **Makaleyi geçme iddiası yok.** SRK, makalenin raporladığı düzeye ulaşıyor; geçmiyor.
- **Fikir ailesi biliniyor.** Hedef istatistikleriyle normalizasyon AdaBN gibi yöntemlerde var. Katkımız, bunun arıza verisi olmadan ve kurulumun ilk günü yapılabildiğini bu TinyML çerçevesinde ölçmek. Bu, doğruluktan çok sahaya uygunluk katkısı.
- **Etiketler.** IMS etiketleri MAD'den türetiliyor. Bağımsız fiziksel etiketler (zarf spektrumunda BPFO enerjisi) ve ikinci bir veri seti gerekiyor.
- **Referans eskimesi.** Katı testte görülen yanlış alarm artışı, referansın nasıl güncelleneceği sorusunu açıyor. Sürekli güncelleme ise yavaş bozulmayı referansa karıştırabilir.
- **Cihaz ölçümü yok.** Tek hedef makine var; Raspberry Pi veya ESP32 ölçümü yapılmadı.

## Dosyalar ve yeniden çalıştırma

```sh
.venv/bin/python novelty/verify_results.py          # son kontrol + A/B protokolleri (~1 dk)
.venv/bin/python novelty/healthy_reference.py       # SRK deneyleri (~3–5 dk)
.venv/bin/python novelty/normalization_check.py     # üç ölçekleme, rastgele bölme
.venv/bin/python novelty/ablation_amplitude.py      # genlik kontrolü
MPLCONFIGDIR=.cache/matplotlib .venv/bin/python novelty/plot_comparison.py
```

Mac'te sayılar birkaç pencere farkla değişebilir.
