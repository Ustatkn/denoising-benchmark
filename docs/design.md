# Denoising Benchmark – Design

Date: 2026-12-18 · Course: SEC 401.1 Image Processing (ALKÜ) · Background: `../../../../project-analysis.md`

## 1. Amaç ve neden
6 RGB fotoğrafa, dersteki gürültü türlerini bilinçli olarak ekliyoruz. Sonra bu gürültüleri
dersteki filtrelerle temizleyip sonuçları ölçüyoruz. Projenin cevaplayacağı soru:

> **Hangi filtre, hangi gürültü türünde ve hangi gürültü seviyesinde en iyi sonucu veriyor?**

Proje, gruptan biri tarafından hocaya **sunum** olarak anlatılacak (13–14. hafta). Ayrıca bir "Project Final
Report" teslim edilecek. Kodun ve raporların
**grup tarafından anlaşılır ve anlatılabilir** olması, en az sonuçların kendisi kadar önemli.

## 2. Hedefler / hedef olmayanlar / anti-hedefler
- **Hedefler**
  - Tekrarlanabilir bir deney: tek bir komut bütün sonuçları ve grafikleri üretir.
  - Slayta dayalı hipotezlerin kendi verimizle test edilmesi.
  - İki rapor:
    - İngilizce proje raporu.
    - Türkçe öğretici rapor: neyin nasıl yapıldığını öğretir, terimler İngilizce kalır.
  - Canva sunumunda kullanılacak, sunuma hazır grafikler.
- **Hedef olmayanlar**
  - Gerçek kamera gürültüsünü modellemek.
  - Derin öğrenme tabanlı denoising.
  - Renkli işleme yöntemlerini karşılaştırmak (intensity-only / HSI yapılmayacak).
  - Bir GUI veya uygulama yazmak.
- **Anti-hedefler**
  - Grubun açıklayamayacağı kod: "akıllıca" kısaltmalar veya kara kutu yöntemler (LPIPS gibi).
  - Slaytla çelişen tanımlar.
  - Hatalı veriyle hazırlanmış grafikler.

## 3. Kısıtlar
- Python, venv, scikit-image + NumPy + matplotlib (+ pytest).
- **Slayta sadık kalmak:** gürültü modelleri, filtreler ve ölçütler slayttaki tanımlarla yapılır. Slaytta olmayan
  her şey raporda ⚠️ ile işaretlenir ve kendimiz tanımlarız.
- Görüntüler RGB işlenir, grayscale'e çevrilmez.
- Teslim tarihi henüz belli değil.

## 4. Yaklaşımlar
| Konu | Seçenekler | Seçilen | Neden |
|---|---|---|---|
| Kütüphane | scikit-image / OpenCV / sadece NumPy | **scikit-image** | Gürültü ekleme, PSNR ve SSIM hazır geliyor; NumPy ile doğal çalışıyor. OpenCV'nin BGR kanal sırası ve tip dönüşümleri kodu karıştırıyor. Sadece NumPy ise iş yükünü çok artırıyor. |
| Renkli işleme | A: her RGB kanalını ayrı işlemek / B: sadece HSI intensity'yi işlemek / C: ikisini karşılaştırmak | **A** (öğrenci seçti) | Week 7 s. 32'deki 1. yaklaşım. En basiti ve slayta dayanıyor. Karşılaştırma istenmedi. |
| Görüntü modu | grayscale / RGB | **RGB** (öğrenci seçti) | Fotoğraflarda doğa sahneleri var; renk kaybolursa görüntüler anlamını yitirir. |

## 5. Kararlaştırılanlar

### 5.1 Veri
- **6 fotoğraf** (2026-12-31'de değiştirildi): hepsini grup verdi. Liste `data/photo-credits.md` dosyasında.
  İlk settekiler ince dokuluydu ve filtrelerin etkisi gözle zor görülüyordu. Ara sürümdeki 4 Pinterest fotoğrafı
  çıkarıldı, yerlerine 2 grup fotoğrafı (`arcade`, `pub`) eklendi.
- Çeşitlilik: düz alanlar, dokular, keskin kenarlar. `new_year_tree`, `arcade` ve `pub` içinde insanlar görünüyor;
  bu fotoğraflar `figures/` içindeki görsellerde kullanılmaz.
- Fotoğraflar önce EXIF yönlendirmesine göre döndürülür, sonra uzun kenarı 512 px olacak şekilde
  küçültülür (oran korunur) ve `uint8` RGB olarak saklanır. 6 fotoğrafın 2'si düşük ışıkta çekildi, yani referansta sensör
  gürültüsü daha yüksek olabilir; raporda sınırlama olarak yazılır. Örnek fotoğraf: `rainbow`.
- Küçültülmüş fotoğraf, deneyin **referans** görüntüsü olur. Fotoğrafın kendi gürültüsü ve JPEG izleri bu referansta
  zaten olabilir; raporda bu belirtilir.

### 5.2 Gürültü (Week 3.2 s. 47–50, Week 4 s. 5)
| Tür | Slayttaki model | Seviyeler (benim önerim) |
|---|---|---|
| Gaussian | I + noise (additive) | σ = 10, 20, 30 (0–255 ölçeğinde; Week 5 s. 54'teki `A + 10·randn` ile aynı) |
| Salt & pepper | Rastgele siyah ve beyaz pikseller | Yoğunluk 0.02, 0.05, 0.10. Piksel bazında: bir piksel bozulunca üç kanalı birden 0 ya da 255 olur. |
| Speckle | I·(1 + noise) (multiplicative) | noise ~ N(0, σ²), σ = 0.1, 0.2, 0.3 |
| Periodic | Periyodik sinüs deseni | Sabit frekans ve açıyla, üç kanala aynı desen eklenir. Genlik 20, 40, 60. |

- Seed sabit olacak, yani her çalıştırmada aynı gürültü üretilir.
- Sonuçlar [0, 255] aralığına kırpılır.

### 5.3 Filtreler (her RGB kanalına ayrı uygulanır)
| Filtre | Kaynak | Parametre | Uygulama |
|---|---|---|---|
| Mean (box) | W3.2 s. 19–27 | 3×3, 5×5 | kütüphane |
| Gaussian | W3.2 s. 39 | 3×3, 5×5 (σ kernel boyutuna göre seçilir) | kütüphane |
| Median | W3.2 s. 55–57 | 3×3, 5×5 | **kendimiz yazıyoruz**; kütüphane sonucuyla test edilir |
| Butterworth lowpass | W5 s. 29–30 | order 2, iki sabit D0 (hafif / güçlü) | NumPy FFT ile |
| Notch reject | Periodic noise frekans domeninde temizlenir (W4 s. 5, W3.2 s. 50). "Notch" adı slaytta geçmiyor ⚠️ | Spektrumdaki parlak noktaların çevresi | **kendimiz yazıyoruz** |

Kenar işleme: mirroring (W3.2 s. 34).

### 5.4 Ölçütler
- **Sayısal:**
  - PSNR ve SSIM (W6 s. 4–6).
  - Sadece slaytta olan bu iki ölçüt kullanılır (öğrencinin kararı). ΔE gibi slayt dışı ölçütler eklenmez.
  - RGB için PSNR ve SSIM üç kanal birlikte hesaplanır.
    alınır.
- **Analiz aracı:** hata–kernel boyutu eğrisi (W5 s. 54–55).
  - Spatial filtreler 3 ile 15 arasındaki tek kernel boyutlarıyla, Butterworth bir D0 aralığıyla denenir.
  - Her gürültü seviyesi için en iyi parametre bulunur.
  - Bu, slayttaki "gürültü arttıkça en iyi pencere değişir" gözlemini kendi verimizle test eder.
- **Görsel:**
  - Difference image, [0, 255] aralığına ölçeklenmiş (W2 s. 38, 41).
  - Kanal histogramları (W3.1).
  - log(1+|F|) spectrum (W4 s. 39), periodic noise ve notch'ın etkisini göstermek için.
  - Zoom'lu kırpıntılar (W5 s. 35).

### 5.5 Hipotezler (sonuçla birlikte doğrulanacak)
- Salt & pepper → en iyi sonucu median verir (W3.2 s. 52, 57).
- Gaussian noise → Gaussian ya da mean filtre (W3.2 s. 49–52, W5 s. 55).
- Periodic noise → notch filtre; spatial filtreler yetersiz kalır (W4 s. 5).
- Gürültü arttıkça en iyi kernel/cutoff değeri değişir (W5 s. 54–55).

### 5.6 Ölçek ve çıktılar
- **Ana deney:** 6 görüntü × 4 gürültü × 3 seviye × 9 filtre ayarı = **648 satır**. Her satırda PSNR ve SSIM var.
  - 9 filtre ayarı: mean, Gaussian ve median için 3×3 ve 5×5 (toplam 6), Butterworth için iki D0 (toplam 2), artı notch.
  - Ayrıca filtresiz "noisy" satırı da tabloya girer, böylece her filtrenin ne kadar iyileştirdiği görülür (+72 satır, toplam **720**).
- **Çıktılar:**
  - `results/results.csv` (tek tablo).
  - `figures/`: gürültü ve ölçüt başına bir heatmap, hata–kernel eğrileri, örnek karşılaştırma ızgaraları,
    difference image'lar, histogramlar ve spektrumlar.
- Tek komut: deneyi çalıştırır ve bütün grafikleri üretir.

### 5.7 Raporlar ve sunum
- **İngilizce proje raporu:** problem, veri, yöntem, sonuçlar, hipotez kontrolü, sınırlamalar.
- **Türkçe öğretici rapor:**
  - Her gürültü için: ne, nasıl oluşur, kodda nasıl üretildi.
  - Her filtre için: nasıl çalışır, hangi slayttan geliyor, kodda nasıl uygulandı.
  - Her ölçüt için: formül, yorum.
  - Sonuçları okuma rehberi.
  - Terimler İngilizce kalır.
- Raporlar repo içinde `reports/` klasöründe tutulur. PDF'ler üst klasördeki `tools/build_pdfs.py` ile üretilir.
  Bu, deneyin tek komutla çalışmasını etkilemez, sadece belge üretimi için kullanılır.
- **Raporlar sonuçlar çıktıktan sonra tek seferde yazılır** (bölüm bölüm onay yok; öğrencinin kararı).
- **Canva sunumu:** 10–12 slayt. Grafikler `figures/` klasöründen alınır. Bu planın kapsamında değil; her şey
  bittikten sonra öğrenciyle birlikte hazırlanacak.

### 5.8 Benim verdiğim kararlar (öğrenci okurken kontrol etsin)
- **Her filtre her gürültüye uygulanır**, böylece heatmap'ler eksiksiz olur. Örneğin notch Gaussian gürültüde neredeyse
  hiçbir şey yapmaz; bu da "notch sadece periodic gürültüye özel" sonucunu gösterir.
- **Ana deneyde hiçbir filtre veriye göre ayarlanmaz.** Spatial filtrelerin 3×3 ve 5×5 olmasına paralel olarak
  Butterworth de önceden seçilmiş iki sabit D0 ile çalışır (hafif / güçlü). Böylece bir filtre, test edildiği
  görüntülerde ayarlandığı için avantaj kazanmaz. En iyi parametreler ayrı bir analiz olan hata eğrisinde gösterilir.
- Hata eğrisinin y ekseni **MSE** olacak. Slayttaki eksende etiket yok, ama değerler MSE ile uyumlu ⚠️.
- Gürültü seviyeleri (5.2) ve kenar işleme olarak mirroring.

## 6. Builder'a kalanlar (mantıklı varsayılanla çözülür)
- Kod yapısı. Öneri: `src/` altında `noise.py`, `filters.py`, `metrics.py`, `experiment.py`, `figures.py`;
  testler `tests/` altında.
- Gaussian filtrede σ ile kernel boyutu arasındaki eşleme, Butterworth D0 aralığı, periodic gürültünün frekansı ve
  açısı.
- Notch'ın parlak noktaları nasıl bulacağı: spektrumda tepe arama ya da bilinen frekansı kullanma.
- Grafiklerin tasarımı (sunuma uygun, okunaklı).

## 7. Açık / dışarıdan beklenen
- **6 fotoğraf:** tamamlandı (bkz. 5.1).
- **Teslim tarihi:** bilinmiyor. Kapsam bu tarihe göre küçültülebilir.
