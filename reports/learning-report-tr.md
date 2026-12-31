# Denoising Benchmark – Öğretici Rapor

SEC 401.1 Basic Methods and Principles in Image Processing (ALKÜ) · Course project

Bu rapor projede **neyin, neden ve nasıl** yapıldığını adım adım anlatır. Amaç, grubun her parçayı (noise, filter, metric, figure) kendi cümleleriyle anlatabilmesidir. Teknik terimler bilerek İngilizce bırakıldı; açıklamalar Türkçe.

- Slayt referansları "Week N s. M" biçimindedir (örnek: Week 3.2 s. 49).
- **⚠️ işareti:** o bilgi slaytta yok, ya bizim seçimimiz ya da kullandığımız kütüphanenin bir detayı. Sunumda bu noktalar "biz böyle seçtik" diye anlatılmalı. Hepsinin listesi en sondadır (bölüm 10).
- Kod `src/` klasöründedir. Sonuçlar `results/`, grafikler `figures/` klasöründedir.

## 1. Proje ne soruyor?

> **Hangi filter, hangi noise türünde ve hangi noise seviyesinde en iyi sonucu veriyor?**

Bunu cevaplamak için 8 temiz fotoğrafa dersteki dört noise türünü bilerek ekliyoruz, sonra dersteki filter'larla temizleyip sonucu orijinal fotoğrafla karşılaştırıyoruz. Orijinali bildiğimiz için "ne kadar iyi temizlendi?" sorusunu sayıyla (PSNR, SSIM) cevaplayabiliyoruz.

**Kısa cevap:** her noise'u düzelten tek bir filter yok. Önce noise'un türünü tanımak, sonra ona uygun filter'ı doğru güçte uygulamak gerekiyor.

- Salt & pepper → 3×3 median. Periodic → notch. İkisi de açık farkla birinci.
- Gaussian ve speckle → Gaussian filter. Düzeltir, ama biraz noise ve blur kalır.
- Yanlış ya da fazla güçlü filter, görüntüyü noisy halinden bile kötü yapabilir.

Bir fotoğraf için akış şöyledir:

```
data/raw/foto.jpg
└─ images.load_image    EXIF'e göre döndür, 512 px, uint8 RGB    → "clean" (reference)
   └─ noise.apply_noise    4 noise türünden biri                  → "noisy"
      └─ 9 filter, her biri noisy'ye ayrı uygulanır               → "filtered"
         └─ metrics.psnr / metrics.ssim (clean ile karşılaştır)   → results.csv'de 1 satır
```

Tek komut her şeyi baştan üretir: `.venv/bin/python run_all.py` (birkaç dakika sürer; Windows'ta `.venv\Scripts\python.exe run_all.py`).

## 2. Veri: fotoğraflar ve "clean" reference

- **8 fotoğraf** var: 4'ünü grup verdi (gökkuşağı, yılbaşı ağacı, taş kemer, su kemeri), 4'ü Pinterest'ten alındı (uçak kanadı, gün batımı, Galata, New York). Kaynaklar `data/photo-credits.md` dosyasında; Pinterest fotoğraflarının fotoğrafçıları bilinmiyor. Fotoğraflar kişisel ya da başkalarına ait olduğu için repo'ya konmadı.
- **Çeşitlilik:** düz alanlar (gökyüzü), ince doku (taş, ağaç), keskin kenarlar (binalar) ve 2 gece çekimi (yılbaşı ağacı, New York).
- **Yükleme (`src/images.py`):**
  1. Telefon dikey fotoğrafı "yan" kaydedip doğru yönü EXIF'e yazar. Önce bu EXIF orientation uygulanır, yoksa fotoğraf yan durur.
  2. Uzun kenar **512 px** olacak şekilde küçültülür, en-boy oranı korunur (⚠️ resampling yöntemi olarak LANCZOS seçildi).
  3. `uint8` RGB array olarak saklanır: her pixel'de 3 sayı (R, G, B), her biri 0–255.
- **Neden 512 px?** Deney 960 kez filter ve metric hesaplıyor, error-curve sweep'i bunun birkaç katı. Telefon fotoğrafları birkaç bin pixel genişliğindedir; tam çözünürlükte bu saatler sürerdi.
- **⚠️ "Clean" aslında tam temiz değil.** Reference, elimize geçen fotoğraf dosyasıdır. İçinde kameranın sensor noise'u ve JPEG izleri zaten olabilir. 8 fotoğrafın 2'si gece çekimi, onlarda sensor noise genelde daha yüksektir. Pinterest fotoğraflarının daha önce nasıl işlendiğini de bilmiyoruz. Yani ölçtüğümüz şey "filter, **bizim eklediğimiz** noise'u ne kadar geri aldı?" sorusudur. Bir filter fotoğrafın kendi noise'unu da silerse, reference'tan uzaklaştığı için ceza bile alabilir.

### uint8, rounding ve clipping (her adımda aynı kural)

Bir pixel `uint8` ise sadece 0–255 arası tam sayı olabilir. Noise eklemek ve filter uygulamak ondalıklı sonuç verir (`107.3` gibi), ayrıca sınırın dışına çıkabilir (`262.6` gibi). Bu yüzden kod her işlemi şöyle yapar:

1. Hesap `float64` ile yapılır (uint8'de `250 + 10` taşar ve `4` olur, float'ta bu sorun yok).
2. Sonuç en yakın tam sayıya yuvarlanır: `np.rint` (⚠️ bizim seçimimiz).
3. 0–255 aralığına kırpılır (clipping): `np.clip`.
4. Tekrar `uint8` yapılır.

Örnek: pixel 250, Gaussian noise +12.6 çekti → 262.6 → rint → 263 → clip → **255**. Bu küçük detayın sonuçlarda iki önemli etkisi var: σ = 10'daki noisy MSE'nin 100 değil 93.5 çıkması (bölüm 5.2) ve notch sonrası karanlık ve çok parlak bölgelerde kalan hafif çizgiler (bölüm 8.4).

## 3. Noise modelleri (`src/noise.py`)

Week 3.2 s. 47: noise, "error in image pixels"dir ve modeli `H*I + noise` olarak gösterilir. Noise'u azaltmaya **image restoration** denir; spatial domain'de ya da frequency domain'de yapılabilir. Dört noise türü de slaytta tanımlı (Week 3.2 s. 48–50, Week 4 s. 5).

| Noise | Slayttaki model | Seviyeler (⚠️ bizim seçimimiz) | Rastgele mi? |
|---|---|---|---|
| Gaussian | `I + Noise` (Week 3.2 s. 49) | σ = 10, 20, 30 gray level | evet |
| Salt & pepper | rastgele siyah ve beyaz pixel'ler (Week 3.2 s. 48) | amount = 0.02, 0.05, 0.10 | evet |
| Speckle | `I · (1 + Noise)` (Week 3.2 s. 49) | σ = 0.1, 0.2, 0.3 | evet |
| Periodic | periyodik bir bozulma (Week 3.2 s. 50, Week 4 s. 5) | amplitude = 20, 40, 60 gray level | hayır |

### 3.1 Gaussian noise

- **Nedir?** Her pixel'e, normal (Gaussian) dağılımdan çekilmiş rastgele bir sayı **eklenir** (additive). Ortalaması 0'dır, σ (standard deviation) ne kadar güçlü olduğunu söyler. Slayt bunu "idealized form of white noise added to image, normally distributed" diye tanımlar: `I + Noise` (Week 3.2 s. 49).
- **⚠️ Gerçekte nereden gelir?** (slaytta yok, genel bilgi) Sensor'un elektronik gürültüsü ve ısıl gürültü buna yakındır.
- **Kodda:** `img + rng.normal(0, σ, size=img.shape)`. `size=img.shape` yani (H, W, 3): **her pixel'in her channel'ına ayrı** bir sayı çekilir. Bu yüzden zoom'lu görüntüde noise renkli benekler gibi görünür (R, G, B farklı yöne kayar).
- **Örnek:** pixel (R, G, B) = (100, 120, 90), çekilen noise'lar (+7.3, −15.8, +2.1) → (107.3, 104.2, 92.1) → rint → (107, 104, 92).
- **Seviye seçimi:** σ = 10, Week 5 s. 54'teki `A + 10*randn(512)` örneğiyle aynıdır. σ = 30'da noise çok belirgin olur.

### 3.2 Salt & pepper noise

- **Nedir?** Pixel'lerin küçük bir kısmı tamamen **siyah (0, pepper)** ya da tamamen **beyaz (255, salt)** olur, geri kalanı hiç değişmez (Week 3.2 s. 48: "randomly distributed black and white pixels"). Buna impulse noise da denir.
- **⚠️ Gerçekte nereden gelir?** (slaytta yok, genel bilgi) Bozuk sensor hücreleri, iletim hataları.
- **Kodda adım adım** (`add_salt_pepper`):
  1. Her pixel için 0 ile 1 arasında **tek bir** uniform sayı çekilir: `draw = rng.random((H, W))`.
  2. `draw < amount/2` ise pixel **pepper** olur: 3 channel birden 0.
  3. `draw ≥ 1 − amount/2` ise pixel **salt** olur: 3 channel birden 255.
  4. Aradaki bütün pixel'ler aynen kalır.
- **Örnek (amount = 0.05):** sınırlar 0.025 ve 0.975. `draw = 0.013` → pepper, `draw = 0.982` → salt, `draw = 0.51` → değişmez. Böylece pixel'lerin ortalama %2.5'i siyah, %2.5'i beyaz olur.
- **Neden 3 channel birlikte?** Slayt "black and white pixels" diyor. Her channel'a ayrı karar verseydik kırmızı, mor gibi renkli noktalar çıkardı.

### 3.3 Speckle noise

- **Nedir?** Pixel değeri rastgele bir sayıyla **çarpılır** (multiplicative): `I · (1 + Noise)`, Noise ~ N(0, σ²) (Week 3.2 s. 49: "pixel values multiplied by random noise"). ⚠️ Slayt sadece "random noise" der; Noise'un Gaussian (normal) dağılımlı olması bizim seçimimizdir.
- **⚠️ Gerçekte nereden gelir?** (slaytta yok, genel bilgi) Ultrasound ve radar (SAR) görüntülerinde görülür.
- **Önemli fark:** noise'un büyüklüğü pixel'in parlaklığına bağlıdır. Karanlık bölgede az, parlak bölgede çok noise olur.
- **Kodda:** `img * (1 + rng.normal(0, σ, size=img.shape))`. Gaussian'da olduğu gibi her pixel ve her channel ayrıdır.
- **Örnek (σ = 0.2, çekilen noise +0.15):** parlak pixel 200 → 200 · 1.15 = **230** (+30). Karanlık pixel 20 → 20 · 1.15 = **23** (sadece +3).
- **İlginç sonuç:** speckle'ın bir pixel'e eklediği hata σ·I kadardır. Fotoğraflarımızın karesel ortalama parlaklığı 105 civarında olduğu için speckle σ = 0.1, ortalamada Gaussian σ = 10'a yakın bir hata verir (noisy MSE 102.5 ve 93.5). Bu yüzden iki noise'un heatmap'leri birbirine benzer. Ama fotoğraf bazında fark büyüktür: karanlık olan yılbaşı ağacında speckle çok az, aydınlık olan su kemerinde çok zarar verir.

### 3.4 Periodic noise

- **Nedir?** Görüntünün üstüne düzenli tekrar eden bir desen (çizgiler) biner. Slayt: "caused by disturbances of a periodic nature" (Week 3.2 s. 50, Week 4 s. 5). Aynı slayt şunu da söyler: salt & pepper, Gaussian ve speckle spatial filter'larla temizlenebilir, **periodic noise ise frequency domain filtering ile** temizlenir.
- **⚠️ Gerçekte nereden gelir?** (slaytta yok, genel bilgi) Elektrik şebekesinin girişimi, tarayıcıların mekanik titreşimi.
- **Kodda** (`add_periodic`): `A · sin(2π · (cx·x/W + cy·y/H))`, cx = cy = 24 (⚠️ frekans ve açı bizim seçimimiz).
  - x sütun, y satır numarasıdır. cx = 24, satır boyunca tam 24 periyot demektir.
  - **Tam sayı periyot seçmenin nedeni:** desen DFT'de tam bir frequency bin'e düşer. Böylece spectrum'da enerjisi tek noktada toplanır ve yayılmaz (leakage olmaz).
  - Desen çapraz çizgiler verir. 384×512'lik (genişlik × yükseklik, dikey) bir fotoğrafta çizgilere dik yönde bir periyot yaklaşık 13 px'tir. Satır boyunca periyot 384 / 24 = 16 px, sütun boyunca 512 / 24 ≈ 21.3 px'tir.
  - Aynı desen 3 channel'a da eklenir. Rastgelelik yoktur: aynı fotoğrafa her zaman aynı çizgiler eklenir.
- **Örnek (A = 40):** desenin değeri −40 ile +40 arasında gidip gelir. Değeri 100 olan bir pixel, çizginin tepesinde 140, çukurunda 60 olur.

### 3.5 Seeding: neden her çalıştırmada aynı noise çıkıyor?

⚠️ Her (fotoğraf, noise türü, seviye) hücresi kendi random generator'ını alır: `np.random.default_rng([2026, image_idx, noise_idx, level_idx])`. 2026 ana seed'dir, diğer üç sayı hücrenin "adresi"dir.

- **Tekrarlanabilirlik:** kod her çalıştığında aynı noisy görüntü üretilir, sonuçlar birebir aynı çıkar.
- **Adil karşılaştırma:** bir hücrenin noisy görüntüsü **bir kez** üretilir, 9 filter'ın hepsi aynı noisy görüntüye uygulanır. Bir filter "şanslı noise" alıp öne geçemez.
- **Figürler de aynı kuralı kullanır:** örnek fotoğrafın figürlerindeki PSNR/SSIM değerleri, results.csv'deki satırlarla aynıdır.

## 4. Filter'lar

Ortak kurallar:

- **RGB her channel ayrı işlenir:** R, G ve B üç ayrı grayscale görüntü gibi filter'lanır, sonra birleştirilir. Bu, Week 7 s. 32'deki 1. yaklaşımdır ("processing each image component individually"). HSI gibi diğer yollar kapsam dışıdır.
- **Kenarlar (border) mirroring ile işlenir** (Week 3.2 s. 34): window görüntünün dışına taşınca görüntü aynada yansıtılmış gibi devam ettirilir. ⚠️ Kenar pixel'inin tekrarlanmadığı türü seçildi. Satır `[a b c d]` ise sol tarafa `… c b` eklenir: `c b | a b c d | c b`. SciPy'da `mode="mirror"`, NumPy'da `np.pad(mode="reflect")` aynı şeydir.
- **⚠️ Filter ayarları önceden sabitlendi, veriye göre ayarlanmadı.** Spatial filter'lar 3×3 ve 5×5, Butterworth D0 = 60 ve 30 (hafif / güçlü). Böylece hiçbir filter test edildiği fotoğraflara göre ayarlandığı için avantaj kazanmadı. "En iyi ayar ne olurdu?" sorusunu ayrı bir analiz, yani error curve cevaplıyor (bölüm 6).

| Etiket | Filter | Domain | Slayt | Kod |
|---|---|---|---|---|
| `mean_3`, `mean_5` | Mean (box, averaging) | spatial | Week 3.2 s. 19–27 | `scipy.ndimage.uniform_filter` |
| `gaussian_3`, `gaussian_5` | Gaussian | spatial | Week 3.2 s. 39 | `scipy.ndimage.gaussian_filter` |
| `median_3`, `median_5` | Median | spatial | Week 3.2 s. 55–57 | **kendi kodumuz** |
| `butterworth_60`, `butterworth_30` | Butterworth lowpass, order 2 | frequency | Week 5 s. 29–30 | NumPy FFT |
| `notch` | ⚠️ Notch reject | frequency | fikir: Week 3.2 s. 50, Week 4 s. 5 | **kendi kodumuz** |

### 4.1 Mean filter (box / averaging)

- **Nasıl çalışır?** Her pixel, kendisinin ve komşularının ortalaması olur (Week 3.2 s. 19: "the intensity of a pixel is the average value of its and its neighbors intensities"). 3×3 kernel'in 9 ağırlığının hepsi 1/9'dur.
- **Örnek:** ortadaki pixel'in 3×3 komşuluğu aşağıdaki gibi olsun. Ortadaki 200, Gaussian noise yüzünden fazla parlak:

```
 90 100 110
 95 200 105
100 100  95      toplam = 995  →  995 / 9 = 110.6  →  rint  →  111
```

  Noise'un etkisi 9 pixel'e dağıldı ve 200 değeri 111'e indi. Ama aynı işlem bir kenarı da yumuşatır: kenarın bir yanındaki değerler öbür yana karışır. Bu bulanıklığa **blur** denir.
- **Window büyüdükçe** (Week 3.2 s. 27): noise daha çok azalır ama blur da artar. 5×5 window 25 pixel'in ortalamasını alır.
- **Kodda:** `scipy.ndimage.uniform_filter(img, size, axes=(0, 1), mode="mirror")`. `axes=(0, 1)` sadece satır ve sütun yönünde ortalama alındığını, channel'ların birbirine karışmadığını söyler.

### 4.2 Gaussian filter

- **Nasıl çalışır?** Yine ağırlıklı bir ortalamadır, ama ağırlıklar Gaussian eğrisinden gelir: `G_σ(r) = e^(−r² / 2σ²)`. Burada r, merkeze uzaklıktır (Week 3.2 s. 39). Merkezdeki pixel en büyük ağırlığı alır, uzaktaki pixel'ler daha az. Bu yüzden aynı window boyutunda mean filter'dan **daha az blur** yapar.
- **⚠️ σ ile kernel boyutu arasındaki kural slaytta yok.** Kullandığımız kural: `σ = 0.3 · ((size − 1) · 0.5 − 1) + 0.8`. Bu kural 3×3 için σ = 0.8, 5×5 için σ = 1.1 verir.
- **⚠️ Kernel tam olarak size×size kesilir.** SciPy normalde kernel'i ±4σ'ya kadar uzatır. `truncate = radius / σ` ayarı, kernel'i 3×3 ya da 5×5'te durdurur.
- **3×3 kernel'in gerçek ağırlıkları** (σ = 0.8, toplamı 1):

```
0.057  0.125  0.057
0.125  0.272  0.125
0.057  0.125  0.057
```

  Merkez 0.272, yani mean filter'daki 1/9 = 0.111'in yaklaşık 2.5 katı. Pixel'in kendi değeri daha çok korunur.
- **Aynı örnek:** yukarıdaki komşulukta sonuç ≈ 0.272·200 + 0.125·(100+95+105+100) + 0.057·(90+110+100+95) ≈ 54.4 + 50.0 + 22.5 = **126.9 → 127**. Mean filter 111 vermişti. Gaussian merkezdeki pixel'e daha çok güvenir, bu yüzden sonuç daha yüksek kalır.
- **Kodda:** `scipy.ndimage.gaussian_filter(img, sigma, truncate=radius/σ, axes=(0, 1), mode="mirror")`.

### 4.3 Median filter (kendi kodumuz)

- **Nasıl çalışır?** Window'daki değerler sıralanır ve **ortadaki değer** (median) alınır: `I'(u, v) ← median{ I(u+i, v+j) | (i, j) ∈ R }` (Week 3.2 s. 55). Bu bir **non-linear** filter'dır, ağırlıklı toplam değildir.
- **Slayttaki örnek** (Week 3.2 s. 55): window değerleri `3 7 2 / 1 0 0 / 9 5 8` → sıralı: `0 0 1 2 3 5 7 8 9` → 9 değerin 5.'si **3**.
- **Neden salt & pepper'da çok iyi?** Düz bir bölgede (bütün değerler 100) tek bir salt pixel (255) olsun:
  - Mean: (8·100 + 255) / 9 = **117.2**. Beyaz nokta silinmedi, gri bir lekeye dönüştü (Week 3.2 s. 52: "linear filter just causes smearing").
  - Median: sıralı `100 100 100 100 100 100 100 100 255` → **100**. Uç değer sıralamanın sonuna gider ve hiç seçilmez. Nokta tamamen silindi.
  - Week 3.2 s. 57 aynı şeyi gösterir: median kenarları ve yapıyı korur, ama küçük düz lekeler oluşturabilir.
- **Kendi kodumuz adım adım** (`spatial.median_filter`):
  1. `radius = size // 2`. 3×3 için radius = 1.
  2. `np.pad(img, ((r, r), (r, r), (0, 0)), mode="reflect")`: görüntü her yandan r pixel mirroring ile büyütülür. Channel ekseni büyütülmez. Böylece kenar pixel'lerinin de tam bir window'u olur.
  3. `sliding_window_view(padded, (size, size), axis=(0, 1))`: her pixel'in size×size window'u, veri kopyalanmadan bir "görünüm" olarak çıkarılır. Sonucun şekli (H, W, 3, size, size): her pixel ve channel için bir küçük window.
  4. `np.median(windows, axis=(-2, -1))`: son iki eksende, yani her window'un içinde median alınır. Sonuç (H, W, 3) şeklindedir.
  5. Sonucu `uint8` yap. 9 ve 25 tek sayı olduğu için median her zaman window'daki gerçek bir değerdir, yani yuvarlama burada hiçbir şeyi değiştirmez.
- **Test:** kendi median'ımız, `scipy.ndimage.median_filter` ile birebir aynı sonucu verdiği test edilerek doğrulandı.
- **⚠️ Error-curve sweep'inde scipy median kullanıldı.** Sweep'te 15×15'e kadar window var; bizim sliding-window kodumuz orada çok yavaş. Sonucun aynı olduğu kanıtlandığı için hız amacıyla scipy kullanıldı. Ana deneydeki 960 satırın hepsi kendi median'ımızla hesaplandı.

### 4.4 Butterworth lowpass filter (frequency domain)

- **Fikir:** Görüntünün **Fourier transform**'u (spectrum), görüntüyü farklı frekanslardaki dalgaların toplamı olarak yazar. Merkezdeki **low frequency**'ler büyük, yavaş değişen alanlardır (gökyüzü, genel parlaklık). Merkezden uzaktaki **high frequency**'ler ince detaylar, kenarlar ve noise'dur. Random noise bütün frekanslara yayılır; görüntünün enerjisi ise çoğunlukla merkezdedir. Lowpass filter merkezi tutup dışarıyı keserek noise'u azaltır, ama ince detayları da kaybeder.
- **Transfer function:** `H(u, v) = 1 / (1 + (D / D0)^(2n))`.
  - D, frekans noktasının spectrum merkezine uzaklığıdır. D0 cutoff'tur, n order'dır.
  - Week 5 s. 29 bu eğriyi ve D = D0'da H = 0.5 olduğunu gösterir. Week 5 s. 30 sonuçları **order 2** ile gösterir, biz de n = 2 kullandık.
  - ⚠️ Formülün kendisi slaytta yazılı değil, sadece eğrisi var. Formül ders kitabından (Gonzalez & Woods) alındı.
- **H değerleri** (n = 2):

| D (merkeze uzaklık) | 30 | 60 | 120 | 200 |
|---|---|---|---|---|
| `butterworth_60` | 0.94 | 0.50 | 0.06 | 0.01 |
| `butterworth_30` | 0.50 | 0.06 | 0.004 | 0.001 |

  384×512'lik (genişlik × yükseklik) bir görüntüde spectrum'un köşesi merkezden yaklaşık 320 birim uzaktadır. D0 = 60, spectrum'un sadece küçük bir merkez diskini tutar. Bu, 512 px'lik detaylı fotoğraflar için **güçlü** bir blur'dur (sonuçlarda göreceğiz).
- **Kodda adım adım** (`frequency.butterworth_lowpass` ve `_apply_transfer`), her channel için:
  1. `np.fft.fft2(channel)`: spectrum'u hesapla.
  2. `np.fft.fftshift(...)`: low frequency'leri merkeze taşı (slaytlardaki gibi).
  3. `spectrum * H`: her frekansı H ile çarp.
  4. `np.fft.ifftshift` ve `np.fft.ifft2`: görüntüye geri dön.
  5. `.real`: sayısal hatadan kalan çok küçük imaginary kısmı at, sonra yuvarla, kırp, `uint8` yap.

### 4.5 Notch reject filter (kendi kodumuz) ⚠️

⚠️ **"Notch" adı slaytlarda geçmiyor.** Slaytlar sadece "periodic noise can be cleaned using frequency domain filtering (later)" der (Week 3.2 s. 50, Week 4 s. 5). Bu filter'ın bütün ayrıntıları bizim tasarımımızdır.

- **Fikir:** periodic noise tek bir frekanstaki sinüs dalgasıdır. Spectrum'da merkeze göre simetrik **iki parlak nokta** (spike) olarak görünür. Bu iki noktayı bulup sadece onları silersek çizgiler gider ve görüntünün geri kalanına neredeyse dokunulmaz. Lowpass filter ise bütün yüksek frekansları keser.
- **Adım 1 – log spectrum** (`_log_spectrum`): her channel'ın ortalaması çıkarılır (merkezdeki dev DC değeri gitsin diye), `log(1 + |F|)` alınır (Week 4 s. 39 gösterimi), üç channel'ın ortalaması alınır. Log kullanmanın nedeni, spectrum değerlerinin çok geniş bir aralıkta olmasıdır. Log ile hem büyük hem küçük değerler aynı ölçekte karşılaştırılabilir.
- **Adım 2 – arka plan:** log spectrum'a 15×15 median filter uygulanır. Bu, spectrum'un "normal" seviyesini verir. Tek pixel'lik bir spike median'ı etkilemez.
- **Adım 3 – tepe (peak) kararı:** bir frequency bin'i şu üç koşulun hepsini sağlarsa peak sayılır.
  1. `log spectrum − arka plan > 3.0`. Log ölçeğinde 3, gerçek büyüklükte e³ ≈ **20 kat** parlaklık demektir.
  2. Merkeze uzaklık > 10. Görüntünün kendi low frequency'leri korunur.
  3. 5×5 komşuluğunun en büyüğü. Aynı spike'tan birden fazla peak çıkmaz.
- **⚠️ Eşik neden 3.0?** İlk denemede 4.0 vardı. Test görüntüsü (skimage `astronaut`) üzerinde eklenen bir periodic desen 3.92 çıktı, yani 4.0 onu kaçırdı. Bu yüzden eşik 3.0'a indirildi. Temiz fotoğraflarımızın hiçbirinde peak bulunmadı (0 peak), yani 3.0 yanlış alarm vermiyor.
- **Bizim fotoğraflarımızda bulunanlar:** periodic noise'un iki tepesi (24, 24) ve (−24, −24) bin'dedir (satır, sütun). Bazı fotoğraflarda clipping'in ürettiği **harmonic**'ler de bulunur, çünkü sinüs kırpılınca artık tam sinüs olmaz ve katı frekanslarda yeni bileşenler oluşur:
  - En karanlık iki fotoğrafta (yılbaşı ağacı, New York) amplitude 40 ve 60'ta **ikinci harmonic**: (48, 48) ve (−48, −48).
  - Uçak kanadında amplitude 60'ta **üçüncü harmonic**: (72, 72) ve (−72, −72).
  - Örnek fotoğrafta harmonic hiç bulunmaz.
- **Adım 4 – her peak için bir "çukur" (Butterworth notch, order 2, radius r = 3):** `H = Π_k D_k⁴ / (D_k⁴ + r⁴)`. D_k, k. peak'e uzaklıktır. Peak'in tam üstünde H = 0, uzaklaştıkça hızla 1'e çıkar:

| D_k (peak'e uzaklık) | 0 | 1 | 2 | 3 | 4 | 6 | 10 |
|---|---|---|---|---|---|---|---|
| H | 0.00 | 0.01 | 0.17 | 0.50 | 0.76 | 0.94 | 0.99 |

  Kodda formül `1 / (1 + (r/D)⁴)` yerine `D⁴ / (D⁴ + r⁴)` olarak yazılır. İkisi matematiksel olarak aynıdır, ama ikincisinde D = 0'da sıfıra bölme olmaz.
- **Adım 5:** bu H, Butterworth'teki gibi her channel'a ayrı uygulanır (FFT → çarp → ters FFT).
- **Peak yoksa:** filter görüntünün bir kopyasını **değiştirmeden** döndürür. Bu yüzden Gaussian, salt & pepper ve speckle noise'ta `notch` sonucu, `noisy` ile byte byte aynıdır. Bu 72 hücrenin 72'sinde böyle. Heatmap'lerde notch satırının noisy satırıyla aynı olmasının nedeni budur.

## 5. Ölçütler (metrics): MSE, PSNR, SSIM (`src/metrics.py`)

Week 6 s. 4: bir iyileştirmenin başarısını ölçmek için bir **reference image** gerekir. Bizde reference, clean fotoğraftır.

### 5.1 MSE (mean squared error)

`MSE = (1 / MN) · Σ_x Σ_y [I(x, y) − Î(x, y)]²` (Week 6 s. 5). I reference, Î işlenmiş görüntüdür. Her pixel'in farkının karesi alınır ve ortalaması hesaplanır. RGB'de ortalama bütün pixel'ler ve **3 channel üzerinden birlikte** alınır.

- Küçük örnek: 4 pixel'lik bir görüntüde farklar (2, −2, 0, 4) olsun. Kareleri (4, 4, 0, 16), MSE = 24 / 4 = **6**.
- Kare almanın etkisi: büyük hatalar çok cezalandırılır. Tek bir 255'lik salt pixel, binlerce küçük hatadan daha çok etki yapabilir.
- Kodda fark `float64` ile alınır. `uint8`'de `3 − 5` işlemi −2 değil 254 verirdi.

### 5.2 PSNR (peak signal-to-noise ratio)

`PSNR = 10 · log10(MAX² / MSE)`, 8-bit görüntüde MAX = 255 (Week 6 s. 5). Birimi dB'dir. **Yüksek PSNR = reference'a daha yakın.** MSE = 0 ise görüntüler aynıdır ve PSNR = ∞ olur.

- **Slayttaki örnek:** MSE = 100 → PSNR = 10 · log10(65025 / 100) ≈ **28.13 dB**.
- **Bizim verimizde:** Gaussian σ = 10 eklenmiş noisy görüntülerin ortalama PSNR'ı **28.44 dB**, ortalama MSE'si 93.5'tir. σ² = 100 beklerdik, 93.5 çıkmasının nedeni clipping'dir: 0'a ya da 255'e yakın pixel'lerde noise'un taşan kısmı kırpılır, böylece hata biraz küçülür.
- **Okuma kuralları:**
  - log ölçeğidir: PSNR'da **+3 dB, MSE'nin yarıya inmesi**, +10 dB ise MSE'nin 10'da 1'e inmesi demektir.
  - ⚠️ (slaytta yok, kaba bir kural) 1 dB'lik fark gözle zor görülür, 3 dB ve üstü genelde görülür.
  - Örnek: periodic amplitude 40'ta notch, noisy'den +15.2 dB iyi (34.83 ve 19.66 dB). Bu, hatanın yaklaşık 33 kat azalması demektir.
- **Heatmap'lerde:** her hücre, 8 fotoğrafın PSNR değerlerinin ortalamasıdır.

### 5.3 SSIM (structural similarity index)

`SSIM(x, y) = ((2·μx·μy + C1) · (2·σxy + C2)) / ((μx² + μy² + C1) · (σx² + σy² + C2))` (Week 6 s. 6).

- **Parçalar:**
  - μx, μy: iki window'un ortalama parlaklığı (brightness).
  - σx², σy²: variance'ları (contrast).
  - σxy: covariance, yani desenlerin birlikte değişip değişmediği (structure).
  - C1, C2: sıfıra bölmeyi önleyen küçük sabitler.
- **Nasıl hesaplanır?** SSIM görüntünün tamamında değil, **küçük local window'larda** hesaplanır ve sonra ortalaması alınır (Week 6 s. 6). PSNR pixel pixel hatayı ölçer; SSIM ise local desenlerin, yani yapının korunup korunmadığına bakar.
- **Okuma:** 1 = aynı görüntü. 1'e yakın daha benzer demektir. Değer genelde 0–1 arasıdır, negatif de olabilir.
- **⚠️ Kütüphane detayları** (scikit-image `structural_similarity`, `data_range=255`):
  - Window 7×7'dir ve her pixel'e eşit ağırlık verilir.
  - C1 = (0.01·255)² ≈ 6.5, C2 = (0.03·255)² ≈ 58.5.
  - SSIM her channel için ayrı hesaplanır, sonra 3 channel'ın ortalaması alınır.

### 5.4 PSNR ve SSIM neden farklı şey söyleyebilir?

- **Blur:**
  - PSNR blur'u sevmez, çünkü kenarlardaki her küçük kayma kare alınarak ceza puanı olur.
  - SSIM, noise'un bozduğu local deseni (σxy) geri getiren yumuşatmayı ödüllendirebilir.
  - Örnek, Gaussian σ = 10: `gaussian_5` PSNR'ı **düşürür** (28.44 → 26.78 dB) ama SSIM'i **yükseltir** (0.702 → 0.795).
- **Tersi de olur:**
  - Güçlü blur bazen PSNR'ı biraz artırırken SSIM'i belirgin düşürür.
  - Örnek, periodic amplitude 40: `mean_5` PSNR'ı +0.20 dB artırır, SSIM'i 0.404'ten 0.289'a düşürür. Çizgiler biraz azalmıştır ama görüntünün yapısı da silinmiştir.
- **Sonuç:** iki ölçüt birlikte okunmalı. Seçilmiş örnekler bölüm 8.5'te.

## 6. Deney düzeni

- **Ana deney (`results/results.csv`):** 8 fotoğraf × 4 noise × 3 seviye × (9 filter + `noisy` satırı) = **960 satır**. Her satırda PSNR ve SSIM var. `noisy` satırı, filter uygulanmamış noisy görüntünün skorudur. Bir filter'ın işe yarayıp yaramadığını bu satırla karşılaştırarak görürüz: filter noisy'den kötüyse, **hiç filter uygulamamak daha iyiydi** demektir.
- **Error curve (`results/error_curve.csv`):** filter'ın gücü adım adım artırılır ve 8 fotoğrafın ortalama MSE'si kaydedilir. Bu fikir Week 5 s. 54–55'teki "error vs window" grafiklerinden gelir.
  - Mean, Gaussian ve median için window = 3, 5, 7, …, 15.
  - Butterworth için D0 = 10, 20, …, 250. ⚠️ Sweep ilk tasarımda 150'de bitiyordu. Bazı minimumlar tam bu sınıra düştüğü için 250'ye uzatıldı.
  - Toplam 4 × 3 × (3·7 + 25) = **552 satır**.
  - ⚠️ y ekseninde **MSE** var. Slayttaki eksende etiket yok, ama değerler MSE ile uyumlu.
- **Slayttaki bağlantı:** Week 5 s. 54'te bir test görüntüsüne `A + 10/20/30·randn` eklenmiş ve frequency domain'de bir window ile temizlenmiş. En iyi window noise arttıkça **küçülüyor** (W = 120, 84, 64). Week 5 s. 55 aynı deneyi spatial lowpass filter'larla yapıyor. Biz bu gözlemi kendi verimizle test ediyoruz.

## 7. Figürleri okuma rehberi (`figures/`)

Bütün örnek-görüntü figürleri **tek bir fotoğrafı** (şehrin üstünde gökkuşağı) ve **orta seviyeyi** (σ = 20, amount = 0.05, σ = 0.2, amplitude = 40) gösterir. Heatmap'ler ve error curve'ler ise 8 fotoğrafın ortalamasıdır.

### 7.1 Heatmap (`heatmap_psnr_*.png`, `heatmap_ssim_*.png`)

<p><img src="../figures/heatmap_psnr_gaussian.png" width="49%"> <img src="../figures/heatmap_ssim_gaussian.png" width="49%"></p>

*Şekil 1: Gaussian noise, solda PSNR, sağda SSIM (8 fotoğrafın ortalaması).*

- **Satırlar** filter'lardır. En üstteki `noisy` satırı beyaz bir çizgiyle ayrılmıştır. **Sütunlar** noise seviyeleridir, soldan sağa güçlenir.
- **Renk:** viridis colormap'i kullanılır. Sarı/parlak = yüksek = iyi, koyu mor = kötü. Renk ölçeği her heatmap'te kendi min ve max değerine göre ayarlanır, bu yüzden iki heatmap'in renkleri doğrudan karşılaştırılamaz. Sayılara bakın.
- **Kalın (bold) sayı**, o sütunun en iyisidir. `noisy` satırı da yarışır ve **eşitlikte `noisy` kazanır**. Gaussian noise'ta `notch` ile `noisy` hep aynı değeri alır, çünkü notch peak bulamaz ve görüntüyü değiştirmez.
- **Şekil 1'de neler görülür?**
  - PSNR'da σ = 10'da en iyi `gaussian_3`'tür, ama kazanç küçüktür (28.44 → 28.80 dB). Notch dışındaki diğer 7 filter noisy'den **kötüdür**.
  - σ = 20'de `gaussian_3` en iyisi. σ = 30'da `gaussian_5` (24.91) ve `gaussian_3` (24.87) neredeyse eşit.
  - SSIM'de en iyi filter noise arttıkça güçlenir: σ = 10'da `gaussian_3` (0.833), σ = 20'de `gaussian_5` (0.711), σ = 30'da `butterworth_60` (0.630).
  - `butterworth_30`, PSNR'da gerçek filter'ların her seviyede en kötüsüdür.

### 7.2 Error curve (`error_curve_*.png`)

![Error curve, Gaussian noise](../figures/error_curve_gaussian.png)

*Şekil 2: Gaussian noise için error curve. Sütunlar σ = 10, 20, 30.*

- **Üst satır:** x ekseni window boyutu (3…15), üç spatial filter ailesi. **Alt satır:** x ekseni Butterworth D0 (10…250). y ekseni ortalama MSE'dir: **düşük = iyi**.
- **★ yıldız** her eğrinin minimumudur. Legend'da "min at 3×3" ya da "min at D0 = 130" diye yazar.
- **Eğrinin şekli ne anlatır?**
  - **Sol tarafta** (küçük window, büyük D0) filter zayıftır, noise kalır.
  - **Sağ tarafta** (büyük window) ve **altta solda** (küçük D0) filter güçlüdür, blur çok olur.
  - Minimum, iki hatanın dengelendiği noktadır.
- **Şekil 2'de:**
  - Bütün spatial eğrilerin minimumu 3×3'tedir ve eğriler window büyüdükçe yükselir. Bu fotoğraflarda ortalama MSE'ye göre 3×3'ten güçlü spatial filter fazla blur yapar.
  - Butterworth'ün minimumu noise arttıkça **sola kayar**: D0 = 200 → 130 → 100. Bu, Week 5 s. 54'teki "noise arttıkça en iyi window küçülür" gözlemiyle aynı yöndedir.
  - Ana deneydeki D0 = 60 ve 30, bu minimumların solundadır, yani fazla güçlüdür.
- **Dikkat:** grafikte **noisy'nin MSE'si çizilmez.** Bir eğrinin minimumu, filter'ın noisy'den iyi olduğu anlamına gelmez. Örnek: σ = 10'da `mean_3`'ün MSE'si 157'dir, noisy ise 93.5'tir.
- **⚠️ Ortalama MSE ile ortalama PSNR her zaman aynı şeyi söylemez.** σ = 10'da `gaussian_3`'ün ortalama MSE'si (99.7) noisy'den biraz kötü, ortalama PSNR'ı (28.80 dB) ise biraz iyidir. Nedeni: ortalama MSE'yi, blur'dan çok zarar gören detaylı fotoğraflar belirler; PSNR log ölçeğinde olduğu için her fotoğrafı daha dengeli sayar. Fotoğraf bazında da durum ortadadır: 4 fotoğrafta `gaussian_3`, 4 fotoğrafta noisy kazanır.

![Error curve, periodic noise](../figures/error_curve_periodic.png)

*Şekil 3: Periodic noise için error curve. Eğriler başka bir hikâye anlatır.*

- **Amplitude 40 ve 60'ta** spatial minimumlar 11×11 ile 15×15 arasına kayar. Muhtemel açıklama: window büyüdükçe çizginin bir periyodunun daha büyük bir kısmının ortalaması alınır ve çizgi daha çok zayıflar. Ama aynı anda görüntü de çok bulanıklaşır. Minimum bu ikisinin dengesidir. Gaussian filter'ın minimumu sweep'in sınırında, 15×15'tedir; daha büyük bir window daha da iyi olabilirdi.
- **Amplitude 40 ve 60'ta Butterworth eğrisi iniş-çıkışlıdır** (amplitude 20'de ise sürekli iner). Çizgilerin frekansı merkezden yaklaşık 34 birim uzaktadır (√(24² + 24²) ≈ 34).
  - Minimum D0 = 30 (A = 40, MSE 506) ve D0 = 20'dedir (A = 60, MSE 588). Büyük olasılıkla bunun nedeni, bu cutoff'ların çizgiyi zayıflatmasıdır: çizginin frekansında H, D0 = 30'da 0.38 (çizgi genliğinin %38'i geçer), D0 = 20'de 0.11'dir. Ama orada görüntü de çok bulanıktır.
  - Minimumun sağında bir **tepe** vardır: A = 40'ta D0 = 70–80 (MSE 804), A = 60'ta D0 = 100 (MSE 1576). Muhtemel açıklama: bu cutoff'larda çizgi neredeyse tamamen geçer, görüntü ise hâlâ bulanıktır. İki seviyede de bu tepe eğrinin en yüksek noktasıdır.
  - D0 daha da büyüdükçe blur azalır ve eğri noisy'nin değerine doğru iner.
- **Amplitude 20'de** Butterworth minimumu sweep'in **tam sınırında**, D0 = 250'dedir ve eğri hâlâ iniyor. Oradaki MSE (191.9) bile noisy'den (186.7) kötüdür. Yani denediğimiz aralıkta en iyi lowpass bile **hiç lowpass uygulamamaktan** kötüdür.

### 7.3 Comparison grid (`grid_*.png`)

![Comparison grid, salt & pepper](../figures/grid_salt_pepper.png)

*Şekil 4: Salt & pepper (amount = 0.05). Her panelin başlığında PSNR / SSIM yazar.*

- Original, noisy ve 9 filter sonucu yan yanadır. Başlıktaki sayılar bu tek fotoğrafa aittir (ortalama değil), sırası: PSNR (dB) / SSIM.
- **Şekil 4'te:**
  - `median_3` (31.68 dB / 0.939) noktaları neredeyse tamamen silmiş.
  - Mean ve Gaussian filter'lar noktaları gri lekelere çevirmiş, Week 3.2 s. 52'deki "smearing".
  - `butterworth_30` bütün görüntüyü bulanıklaştırmış.
  - `notch` noisy ile aynı (18.25 dB / 0.316).
- Bu boyutta (küçük paneller) ince farklar görünmez. Detay için zoom figürüne bakılır.

### 7.4 Zoom (`zoom_*.png`)

![Zoom, periodic noise](../figures/zoom_periodic.png)

*Şekil 5: Periodic noise (amplitude 40), 96×96'lık bir kırpıntı büyütülmüş.*

- Week 5 s. 35'teki gibi, ince farkı görmek için küçük bir bölge (çatı kenarı, balkon ve gökkuşağının ucu) büyütülür. Paneller: original, noisy ve PSNR'a göre **en iyi iki filter**. Dikkat: sıralama kırpıntıya göre değil, **tüm görüntünün** PSNR'ına göredir.
- **Şekil 5'te önemli bir tuzak var:**
  - İkinci filter `butterworth_30`'dur (23.32 dB) ve noisy'den (19.31 dB) 4 dB yüksektir. Sayıya bakınca işe yaramış gibi görünür.
  - Ama gözle bakınca çizgiler hâlâ oradadır ve çatı ile balkon tanınmaz hale gelmiştir. PSNR'ın artması, görüntünün düzeldiği anlamına gelmez.
  - Notch ise çizgileri silmiş, gökkuşağını ve çatı kenarını korumuş. Çatının altındaki karanlık bölgede hafif çizgiler kalmıştır (bölüm 8.4).

### 7.5 Difference image (`diff_*.png`)

<p><img src="../figures/diff_salt_pepper.png" width="85%"></p>

*Şekil 6: Salt & pepper, `|original − median_3|` farkı 0–255'e ölçeklenmiş.*

- Üçüncü panel, original ile en iyi filter arasındaki **mutlak fark**tır: `|original − best|`, 3 channel'ın ortalaması. Siyah = fark yok, parlak = büyük fark. Week 2 s. 38'deki image subtraction kullanımının aynısıdır.
- **Ölçekleme** (Week 2 s. 41): farklar genelde çok küçük olduğu için ham haliyle görüntü neredeyse tamamen siyah olur. Bu yüzden `f_m = f − min(f)` ve `f_s = 255 · f_m / max(f_m)` ile 0–255'e yayılır. Gerçek en büyük hata başlıkta yazar (burada 145.0 gray level). Bir uyarı: ölçekleme yüzünden **iki diff figürünün parlaklığı karşılaştırılamaz**.
- **Şekil 6'da:** hata kenarlarda ve detaylı bölgelerde (balkon demirleri, uzaktaki binalar, ağaçlar) toplanmış. Gökyüzü neredeyse simsiyah, çünkü median düz bölgeyi çok iyi geri getirir. Median'ın kaybettiği şey ince detaydır.

<p><img src="../figures/diff_periodic.png" width="85%"></p>

*Şekil 7: Periodic noise (amplitude 40), notch sonrası kalan fark.*

- **Şekil 7'de** notch sonrası kalan hata **çapraz çizgiler** halindedir. En çok karanlık bölgelerde (çatının altı, ağaçlar, sağdaki duvar) ve güneş alan parlak binalarda görülür. Gökyüzünün ortası ise simsiyahtır, yani orada çizgi kalmamıştır. Nedeni bölüm 8.4'te.

### 7.6 Histogram (`hist_salt_pepper.png`)

![Histograms, salt & pepper](../figures/hist_salt_pepper.png)

*Şekil 8: R, G, B histogramları: original, noisy (amount 0.05), median_3 sonrası. y ekseni log ölçeğinde.*

- Histogram, her gray level'da (0–255) kaç pixel olduğunu gösterir (Week 3.1 s. 7, 10). Her channel ayrı çizilir.
- **y ekseni log ölçeğindedir.** Gökyüzü geniş ve düz olduğu için 130–160 arasında binlerce pixel'lik tepeler var, bazı seviyelerde ise sadece birkaç pixel. Normal ölçekte küçük değerler görünmezdi.
- **Nasıl okunur?**
  - Noisy histogramda **255'te** ve **0'da** üç channel için de ani bir sıçrama vardır (her biri yaklaşık 5000 pixel). 255'tekiler salt, 0'dakiler pepper pixel'leridir.
  - B channel'ında 0'da original'de de küçük bir tepe var (729 pixel): bunlar fotoğrafın gerçekten karanlık yerleridir.
  - median_3 sonrası bu sıçramalar kaybolur ve histogramın şekli original'e döner. Bir yan etki de görülür: tam 255 olan pixel sayısı R'de 334'ten 13'e, G'de 279'dan 52'ye iner. Median çok parlak küçük detayları komşularıyla değiştirmiştir.

### 7.7 Spectrum (`spectrum_periodic.png`)

<p><img src="../figures/spectrum_periodic.png" width="75%"></p>

*Şekil 9: Periodic noise (amplitude 40): solda noisy, sağda notch sonrası `log(1 + |F|)`.*

- Gösterim `log(1 + |F|)`'dir, Week 4 s. 39'daki gibi: gray görüntünün (channel ortalaması) merkezlenmiş spectrum'u. Merkez low frequency, kenarlar high frequency'dir.
- **Turuncu halkalar**, notch'un bulduğu peak'lerdir. Spike'lar tek pixel olduğu için bu boyutta zor görülür, halkalar bu yüzden çizildi.
- **Nasıl okunur?**
  - Solda halkaların içinde **parlak** noktalar var: bunlar çizgilerdir.
  - Sağda aynı yerlerde **karanlık** bir çukur var: notch bu frekansları silmiştir.
  - Spectrum'un geri kalanı iki panelde neredeyse aynıdır, yani notch görüntünün geri kalanına çok az dokunmuştur.

## 8. Sonuçlar ve hipotez kontrolü

### 8.1 En iyi filter tablosu (8 fotoğrafın ortalaması, PSNR dB / SSIM)

| Noise | Seviye | noisy | En iyi (PSNR) | En iyi (SSIM) |
|---|---|---|---|---|
| Gaussian | σ = 10 | 28.44 / 0.702 | gaussian_3 (28.80) | gaussian_3 (0.833) |
| Gaussian | σ = 20 | 22.62 / 0.478 | gaussian_3 (26.81) | gaussian_5 (0.711) |
| Gaussian | σ = 30 | 19.29 / 0.353 | gaussian_5 (24.91) | butterworth_60 (0.630) |
| Salt & pepper | 0.02 | 21.75 / 0.681 | median_3 (28.20) | median_3 (0.872) |
| Salt & pepper | 0.05 | 17.76 / 0.434 | median_3 (27.98) | median_3 (0.868) |
| Salt & pepper | 0.10 | 14.74 / 0.260 | median_3 (27.38) | median_3 (0.859) |
| Speckle | σ = 0.1 | 28.61 / 0.789 | gaussian_3 (28.64) | gaussian_3 (0.850) |
| Speckle | σ = 0.2 | 22.78 / 0.637 | gaussian_3 (26.56) | gaussian_3 (0.761) |
| Speckle | σ = 0.3 | 19.43 / 0.526 | gaussian_5 (24.63) | gaussian_5 (0.693) |
| Periodic | A = 20 | 25.44 / 0.635 | notch (41.89) | notch (0.957) |
| Periodic | A = 40 | 19.66 / 0.404 | notch (34.83) | notch (0.914) |
| Periodic | A = 60 | 16.33 / 0.279 | notch (29.75) | notch (0.852) |

**Fotoğraf bazında bakınca (PSNR):**

- Salt & pepper'da median_3, 24 hücrenin 22'sinde en iyidir. Kalan 2 hücrede (amount 0.02) gaussian_3 kazanır.
- Periodic'te notch 24 hücrenin 24'ünde en iyidir.
- Gaussian σ = 20'de gaussian_3 6 fotoğrafta, gaussian_5 2 fotoğrafta en iyidir. σ = 30'da 4'e 4 berabere kalırlar.
- Speckle σ = 0.2'de sonuç dağınıktır: 4 fotoğrafta gaussian_3, 2'sinde gaussian_5, 2 gece fotoğrafında ise noisy kazanır. Speckle karanlık bölgede az hata yaptığı için gece fotoğraflarında blur'un zararı daha büyüktür.

### 8.2 Hipotezler

1. **Salt & pepper → en iyi sonucu median verir** (Week 3.2 s. 52, 57). **DOĞRULANDI.**
   - median_3 her seviyede hem PSNR'da hem SSIM'de birincidir.
   - Noise arttıkça bile çok az kötüleşir: 28.20 → 27.98 → 27.38 dB. Aynı aralıkta noisy 21.75'ten 14.74 dB'ye düşer.
2. **Gaussian noise → Gaussian ya da mean filter** (Week 3.2 s. 50, Week 5 s. 55). **Gaussian filter için DOĞRULANDI:** ortalama PSNR'da her seviyede bir Gaussian filter birincidir. σ = 10'da kazanç çok küçüktür (+0.36 dB). Mean filter ise ortalamada hiçbir seviyede birinci değildir. Speckle'da da sonuç aynıdır (σ = 0.1'de kazanç sadece +0.03 dB, yani pratikte eşitlik).
3. **Periodic noise → notch; spatial filter'lar yetersiz kalır** (Week 3.2 s. 50, Week 4 s. 5). **DOĞRULANDI.**
   - Notch, noisy'ye göre +13 ile +16 dB kazandırır.
   - Spatial filter'lar ve Butterworth çizgileri silemez, görüntüyü bulanıklaştırır. Amplitude 20'de hepsi noisy'den kötüdür.
4. **Noise arttıkça en iyi kernel/cutoff değişir** (Week 5 s. 54–55). **KISMEN DOĞRULANDI.**
   - **Butterworth'te açıkça doğrulandı:** en iyi D0 noise arttıkça küçülür. Gaussian'da 200 → 130 → 100, speckle'da 190 → 120 → 90, salt & pepper'da 120 → 80 → 60. Slayttaki 120 → 84 → 64 ile aynı yönde.
   - **Spatial filter'larda** Gaussian ve speckle noise için en iyi window hep 3×3'te kaldı. Salt & pepper'da ise değişti: Gaussian filter 3×3 → 5×5 → 7×7, mean filter 0.10'da 5×5. Median hep 3×3'te kaldı.
   - Periodic'te minimum, güçlü smoothing'e kayar (bölüm 7.2).
5. **"Her filter noisy'yi iyileştirir"** (planın sanity check'i). **ÇÜRÜTÜLDÜ.** Bu, projenin en öğretici bulgusu.
   - **Gaussian σ = 10 ve speckle σ = 0.1:**
     - Notch dışındaki 8 gerçek filter'ın 7'si ortalama PSNR'ı düşürür. Sadece gaussian_3 noisy'yi geçer, o da çok az farkla (+0.36 ve +0.03 dB).
     - Fotoğraf bazında noisy, 8 gerçek filter'ın hepsini Gaussian'da 4, speckle'da 3 fotoğrafta yener.
     - Neden? Noise zayıftır (MSE ≈ 95–100). Filter'ın detaylı 512 px'lik fotoğrafta yaptığı blur hatası, çoğu zaman sildiği noise'dan daha büyüktür.
   - **Periodic:** notch dışındaki bütün filter'lar amplitude 20'de noisy'den kötüdür. Amplitude 40'ta üçü geçer (butterworth_30 +1.76, mean_5 +0.20, gaussian_5 +0.12 dB). Amplitude 60'ta 8 filter'ın 7'si geçer, ama butterworth_30 (+3.84 dB) dışında kazanç en fazla 1.2 dB'dir.
   - **Bütün seviyelerin ortalamasında:** Gaussian ve speckle noise'ta sadece butterworth_30 noisy'den **kötüdür** ve iki noise'ta da en kötü filter'dır (≈ 22.6 dB).
   - **Ama "filter etme" diye bir sonuç çıkmaz.** σ = 10'da error curve'e göre D0 = 200'lük çok hafif bir Butterworth'ün MSE'si 60.2'dir, noisy'nin MSE'si ise 93.5'tir. Yani **doğru güçte** bir filter zayıf noise'ta bile işe yarar. Sorun filter etmek değil, **fazla güçlü** filter etmektir.

### 8.3 Ana bulgular

- **En zayıf noise'ta 5×5 window'lar ve D0 = 60 / 30 fazla güçlüdür.** O seviyede hafif bir Butterworth (D0 ≈ 200) açıkça en iyi sonucu verir. Noise güçlendikçe 5×5 Gaussian, 3×3'e yetişir.
  - Rastgele noise'larda (Gaussian, salt & pepper, speckle) error curve'lerdeki en iyi D0 60–200 aralığındadır. Sabit seçtiğimiz D0 = 60 sadece en güçlü salt & pepper'da en iyi değerdir.
  - Fotoğraflar 512 px'e küçültüldüğü için orijinaldeki birçok pixel'lik bir alan tek bir pixel'e sığar. Yani her pixel yoğun detay taşır ve blur'un cezası büyüktür.
- **Sonuç fotoğrafa da bağlıdır.** En güçlü salt & pepper'da median_3 uçak kanadında +18.1 dB, New York'ta +8.9 dB kazandırır. Düz alanı çok olan fotoğraf daha iyi düzelir; ince ışık ve yazılar ise noise ile birlikte silinir.
- **Notch, non-periodic noise'ta noisy'nin aynısıdır.** Peak bulamaz ve görüntüyü değiştirmez. Bu bir hata değil, tasarımın gereğidir. Heatmap'lerde eşitlik olduğunda bold `noisy`'ye gider.
- **Gaussian filter, aynı window boyutundaki mean filter'dan çoğunlukla iyi:** PSNR'da 24 karşılaştırmanın 20'sinde. Merkezdeki pixel'e daha çok ağırlık verip daha az blur yapar. Dört istisna: salt & pepper 0.10'da mean_3 (21.75 ve 21.47 dB), periodic 40'ta mean_5 (19.86 ve 19.78 dB), periodic 60'ta mean_3 (16.64 ve 16.62 dB) ve mean_5 (17.53 ve 17.00 dB).

### 8.4 Notch sonrası kalan çizgiler: clipping

Notch sonrası karanlık ve çok parlak bölgelerde hafif çapraz çizgiler kalır (Şekil 7). Örnek fotoğraf üzerinde (amplitude 40) şunu ölçtük:

- Noisy görüntüdeki değerlerin **%5.2**'si 0 ya da 255'tir, yani büyük ölçüde kırpılmıştır. En çok B channel'ı etkilenir (%10.2; R %2.9, G %2.6), çünkü sarı ve turuncu binalarda B zaten düşüktür.
- Bu değerlerde notch sonrası ortalama (RMS) hata **12.8**, geri kalan değerlerde **1.3** gray level'dır.
- Gökyüzünün ortasında (R, G, B ≈ 135) hiç kırpma yoktur ve kalan hatanın standard deviation'ı en fazla 0.44'tür, yani çizgiler gitmiştir.

Açıklama: pixel 20 iken sinüs −40 eklerse sonuç −20 olmalıdır, ama **clipping onu 0'a kırpar**. Kırpılmış sinüs artık tek frekanslı bir dalga değildir. İçinde yeni harmonic'ler ve bir DC kayması vardır. Notch sadece bulduğu peak'leri siler. Örnek fotoğrafta bunlar yalnızca temel frekansın iki peak'idir, geri kalanı görüntüde kalır. Sorunun kaynağı notch kodu değil, [0, 255] clipping'idir.

### 8.5 PSNR ve SSIM'in anlaşmadığı yerler

Bir filter noisy'ye göre PSNR'ı bir yöne, SSIM'i öbür yöne götürüyorsa (ortalamalar; böyle 19 hücreden seçilmiş 9 örnek):

| Noise, seviye | Filter | PSNR farkı | SSIM farkı |
|---|---|---|---|
| Gaussian σ = 10 | gaussian_5 | −1.65 dB | +0.093 |
| Gaussian σ = 10 | mean_3 | −1.45 dB | +0.087 |
| Gaussian σ = 10 | median_3 | −1.22 dB | +0.079 |
| Gaussian σ = 10 | butterworth_60 | −2.91 dB | +0.054 |
| Speckle σ = 0.1 | gaussian_5 | −1.90 dB | +0.019 |
| Salt & pepper 0.02 | mean_5 | +2.31 dB | −0.036 |
| Periodic A = 40 | mean_5 | +0.20 dB | −0.116 |
| Periodic A = 40 | butterworth_30 | +1.76 dB | −0.015 |
| Periodic A = 60 | mean_5 | +1.20 dB | −0.084 |

- **Düşük noise'ta** hafif smoothing SSIM'i artırır (local yapıyı toparlar), ama blur yüzünden PSNR'ı düşürür.
- **Periodic noise'ta** güçlü blur çizgilerin enerjisini azaltır ve PSNR biraz artar. Ama yapı silindiği için SSIM düşer.
- **Bir ölçüt "en iyi" derken diğeri başka bir filter seçebilir.** Örnekler: Gaussian σ = 20'de PSNR'ın en iyisi gaussian_3, SSIM'in en iyisi gaussian_5. σ = 30'da PSNR'ın en iyisi gaussian_5, SSIM'in en iyisi butterworth_60.

## 9. Sınırlamalar

- **Veri az.** 8 fotoğraf var ve figürler tek bir fotoğraftan yapıldı. Median ve notch sonuçları fotoğraf bazında tutarlı, ama Gaussian ve speckle'da kazanan fotoğrafa göre değişiyor. Genelleme sınırlıdır.
- **Noise yapay.** Gerçek kamera noise'u değil, slayt modelleri kullanıldı. Periodic noise'ta tek bir frekans ve açı (⚠️) denendi.
- **⚠️ Reference temiz değil.** Fotoğrafların kendi noise'u ve JPEG izleri olabilir, özellikle 2 gece çekiminde. 4 Pinterest fotoğrafının nasıl işlendiği bilinmiyor.
- **Filter ayarları sabit.** Ana deneydeki ayarlar bilerek veriye göre seçilmedi. En iyi ayarlar error curve'de görülüyor, ama bu ayarlar ana deneyde test edilmedi.
- **Sadece PSNR ve SSIM kullanıldı.** İkisi de insan algısını tam ölçmez.
- **Clipping etkisi var.** Hem noise modelini (σ = 10 → MSE 93.5) hem de notch sonucunu (karanlık ve parlak bölgelerdeki çizgiler) etkiliyor.
- **Renk işleme tek yöntemle yapıldı.** RGB sadece per-channel işlendi. HSI gibi yaklaşımlar karşılaştırılmadı (kapsam dışı).

## 10. ⚠️ Slaytta olmayan / bizim seçtiğimiz her şey

| # | Konu | Ne yaptık |
|---|---|---|
| 1 | Notch filter | "Notch" adı slaytta yok. Peak bulma: log spectrum − 15×15 median arka plan > 3.0, merkeze uzaklık > 10, 5×5 local max. Butterworth notch, radius 3, order 2. Peak yoksa giriş aynen döner. |
| 2 | Notch eşiği | 3.0, çünkü 4.0 astronaut testinde bir deseni kaçırdı (3.92 < 4.0). Temiz fotoğraflarda 0 peak. |
| 3 | Gaussian filter σ | `σ = 0.3·((size−1)·0.5−1)+0.8` (3×3 → 0.8, 5×5 → 1.1). Kernel tam size×size kesildi. |
| 4 | Butterworth formülü | `1/(1+(D/D0)^(2n))` ders kitabından. Slaytta sadece eğri ve order 2 sonuçları var. |
| 5 | Sabit filter ayarları | 3×3 / 5×5 ve D0 = 60 / 30. Veriye göre ayarlanmadı. |
| 6 | Noise seviyeleri | σ = 10/20/30, amount = 0.02/0.05/0.10, speckle σ = 0.1/0.2/0.3, amplitude = 20/40/60. |
| 7 | Periodic desen | 24×24 tam periyot (çapraz çizgiler), üç channel'da aynı. |
| 8 | Rounding | Noise'tan ve filter'dan sonra `np.rint` + clip ile `uint8`. |
| 9 | Seeding | `default_rng([2026, image_idx, noise_idx, level_idx])`. |
| 10 | Error curve ekseni | y ekseninde MSE. Slaytta etiket yok. |
| 11 | Sweep'te median | Hız için scipy median kullanıldı. Bizim median'la birebir aynı olduğu kanıtlandı. |
| 12 | Butterworth sweep | D0 = 250'ye uzatıldı, çünkü minimumlar eski sınır 150'deydi. |
| 13 | Reference | Elimizdeki fotoğraf dosyasıdır (4'ü gruptan, 4'ü Pinterest'ten). 2 gece çekiminde sensor noise daha yüksek olabilir. |
| 14 | Mirroring türü | Kenar pixel'i tekrarlanmaz (`mirror` / `reflect`). |
| 15 | SSIM ayrıntıları | scikit-image: 7×7 uniform window, C1 = (0.01·255)², C2 = (0.03·255)², channel ortalaması. |
| 16 | Resize | EXIF orientation, sonra LANCZOS ile uzun kenar 512 px. |
| 17 | Speckle dağılımı | Çarpan `1 + N(0, σ²)`: Gaussian dağılım bizim seçimimiz, slayt sadece "random noise" der. |
| 18 | Arka plan bilgisi | Noise'ların gerçekte nereden geldiği (bölüm 3) ve "1 dB zor görülür, 3 dB görülür" kuralı (bölüm 5.2) slaytta yok. |
