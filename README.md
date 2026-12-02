# CENG442 Ödev 1: Türkçe Diyalog Duygu (Sentiment) Derlemi

CENG442 Doğal Dil İşleme (NLP), Güz 2026. Teslim: **1 Aralık 2026, 23:59**.

## Proje ne istiyor? (kısa açıklama)

Grup (3–4 kişi) **gerçek Türkçe diyaloglar** toplar ve her konuşma sırasını (turn) satır satır
yazıya döker. Sonra her turn'e iki kişi bağımsız olarak **positive / negative / neutral**
etiketi verir, iki etiketin ne kadar uyuştuğu ölçülür ve bu etiketlerle duygu sınıflandırıcıları
eğitilir.

| Bölüm | Ne yapılıyor | Kim yapar | Puan |
|---|---|---|---|
| 1. Toplama | Kişi başı en az 300 turn ve 5 diyalog. En az 3 tür (yüz yüze, telefon, röportaj, mesajlaşma), hiçbir tür %50'yi geçmez. Yazılı onam ve anonimleştirme zorunlu | **Siz (insan)** + araçlar | 15 (+10 bonus) |
| 2. Etiketleme | Rehber v1 → 50 turn'lük pilot → rehber v2. Her turn'ü iki kişi etiketler, ayrıca herkes 100 turn'lük ortak seti etiketler. Anlaşmazlıklar üçüncü kişiyle çözülür. Cohen ve Fleiss kappa hesaplanır | **Siz (insan)** + kod | 10 + 15 |
| 3. n-gram | Kendi tokenizer'ımız, Naive Bayes (add-k), sınıf başına bigram dil modeli, perplexity, OOV analizi | **Kod hazır** | 20 |
| 4. fastText | Makale soruları, kendi vektörlerimiz ve hazır vektörlerle softmax regresyon, denetimli fastText | **Kod hazır** + raporda yorum | 20 |
| 5. Değerlendirme | Sonuç tablosu, tür bazında skorlar, etiket kalitesi deneyi, hata analizi | **Kod hazır** + elle kategorize | 15 |
| Kod kalitesi | README'de her sayıyı üreten komutlar | **Hazır** | 5 |

**Bonus:** doğal (natural) yüz yüze veya telefon konuşmalarının turn payı × 20, en fazla 10
puan. Örneğin turn'lerin %50'si doğal konuşmaysa 10 puan alınır.

## ⚠️ Kesin kurallar: bunları kod yapamaz, yapmamalı

- **Diyaloglar gerçek olmalı.** LLM ile yazılmış ya da tamamlanmış diyalog yasak.
- **Etiketler insan elinden çıkmalı.** LLM veya otomatik araç etiket üretemez, öneremez.
  `annotate.py` bu yüzden hiçbir öneri göstermez.
- **Yazılı onam olmadan kayıt yapmayın** (TCK 133). Ses dosyaları sadece kendi diskinizde
  kalır (`D:\ceng442\audio_PRIVATE`). Git'e eklemeyin, teslim etmeyin.
- Ödev "kodu kendiniz yazın" diyor. Bu depodaki kodun her satırını anlayın ve raporda
  açıklayabilecek durumda olun. Dersin yapay zekâ kullanım politikasını kontrol edin.
- `code/tests/` altındaki **sentetik veri yalnızca test içindir.** Asla `data/` klasörüne
  kopyalamayın.

## Kurulum (her şey D: sürücüsüne)

1. Bu depoyu bilgisayarınıza indirin (örneğin `D:\NLOPROJECT1`).
2. `setup_windows.bat` dosyasına çift tıklayın. Betik şunları yapar:
   - `D:\ceng442\python311` içine Python 3.11 kurar (sistem PATH'ine dokunmaz). Python 3.11
     zaten kuruluysa onu kullanır.
   - `D:\ceng442\venv` sanal ortamını oluşturur ve yalnızca izin verilen kütüphaneleri
     yükler (numpy, pandas, matplotlib, fastText). pip önbelleği de D:'de tutulur.
   - `D:\ceng442\{vectors, pool_raw, ft_work, whisper_models, audio_PRIVATE}` klasörlerini
     oluşturur.
   - Sentetik veriyle tüm hattı test eder ("SMOKE TEST PASSED" görmelisiniz).
3. İsteğe bağlı eklemeler (PowerShell'de):
   ```
   setup_windows.bat -WithWhisper -DownloadVectors -DownloadSubtitles
   ```
   - `-WithWhisper`: çevrimdışı konuşma tanıma (faster-whisper). Taslak transkript içindir.
   - `-DownloadVectors`: Facebook'un hazır Türkçe fastText vektörleri (`cc.tr.300.bin`,
     yaklaşık 7 GB, yüklemek için 8 GB+ RAM gerekir).
   - `-DownloadSubtitles`: etiketsiz havuz için OpenSubtitles Türkçe, ilk 3 milyon satır.

Ortamı açmak için:

```
D:\ceng442\venv\Scripts\activate
cd code
```

## Transkripsiyon (Whisper) ve YouTube

Ayrıntılar `docs/transkripsiyon_rehberi.md` dosyasında. Kısaca:

1. `setup_windows.bat -WithWhisper` ile çevrimdışı Whisper, yt-dlp ve deno D: sürücüsüne kurulur.
2. Ses kaydını taslağa çevirin. Çıktı bir taslak CSV ve bir **kontrol sayfası** (HTML) olur:
   ```
   python tools\transcribe_offline.py <kayıt> --dialogue-id D01 --speakers 2 --roles friend friend
   ```
3. YouTube röportajı için sesi indirin. Kaynak satırı da hazırlanır:
   ```
   python tools\youtube_to_turns.py <link> --dialogue-id D05 --start 0:00 --end 10:00
   ```
4. Kontrol sayfasında her satırı dinleyerek düzeltin. Kısa tepkiler ve
   [laughs]/[pause]/[overlap]/[unclear] işaretleri düğmelerle eklenir. Bitince
   **CSV indir** deyin.
5. Kişisel dosyalarınızı oluşturup kontrol edin:
   ```
   python tools\member_files.py add/check/zip
   ```
   `zip` komutu data.zip ile aynı yapıyı üretir. Zülal birleştirme için `merge` kullanır.

Zülal'in data.zip dosyası için yapılan inceleme `docs/data_zip_inceleme.md` dosyasında.

## Adım adım iş planı (5 gün kaldı, hızlı plan)

| Gün | İş | Komut / dosya |
|---|---|---|
| 1 | Onam toplayın, kayıt yapın, WhatsApp sohbetlerini dışa aktarın | `docs/consent_tr.md`, `tools/whatsapp_to_turns.py` |
| 1–2 | Kayıtları yazıya dökün: Whisper taslağı + **dinleyerek düzeltme** + anonimleştirme | `tools/transcribe_offline.py` |
| 2 | `data/dialogues.csv`, `turns.csv`, `consent_log.csv` dosyalarını doldurun ve kontrol edin | `python -m a1.validate` |
| 2 | Rehber v1'i kendi örneklerinizle tamamlayın, PDF'e çevirin | `docs/guideline_v1.md` |
| 2 | Etiketleme görevlerini dağıtın | `python -m a1.assign --members ...` |
| 2–3 | Pilot (herkes aynı 50 turn) → toplantı → rehber v2 | `python -m a1.annotate --task pilot` |
| 3–4 | Ortak 100 turn ve çift etiketleme (kimse kendi topladığı diyaloğu etiketlemez) | `python -m a1.annotate` |
| 4 | Etiketleri birleştirin, anlaşmazlıkları 3. kişiyle çözün | `python -m a1.merge_labels` (iki kez) |
| 4 | Split'i bir kez sabitleyin ve tüm modelleri çalıştırın | `python -m a1.split`, `python -m a1.run_all ...` |
| 5 | 20 hatayı elle kategorize edin, raporu yazın, zip'i hazırlayın | `docs/report_template.md`, `tools/make_submission.py` |

Komutların tam listesi `code/README.md` dosyasında.

## Klasörler

```
data/          dialogues.csv, turns.csv, consent_log.csv (şu an yalnızca başlık satırları)
annotation/    a1.assign'ın ürettiği etiketleme sayfaları (sonradan oluşur)
results/       raporda kullanılacak tüm tablolar (.md) ve kesin değerler (.json)
docs/          rehber v1, v2 değişiklik şablonu, onam metni, rapor şablonu
code/          tüm kaynak kod, araçlar, testler ve README.md (yeniden üretim komutları)
```

## Teslim

```
python tools/make_submission.py --group NN --consent D:\ceng442\consent_PRIVATE
```

Bu komut eksik dosya, gold etiketi ya da split olup olmadığını kontrol eder. Sonra
`ceng442_a1_groupNN.zip` dosyasını (report.pdf, guideline_v1.pdf, guideline_v2.pdf, data/,
code/) ve ayrı onam zip'ini oluşturur.
