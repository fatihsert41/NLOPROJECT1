# Ses kaydı ve YouTube'dan turns.csv'ye: adım adım rehber (D: sürücüsü)

Bu rehber grup planındaki 3.4 ve 3.5 bölümlerine göre hazırlandı. Çıkan dosyalar Zülal'in
`data.zip` dosyasıyla aynı biçimde olur: `data/turns.csv`, `data/dialogues.csv`,
`data/consent_log.csv`.

> **Kurallar.** Whisper **yalnızca kendi bilgisayarınızda** çalışır. Ses kaydını online bir
> servise yüklemek yasaktır. Whisper'ın çıktısı sadece **taslaktır**. Her satırı sesi
> dinleyerek düzeltmek zorunludur. LLM ile metin tamamlatmak yasaktır.
> Ses dosyaları `D:\ceng442\audio_PRIVATE\` klasöründe kalır. Gruba atılmaz, git'e eklenmez.

## 0. Kurulum (bir kez, 10–15 dk)

```
setup_windows.bat -WithWhisper
D:\ceng442\venv\Scripts\activate
cd D:\NLOPROJECT1\code
```

Bu komut faster-whisper, yt-dlp ve deno'yu D: sürücüsüne kurar. Whisper modeli ilk
çalıştırmada `D:\ceng442\whisper_models` klasörüne iner (`large-v3-turbo`, yaklaşık 1,6 GB).

## 1. Kendi kayıtlarınız (yüz yüze ve telefon)

Kayıtları `D:\ceng442\audio_PRIVATE\` klasörüne koyun. `.m4a`, `.mp4`, `.mp3` ve `.wav`
dosyalarının hepsi olur. Sonra her kayıt için şunu çalıştırın:

```
python tools\transcribe_offline.py D:\ceng442\audio_PRIVATE\Yeni_Kayit_3.m4a --dialogue-id D01 --speakers 2 --roles friend friend
```

| Seçenek | Ne işe yarar |
|---|---|
| `--speakers N` | Konuşmacı sayısı. Konuşmacı tahmini için gerekli. |
| `--roles ...` | S1, S2… sırasıyla roller: `mother daughter`, `friend friend`, `father son` gibi (küçük harf, İngilizce). |
| `--start 1:30 --end 9:00` | Uzun kayıttan tek bir kesintisiz parça alır. Bir diyalog 20–150 tur olmalı; ~150'yi geçerse kısaltın. |
| `--model large-v3` | Daha doğru ama CPU'da yavaş. Varsayılan `large-v3-turbo`. Çok yavaşsa `medium`. |

Süre: CPU'da `large-v3-turbo` ile 10 dakikalık kayıt yaklaşık 5–15 dakika sürer. NVIDIA
ekran kartı varsa çok daha hızlıdır.

**Çıktılar** `D:\ceng442\drafts\` klasörüne yazılır:

- `D01_draft.csv`: taslak.
- `D01_review.html`: **kontrol sayfası**. Chrome veya Edge ile açın. Ses dosyası kendiliğinden
  yüklenmezse sayfanın üstündeki "Ses dosyası" düğmesiyle seçin.

## 2. Kontrol sayfasında düzeltme (en önemli kısım)

Her satırda şunları yapın:

1. **▶** ile turu dinleyin (`Ctrl+Enter`). Metni söylendiği gibi düzeltin: ağız, argo ve
   dolgu sözcükleri (ee, ıı) kalsın.
2. **Konuşmacıyı** (S1/S2) kontrol edin. Tahmin sesin tınısından yapıldı ve yanlış olabilir.
3. Eksik işaretleri ekleyin. Önem sırasıyla:
   - **Kısa tepkiler** ("hı hı", "evet", "aynen"): **+ tepki** düğmesi altına **ayrı tur**
     olarak ekler. Whisper bunları sık atlar, bu yüzden en çok buraya dikkat edin.
   - **[laughs]**: gülme (kısayol `Ctrl+Shift+L`).
   - **[unclear]**: anlaşılmayan kelime. Tahmin yazmaktan iyidir. Turuncu "düşük güven"
     kelimelerine özellikle bakın.
   - **[pause]**: 2 saniyeden uzun sessizlik. Taslak bunların çoğunu kendisi ekler.
   - **[overlap]**: biri konuşurken araya giren tur. Düğme turun başına ekler.
   - **[NAME] / [PLACE] / [NUMBER]**: isim, yer, okul, iş yeri, numara.
4. Gerekirse **böl** (imleç yerinden ikiye ayırır), **↑ birleştir** ve **sil** düğmelerini
   kullanın.
5. **kontrol edildi** kutusunu işaretleyin.

"Kontrol" kutusu turlar 20–150 arasında mı, kaç işaret ve kaç kısa tepki var, büyük harfli
kelimeler (isim olabilir) ve aynı konuşmacının arka arkaya turları gibi uyarıları canlı
gösterir. Çalışmanız tarayıcıda otomatik saklanır. Yine de arada **Yedek (JSON)** alın.
Bitince **CSV indir** deyin; `D01.csv` dosyası iner.

Sağlık, din, siyaset ve özel hayatla ilgili kısımları **sil** ile çıkarın. Gerekirse
`--start/--end` ile başka bir kesit seçin.

## 3. YouTube röportajı (D05, interview / published)

```
python tools\youtube_to_turns.py "https://www.youtube.com/watch?v=O0tTa7GMq1o" --dialogue-id D05 --topic "<konu>" --collected-by Fatih --info-only
```

`--info-only` yalnızca sesi indirir ve videonun süresini, kanalını, başlığını ve tarihini
yazar. Kısa soru-cevaplı bir bölüm seçip asıl komutu çalıştırın:

```
python tools\youtube_to_turns.py "https://www.youtube.com/watch?v=O0tTa7GMq1o" --dialogue-id D05 --topic "<konu>" --collected-by Fatih --start 0:00 --end 10:00 --speakers 2
```

- Roller kendiliğinden `interviewer interviewee` olur. Üç veya daha fazla kişi varsa
  `--speakers 3` verin.
- `D05_dialogue_row.csv` dosyasında `source` alanı Zülal'in biçimiyle hazırdır:
  `YouTube, <kanal>, <başlık>, <tarih> (başlangıç-bitiş), https://youtu.be/...`
- Ünlü olmayan kişilerin adlarını `[NAME]` yapın. Onam satırı gerekmez.
- Aynı video grupta iki kez kullanılamaz. Linki gruba yazın.

## 4. Dosyalarınıza ekleme, kontrol ve paket

Her düzeltilmiş diyalog için:

```
python tools\member_files.py add --name Fatih --csv "%USERPROFILE%\Downloads\D01.csv" --type face_to_face --setting natural --topic "akşam yemeği" --consent message --date 2026-12-02
python tools\member_files.py add --name Fatih --csv "%USERPROFILE%\Downloads\D03.csv" --type phone --setting natural --topic aile --consent message --date 2026-12-02
python tools\member_files.py add --name Fatih --csv "%USERPROFILE%\Downloads\D05.csv" --type interview --setting published --topic spor --source-from D:\ceng442\drafts\D05_dialogue_row.csv
```

WhatsApp kesiti (D04):

```
python tools\whatsapp_to_turns.py sohbet.txt --dialogue-id D04 --out D:\ceng442\drafts\D04.csv
```

Sonra yukarıdaki gibi `add --type messaging --setting natural --consent message ...` ile
ekleyin.

Ardından kontrol edip paketleyin:

```
python tools\member_files.py check --name Fatih
python tools\member_files.py zip --name Fatih
```

`check` komutu plandaki 4. bölümün kontrol listesini yazdırır: 5 diyalog, en az 300 tur,
20–150 tur/diyalog, ID aralığı, onam satırları, işaret sayıları, kısa tepkiler, olası
isimler. `zip` komutu `D:\ceng442\teslim\data_Fatih.zip` dosyasını data.zip ile aynı yapıda
oluşturur. Ayrı ayrı dosya istenirse `turns_Fatih.csv`, `dialogues_Fatih.csv` ve
`consent_log_Fatih.csv` aynı klasördedir.

**Zülal için birleştirme:** Herkesin dosyalarını ya da zip'lerini bir klasöre koyun ve
şunu çalıştırın:

```
python tools\member_files.py merge --dir D:\ceng442\teslim --out ..\data
```

Bu komut ID çakışmalarını, 20–150 sınırını, kişi başı en az 300 turu, %50 tür sınırını,
bonus oranını ve onam eksiklerini raporlar.

## 5. Raporda yazılacak

"Transkripsiyon taslağı faster-whisper (`large-v3-turbo`) ile tamamen yerel olarak
çıkarıldı. Konuşmacı ayrımı MFCC ve perde (pitch) kümelemesiyle tahmin edildi. Her satır
kayıt dinlenerek elle düzeltildi; kısa tepkiler ve işaretler elle eklendi."
