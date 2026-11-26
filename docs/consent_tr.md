# Onam metni (Türkçe çeviri) ve kayıt şablonları

> Bu dosya yalnızca metni içerir. İmzalı formları ve ekran görüntülerini **depoya koymayın**.
> Onları `D:\ceng442\consent_PRIVATE\` altında saklayın ve `ceng442_a1_groupNN_consent.zip`
> olarak ayrıca teslim edin.

## Onam metni

> Bu konuşma, Ankara Yıldırım Beyazıt Üniversitesi'ndeki CENG442 Doğal Dil İşleme dersinin bir
> ödevi için kaydedilecektir. Kayıt, isimler ve diğer kimlik belirleyici bilgiler çıkarılarak
> yazıya dökülecektir. Anonimleştirilmiş metin, dersin öğretim üyesi Dr. Yusuf Evren Aykaç
> tarafından akademik araştırma ve yayınlarda da kullanılabilir. Ses kaydı paylaşılmayacak ve
> notlandırmadan sonra silinecektir. Katılım gönüllüdür: kaydı istediğiniz zaman durdurabilir,
> ödev teslim edilmeden önce söylediklerinizin çıkarılmasını isteyebilirsiniz. Katılmayı kabul
> ediyor musunuz?

## A) İmzalı form (yüz yüze ve telefon kayıtları)

| Diyalog | Konuşmacı kodu | Ad Soyad | 18 yaşından büyüğüm (✓) | Kabul ediyorum (✓) | Tarih | İmza |
|---|---|---|---|---|---|---|
| D__ | S1 | | | | | |
| D__ | S2 | | | | | |

## B) Mesajla onam (WhatsApp / Telegram)

Yukarıdaki metni gruba ya da kişiye gönderin. Her katılımcı **yazılı olarak** "Kabul ediyorum"
yanıtını versin. Bu yanıtların ekran görüntüsünü alın. Kabul etmeyen biri varsa o sohbeti
kullanmayın.

## `data/consent_log.csv` satırları

```
dialogue_id,speaker,method,date
D07,S1,form,2026-11-15
D07,S2,form,2026-11-15
D12,S1,message,2026-11-16
```

`method` yalnızca `form` ya da `message` olabilir. `published` (yayımlanmış) diyaloglar için
onam satırı gerekmez. `python -m a1.validate` eksik satırları listeler.

## Hatırlatma (TCK 133 ve ödev kuralları)

- Herkes 18 yaşından büyük olmalı ve **kayıttan önce** yazılı onam vermeli.
- Onam vermemiş biri konuşmaya katılırsa kaydı durdurun ya da o bölümü yazıya dökmeyin.
- Sağlık, din, siyasi görüş ve özel hayatla ilgili bölümleri dışarıda bırakın.
- İsimleri `[NAME]`, yerleri, iş yerlerini ve okulları `[PLACE]`, numaraları `[NUMBER]` ile
  değiştirin.
- Ses dosyaları yalnızca kendi cihazınızda kalsın. Notlar açıklandıktan sonra silin.
