# data.zip incelemesi (Zülal: D13–D15)

`python -m a1.validate` ve elle okuma sonuçları. Mehmet'in anonimleştirme kontrolüne de
girdi olarak kullanılabilir.

## Biçim

Biçim plan 3.5 ile birebir uyuyor. Sütunlar doğru, UTF-8, `turn_id` 1'den başlıyor,
`source` alanında kanal, başlık, tarih, kesit ve link var. Diğer üyeler de **tam olarak bu
biçimi** kullanmalı. `tools/member_files.py zip` aynı yapıyı üretir.

## Sayılar

| Diyalog | Tür / ortam | Tur | Not |
|---|---|---|---|
| D13 | face_to_face / elicited | 89 | Bonusa sayılmaz (yalnız `natural` sayılır). |
| D14 | messaging / natural | 51 | |
| D15 | interview / published | 48 | |
| **Toplam** | | **188** | Kişi başı en az 300 tur ve 5 diyalog gerekiyor. **D11 ve D12 (yüz yüze, natural) eksik.** |

## Düzeltilmesi önerilenler

1. **D13'te işaret ve kısa tepki çok az.** 89 turda hiç `[laughs]`, `[pause]`,
   `[unclear]` ya da "hı hı" yok. Metin düzeltilmiş yazı diline benziyor. Kaydı tekrar
   dinleyip kısa tepkileri ayrı tur olarak, gülmeleri de `[laughs]` olarak eklemek gerekir.
   Plan 3.4'e göre konuşma söylendiği gibi yazılmalı.
2. **D13'ün ortamı (setting).** Anne-kız sohbetinde soruları kız yönlendiriyorsa ("dün ne
   yaptın?") `elicited` doğru. Konuşma zaten olacaksa `natural` olur ve bonusa sayılır.
   Dürüst seçim Zülal'e kalmış. D11 ve D12'yi `natural` yapmak bonus için önemli.
3. **D14'te özel hayat.** 26–34. turlarda maddi sıkıntı, burs ve iş kaybı konuşuluyor.
   Plan 3.1/5'e göre özel hayatla ilgili kısımlar çıkarılmalı. Ya bu bölümü içermeyen
   başka bir kesit seçilmeli ya da konuşmacıya sorulmalı. Mehmet bunu kontrol etmeli.
4. **D15:**
   - "IIIII" dolgusu standart yazımla `ıı` olarak yazılmalı.
   - "Elif'e" milli oyuncu olduğu (kamuya mal olmuş kişi) için kalabilir.
   - Antrenör adları `[NAME]` yapılmış; bu tutarlı.
   - Validate'in "isim olabilir" uyarıları (Texas, Arlington, Antalya, Galatasaray, Leyla
     dizi karakteri) yayınlanmış içerik ve kamuya açık adlar olduğu için sorun değil.
5. **Roller:** `daughter`, `mother`, `friend`, `interviewer`, `interviewee`. Hepsi doğru
   biçimde.
