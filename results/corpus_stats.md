# Corpus statistics (Part 1)

```
[OK] every turn's dialogue is in dialogues.csv (unknown: [])
[OK] every dialogue has turns
[FAIL] D01: 4 turns (must be 20-150)
[WARN] D01: 1 consecutive turns by the same speaker (merge in chats?)
[FAIL] member Fatih: 4 turns, 1 dialogues (need >=300, >=5)
[FAIL] member Zülal: 188 turns, 3 dialogues (need >=300, >=5)
[FAIL] 2 collectors (group size 3 or 4)
[OK] at least 3 dialogue types used
[OK] type face_to_face: 48.4% of turns (max 50%)
[OK] type interview: 25.0% of turns (max 50%)
[OK] type messaging: 26.6% of turns (max 50%)
[OK] consent logged for every speaker (missing: [])
[WARN] 11 possible unredacted names/places (check by hand), e.g. D13#34:Leyla'nın, D15#1:Devletleri'ndeyiz, D15#1:Arlington'dayız, D15#5:Ligi'ndeyiz, D15#8:Antalya'da, D15#19:Galatasaray'la, D15#21:Galatasaray'la, D15#21:Galatasaray'da
```

| metric | value |
|---|---|
| dialogues | 4 |
| turns | 192 |
| members | 2 |
| natural spoken turns | 4 (2.1%) |
| estimated bonus | 0.4 / 10 |

| type | turns | share |
|---|---|---|
| face_to_face | 93 | 48.4% |
| phone | 0 | 0.0% |
| interview | 48 | 25.0% |
| messaging | 51 | 26.6% |

| setting | turns |
|---|---|
| natural | 55 |
| elicited | 89 |
| staged | 0 |
| published | 48 |

| member | dialogues | turns |
|---|---|---|
| Fatih | 1 | 4 |
| Zülal | 3 | 188 |

Dialogue length: min 4, median 51, max 89 turns.
