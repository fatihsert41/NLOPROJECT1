# CENG442 Assignment 1: Turkish Dialogue Sentiment Corpus

Group NN · «member names» · Fall 2026

> Template. Each «…» is filled from the files in `results/`, produced by
> `python -m a1.run_all` (see `code/README.md`). The report is at most 8 pages without
> appendices. Export it to `report.pdf`, for example with
> `pandoc report.md -o report.pdf --pdf-engine=xelatex -V mainfont="DejaVu Sans"`, or paste it
> into Word or Google Docs.

## 1. Corpus (Part 1) → `results/corpus_stats.md`

- Size: «N» dialogues, «N» turns; per member: «table». Types and settings: «table, no type
  above 50 %».
- Natural spoken share: «x %» → bonus «x» points.
- Collection: recording devices, consent procedure (form or message, `consent_log.csv`), and
  anonymisation (`[NAME]`, `[PLACE]`, `[NUMBER]`, plus passages left out).
- Transcription: marks used; speech recognition tool «faster-whisper medium, offline / none».
  Every line was corrected by listening to the audio.
- Unlabelled pool: «sources, lines, tokens» (printed by `tools/prepare_pool.py`).

## 2. Annotation and agreement (Part 2) → `results/agreement.md`

- Guideline v1 → pilot → v2: «Fleiss pilot κ», main changes (see `guideline_v2_changes.md`).
- Double annotation: pair rotation (`annotation/assignment.csv`); nobody labelled their own
  dialogues.
- Cohen's κ per pair «table», whole set «κ». Fleiss' κ on the 100-turn subset «κ».
- 3×3 confusion matrix and analysis: «where disagreement concentrates, e.g. neutral↔positive
  on politeness formulas and short replies».
- Adjudication: «n» turns (`gold_source = adjudication`), «n» by agreement.

## 3. n-gram models (Part 3) → `results/split.md`, `results/ngram.md`

- Split: seed 442, by dialogue, «train/dev/test turns», every type in train and test.
- Tokenizer: Turkish casing (I→ı, İ→i), apostrophe suffix split (`ankara 'da`),
  transcription marks as tokens, elongation (`çoook` → `çok <elong>`), emojis, fillers →
  `<filler>`, numbers → `<num>`, diacritics kept. Give the reason for each choice (see the
  `a1/tokenizer.py` docstring).
- Model A: chosen k «», unigram vs uni+bigram results.
- Model B: chosen k «», λ «», min count «». Perplexity 3×3 table and what it shows.
- OOV rate «x %» (tokens), «x %» (types); five inflection examples, picked by hand from the
  candidate list: «test word ← seen word».

## 4. fastText (Part 4) → `results/fasttext.md`

### 4.1 Research questions (≈ 1 page; rewrite in your own words)

**Q1. Character n-grams vs word2vec skip-gram.** word2vec skip-gram gives every word type one
independent vector and trains it to predict context words (with negative sampling).
Bojanowski et al. (2017) keep the same skip-gram objective but represent a word *w* as the
set G_w of its character n-grams (n = 3…6, with boundary symbols, e.g. `<gü`, `güz`, `üze`,
…, `el>`) plus the whole word `<güzel>`. The word vector is the sum of the n-gram vectors, and
the score of a (word, context) pair is s(w, c) = Σ_{g∈G_w} z_gᵀ v_c. N-grams are hashed into
a fixed number of buckets (2 M by default). Words that share n-grams, such as inflections of
one stem, therefore share parameters, while word2vec treats `güzel` and `güzeldi` as
unrelated symbols.

**Q2. Vectors for unseen words.** For an out-of-vocabulary word, fastText sums the vectors of
its character n-grams that were seen in training. word2vec has no vector at all for such a
word. In our data: «e.g. `güzelleşmiş` gets neighbours `güzel`, `güzelleşti` …» (table
"OOV test words").

**Q3. Why subwords matter for Turkish.** Turkish is agglutinative: one stem appears with many
suffix chains (`gel-, geldi, gelemedim, geliyormuşsun`), so most word forms are rare and the
OOV rate is high («x %» in our test set). Chat text adds missing diacritics (`cok`, `guzel`),
lengthening (`çoook`) and typos. Corpus examples: «…». Subword n-grams let these forms share
the stem's information, and the negative suffix `-me/-ma` («e.g. `beğenmedim`») is itself an
n-gram that carries sentiment.

**Q4. Supervised fastText and word n-grams.** Joulin et al. (2017) average the embeddings of
a text's words (and optionally of its word n-grams) into one hidden vector and feed it to a
linear classifier with softmax (hierarchical softmax for many classes). Everything is trained
with SGD and a linearly decaying learning rate, like CBOW with the label as the predicted
word. The model is a fast linear bag-of-words model. Averaging ignores word order, and
`wordNgrams=2` adds hashed bigram features that recover local order cheaply, e.g. `hiç
güzel`, `güzel değil`, `iyi değil`, where negation flips the sentiment of a positive word.

### 4.2 Models and analysis

- Model C (own / own without subwords / pretrained `cc.tr.300`): «table».
- Model D (unigram / bigram): chosen lr and epoch, «table».
- Nearest neighbours of 5 sentiment words and of 5 OOV test words: «tables».
- Subwords on vs off: «one paragraph: what subwords bought, both in neighbours and in Model C
  accuracy».

## 5. Evaluation and label quality (Part 5) → `results/evaluation.md`, `label_quality.md`, `error_analysis.md`

- Results table (majority baseline, A uni, A uni+bi, B, C own, C pretrained, D uni, D bi):
  «table + `results/figures/models.png`».
- Best model (by dev macro-F1): «» · per-type macro-F1: «table».
- Label-quality experiment: six runs, plus accuracy on agreed vs adjudicated test turns.
  «1–2 paragraphs on the value of double annotation».
- Error analysis: 20 errors, categories with counts, one example each.

## 6. Contribution statement

| member | collected | annotated | code / report |
|---|---|---|---|
| «M1» | «D01–D06» | «…» | «…» |

## Appendix

Guideline v1/v2 are submitted as separate PDFs. Include any extra tables here.
