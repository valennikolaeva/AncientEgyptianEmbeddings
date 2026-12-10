The Egyptians believed the most significant thing you could do in your life was die.

# Ancient Egyptian Contextual Embeddings 𓇓𓏏𓈖𓇋𓇋𓀭

Can modern language models tell the different meanings of an Ancient Egyptian word apart, and can they see how word meanings change over three thousand years?

This repository holds the code, results and figures for a master's research project at ITMO (AI Talent Hub). It uses the *Thesaurus Linguae Aegyptiae* (TLA): about 100k lemmatised Egyptian sentences, each with a German translation, from the Old Kingdom up to the Roman period.

**Author:** Valentina Nikolaeva · **Supervisor:** Innokenty Humonen

> **Status (December 2026).** The word-sense experiments (RQ1–RQ3) are finished. The diachrony experiments (RQ4) have first results. Retrieval (RQ5) has not started yet.
> The [year-1 results](#history-and-corrections) (word2vec vs. LaBSE on Old Kingdom texts) and the SONAR stage are kept, but some of their claims did not hold up on the larger benchmark. See [History and corrections](#history-and-corrections).

---

## Contents

- [The idea in one minute](#the-idea-in-one-minute)
- [Research questions and answers](#research-questions-and-answers)
- [How we evaluate](#how-we-evaluate)
- [Main results](#main-results)
- [Meaning change over time (RQ4)](#meaning-change-over-time-rq4)
- [Interactive maps](#interactive-maps)
- [Repository structure](#repository-structure)
- [Notebooks](#notebooks)
- [Data](#data)
- [Running the notebooks](#running-the-notebooks)
- [History and corrections](#history-and-corrections)
- [Limitations](#limitations)
- [Next steps](#next-steps)
- [Data licence and citation](#data-licence-and-citation)

---

## The idea in one minute

Many Egyptian words have several meanings. For example, *wꜥ* can be the numeral "one", the noun "the sole one", or (in Late Egyptian) the indefinite article "a". In the TLA, Egyptologists have already marked which meaning is used in each sentence: every meaning has its own **lemma ID**. That gives us an answer key.

For each use of a word, a model produces a vector. A good model puts uses of the **same** meaning close together and uses of **different** meanings further apart. We measure how often this is true for 459 polysemous words. The model never sees the meaning labels when it builds the vectors. It sees only the sentence, and the word itself is hidden by `[MASK]`, so the model has to judge from the context alone.

We compare three families of models:

| family | idea | models |
|---|---|---|
| **static baselines** | one vector per word, or a bag of words | TF-IDF, word2vec |
| **cross-lingual transfer** | learn Egyptian through its German translations (sentence embeddings) | LaBSE, SONAR, Qwen3-Embedding |
| **masked language models** | learn Egyptian from Egyptian text itself (masked-word prediction), then take the vector at the `[MASK]` position | mBERT (+MLM on TLA), a small BERT trained **from scratch** on TLA only |

On top of the masked language models, we optionally add **triplet training on senses**. Two uses of a word with the same meaning are pulled together, and a use with a different meaning is pushed away. This training uses one set of words, and the evaluation uses words that were never in it.

---

## Research questions and answers

| | question | short answer |
|---|---|---|
| **RQ1–RQ2** | Do contextual embeddings separate TLA senses better than static baselines? Does supervision on senses (triplets) carry over to words that were never in training? | **Yes, but only the masked language models.** The `[MASK]` vector of a BERT trained on Egyptian text beats word2vec. Models that learnt Egyptian through German sentence translations (LaBSE, SONAR, Qwen) do not. Triplets add a small but consistent gain on unseen words (+0.013 to +0.018 AUC, p < 0.001). |
| **RQ3** | Does pre-training on living languages help a dead language, or is a model trained from scratch on TLA enough? | **A small BERT trained from scratch on TLA alone (6 layers, 512 hidden) is at least as good as mBERT.** Over 2 pre-training seeds: +0.021 AUC (p = 0.005) and +0.060 ARI (p = 0.0003) over mBERT + MLM. With triplets it reaches the best score, AUC 0.689. Against mBERT + triplets the difference is not significant (p = 0.09), and mBERT's learning rate was not tuned. |
| **RQ4** | Can the embeddings see known changes of meaning over time, without false alarms on stable words? | **Partly.** The clearest case is *wꜥ*: the indefinite article and the numeral are well separated in the XIX dynasty, but much less in the XX. For *pr-ꜥꜣ* ("Great House" → "Pharaoh"), the change is already encoded in how TLA lemmatises the word (palace titles vs. a standalone word). *jtn* (disc / Aton) is confounded with text genre. False alarms on control words: 0–8 %. |
| **RQ5** | Semantic search over the TLA | not started |

---

## How we evaluate

- **Words.** We take 459 polysemous lemmas: spellings that TLA maps to two or more lemma IDs, each with enough examples. Together they give 131,802 contexts.
- **Splits by word, not by sentence.** Models that get sense supervision are trained on one set of words and tested on others.
  - For mBERT and the scratch BERT, 277 words are used to train triplets.
  - 30 words are a development set, used to choose epochs and learning rates.
  - SONAR and Qwen were trained on their own word lists.
  - **Headline numbers are on the words that no model saw during sense training**: 96 words, or 93 after removing 3 proper names.
- **Vector.** The model's last layer at the `[MASK]` position of the target word. For sentence models (LaBSE, SONAR, Qwen), the vector is the sentence with the target word removed.
- **Metrics per word, then averaged over words.**
  - **AUC**: the probability that two uses with the same meaning are closer (by cosine) than two uses with different meanings. 0.5 means chance, 1.0 means perfect.
  - **ARI**: agreement between KMeans clusters (k = number of meanings) and the TLA labels.
  - **% significant**: share of words where AUC beats a label-permutation test.
- **Statistics.** Models are compared word by word with the Wilcoxon signed-rank test.

---

## Main results

### All model families, 96 unseen words ([`compare_models`](notebooks/06_benchmark/compare_models.ipynb))

| model | AUC (mean) | ARI (median) | words with significant separation |
|---|---:|---:|---:|
| TF-IDF (bag of words) | 0.594 | 0.036 | 75 % |
| word2vec (trained on all of TLA) | 0.630 | 0.124 | 78 % |
| LaBSE base → contrastive EGY↔DEU | 0.574 → 0.595 | 0.040 → 0.049 | 61 → 76 % |
| SONAR base → contrastive → curriculum triplets | 0.567 → 0.598 → 0.620 | 0.021 → 0.051 → 0.078 | 59 → 77 → 75 % |
| Qwen3-Embedding base → contrastive → triplets (LoRA) | 0.571 → 0.595 → 0.616 | 0.025 → 0.062 → 0.089 | 59 → 72 → 79 % |
| mBERT base | 0.567 | 0.037 | 60 % |
| **mBERT + MLM on TLA** | **0.655** | **0.134** | **88 %** |

Learning Egyptian through German translations helps each sentence model compared with its base version, but none of them beats word2vec. Masked-word training on Egyptian text is the only approach that does: median +0.026 AUC per word, Wilcoxon p = 0.004.

### Masked language models, 93 unseen words ([`BERT_scratch_lr`](notebooks/08_bert_scratch/BERT_scratch_lr.ipynb))

| model | AUC (mean) | ARI (median) |
|---|---:|---:|
| word2vec | 0.626 | 0.122 |
| mBERT + MLM | 0.653 | 0.130 |
| mBERT + MLM, 6 more epochs of MLM (control) | 0.661 | 0.157 |
| mBERT + MLM + triplets (6 ep) | 0.680 | 0.159 |
| BERT from scratch (seed 42 / seed 2) | 0.674 / 0.675 | 0.181 |
| BERT from scratch, 6 more epochs of MLM, lr 2e-4 (control) | 0.676 | 0.171 |
| **BERT from scratch + triplets, lr 2e-4** | **0.689** | 0.181 |

- **Triplets vs. the same amount of plain MLM training:**
  - mBERT: +0.018 AUC (p < 0.001);
  - scratch BERT: +0.013 AUC (p < 0.001).
  - ARI gains are not significant.
- **Learning rate.** For the scratch model, it was chosen on the development words only: 2e-5, 5e-5, 1e-4, 2e-4 gave dev AUC 0.658 / 0.662 / 0.665 / 0.672. The best value is at the edge of the grid.
- **By word type**, the best model scores AUC 0.719 on homonyms (unrelated meanings) and 0.652 on words whose meanings share a root (e.g. verb / noun of the same root). The second kind is harder for every model.

---

## Meaning change over time (RQ4)

**Periods.** Each sentence is dated by the TLA date of its object. We use 12 periods: Old Kingdom, First Intermediate Period, Middle Kingdom, Second Intermediate Period, XVIII dynasty, Amarna, XIX, XX, XXI, XXII–XXV, Late Period, Graeco-Roman.

The date belongs to the **copy**, not to the original text. A Middle Kingdom composition copied on a XIX-dynasty ostracon counts as XIX dynasty.

**Method** ([`diachrony_v3`](notebooks/09_diachrony/diachrony_v3.ipynb)):
- **Shift between periods.** For each pair of neighbouring periods, we compare the average vector of a word in period A and in period B. We use 10 random examples per period and 200 repetitions, and subtract the noise between two halves of the same period.
- **Background percentile.** The shift is ranked among ~500 ordinary frequent lemmas over the same two periods.
- **Controls.** We also compute the percentile among function words only and within a single genre, and measure the false-alarm rate on words whose meaning is known to be stable.

**Findings**

| word | what we see |
|---|---|
| ***wꜥ*** — article vs. numeral "one" | Within the XIX dynasty, the Egyptian-trained models separate the article from the numeral with AUC 0.79–0.84. In the XX dynasty, only 0.61–0.65. For all Egyptian-trained models, both periods are significant in a permutation test. mBERT without Egyptian training stays at chance (0.535). This is the clearest result. |
| ***pꜣ*** — "this" vs. definite article | The largest shift comes at Amarna → XIX dynasty. In the Second Intermediate Period, the two uses sit in almost the same contexts (cosine 0.72, ~100th percentile). |
| ***pr-ꜥꜣ*** — "Great House" → "Pharaoh" | The early meaning lives inside compound **title lemmas**. Old Kingdom: 547 uses inside titles, 2 standalone. XIX dynasty: 26 / 177. Late Period: 0 / 121. So the change is visible in the lemmatisation itself. |
| ***jtn*** — disc vs. the god Aton | The shift goes together with a change in the kinds of texts the word appears in. It cannot be separated from genre. Across all words, shift percentile and genre change correlate at 0.32–0.37. |

**Trajectories of *nswt* and *pr-ꜥꜣ*** ([`trajectories`](notebooks/09_diachrony/trajectories.ipynb), [figures](reports/diachrony)):
- **No convergence.** Once *pr-ꜥꜣ* appears as a standalone word (XIX dynasty), the cosine between the two words' average vectors stays at about 0.45 (XIX, XX) and then 0.37 (Graeco-Roman). The two meanings do **not** converge over time.
- **But the relation is lopsided.** Among 300 ordinary words, *nswt* is one of the closest to *pr-ꜥꜣ* (97th–99th percentile). Seen from *nswt*, *pr-ꜥꜣ* is only at the 65th–71st percentile.
- **Interpretation.** *Pr-ꜥꜣ* is used in royal contexts from the moment it becomes a word, but it does not become a synonym of *nswt*.

---

## Interactive maps

The HTML pages are self-contained and work offline. GitHub Pages serves them directly:

| map | what it shows |
|---|---|
| [**Map of Ancient Egyptian**](https://valennikolaeva.github.io/AncientEgyptianEmbeddings/reports/maps/egypt_map.html) | up to 6,000 most frequent lemmas embedded by the best model (BERT from scratch + triplets). Search, colour by semantic cluster / typical period / frequency. Click a word to see its 12 nearest neighbours, frequency by period, and example sentences with German translations. |
| [**How models separate the senses of one word**](https://valennikolaeva.github.io/AncientEgyptianEmbeddings/reports/maps/sense_compare.html) | Three maps side by side (word2vec, mBERT without Egyptian, best model) for each polysemous word. One dot is one use, coloured by TLA sense. Clicking a sentence highlights it on all three maps. |
| [Sense maps of single words](reports/maps) | `senses_*.html`: all uses of *jtn*, *wꜥ*, *pꜣ* … coloured by sense or by period |
| [Year 1: word2vec models](https://valennikolaeva.github.io/AncientEgyptianEmbeddings/reports/all_models_comparison.html) | the original static-embedding maps (Old Kingdom) |

---

## Repository structure

```
├── data/
│   ├── README.md                  # sources, processing, statistics
│   └── processed/                 # year-1 corpora (Old Kingdom) and parallel pairs
├── notebooks/
│   ├── 01–04_*.ipynb              # year 1: data, word2vec, WSI baseline, tokenizer + LaBSE
│   ├── 05_cross_lingual/          # LaBSE, SONAR, Qwen3-Embedding trained via German translations
│   ├── 06_benchmark/              # the 459-word benchmark, sanity checks, results by word type
│   ├── 07_mlm/                    # mBERT + MLM, triplet training, controls, seeds
│   ├── 08_bert_scratch/           # BERT from scratch (RQ3): seeds, learning rate
│   ├── 09_diachrony/              # meaning change over time (RQ4), trajectories
│   └── 10_maps/                   # interactive maps
├── reports/
│   ├── maps/                      # interactive HTML maps (this stage)
│   ├── diachrony/                 # trajectory and closeness figures
│   ├── results/                   # result tables (.xlsx)
│   └── …                          # year-1 and SONAR-stage reports and maps
└── project_description.md         # project description from the SONAR stage (in Russian)
```

Trained models (`outputs/` on the training machine, several GB) are not stored in the repository.

---

## Notebooks

All notebooks keep their outputs, so the results can be read on GitHub without running anything. Each notebook opens with a short description of what it does and why. A full guide is in [`notebooks/README.md`](notebooks/README.md).

| folder | notebook | in short |
|---|---|---|
| year 1 | `01_data_preparation` … `04_tokenizer_and_LaBSE` | corpus preparation, word2vec, LaBSE on Old Kingdom texts |
| `05_cross_lingual` | `LaBSE_reproducible`, `SONAR_reproducible`, `Qwen_egyptian` | contrastive EGY↔DEU training, then triplets / curriculum; Qwen with an honest word-level split |
| `06_benchmark` | `compare_models` | all models on the same 459 words and the same metrics: **the main table** |
| | `check_wsi` | sanity checks: shuffled labels give AUC 0.5; reproduces the year-1 numbers; vector of the word vs. context without the word |
| | `results_clean` | removes proper names; results by word type (one root / homonyms / mixed) |
| `07_mlm` | `MLM_BERT_egyptian` | extends mBERT's vocabulary with Egyptian lemmas and trains it with MLM on all of TLA |
| | `MLM_triplet`, `MLM_triplet_6ep` | mBERT + MLM + sense triplets |
| | `MLM_control_mlm_only`, `MLM_control_6ep` | control: the same number of steps with MLM only |
| | `MLM_seeds_T`, `MLM_seeds_control` | repeats with other training seeds |
| `08_bert_scratch` | `BERT_scratch` | own WordPiece tokenizer and a 6-layer BERT trained only on TLA; + triplets |
| | `BERT_scratch_seed2` | second pre-training seed |
| | `BERT_scratch_lr` | learning-rate selection on development words; MLM-only control |
| `09_diachrony` | `diachrony_v2`, `diachrony_v3` | shifts of *pr-ꜥꜣ*, *jtn*, *pꜣ*, *wꜥ* … against noise, background, function words and genre |
| | `trajectories` | period-by-period trajectories of two words, with closeness and background percentile in the full space |
| `10_maps` | `egypt_map` | the interactive map of up to 6,000 lemmas |
| | `sense_compare` | side-by-side sense maps for word2vec / mBERT / best model, with AUC per word |

---

## Data

The source is the **Thesaurus Linguae Aegyptiae** (Berlin-Brandenburg Academy of Sciences and Humanities): 101,785 lemmatised sentences with German translations and object metadata (date, object type, find spot). See [`data/README.md`](data/README.md).

The notebooks from `05_` onwards read two files that are **not** in the repository because of their size:

| file | content |
|---|---|
| `data/pairs_df.csv` (~260 MB) | one row per TLA sentence: lemmas, lemma IDs, translation, object metadata |
| `data/aaew_ths.json` | TLA metadata thesaurus: maps date IDs to period names |

Sentences per period: Old Kingdom 28,918 · FIP 842 · Middle Kingdom 6,623 · SIP 3,424 · XVIII dyn. 15,321 · Amarna 1,076 · XIX 10,232 · XX 7,001 · XXI 2,020 · XXII–XXV 634 · Late Period 4,176 · Graeco-Roman 8,673. Another 613 sentences are dated only to "New Kingdom" or "Third Intermediate Period" and are left out of period comparisons.

---

## Running the notebooks

- **Hardware.** The experiments ran on A100 80 GB GPUs. Most notebooks have a cell near the top that selects the GPU (`GPU_ID`).
- **Environment.** Python 3.11, `torch` 2.9, `transformers` 4.57, plus `scikit-learn`, `scipy`, `pandas`, `matplotlib`, `tqdm`.
  - Some notebooks also need `peft` (Qwen), `sentence-transformers` (LaBSE), `sonar-space` with `fairseq2` (SONAR), `gensim` (word2vec) or `umap-learn` (maps).
  - The first cell lists any missing packages.
- **Folder layout.** The notebooks expect this working folder:
  ```
  ~/work/egypt/
  ├── data/        # pairs_df.csv, aaew_ths.json
  └── outputs/     # models and results are written here (mlm/, check/, map/, diachrony_v3/ …)
  ```
  Most notebooks find it automatically. If one cannot find `data/`, run `%cd ~/work/egypt` in the first cell.
- **Order.** Later notebooks load models trained by earlier ones:
  - `MLM_BERT_egyptian` → `MLM_triplet*`;
  - `BERT_scratch` → `BERT_scratch_*`;
  - any trained model → `compare_models`, `diachrony_*`, maps.
- **Caching.** Every long step caches its result, so a notebook can be re-run after an interruption.

---

## History and corrections

The project went through three stages. Later stages re-checked earlier claims on a larger and stricter benchmark.

1. **Year 1 (January 2026): word2vec vs. LaBSE on Old Kingdom texts.** LaBSE fine-tuned on Egyptian–German pairs reached Recall@1 71.3 % / Recall@5 90.3 % for finding the right German translation. Its word-sense results were measured on only a handful of words.
   - On the 459-word benchmark, the same kind of model (LaBSE contrastive) is at the level of TF-IDF (AUC 0.595 vs 0.594) and below word2vec.
   - `check_wsi` reproduces the year-1 numbers and checks how much of them came from spelling variants rather than context.
2. **SONAR stage (February–March 2026): cross-lingual transfer with SONAR and Qwen** ([`project_description.md`](project_description.md)).
   - The curriculum triplets do help SONAR (AUC 0.567 → 0.620 on unseen words), but they do not beat word2vec.
   - **The claim "cosine between *nswt* and *pr-ꜥꜣ* is > 0.94 in every period" is not informative.** Base SONAR, which has never seen Egyptian, gives 0.999 for the same comparison. Average sentence vectors in this space are almost identical for any pair of words. The trajectory analysis above replaces it.
3. **Current stage (2026): masked language models, BERT from scratch, diachrony, maps.**

---

## Limitations

- **Sense labels are TLA lemma IDs.** They mark dictionary entries, not every shade of meaning. Some "senses" are separate words that happen to be spelled the same.
- **Dates belong to the copy of a text, not to its composition.** Text genre changes together with period. The diachrony notebooks control for genre, but cannot remove it completely.
- **Some periods are small:** FIP 842, Amarna 1,076, XXII–XXV 634 sentences. Results for them are less reliable.
- **Pre-training is seed-dependent.** The scratch BERT has two pre-training seeds. The triplet runs on top of it have one seed.
- **mBERT's learning rate was not tuned.** The scratch model's was. The comparison is therefore slightly in favour of the scratch model.

## Next steps

- **RQ5:** semantic search over TLA ("find passages that mean the same thing").
- **Close the open questions in RQ3:**
  - tune the learning rate for mBERT + triplets;
  - try a learning rate above 2e-4 for the scratch model;
  - run more seeds for the triplet runs.
- **RQ4:**
  - a summary table per model;
  - *pr-ꜥꜣ* trajectories that include the title lemmas;
  - more permutations for the *wꜥ* test.

---

## Data licence and citation

The TLA raw data are published by the Berlin-Brandenburg Academy of Sciences and Humanities under an open licence, usually **CC BY-SA 4.0** ([data publications](https://aaew.bbaw.de/daten-veroeffentlichungen)). The maps and reports in this repository contain TLA sentences and translations and are shared under the same terms.

When using the data, please cite the Thesaurus Linguae Aegyptiae (<https://thesaurus-linguae-aegyptiae.de>) and the specific corpus version.
