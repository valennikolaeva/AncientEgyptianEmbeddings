# Research notebooks

The notebooks are grouped by research stage. Each one starts with a markdown cell that explains what it does and why, and each is saved with its outputs, so the results can be read without running anything.

Paths, hardware and run order are described in the [main README](../README.md#running-the-notebooks).

## Year 1: Old Kingdom, word2vec vs. LaBSE

| notebook | what it does |
|---|---|
| `01_data_preparation.ipynb` | cleans and normalises the TLA corpus, builds Egyptian–German sentence pairs |
| `02_word2vec_experiments.ipynb` | static baseline: word2vec on the Old Kingdom corpus |
| `03_wsi_word2vec.ipynb` | word-sense induction with word2vec: clustering, ARI / silhouette |
| `04_tokenizer_and_LaBSE.ipynb` | custom WordPiece tokenizer, LaBSE fine-tuned on Egyptian–German pairs, layer-11 vectors |

## `05_cross_lingual/`: learning Egyptian through German translations

| notebook | what it does |
|---|---|
| `LaBSE_reproducible.ipynb` | reproducible LaBSE fine-tuning on Egyptian–German pairs (Old Kingdom and all of TLA) |
| `SONAR_reproducible.ipynb` | SONAR in three stages, each starting from the previous one: **A**, contrastive EGY↔DEU on 91k pairs; **B**, triplets on 7 words with the target word masked; **C**, curriculum triplets (easy → medium negatives) with regularisation against collapse. Each result is printed next to the number from the original run. |
| `Qwen_egyptian.ipynb` | Qwen3-Embedding with LoRA, stages A (contrastive) and B (triplets). Words are split ~70 / 30 for an honest test on unseen words. |

## `06_benchmark/`: one benchmark for all models

| notebook | what it does |
|---|---|
| `compare_models.ipynb` | **The main comparison.** TF-IDF, word2vec, LaBSE, SONAR, mBERT and Qwen at every training stage, on the same 459 polysemous words (131,802 contexts) with the same metrics: AUC, triplet accuracy, 1-NN gain, ARI, permutation test, Wilcoxon against baselines. |
| `check_wsi.ipynb` | Sanity checks. Shuffled labels must give AUC ≈ 0.5. Reproduces the year-1 LaBSE table with the original code. Compares the vector *of the word itself* with the *context without the word*. |
| `results_clean.ipynb` | Removes 18 proper names. Splits results by word type: one root (verb / noun of the same root), homonyms, mixed, no translation. Needs no GPU. |

## `07_mlm/`: masked language models (mBERT)

| notebook | what it does |
|---|---|
| `MLM_BERT_egyptian.ipynb` | adds frequent Egyptian lemmas and transliteration characters to mBERT's vocabulary, trains with MLM on all of TLA (5 % held out), evaluates the `[MASK]` vector |
| `MLM_triplet.ipynb` | mBERT + MLM, then sense triplets (anchor / positive: same sense; negative: another sense of the same word) together with MLM; 277 training words, 30 dev words |
| `MLM_control_mlm_only.ipynb` | control: the same steps without the triplet loss, so any gain can be attributed to the triplets |
| `MLM_triplet_6ep.ipynb`, `MLM_control_6ep.ipynb` | the same pair with 6 epochs |
| `MLM_seeds_T.ipynb`, `MLM_seeds_control.ipynb` | repeats with other training seeds |

## `08_bert_scratch/`: does a dead language need living ones? (RQ3)

| notebook | what it does |
|---|---|
| `BERT_scratch.ipynb` | WordPiece tokenizer on TLA that keeps diacritics (ḥ stays ḥ); a 6-layer, 512-dim BERT trained with MLM **only on TLA**; then triplets and an MLM-only control |
| `BERT_scratch_seed2.ipynb` | the same model with a second pre-training seed; compares both seeds against mBERT + MLM |
| `BERT_scratch_lr.ipynb` | chooses the triplet learning rate (2e-5 … 2e-4) on development words only; MLM-only control at the chosen rate. **Best model: BERT from scratch + triplets, lr 2e-4, AUC 0.689.** |

## `09_diachrony/`: meaning change over time (RQ4)

| notebook | what it does |
|---|---|
| `diachrony_v2.ipynb` | first version: shift of word centroids between periods, against noise and a background of ordinary words; false-alarm rate on stable words |
| `diachrony_v3.ipynb` | 12 fine periods (XVIII dyn., Amarna, XIX, XX …); percentiles against all words, against function words and within one genre; **pr-ꜥꜣ inside title lemmas**; **wꜥ article vs. numeral** within one period with a permutation test |
| `trajectories.ipynb` | trajectories of word pairs across periods (*nswt* / *pr-ꜥꜣ*, *wꜥ* article / numeral, *pꜣ* article / "this"); closeness in the full space with bootstrap intervals and a background percentile |

## `10_maps/`: interactive maps

| notebook | what it does |
|---|---|
| `egypt_map.ipynb` | map of up to 6,000 lemmas from the best model (UMAP, KMeans clusters, nearest neighbours, examples); also one sense map per homograph |
| `sense_compare.ipynb` | for every polysemous word: maps from word2vec (average of neighbouring words), mBERT without Egyptian, and the best model, side by side, with AUC per word and a static figure |

## Metrics used

- **AUC**: the probability that two uses with the same sense are closer than two uses with different senses (0.5 = chance).
- **ARI (Adjusted Rand Index)**: KMeans clusters (k = number of senses) vs. TLA lemma IDs.
- **Triplet accuracy / 1-NN gain**: how often the nearest neighbour has the same sense, compared with always guessing the most frequent sense.
- **Permutation test**: is a word's AUC above what shuffled labels give?
- **Wilcoxon signed-rank test**: compares two models word by word.
- **Recall@1 / Recall@5** (year 1): finding the right German translation.
