# Reports and figures

## Current stage: maps and diachrony

| file | what it shows |
|---|---|
| [**Map of Ancient Egyptian**](https://valennikolaeva.github.io/AncientEgyptianEmbeddings/reports/maps/egypt_map.html) (`maps/egypt_map.html`) | up to 6,000 lemmas embedded by the best model (BERT from scratch + triplets). Search, colouring by cluster / period / frequency, neighbours and examples on click. |
| [**Senses of one word, three models**](https://valennikolaeva.github.io/AncientEgyptianEmbeddings/reports/maps/sense_compare.html) (`maps/sense_compare.html`, `maps/sense_compare.png`) | word2vec vs. mBERT without Egyptian vs. best model; one dot per use, coloured by TLA sense |
| `maps/senses_*.html` | all uses of single homographs (*jtn*, *wꜥ*, *pꜣ* …), coloured by sense or period |
| `diachrony/traj_*.png` | period-by-period trajectories of word pairs (UMAP; neighbourhoods are kept, distances are not) |
| `diachrony/close_*.png` | the same pairs measured in the full space: cosine between centroids (95 % interval) and percentile against 300 ordinary words |
| `results/*.xlsx` | result tables from the benchmark, the RQ3 and RQ4 notebooks and the maps |

## Earlier stages

## Map of the Ancient Egyptian language with different trained Word2Vec models

[![View Report](https://img.shields.io/badge/View-Interactive_Report-blue?style=for-the-badge&logo=github)](https://valennikolaeva.github.io/AncientEgyptianEmbeddings/reports/all_models_comparison.html)

## Map of the  Russian language

[![View Report](https://img.shields.io/badge/View-Interactive_Report-blue?style=for-the-badge&logo=github)](https://valennikolaeva.github.io/AncientEgyptianEmbeddings/reports/russian_umap.html)

## Map of the  English language

[![View Report](https://img.shields.io/badge/View-Interactive_Report-blue?style=for-the-badge&logo=github)](https://valennikolaeva.github.io/AncientEgyptianEmbeddings/reports/english_umap.html)


## WSI Word2Vec
[wsi_word2vec](word2vec_semantic_analysis.pdf)


## WSI LaBSE

[wsi_labse](labse_semantic_analysis_2.pdf)

