# Discovery: words whose contextual meaning shifts over time

**In short.** We let a BERT model trained only on Egyptian scan the 600 most frequent words of the TLA for changes of context between periods, without telling it what to look for. It found known changes in grammar and several shifts that we then checked by reading the sentences and comparing with Egyptological literature:

- **"Osiris N"**: in the Old Kingdom the name after "Osiris" is a king (Pyramid Texts); in the New Kingdom it is the empty slot "NN" of the Book of the Dead; from the 19th Dynasty it is private persons, priests and officials.
- **"Justified" (mꜣꜥ-ḫrw) under Akhenaten**: the epithet stays, but gods, and Osiris in particular, disappear from its sentences in the Amarna Period and come back afterwards (figure below).
- **"My brother" in laments**: in the Late and Graeco-Roman Periods sn "brother" is often "my brother", Isis and Nephthys addressing the dead Osiris; the "beloved" of love songs is sn.t "sister".
- **Grammaticalisation**: the model separates the auxiliary verb jri̯ from jri̯ "to do", and the indefinite article wꜥ from the numeral "one" (figure below).
- **A false alarm**: tꜣ "land" looks as if it changed meaning in the 19th Dynasty, but this is the topic of the texts (the battle of Kadesh), not a new meaning.

![mꜣꜥ-ḫrw and gods](fig_maa_hrw_gods.png)

Share of sentences with mꜣꜥ-ḫrw "justified" that also name a god (blue) or Osiris (red). In the Amarna Period (38 sentences, mostly tomb inscriptions of officials) gods almost vanish from the epithet's context.

![Grammaticalisation](fig_grammaticalisation_auc.png)

How well the model separates two uses of the same word (ROC AUC; 0.5 = chance). Blue: auxiliary jri̯ vs "to do"; orange: indefinite article wꜥ vs the numeral "one" (range across models). The separation is clear for wꜥ and weaker but significant for jri̯.

The details of each check, the numbers and the literature follow below.


[`notebooks/09_diachrony/discovery.ipynb`](../../notebooks/09_diachrony/discovery.ipynb), model `bert_scratch_egyptian` (no sense labels used).

## Method

**Method.** For each of the 600 most frequent lemmas, we take [MASK]-vectors per fine period (dedup of identical contexts, ≥20 contexts) and measure the between-period shift of the centroid **above within-period noise** (split-half, 100 repeats). The shift is ranked against all words on the same transition (percentile). Each shift is then corrected for genre change (Jensen–Shannon divergence of text-object types; residual and within-type variants).

**Sanity checks.** Five control words (jr.t "eye", ḏd "say", rd "foot", mw "water", p.t "sky") give 0 / 35 transitions at ≥95th percentile. The scan independently recovers the wꜥ "one → indefinite article" shift on XIX → XX (98.7th percentile, 99th within type). Shift correlates with genre change (Spearman 0.41), so every candidate was checked by reading contexts (§7 of the notebook).

## Verdicts

| # | Hypothesis from neighbours | Check | Verdict |
|---|---|---|---|
| 1 | "Osiris N" moves from king to private persons | words right after "Osiris" | **Confirmed** |
| 2 | mꜣꜥ-ḫrw "justified" loses its divine context in Amarna | share of contexts with a god name | **Confirmed, genre-confounded** |
| 3 | sn "brother" → "colleague" / "beloved" | German translations of contexts | **Not confirmed for sn**; "beloved" is sn.t; new: "my brother" in Osirian laments |
| 4 | tꜣ "land" becomes military | neighbours within papyri only | **Genre (Kadesh texts), not meaning** |
| 5 | auxiliary jri̯ separates from "to do" (like wꜥ) | pairwise AUC, permutation test | **Confirmed, weaker than wꜥ** |

### 1. "Osiris N": king → anyone → named priests and officials

The word right after *Wsjr* changes by period:

- **OK:** royal names, i.e. Pyramid Texts (Ppy ×191, Nj.t ×147, Wnjs ×70, Nfr-kꜣ-Rꜥw ×39, Mr.n-Rꜥw); 84% of contexts come from tombs. Example: "Osiris Unas, take for yourself the Eye of Horus".
- **NK-18:** "Osiris NN, justified" (mꜣꜥ-ḫrw ×104), the empty name slot of Book of the Dead papyri.
- **XIX:** titles of private persons: jtj-nṯr "god's father", wꜥb priest, "third prophet of Amun", treasury scribe of the domain of Amun. Rarely still a king (Menmaatre, Seti I).
- **LP / GR:** named private individuals (Panehsi, Nesmin, Imhotep) and priestly titles; mꜣꜥ-ḫrw ×404 in GR.

Across all periods "Osiris N" stays one of the nearest neighbours of the god Osiris. The identification with the god persists; what changes is *who* is identified with him.

*Caveat:* the corpus has no "Osiris N" contexts in the Middle Kingdom, which is exactly when Coffin Texts extend the designation to non-royal people. The "general" among late-period neighbours comes from a single text and is not supported by the words after the name.

### 2. mꜣꜥ-ḫrw in Amarna: the epithet stays, the gods leave

| | MK | SIP | NK-18 | **Amarna** | XIX | XX |
|---|---|---|---|---|---|---|
| context contains a god | 0.32 | 0.22 | 0.41 | **0.05** | 0.22 | 0.14 |
| context contains Osiris | 0.07 | | 0.11 | **0.00** | 0.05 | |

The cosine with Ra's centroid also falls, from 0.59 (NK-18) to 0.19 (Amarna). The Aten never co-occurs with the epithet. In Amarna, mꜣꜥ-ḫrw follows tomb owners' names and titles (Huya, Parennefer, Mahu, Meryre). In NK-18 it sits mostly in Book of the Dead papyri.

*Caveat:* n = 38 in Amarna, and the change of religion coincides with a change of text type (tomb inscriptions vs. funerary papyri), so the two cannot be separated here.

### 3. sn "brother": literal kinship; love and lament live elsewhere

- *sn* is translated "Bruder" in 74–100% of contexts in every period. "Kollege" peaks at 0.08–0.09 (XX–XXI); "Geliebter" stays ≤ 0.06.
- The XIX shift comes from narrative literature: the Tale of the Two Brothers, and Horus and Seth ("Seth, brother from the same mother").
- The "beloved" sense is carried by **sn.t** "sister": translated "Schwester" in NK-18, "Liebste" in XIX–XX (ostraca and a vessel, i.e. love songs). There are only 25–30 contexts.
- **New finding.** The share of "my brother" (sn=j) rises to 0.27 in LP and 0.50 in GR. These contexts are translated with "come", "brother" and "Osiris", and their neighbours are mother, sister, love and rmi̯ "weep". These are Isis and Nephthys lamenting Osiris: "brother" becomes an address to the dead god.

### 4. tꜣ "land": change of topic, not of meaning

The XIX jump (228 contexts) is driven by the Kadesh texts ("land of Hatti", "land of Dardany", Ugarit). Military neighbours persist inside papyri because the Kadesh poem also survives on papyrus. NK-18 contexts are literary laments about the land ("turmoil", "Asiatics"). The meaning stays "land"; what changes is the subject matter of the texts. This makes it a useful negative example: the shift metric picks up topic change.

### 5. jri̯ "do" vs auxiliary jri̯: a second grammaticalization case

| | XIX | XX | TIP-22–25 | LP | GR |
|---|---|---|---|---|---|
| AUC lexical 28550 vs auxiliary 600080 | 0.585 | 0.591 | 0.497 (n=34, ns) | 0.593 | 0.622 |

The difference is significant everywhere except TIP-22–25 (p = 0.0005, 2000 permutations), but weaker than wꜥ in XIX (0.74–0.79). The neighbours of auxiliary jri̯ are Late Egyptian conjugation elements: mtw=, jw, ḫru̯. A typical construction is the negative aorist *bw jri̯=f sḏm* "he does not hear", where the auxiliary still sits in a verb-like slot.

*Caveat:* auxiliary jri̯ is concentrated in letters (up to 60% in XX), so part of the separation may come from genre.

## What Egyptology already says

All five results agree with established Egyptological knowledge. The contribution is that the embeddings recover them **without supervision** and with period resolution.

| Finding | Literature |
|---|---|
| "Osiris N": king → non-royal | Pyramid Texts call the dead king "the Osiris of NN"; in Coffin Texts non-royal people are called "the Osiris of so-and-so" (Smith 2009, UEE "Democratization of the Afterlife"). The "democratization" model itself is disputed (Hays 2011; Smith 2017, *Following Osiris*), which our missing-MK gap cannot resolve. |
| Amarna without Osiris | Traditional netherworld scenes and Osiris are absent from Amarna funerary art (Sofianou, Leiden MA thesis). Smith 2017, ch. 5 discusses whether Osiris was proscribed under Akhenaten. |
| sn / sn.t as lovers | Lovers in New Kingdom love songs address each other as "brother" and "sister" (P. Chester Beatty I, P. Harris 500; Fox 1985; Mathieu 1996). The four collections date to Dyn. 19, which matches our XIX–XX "Liebste". |
| "My brother" in laments | Lamentations of Isis and Nephthys (P. Berlin 3008, 2nd c. BC; Faulkner): "I am your sister by your own mother… O my brother, my brother!" Also the Songs of Isis and Nephthys, P. Bremner-Rhind. |
| auxiliary jri̯ | Late Egyptian periphrastic conjugation: auxiliary jri̯ + subject + infinitive, e.g. negative aorist *bw ir=f sḏm*, First Perfect *iry=f sḏm* → Coptic. Stauder 2020 and Winand 2018 give an overview. |
| wꜥ / pꜣ (main RQ4 cases) | Definite article pꜣ grammaticalized by the 18th Dyn.; the indefinite article from "one" appears after it (Kupreyev 2014). This matches our NK-19 peak. |

**Related computational work:** Huang (2026, LREC) on cross-stage semantic alignment of Egyptian; an ALP 2025 workshop paper on language models trained on TLA v18 (models at huggingface.co/asahala); Chantrain on metaphor-driven semantic change in Late Egyptian (Ramses corpus); Georgakopoulos & Polis (2019) on diachronic semantic maps.

## References

- Fox, M. V. 1985. *The Song of Songs and the Ancient Egyptian Love Songs.* Madison.
- Hays, H. M. 2011. The Death of the Democratisation of the Afterlife. In Strudwick & Strudwick (eds), *Old Kingdom, New Perspectives.*
- Kupreyev, M. 2014. The Origins and Development of the Definite Article in Egyptian-Coptic. *SAAC* 18. doi:10.12797/SAAC.18.2014.18.14
- Smith, M. 2009. Democratization of the Afterlife. *UCLA Encyclopedia of Egyptology.*
- Smith, M. 2017. *Following Osiris: Perspectives on the Osirian Afterlife from Four Millennia.* Oxford.
- Mathieu, B. 1996. *La poésie amoureuse de l'Égypte ancienne.* Cairo.
- Stauder, A. 2020. History of the Egyptian Language. In Shaw & Bloxam (eds), *The Oxford Handbook of Egyptology*, ch. 46.
- Winand, J. 2018. Late Egyptian. *UCLA Encyclopedia of Egyptology.*
- Faulkner, R. O. (transl.). The Lamentations of Isis and Nephthys, P. Berlin 3008.
- Huang, H. 2026. Semantic Alignment across Ancient Egyptian Language Stages via Normalization-Aware Multitask Learning. LREC 2026.
- Georgakopoulos, T. & Polis, S. 2019. Lexical diachronic semantic maps.
