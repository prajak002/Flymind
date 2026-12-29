# Sentiment, summarisation and classification for Hindi, Bangla, English and code-mixed text on small offline models

Scope: 2019–2026 papers and datasets for three tasks (sentiment, summarisation, topic/intent classification) in hi, bn, en and romanised or native-script Hinglish/Banglish, for models of about 10–150M parameters on a watch. Budget-limited pass: about 20 tool calls. Licences and numbers that could not be confirmed against a primary source are marked UNVERIFIED or listed under Gaps.

## Sentiment: benchmarks, winning systems, small vs large models

### Takeaway
On every benchmark checked, the ceiling for 3-class code-mixed sentiment is roughly 70–75 F1. On SemEval-2020 SentiMix the best Hinglish system reached 75.0 F1. On SentNoB, a noisy Bangla set, hand-crafted lexical features beat pretrained LMs. So a small model with character/byte input plus lexical features can get close to the top systems, and the label noise sets the ceiling, not model size.

### Cited Findings
- SemEval-2020 Task 9 SentiMix (Patwa et al., SemEval 2020). Hinglish has about 20K tweets and Spanglish about 19K, with 3 classes (pos/neg/neutral). There were 61 Hinglish submissions. Best results were 75.0 F1 on Hinglish and 80.6 F1 on Spanglish. BERT-like models and ensembles were the most common and the most successful approaches. — [ACL Anthology 2020.semeval-1.100](https://aclanthology.org/2020.semeval-1.100); [arXiv 2008.04277](https://arxiv.org/pdf/2008.04277)
- Other SentiMix Hinglish systems: LT3 (cross-lingual embeddings) scored 70.52 F1 on test. C1 (feature engineering) reported 0.65 weighted F1, which is not directly comparable with macro-F1. — [LT3 arXiv 2010.11019](https://arxiv.org/pdf/2010.11019); [C1 arXiv 2008.13549](https://arxiv.org/pdf/2008.13549)
- GLUECoS (Khanuja et al., ACL 2020) covers en-hi and en-es across 6 tasks: LID, POS, NER, sentiment, QA and code-switched NLI. mBERT beat cross-lingual embedding methods on all tasks. The best setup was mBERT further fine-tuned on synthetic code-switched data plus a small amount of real code-switched data. — [ACL 2020.acl-main.329 / arXiv 2004.12376](https://arxiv.org/abs/2004.12376v2)
- L3Cube HingCorpus / HingBERT (Nayak and Joshi, WILDRE 2022): a Twitter corpus of 52.93M Hinglish sentences and 1.04B tokens, used to pretrain HingBERT, HingMBERT and HingRoBERTa. They were evaluated on GLUECoS sentiment and other tasks. A 2023 follow-up found that HingBERT-based models beat the other models on code-mixed sentiment, emotion and hate speech, and that vanilla BERT did poorly. — [ACL 2022.wildre-1.2](https://aclanthology.org/2022.wildre-1.2); [arXiv 2305.15722](https://arxiv.org/pdf/2305.15722)
- SentNoB (Islam et al., Findings EMNLP 2021): about 15.7K noisy Bangla social-media comments from 13 domains, 3 classes, Fleiss' kappa 0.53. Hand-crafted lexical features did better than neural networks and pretrained LMs. — [ACL 2021.findings-emnlp.278](https://aclanthology.org/2021.findings-emnlp.278)
- SentNoB licence on the HF card: CC BY-ND 4.0. The card has 15,728 rows in a single "train" split. — [HF khondoker/SentNoB](https://huggingface.co/datasets/khondoker/SentNoB)
- BnSentMix (Alam et al., LoResLM 2025): 20,000 Bengali-English code-mixed samples (romanised Bengali plus English) from Facebook, YouTube and e-commerce, with 4 sentiment labels. The best of 14 baselines, a transformer further pretrained on code-mixed bn-en, reached 69.8% accuracy and 69.1 F1. — [ACL 2025.loreslm-1.4](https://aclanthology.org/2025.loreslm-1.4); [arXiv 2408.08964](https://arxiv.org/html/2408.08964v3)
- Banglish e-commerce reviews (arXiv 2412.13161): 1.74M Banglish reviews from 128k Daraz products, labelled with 5 sentiment classes. — [arXiv 2412.13161](https://web3.arxiv.org/pdf/2412.13161)
- IndicSentiment (part of IndicXTREME, Doddapaneni et al., ACL 2023): new, n-way parallel product-review sentiment in 13 Indic languages, translated from English reviews, with an English review field. The HF card does not state a licence. — [ACL 2023.acl-long.693](https://aclanthology.org/2023.acl-long.693); [HF ai4bharat/IndicSentiment](https://huggingface.co/datasets/ai4bharat/IndicSentiment)
- IndicXTREME: 9 NLU tasks, 20 languages, 105 evaluation sets (52 new). IndicBERT v2 gains about 2 points on average over a strong baseline. — [arXiv 2212.05409](https://arxiv.org/pdf/2212.05409v3.pdf)

### Inferences
- Design choice: train one 3-class sentiment head on a mix of SentiMix (Hinglish), BnSentMix (Banglish), SentNoB (native Bangla) and IndicSentiment (hi/bn native, en). Report macro-F1 per set, and use 75 F1 on SentiMix and about 69 F1 on BnSentMix as the targets for "near SOTA".
- The SentNoB result (lexical features above PLMs) and the noisy labels (kappa 0.53) suggest that a char n-gram/TF-IDF baseline is a strong, mandatory control. A small model that cannot beat it is not worth shipping. This fits the existing TF-IDF baseline in `src/flytasks.py`.
- GLUECoS shows that synthetic code-switched augmentation plus a little real data works best, which is cheap for a small model: generate Hinglish by word-level substitution or transliteration.
- IndicSentiment is translated from English, so it under-represents real code-mixing. Do not use it as the only Hindi/Bangla sentiment test.

### Gaps
- SentiMix licence: no licence was found in this pass. It is tweet-derived, so redistribution may be restricted (UNVERIFIED).
- BnSentMix, the Banglish Daraz set and HingCorpus: licences not checked (UNVERIFIED).
- IndicSentiment licence: the HF card shows none. AI4Bharat usually uses CC0 or CC BY 4.0 for IndicXTREME, but that is UNVERIFIED.
- IndicBERT v2 per-language IndicSentiment accuracy: not retrieved.
- BanglaBook (Bangla book-review sentiment) and LinCE: not checked in this pass. No numbers or licences.
- The exact name and system of the SentiMix Hinglish winner were not retrieved. The overview only says that BERT-like models and ensembles won.
- No direct study was found that compares a 10–150M model trained from scratch with XLM-R/mBERT on SentiMix.

## Summarisation: XL-Sum, GupShup, IndicNLG; extractive vs abstractive; ROUGE for Indic scripts

### Takeaway
XL-Sum is the main hi/bn/en benchmark. Its mT5 multilingual model reaches ROUGE-2 of 16.9 for hi, 12.1 for bn and 15.2 for en, but the data is CC BY-NC-SA, so research only and non-commercial. GupShup is the only Hinglish dialogue-summarisation set, and mBART and multi-view seq2seq did best on it. IndicBART shows that a smaller Indic-specific seq2seq can match larger ones. Scoring ROUGE on Devanagari and Bengali needs a script-aware tokeniser.

### Cited Findings
- XL-Sum (Hasan et al., Findings ACL 2021): about 1M BBC article-summary pairs in 44 languages. mT5 multilingual gets more than 11 ROUGE-2 on the 10 languages benchmarked, some above 15. — [arXiv 2106.13822](https://arxiv.org/abs/2106.13822)
- XL-Sum mT5 multilingual ROUGE-1/2/L from the repo: Bengali 29.57/12.11/25.13, Hindi 38.59/16.88/32.01, English 37.60/15.15/29.88. — [GitHub csebuetnlp/xl-sum](https://github.com/csebuetnlp/xl-sum)
- XL-Sum licence: "restricted to only non-commercial research purposes under ... CC BY-NC-SA 4.0". — [GitHub csebuetnlp/xl-sum](https://github.com/csebuetnlp/xl-sum); [HF GEM/xlsum](https://huggingface.co/datasets/GEM/xlsum/blob/main/README.md?code=true)
- GupShup (Mehnaz et al., EMNLP 2021): over 6,800 Hindi-English code-switched conversations (76,330 utterances), each with human summaries in English and in Hinglish. Multilingual mBART and multi-view seq2seq did best. There are h2e (Hinglish to English) and e2e tasks, and access goes through a request form. — [ACL 2021.emnlp-main.499](https://aclanthology.org/2021.emnlp-main.499.pdf); [HF midas/gupshup_h2e_t5](https://huggingface.co/midas/gupshup_h2e_t5)
- IndicNLG Benchmark (Kumar et al., EMNLP 2022): 11 Indic languages (hi and bn included) and 5 tasks, including headline generation and sentence summarisation. IndicBART-based models are on par with or better than mT5. Fine-tuning the headline-generation model before XL-Sum gives about +5 ROUGE-L on average. — [arXiv 2203.05437](https://arxiv.org/abs/2203.05437v2); [AI4Bharat IndicNLG Suite](https://ai4bharat.iitm.ac.in/indicnlg-suite/)
- IndicBART (Dabre et al., Findings ACL 2022) is competitive with or better than mBART50 on NMT and extreme summarisation across 7 languages, with significantly fewer parameters. — [arXiv 2109.02903](https://arxiv.org/pdf/2109.02903.pdf)
- ROUGE on non-Latin scripts: ROUGE implementations often mishandle segmentation by filtering non-alphanumeric Latin characters, which leads to poor correlation with humans on fusional and non-Latin languages (ACL 2025). — [ACL 2025.acl-long.932](https://aclanthology.org/2025.acl-long.932)
- `multilingual-rouge` (the XL-Sum authors' scorer) adds Bengali and Hindi stemmers and supports custom tokenisers. A Hindi replication with NFC normalisation and a light suffix stemmer matched that scorer exactly on 20 docs. — [PyPI multilingual-rouge](https://pypi.org/project/multilingual-rouge/); [arXiv 2609.29090](https://arxiv.org/pdf/2609.29090)
- ITEM (ACL 2026) benchmarks how well automatic MT and summarisation metrics agree with humans for hi, bn, mr, gu, ta and te. — [ACL 2026.acl-long.1171](https://aclanthology.org/2026.acl-long.1171.pdf)

### Inferences
- Design choice: on a watch with about 10–150M parameters, start with extractive or very short abstractive (headline-style) summaries. XL-Sum and IndicNLG headline generation are single-sentence targets, which suit a small decoder. IndicNLG's headline-to-summary transfer gain (+5 ROUGE-L) suggests pretraining the summary head on headline generation first.
- Always score with `multilingual-rouge` (or an NFC-normalised, script-aware tokeniser). Default `rouge-score` drops Devanagari and Bengali characters and will report wrong numbers.
- Licence implication: XL-Sum is CC BY-NC-SA. Models trained on it are fine for research, but a released model is arguably bound by NC/SA (UNVERIFIED legal reading). GupShup is gated behind a form.
- Small abstractive models are known to hallucinate. Pairing the generator with an extractive fallback, plus a simple entity-overlap check, is a cheap guard. This is an inference: no faithfulness paper specific to small Indic models was found.

### Gaps
- No GupShup ROUGE numbers were retrieved, and the GupShup licence was not confirmed.
- No hi/bn study of faithfulness or hallucination in small summarisers was found in this pass.
- No direct extractive-vs-abstractive comparison for small Indic models was found.
- IndicNLG per-language ROUGE tables and the dataset licence were not retrieved. AI4Bharat sets are often CC0 or CC BY, but that is UNVERIFIED.
- Varta (headline generation, arXiv 2305.05858) appeared in search results but was not examined.

## Classification: topic and intent for Indic and code-mixed text; pooling and heads

### Takeaway
MASSIVE (CC BY 4.0, includes hi-IN and bn-BD, 60 intents) is the cleanest permissively licensed intent set for a watch assistant. IndicGLUE news-category data covers topic classification, but its licence is unclear. No source found here settles which pooling method works best on small encoders.

### Cited Findings
- MASSIVE (FitzGerald et al., 2022/ACL 2023): 1M parallel virtual-assistant utterances localised from SLURP into 51 languages (52 in v1.1), with 60 intents and 55 slots. bn-BD and hi-IN are included. Licence is CC BY 4.0. The baselines are XLM-R and mT5, scored on exact match, intent accuracy and slot F1. — [HF AmazonScience/massive](https://huggingface.co/datasets/AmazonScience/massive/blob/main/README.md?code=true); [arXiv 2204.08582](https://arxiv.org/abs/2204.08582v2)
- IndicNLPSuite / IndicGLUE (Kakwani et al., Findings EMNLP 2020) has a news-article classification task with about 125k articles in 9 languages. The sources are Soham articles, iNLTK headlines and BBC News (Hindi). No licence is stated on the AI4Bharat page or in the HF loader. — [ACL 2020.findings-emnlp.445](https://aclanthology.org/2020.findings-emnlp.445); [IndicGLUE](https://indicnlp.ai4bharat.org/indic-glue/)
- GLUECoS adds a code-switched NLI task for en-hi, usable as a harder classification check. — [arXiv 2004.12376](https://arxiv.org/abs/2004.12376v2)

### Inferences
- Design choice: an intent head trained on MASSIVE en-US, hi-IN and bn-BD. The data is parallel, so cross-lingual transfer can be measured directly. MASSIVE is native script and translated, so it lacks Hinglish/Banglish. Add a romanised copy made with transliteration (e.g. IndicXlit) to cover code-mixed voice transcripts (inference).
- For topic classification, BBC Hindi news and the IndicGLUE news-category sets are usable for research, but release rights are unclear. Keep them evaluation-only until the licence is checked.
- Pooling: for small encoders, mean pooling over tokens (or attention pooling) is the usual choice over a CLS token without NSP-style pretraining. This is an inference: no source was found in this pass.

### Gaps
- Per-language MASSIVE intent accuracy for hi-IN and bn-BD was not retrieved: the PDF could not be parsed.
- IndicXNLI, BBC Hindi standalone, and code-mixed intent sets (e.g. Hinglish TOP / CST5) were not checked.
- No paper was found that compares pooling or head choices on small Indic encoders.
- The IndicGLUE news-category licence is unknown, and the BBC-derived data likely carries BBC terms (UNVERIFIED).

## Code-mixing handling: transliteration, script normalisation, byte/char vs subword

### Takeaway
For romanised Hinglish, a tokeniser trained on Hinglish beats an English BPE tokeniser by a larger margin than pretraining does. Byte-level models (ByT5) are more robust to the spelling noise typical of Hinglish/Banglish. No head-to-head byte-vs-subword study on Hinglish benchmarks was found.

### Cited Findings
- HingLM (Deshmukh and Deshmukh, NeurIPS 2026 workshop poster): a BPE tokeniser trained on Hinglish uses 24.9% fewer tokens than GPT-2 and about 33% more characters per token. The gain grows with mixing, from 6.2% on light to 29.9% on heavy mixing. Token-level LID macro-F1 rises 3.36 points (pretrained init, 10 seeds) and 4.56 points (from scratch). The tokeniser effect was larger than the pretraining effect. Byte and character tokenisers were not tested. — [NeurIPS 2026 virtual 164774](https://neurips.cc/virtual/2026/164774)
- ByT5 (Xue et al., TACL 2022): byte-level models are competitive with token-level ones and significantly more robust to noise, and better on spelling- and pronunciation-sensitive tasks. The cost is much longer sequences. — [arXiv 2105.13626](https://ar5iv.labs.arxiv.org/html/2105.13626)
- Bengali grapheme clusters (diacritics and conjuncts) split badly under standard tokenisers, which raises fertility. — [arXiv 2608.12278](https://arxiv.org/pdf/2608.12278)
- BnSentMix notes that romanised Bengali and English tokens co-occur, so script mixing within one sentence is the norm. — [arXiv 2408.08964](https://arxiv.org/html/2408.08964v3)

### Inferences
- Design choice: FlyFormer's byte-level input is a reasonable default for code-mixed text, with no OOV problem and robustness to spelling variation (ByT5). The cost is sequence length: Devanagari and Bengali use 3 bytes per character in UTF-8, so native-script inputs are about 3x longer than romanised ones. On a watch, cap the input length, or add a small script-aware byte-pair/grapheme layer.
- Apply Unicode NFC normalisation (and strip ZWJ/ZWNJ variants consistently) before byte encoding so that the same word maps to the same bytes.
- Transliteration as data augmentation (native to romanised and back) is the cheapest way to cover both scripts. Whether to normalise everything to one script at inference time is untested: run it as an ablation with multiple seeds and the shuffled-connectome control.

### Gaps
- No paper was found that directly compares byte, char and subword models on SentiMix, GLUECoS, GupShup or MASSIVE.
- No evidence was gathered on transliteration-normalisation vs mixed-script training for downstream accuracy. Candidate sources not checked: IndicXlit/Aksharantar (AI4Bharat 2022), and Khanuja et al. on synthetic code-switching.
- The HingLM model sizes were not stated on the page.

## Dataset licences: summary

### Takeaway
Only MASSIVE (CC BY 4.0) is clearly permissive for both research and model release. XL-Sum is non-commercial share-alike, and SentNoB is no-derivatives. The rest are unverified.

### Cited Findings
- MASSIVE: CC BY 4.0. — [HF card](https://huggingface.co/datasets/AmazonScience/massive/blob/main/README.md?code=true)
- XL-Sum: CC BY-NC-SA 4.0, non-commercial research only. — [GitHub](https://github.com/csebuetnlp/xl-sum)
- SentNoB: CC BY-ND 4.0. — [HF card](https://huggingface.co/datasets/khondoker/SentNoB)
- IndicSentiment: no licence on the HF card. — [HF card](https://huggingface.co/datasets/ai4bharat/IndicSentiment)
- IndicGLUE news category: no licence found. — [HF loader](https://huggingface.co/datasets/indic_glue/blob/refs%2Fpr%2F2/indic_glue.py)
- GupShup: gated by a request form. — [HF model card](https://huggingface.co/midas/gupshup_h2e_t5)

### Inferences
- CC BY-ND (SentNoB) arguably forbids redistributing modified data but not training on it. Whether released weights count as a derivative is legally unsettled (UNVERIFIED). Treat SentNoB, XL-Sum and GupShup models as research-only and do not upload them publicly to `Pras13/` without a check.
- CLAUDE.md rule 3 currently lists only CodiEsp-en, MTSamples and SST-2 as approved public data. Adding these sets needs the user's agreement.

### Gaps
- SentiMix, BnSentMix, HingCorpus, IndicNLG, GLUECoS component sets, BanglaBook and LinCE licences: not verified.
