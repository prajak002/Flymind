# On-device multilingual and code-mixed retrieval, and retrieval-grounded answering with abstention (en / hi / bn, Hinglish / Banglish), for an offline Apple Watch assistant

Note on verification: items marked **[verified]** were read from the primary source in this session. Items marked **[unverified, from memory]** were not fetched in this session and must be checked before they go into a report. No number below is invented. Where a figure is missing it is listed under Gaps.

## 1. Sparse retrieval for Indic languages (BM25 tokenisation, normalisation, stemming; BM25 vs dense on MIRACL / Mr.TyDi for hi and bn)

### Takeaway
On Hindi and Bengali Wikipedia, plain BM25 with Lucene's language analyzers is stronger than zero-shot mDPR, but modern small dense models (mE5-small) beat it by a lot. A BM25 + dense hybrid beats either alone. BM25 with an Indic analyzer is therefore the cheap, flash-friendly first stage, and it should be fused with a small dense model rather than replaced by it.

### Cited Findings
- MIRACL (Zhang, Thakur et al., Univ. Waterloo / Huawei; arXiv 2022, published TACL 2023): 18 languages, about 77k queries and over 700k native-speaker relevance judgments over Wikipedia. Released under Apache 2.0. **[verified]** — [MIRACL paper](https://arxiv.org/abs/2210.09984)
- The MIRACL BM25 baseline uses Anserini (Lucene) "with default parameters and the corresponding language-specific analyzer provided by Lucene". **[verified]** — [MIRACL paper](https://arxiv.org/abs/2210.09984)
- MIRACL dev nDCG@10 / Recall@100 (BM25, zero-shot mDPR, Hybrid with alpha = 0.5 score interpolation): **[verified]** — [MIRACL paper, Table 2](https://arxiv.org/abs/2210.09984)
  - Bengali: BM25 0.508 / 0.909; mDPR 0.443 / 0.819; Hybrid 0.654 / 0.932
  - Hindi: BM25 0.458 / 0.868; mDPR 0.383 / 0.776; Hybrid 0.616 / 0.912
  - Average over 16 languages: BM25 0.393 / 0.787; mDPR 0.415 / 0.788; Hybrid 0.578 / 0.889
- MIRACL corpus sizes: Bengali 297,265 passages (from 63,762 articles); Hindi 506,264 passages (148,107 articles). Bengali has 1,631 training queries, Hindi 1,169. **[verified]** — [MIRACL paper, Table 1](https://arxiv.org/abs/2210.09984)
- The BGE-M3 paper reports a weaker BM25 on MIRACL (its own run): nDCG@10 average 31.9, bn 48.2, hi 35.0. This differs from MIRACL's own 0.458 for Hindi, which suggests BM25 setup (analyzer and tokenisation) changes Hindi results by about 10 points. **[verified numbers; the interpretation is mine]** — [BGE-M3 paper, Table 1](https://arxiv.org/html/2402.03216v4)
- The BGE-M3 learned sparse head alone ("Sparse") gets MIRACL nDCG@10 avg 53.9, bn 68.9, hi 48.2. That is much better than BM25 and needs only one weight per token. **[verified]** — [BGE-M3 paper](https://arxiv.org/html/2402.03216v4)
- In code-mixed IR work, FIRE participants found that turning off stemming and stopword removal helped on transliterated Bengali. Normalisation, stopword engineering, transliteration and phonetic indexing ("Hindex") gave 15–16% MAP gains in earlier Indic code-mixed IR. **[verified, as reported in the overview's related-work section]** — [FIRE 2025 CMIR overview](https://ceur-ws.org/Vol-4173/T3-1.pdf)
- Mr.TyDi (Zhang et al., MRL workshop 2021) is the earlier 11-language retrieval benchmark that MIRACL builds on. It includes Bengali but not Hindi. **[unverified, from memory; MIRACL confirms that it builds on Mr.TyDi and that Hindi was one of the languages it added]** — [MIRACL paper](https://arxiv.org/abs/2210.09984)

### Inferences
- Design choice: build the BM25 index with Lucene-equivalent Hindi and Bengali analyzers. That means Unicode normalisation (NFC, nukta and chandrabindu folding, ZWJ/ZWNJ removal), the light Hindi and Bengali stemmers and stopword lists. Report results with the exact analyzer used, because Hindi BM25 varies by about 10 nDCG points across setups.
- For a watch, an inverted index with memory-mapped postings on flash is the cheapest component. RAM use is roughly the term dictionary plus a few posting blocks.
- If a dense model is affordable, a BGE-M3-style learned sparse output can replace BM25 and keep the inverted-index format. The cost is running the encoder on the query only.

### Gaps
- I did not find a 2019–2026 paper that compares Hindi and Bengali stemmers (light vs aggressive, or YASS) for BM25 on MIRACL.
- I did not fetch Mr.TyDi's own Bengali BM25 numbers.

## 2. Transliteration for romanised and code-mixed queries (IndicXlit / Aksharantar; code-mixed retrieval benchmarks)

### Takeaway
Aksharantar / IndicXlit is the standard open romanised-to-native transliterator for 21 Indic languages. The only maintained code-mixed retrieval benchmark found is the FIRE CMIR track, which is Bengali–English social media (romanised in 2024, mixed-script in 2025). Its best systems fuse BM25 with neural models, and absolute scores are low (MAP about 0.21). No Hinglish retrieval benchmark was found.

### Cited Findings
- Aksharantar (AI4Bharat; arXiv 2022, expanded version of an EMNLP Findings 2023 paper): 26 million transliteration pairs, 21 Indic languages, 12 scripts, "21 times larger than existing datasets". The test set has 103k word pairs in 19 languages. The IndicXlit model "improves accuracy by 15% on the Dakshina test set". Released "under open-source licenses" (the exact licence is not named on the abstract page). **[verified]** — [Aksharantar](https://arxiv.org/abs/2205.03018)
- FIRE 2025 CMIR (Chanda, Tewari, Pal; CEUR Vol-4173, published 2026): the second edition of the code-mixed IR track. CMIR-2024 used Roman-script Bengali only. CMIR-2025 keeps Bengali words in native script, so the text is mixed-script Bengali–English social media. 8 teams submitted 26 runs. "fusion and hybrid retrieval systems consistently outperform standalone models". **[verified]** — [FIRE 2025 CMIR overview](https://ceur-ws.org/Vol-4173/T3-1.pdf)
- Top CMIR-2025 team (MUCS) used rank fusion of BM25, a Dirichlet language model and other classical models: MAP 0.2118, nDCG 0.4855, P@5 0.42. Another single-run team scored MAP 0.1518 and nDCG 0.4151. Earlier FIRE mixed-script tracks reported MAP of about 0.15–0.18 with TF-IDF/BM25. **[verified]** — [FIRE 2025 CMIR overview](https://ceur-ws.org/Vol-4173/T3-1.pdf)
- CMIR-2025 participant systems included BM25 + E5 + MiniLM cross-encoder with an XGBoost meta-learner, RRF of dense and sparse retrieval, ColBERT, and BM25 to SBERT reranking. **[verified titles and abstracts via search]** — [T3-3](https://ceur-ws.org/Vol-4173/T3-3.pdf), [T3-7](https://ceur-ws.org/Vol-4173/T3-7.pdf), [T3-8](https://ceur-ws.org/Vol-4173/T3-8.pdf)
- CSR-L / CS-MTEB (arXiv 2604.17632, April 2026, listed as ACL Findings 2026): a code-switched retrieval benchmark, but only for English mixed with Chinese, Japanese and European languages, in native script, with no Indic pairs and no romanised text. On CSR-L-Chinese, nDCG@10 falls under code-switching for BM25 (37.59 to 31.03), mE5-large (49.66 to 42.76), all-MiniLM-L12 (42.45 to 30.09) and ColBERTv2 (42.57 to 31.26). The large Qwen3-Embedding-8B drops least (69.88 to 66.20). Drops on CS-MTEB reach 27%. "No retrieval paradigm is notably more robust." **[verified]** — [CSR-L / CS-MTEB](https://arxiv.org/html/2604.17632v1)
- The Edinburgh WMT22 MixMT submission built a Hinglish-to-Hindi transliterator from the AI4Bharat transliterator and Xlit-Crowd pairs. This is useful for normalising Hinglish queries. **[verified via search snippet only]** — [Edinburgh MixMT](https://arxiv.org/pdf/2210.11309)

### Inferences
- Design choice: detect romanised Hindi or Bengali at the token level (word-level language ID), transliterate those tokens to native script with an IndicXlit-style model (top-k candidates), and run BM25 on both the original query and the transliterated one. Fuse the two rankings with RRF. English tokens should stay as they are.
- Small encoders lose the most on code-mixed queries (MiniLM about 12 points), so the lexical and transliteration path is more important on a watch than on a server.
- The project needs to build its own small Hinglish/Banglish query set over the hi, bn and en index (for example, romanised paraphrases of MIRACL hi/bn dev queries) for evaluation. No public one exists for Hinglish.

### Gaps
- I did not find a measured effect of IndicXlit transliteration on retrieval scores for romanised queries (for example, MIRACL-hi queries romanised and then back-transliterated).
- I did not confirm the IndicXlit model size or licence (the GitHub repo should be checked; it is believed to be MIT for code and CC-BY for data, unverified).
- I found no Hinglish code-mixed retrieval or QA benchmark from 2019–2026.

## 3. Compact dense retrieval (small multilingual embedders, binary/PQ quantisation, Matryoshka)

### Takeaway
mE5-small is the best-documented small multilingual retriever for hi and bn (MIRACL nDCG@10 hi 55.2, bn 68.2, vs BM25 45.8 and 50.8). Binary quantisation cuts storage 32x and keeps about 92–96% of quality with float rescoring, but this depends on the model and must be measured for mE5-small. Matryoshka truncation can be combined with it.

### Cited Findings
- Multilingual E5 technical report (Wang et al., Microsoft; arXiv Feb 2024): MIRACL dev nDCG@10 / R@100 average: BM25 39.3 / 78.7; mE5-small 60.8 / 92.4; mE5-base 62.3 / 93.1; mE5-large 66.5 / 94.3; mE5-large-instruct 65.7 / 94.6. **[verified]** — [mE5 report](https://arxiv.org/html/2402.05672v1)
- mE5 per language (nDCG@10 / R@100): Bengali: small 68.2 / 97.4, base 70.2 / 96.6, large 75.9 / 98.2. Hindi: small 55.2 / 91.0, base 58.4 / 92.6, large 62.0 / 93.9. **[verified]** — [mE5 report](https://arxiv.org/html/2402.05672v1)
- mE5-small is about 118M parameters with 384-dimensional output. mE5 models are MIT-licensed on Hugging Face. **[unverified, from memory; not stated on the fetched page]**
- BGE-M3 / M3-Embedding (Chen et al., BAAI; arXiv 2024; XLM-R-large backbone, believed to be about 568M parameters, unverified): MIRACL nDCG@10 avg / bn / hi: Dense 69.2 / 80.0 / 59.5; Multi-vector 70.5 / 81.0 / 61.5; Dense+Sparse 70.4 / 80.7 / 62.9; All 71.5 / 81.5 / 63.3. **[verified]** — [BGE-M3](https://arxiv.org/html/2402.03216v4)
- Embedding quantisation (Hugging Face / Sentence-Transformers blog, 2024): binary quantisation uses 32x less memory, and exact search was on average 24.8x faster on CPU. mxbai-embed-large keeps 92.5% of float32 NDCG@10 without rescoring and 96.45% with float-query rescoring of 4 x top-k candidates. int8 keeps 97%, or about 99% with rescoring. Retention depends on the model: all-MiniLM-L6 (384d) binary 93.79%, e5-base-v2 binary only 74.77% (blamed on dimension collapse). A 41M-passage Wikipedia binary index used 5.2 GB vs about 200 GB in float32. **[verified; this is a blog post, not peer-reviewed]** — [HF embedding quantization](https://huggingface.co/blog/embedding-quantization)
- Matryoshka Representation Learning (Kusupati et al.; arXiv 2022; NeurIPS 2022 per memory): up to 14x smaller embeddings at the same ImageNet-1K accuracy, and up to 14x real-world retrieval speed-ups. **[numbers verified from abstract; venue unverified]** — [MRL](https://arxiv.org/abs/2205.13147)
- The same HF blog cites OpenAI text-embedding-3-large keeping 93.1% at 12x compression through MRL. It presents MRL truncation plus binary quantisation as a projection (about 3% loss), not a measurement. **[verified as blog claim]** — [HF embedding quantization](https://huggingface.co/blog/embedding-quantization)
- LaBSE (Feng et al., ACL 2022) and L3Cube IndicSBERT (2023) are sentence-similarity models for Indic languages, not retrieval-tuned. LaBSE is known to do poorly on asymmetric query-passage retrieval. **[unverified, from memory; not fetched]**

### Inferences
- Design choice: use mE5-small (or a distilled smaller student) as the dense encoder. Store passage vectors as 1-bit codes on flash: 384 bits = 48 bytes per passage, so about 500k Hindi passages need about 24 MB. Keep int8 copies (384 bytes each) on flash for rescoring the top 40–100 candidates only.
- Test whether mE5-small survives binarisation on MIRACL-hi/bn before committing. The blog shows that some e5 variants lose about 25%.
- mE5-small is not Matryoshka-trained, so truncating it is risky. A Matryoshka-trained multilingual model would allow 128–256 dimensions; this needs a check of which ones exist.
- The query encoder (about 118M parameters, about 120 MB at int8) is likely the biggest RAM item in the retrieval stack on a watch. A distilled 20–40M encoder or a sparse-only path may be needed.

### Gaps
- I found no published MIRACL-hi/bn numbers for binary or PQ-quantised mE5-small or BGE-M3.
- IndicSBERT and LaBSE MIRACL numbers were not found or fetched.
- I did not search for product quantisation (PQ) results on multilingual retrieval specifically.

## 4. Hybrid fusion (RRF) and small cross-encoder re-rankers

### Takeaway
Fusing lexical and dense retrieval is consistently the largest cheap gain for hi and bn. On MIRACL, BM25 + mDPR interpolation lifts nDCG@10 by about 15 points over either alone, and BGE-M3's dense + sparse fusion adds about 3 points for Hindi. In noisy code-mixed Bengali, fusion systems won the FIRE track.

### Cited Findings
- MIRACL Hybrid (alpha = 0.5 interpolation of BM25 and mDPR scores) vs best single system, nDCG@10: bn 0.654 vs 0.508; hi 0.616 vs 0.458. Recall@100: hi 0.912 vs 0.868. **[verified]** — [MIRACL paper](https://arxiv.org/abs/2210.09984)
- BGE-M3 on Hindi: Dense 59.5 to Dense+Sparse 62.9 to All (with multi-vector) 63.3 nDCG@10. **[verified]** — [BGE-M3](https://arxiv.org/html/2402.03216v4)
- FIRE 2025 CMIR: the top team used rank fusion. "fusion and hybrid retrieval systems consistently outperform standalone models". BM25, language models, SPLADE and Reciprocal Rank Fusion "emerged as reliable baselines". **[verified]** — [FIRE 2025 CMIR overview](https://ceur-ws.org/Vol-4173/T3-1.pdf)
- CSR-L: cross-encoder rerankers also degrade on code-switched queries (Qwen3-Reranker-8B −6.67; bge-reranker-v2-m3 and jina-reranker-v3 about −3). On CS-MTEB, reranking is the most fragile task. **[verified]** — [CSR-L / CS-MTEB](https://arxiv.org/html/2604.17632v1)
- RRF itself comes from Cormack, Clarke and Buettcher (SIGIR 2009), which is outside the 2019–2026 window. It is the standard k = 60 rank fusion. **[unverified, from memory]**

### Inferences
- Design choice: use RRF (k = 60) over BM25-native, BM25-on-transliterated query and binary dense, each taking the top 50–100. RRF needs no score calibration across languages and no extra model.
- A cross-encoder re-ranker (for example bge-reranker-v2-m3, about 568M parameters) is probably too large for a watch. It is better to drop the re-ranker and spend the budget on the reader, or use int8 rescoring of dense vectors as a "free" re-rank.

### Gaps
- I did not find a published gain for a small (<100M) multilingual cross-encoder on MIRACL-hi/bn.
- I did not fetch an RRF-vs-interpolation comparison on MIRACL.

## 5. Cross-lingual retrieval (Hindi/Bangla query to English passage)

### Takeaway
Multilingual dense models handle cross-lingual retrieval much better than BM25. On MKQA (queries in many languages, English passages), BGE-M3 dense gets Recall@100 75.1 vs BM25 39.9. XOR-TyDi has Bengali (not Hindi) to English questions.

### Cited Findings
- MKQA cross-lingual (queries in about 25 languages, English Wikipedia passages), average Recall@100: BM25 39.9; mE5-large 70.9; BGE-M3 Dense 75.1; BGE-M3 All 75.5. Recall@20: BM25 28.1, mE5-large 63.5, M3 Dense 67.8, M3 All 68.8. **[verified]** — [BGE-M3](https://arxiv.org/html/2402.03216v4)
- XOR QA / XOR-TyDi (Asai et al., NAACL 2021): 40k native-speaker questions in 7 languages, retrieving from English Wikipedia. Tasks are XOR-Retrieve, XOR-English Span and XOR-Full. Licence is CC BY-SA 4.0. **[verified]** — [XOR QA paper](https://arxiv.org/abs/2010.11856), [XOR QA site](https://nlp.cs.washington.edu/xorqa/)
- The 7 XOR languages are Arabic, Bengali, Finnish, Japanese, Korean, Russian and Telugu. Hindi is not included. **[unverified, from memory; the fetched pages did not list them]**

### Inferences
- Design choice: index English passages in the same multilingual dense space as hi and bn passages. One shared index means a Hindi or Bangla query reaches English passages without translation. BM25 is only useful for the same-language path.
- Translating the query to English on the watch would cost an extra seq2seq model, so a shared multilingual embedding is the smaller option.

### Gaps
- I did not fetch per-language MKQA numbers for hi and bn, or mE5-small (not large) cross-lingual numbers.
- I did not fetch the XOR-Retrieve translate-then-retrieve vs multilingual-dense comparison from the XOR paper.

## 6. RAG with small LMs (<1B): faithfulness, extractive vs generative, abstention, citations

### Takeaway
The evidence says that LLMs, especially smaller open ones, hallucinate when the retrieved passages do not contain the answer. Multilingual RAG benchmarks covering hi and bn (NoMIRACL, MIRAGE-Bench) show open models well behind GPT-4-class models. Refusal and citation training (Trust-Align) improves grounded refusal a lot, but was shown on 0.5B–8B models in English. For a sub-1B reader on a watch, the safe design is extractive-first with an explicit retrieval-score threshold for "I don't know".

### Cited Findings
- NoMIRACL (Thakur et al., EMNLP Findings 2024): multilingual relevance-assessment benchmark over 18 languages built from MIRACL. It measures hallucination rate (answering when no passage is relevant) and error rate (failing to recognise relevant passages). LLaMA-2 and Orca-2 hallucinate over 88% of the time on the non-relevant subset. Mistral and LLaMA-3 hallucinate less but have error rates up to 74.9%. GPT-4 has the best trade-off. **[verified; whether hi and bn are among its 18 languages was not confirmed on the abstract page, though it is built from MIRACL, which has both]** — [NoMIRACL](https://arxiv.org/abs/2312.11361)
- MIRAGE-Bench (Thakur et al., NAACL 2025): multilingual RAG generation benchmark on 18 languages including bn and hi, built on MIRACL, scored with heuristics plus LLM-as-judge. Proprietary and large open models dominate. GPT-4o-generated training data improves 7–8B open models. **[verified via ACL Anthology / search]** — [MIRAGE-Bench](https://aclanthology.org/2025.naacl-long.14)
- Trust-Score / Trust-Align (Song et al., ICLR 2025): Trust-Score measures grounded refusals, answer correctness and citation support, separately from retriever quality. Trust-Align (preference alignment on about 19K examples with refusal samples) improves 26 of 27 models on ASQA, QAMPARI and ELI5. The ablation shows refusal samples matter most. Exact gains differ between arXiv versions (for example, LLaMA-3-8B +12.56 / +36.04 / +17.69 over FRONT in v4), so check the final ICLR PDF before quoting. **[verified via search snippets; numbers vary by version]** — [Trust-Align](https://arxiv.org/abs/2409.11242)
- MobileRAG (arXiv July 2025) ran on-phone RAG with Qwen2.5-0.5B, Qwen2.5-1.5B and DeepSeek-R1-1.5B as readers and GTE-Small (about 33M) as the embedder, with BERTSUM compression of retrieved text. This shows a 0.5B reader is a working configuration on a phone. It reports no faithfulness or abstention metrics. **[verified]** — [MobileRAG](https://arxiv.org/html/2507.01079v1)

### Inferences
- Design choice, abstention: put an explicit gate before the reader. If the top fused retrieval score (or a small relevance classifier) is below a threshold tuned on MIRACL-hi/bn dev with NoMIRACL-style non-relevant sets, answer "I don't know". Do not rely on a sub-1B generator to refuse by itself; NoMIRACL shows even 7B models answer over 88% of unanswerable cases.
- Design choice, answer form: prefer extractive answers (span or sentence selection from the top passage, as in TyDi QA / IndicQA style). Use the small generator only to rephrase the selected sentence. Every answer always cites the passage ID or title. Extractive answers make citations correct by construction.
- If a generative reader is fine-tuned, include refusal examples (Trust-Align style) in hi, bn and code-mixed forms, and evaluate with Trust-Score-like metrics (grounded refusal, citation support).

### Gaps
- I found no paper that measures faithfulness or abstention for sub-1B readers in Hindi or Bengali.
- I did not find R-Tuning, Self-RAG or similar refusal results for models under 1B in this session.
- MIRAGE-Bench per-language small-model scores were not fetched.

## 7. On-device / edge retrieval systems with memory-mapped indexes (latency, memory)

### Takeaway
Two recent systems papers show that a full in-RAM vector index does not fit on edge devices, and that disk (flash)-resident indexes with caching or online embedding are the working approach. Their test hardware (8 GB Jetson Orin Nano, 8 GB Galaxy S24) is far larger than a watch (about 1–2 GB RAM), so a watch needs a much smaller design.

### Cited Findings
- EdgeRAG (Seemakhupt et al., arXiv Dec 2024; UVA / Google / Waterloo): naively keeping the whole index in main memory "would not fit into the memory of mobile platforms", and storing it on disk adds large access latency. EdgeRAG prunes second-level IVF embeddings and recomputes them online, precomputes them for large tail clusters, and caches adaptively. Result: 1.8x faster time-to-first-token than an IVF baseline on average (3.82x on larger datasets), with recall and generation scores within 5% of a flat index. Tested on an Nvidia Jetson Orin Nano with 8 GB shared memory. **[verified via search snippets of arXiv]** — [EdgeRAG](https://arxiv.org/abs/2412.21023)
- MobileRAG (arXiv July 2025): EcoVector index (disk-resident IVF with small per-cluster graphs of about 200–300 points) plus Selective Content Reduction. On a Samsung Galaxy S24 (8 GB): search 1.72–8.89x faster at 0.93 recall@10 on SIFT, TTFT 1.18–1.41x faster, 10.7–54.5% less memory, 24.4–40.2% less power. Retrieval-phase energy is 61–75% lower than EdgeRAG. SCR cuts reader input by 7–42% with no reported accuracy loss. **[verified]** — [MobileRAG](https://arxiv.org/html/2507.01079v1)
- Binary embeddings of 41M Wikipedia passages took 5.2 GB in RAM vs about 200 GB in float32. **[verified, blog]** — [HF embedding quantization](https://huggingface.co/blog/embedding-quantization)

### Inferences
- Design choice: keep everything except small headers on flash and memory-map it. That covers the BM25 postings, the binary vector file and the int8 rescoring file. Use IVF-style clustering of the binary codes so that a query reads only a few clusters, and use Hamming distance with popcount on the CPU.
- Keep the corpus small enough for a watch: for example, a curated subset of hi, bn and en Wikipedia (lead sections or MIRACL passages from frequently viewed articles), not full dumps. Full MIRACL-hi (506k passages) as binary vectors is about 24 MB, which is feasible. The passage text itself is the larger storage cost.
- Apply a SCR-style step (send only the top sentences to the reader) to cut reader latency on the watch.

### Gaps
- I found no paper reporting retrieval latency or memory on a smartwatch (Apple Watch or Wear OS).
- EdgeRAG and MobileRAG absolute memory numbers (MB) were not extracted; MobileRAG has them only in a figure.

## 8. Public datasets and licences

### Takeaway
All the core benchmarks are under permissive or share-alike licences that allow research use and redistribution of derived indexes, with attribution (and share-alike for CC BY-SA sources).

### Cited Findings
- MIRACL: Apache 2.0; 18 languages including hi and bn. **[verified]** — [MIRACL paper](https://arxiv.org/abs/2210.09984)
- XOR-TyDi QA: CC BY-SA 4.0. **[verified]** — [XOR QA site](https://nlp.cs.washington.edu/xorqa/)
- IndicQA (AI4Bharat, part of the IndicXTREME collection): CC BY 4.0. Languages include Bengali and Hindi, among about 10–11 Indic languages. Per-language sizes are not on the card. **[verified licence; source paper not confirmed on card]** — [IndicQA HF card](https://huggingface.co/datasets/ai4bharat/IndicQA)
- Aksharantar / IndicXlit: "open-source licenses", exact licence not named on the abstract page. **[partly verified]** — [Aksharantar](https://arxiv.org/abs/2205.03018)
- FIRE CMIR overview paper is CC BY 4.0. The dataset licence was not stated in the extracted text. **[verified for the paper only]** — [FIRE 2025 CMIR overview](https://ceur-ws.org/Vol-4173/T3-1.pdf)
- NoMIRACL: the article is CC BY-SA 4.0. The dataset licence is in the GitHub repo and was not checked. **[partly verified]** — [NoMIRACL](https://arxiv.org/abs/2312.11361)
- TyDi QA (Clark et al., TACL 2020): Apache 2.0. Mr.TyDi: Apache 2.0. Wikipedia text dumps (hi, bn, en): CC BY-SA 4.0 (older dumps: CC BY-SA 3.0 and GFDL). **[unverified, from memory]**

### Inferences
- A watch index built from Wikipedia passages is a derivative of CC BY-SA content. Shipping it requires attribution, and the passage text keeps share-alike terms. Show article titles as citations, which also covers attribution.
- MIRACL hi/bn dev plus NoMIRACL non-relevant sets give a ready, licensed evaluation set for both retrieval and abstention. XOR-TyDi (bn) covers cross-lingual retrieval. A Hinglish/Banglish romanised query set has to be created in-house.

### Gaps
- Licences of TyDi QA, Mr.TyDi, IndicXlit models, the FIRE CMIR data and the NoMIRACL data were not confirmed in this session. Check their GitHub or Hugging Face cards.
- Hindi is not in XOR-TyDi or Mr.TyDi (unverified), so there is no Hindi-to-English cross-lingual QA benchmark among these. MKQA (Apple, CC BY-SA 3.0 per memory, unverified) includes Hindi? Not checked.
