# Small streaming on-device ASR for Hindi, Bangla, English and code-mixed Hinglish/Banglish (5-20M params, Apple Watch, offline)

Scope note: about 18 searches and fetches. Numbers come from primary pages (arXiv abstracts, ISCA, OpenSLR, Hugging Face cards, GitHub READMEs) unless flagged. Some ISCA PDFs could not be parsed as text, so a few per-team figures are missing; they are listed under Gaps.

## Which small streaming ASR architectures work best under ~20M parameters, and what WER/CER do they report?

### Takeaway
The best-documented small streaming design is a causal Zipformer encoder with a pruned RNN-T (transducer) head and a stateless predictor (icefall / k2). A third-party 5.5M-parameter version gets about 6.7% / 16.1% streaming WER on LibriSpeech dev-clean/dev-other with 320 ms chunks. Moonshine (27-34M) and Whisper-tiny (39M) are larger than our budget. Whisper-tiny is also not streaming, and Moonshine streams only in its 2026 v2 version. For a model trained from scratch at 5-20M, use a streaming Zipformer transducer, not a Whisper-style seq2seq decoder.

### Cited Findings
- **Zipformer** (Yao et al., Xiaomi / Next-gen Kaldi; arXiv 2310.11230, published at ICLR 2024). The encoder downsamples to several frame rates in a U-Net-like way and uses the ScaledAdam optimiser. The icefall LibriSpeech recipe lists **Zipformer-small at 23.2M parameters, 2.42% / 5.73% WER on test-clean/test-other** (non-streaming, LibriSpeech 960 h only, 50 epochs on 2 GPUs) — [Zipformer paper](https://arxiv.org/pdf/2310.11230); [icefall](https://github.com/k2-fsa/icefall) (the figure came through a search snippet of the icefall README and was not checked in RESULTS.md).
- **Streaming small Zipformer** trained on about 20k h of Chinese and English: transducer 8.15% / 16.91% on LibriSpeech test-clean/test-other, and the **CTC head is much worse at 19.4% / 29.66%**. The card gives about 35M parameters for the transducer and about 25M for CTC. This is the clearest evidence that a transducer beats CTC at small scale — [pkufool/zipformer-small-streaming](https://huggingface.co/pkufool/zipformer-small-streaming); [pkufool/zipformer-small](https://huggingface.co/pkufool/zipformer-small)
- **sanoASR** (third party, Ampixa Labs, Apache-2.0) is a causal Zipformer transducer with a 2-token stateless predictor and 500-piece BPE.
  - Size: **5.54M parameters = 6.7 MB int8**, and 1.99M parameters = 2.6 MB int8.
  - Streaming WER: 6.72% / 16.11% for 5M and 11.29% / 23.47% for 2M (dev-clean/dev-other, int8, greedy, no LM, 320 ms chunks). At 640 ms chunks the 5M model gets 5.90% / 14.76%.
  - Compute: about 214M MACs per second of audio.
  - Training: LibriSpeech only, about 17 GPU-hours on one RTX 4090.
  - Robustness: the 2M model gets about 40% WER on VoxPopuli, so out-of-domain robustness is poor.
  - [sanoASR card](https://huggingface.co/ampixa/sanoasr)
- **Moonshine** (Useful Sensors, arXiv 2410.15608, 2024) is an encoder-decoder transformer with RoPE that handles variable-length input with no 30 s padding.
  - Speed: Tiny needs about **5x less compute than Whisper tiny.en** for a 10 s clip, with no WER increase.
  - Size: the Tiny model is 27M parameters.
  - WER: Open ASR leaderboard average 12.66 vs 12.81 for Whisper tiny.en. On LibriSpeech clean/other it gets 4.52 / 11.71 vs 5.66 / 15.45.
  - [Moonshine abstract](https://arxiv.org/abs/2410.15608); [paper PDF](https://arxiv.org/pdf/2410.15608) (per-set numbers came through a search summary)
- **Flavors of Moonshine** (arXiv 2509.02523, 2025): monolingual 27M Tiny models for Arabic, Chinese, Japanese, Korean, Ukrainian and Vietnamese average **48% lower WER/CER than Whisper Tiny**. Their claim is that small models do better monolingual than multilingual. There is no Indic model — [Flavors of Moonshine](https://arxiv.org/abs/2509.02523)
- **Moonshine Streaming Tiny** (2026, arXiv 2602.12241) has **34M parameters**. The model card lists an Open ASR average WER of about 12 and RTFx 847, and the paper gives 19.03 WER on AMI — [model card](https://huggingface.co/UsefulSensors/moonshine-streaming-tiny); [v2 paper](https://arxiv.org/pdf/2602.12241) (I did not read the full tables)

### Inferences
- At 5-20M parameters a **streaming Zipformer encoder (about 10-15M) with a pruned RNN-T head and a stateless predictor** is the evidence-backed default. The CTC head lost 11-13 WER points to the transducer in the same small model.
- A useful target: a LibriSpeech-only 5.5M transducer already gets about 6.7% clean WER. Our trilingual model will need more capacity, roughly 12-20M, plus noise and speed augmentation, because the 2M/5M models degrade badly out of domain.
- Small models gain from specialising (Flavors of Moonshine). If one shared model under 20M underperforms, consider per-language-pair models, such as a Hindi+English model and a Bangla+English model.

### Gaps
- I did not check Squeezeformer (NeurIPS 2022), the Conformer-S/M parameter-WER tables, or the full icefall streaming RESULTS.md for official streaming-small parameter counts and WERs.
- I could not confirm Moonshine's per-dataset English WERs from the PDF itself.

## Published work on Indian-language and code-mixed ASR: key results for Hindi, Bangla, Hindi-English, Bengali-English

### Takeaway
AI4Bharat's IndicWhisper (Vistaar, Interspeech 2023) is the reference for Hindi and Bangla, with about 10-25% WER depending on the benchmark. The only public code-switched Hinglish/Banglish speech benchmark found is MUCS 2021, where the baseline was 32.45% WER and wav2vec2-class systems reached about 22% (Hi-En) and 28% (Bn-En). A 5-20M from-scratch model should expect to land above these numbers.

### Cited Findings
- **Vistaar / IndicWhisper** (Bhogale et al., Interspeech 2023, arXiv 2305.15386): Whisper fine-tuned on **10.7k h of public data in 12 Indian languages**.
  - Overall: lowest WER on 39 of 59 benchmarks, with an average reduction of 4.1 WER points. Hindi average **13.6 WER** vs Google STT 23.9, Azure 20.0 and Nvidia-large 18.6.
  - Models are MIT-licensed.
  - [arXiv](https://arxiv.org/pdf/2305.15386); [Interspeech PDF](https://www.isca-archive.org/interspeech_2023/bhogale23_interspeech.pdf); [GitHub](https://github.com/AI4Bharat/vistaar)
- IndicWhisper WER by benchmark — [Vistaar GitHub](https://github.com/AI4Bharat/vistaar):

  | Benchmark | Hindi | Bangla |
  |---|---|---|
  | Kathbath | 10.3 | 16.6 |
  | Kathbath-Hard | 12.0 | 19.4 |
  | CommonVoice | 11.4 | 24.7 |
  | FLEURS | 15.0 | 20.9 |
  | IndicTTS | 7.6 | 18.8 |
  | MUCS | 12.0 | n/a |
  | Gramvaani (phone speech) | 26.8 | n/a |

  The README contradicts itself on Hindi: another table swaps the CommonVoice and FLEURS values (15.0 and 11.4).
- **MUCS 2021** (Diwan et al., Interspeech 2021, arXiv 2104.00235): the multilingual subtask covers 6 low-resource Indian languages, and the code-switching subtask covers Hindi-English and Bengali-English. Baselines were **30.73% (multilingual) and 32.45% (code-switching)** WER — [arXiv](https://arxiv.org/abs/2104.00235); [ISCA](https://www.doi.org/10.21437/INTERSPEECH.2021-1339)
- MUCS code-switching data (OpenSLR 104) comes from **spoken tutorials on technical topics**, so the code-switching is mostly English technical terms. Hi-En is 89.86 h train and 5.18 h test; Bn-En is 46.11 h train and 7.02 h test — [OpenSLR 104](https://www.openslr.org/104/)
- Hussein et al. (arXiv 2106.05885, 3rd place in the MUCS CS track) report 14.1% (Hi-En) and 27.1% (Bn-En) relative WER gains over their own baseline — [arXiv 2106.05885](https://arxiv.org/abs/2106.05885)
- A wav2vec 2.0 study (arXiv 2203.16578) reports **21.77 WER on Hindi-English and 28.27 on Bengali-English** — [arXiv 2203.16578](https://arxiv.org/pdf/2203.16578v2.pdf) (from a search summary; I did not check it in the PDF)
- Srivastava et al. 2019 (Microsoft, arXiv 1906.09426) build end-to-end grapheme ASR for code-switched Hindi-English with under 50 h of data. Multitask learning and corpus balancing help — [arXiv 1906.09426](https://arxiv.org/pdf/1906.09426)
- Code-switched TTS augmentation (arXiv 2010.05549): a char-level CTC-attention model for Hi-En **tends to stay in the dominant Hindi matrix language and under-produces English switches**. The authors add a loss term favouring English characters and augment with synthetic code-switched TTS speech — [arXiv 2010.05549](https://arxiv.org/pdf/2010.05549)
- **LAHAJA** (Javed et al., Interspeech 2024, arXiv 2408.11440) is a 12.5 h multi-accent Hindi benchmark with 132 speakers from 83 districts. Existing models do poorly on it, worst for North-East and South Indian speakers and named-entity-heavy speech. A model trained on speaker-diverse multilingual data does better — [arXiv](https://arxiv.org/abs/2408.11440); [ISCA](https://www.isca-archive.org/interspeech_2024/javed24_interspeech.html)
- **IndicVoices** (Javed et al., ACL Findings 2024, arXiv 2403.01926) has 7,348 h in the paper: 9% read, 74% extempore and 17% conversational, from 16,237 speakers in 145 districts and 22 languages. AIKosh now lists about 23.7k h from 51k speakers, probably a later release — [ACL Anthology](https://aclanthology.org/2024.findings-acl.639.pdf); [AIKosh](https://aikosh.indiaai.gov.in/home/datasets/details/indicvoices.html)

### Inferences
- Pre-register MUCS Hi-En / Bn-En test WER as the code-mixed target, with reference points of 32.45% (baseline) and about 22% / 28% (wav2vec2-class). Evaluate Hindi on Kathbath, FLEURS and LAHAJA, and Bangla on Kathbath and FLEURS, against IndicWhisper.
- MUCS speech is lecture-domain technical code-switching. Voice-assistant Hinglish (short commands, casual speech) is not covered, so plan synthetic code-switched augmentation via TTS or concatenation. Also add a bias or balancing term so the model does emit English tokens.
- Accent diversity matters more than raw hours (LAHAJA), so use IndicVoices' extempore and speaker-diverse data, not only read speech.

### Gaps
- I could not find per-team top WERs from the official MUCS 2021 leaderboard (the ISCA PDF did not parse).
- I did not verify IndicConformer (AI4Bharat, NeMo) parameter counts and WERs.
- I found no published code-mixed ASR model under 20M parameters.
- I found no public Banglish voice-assistant speech data beyond MUCS Bn-En.

## Output units: characters vs subwords vs bytes for multi-script code-mixed speech; romanised vs native script

### Takeaway
Small transducers commonly use about 500 BPE pieces. Indic code-mixed work mostly uses graphemes or a single unified script: either English kept in Latin script, or everything transliterated into Devanagari with similar-sounding characters merged. I found no direct published comparison of romanised vs native-script output for Hinglish.

### Cited Findings
- sanoASR and icefall small transducers use a **500-piece BPE** vocabulary — [sanoASR](https://huggingface.co/ampixa/sanoasr)
- Verma, Shree & Modi (Interspeech 2023), "ASR for Low Resource and Multilingual Noisy Code-Mixed Speech": they **transliterate all text into Devanagari and merge similar-sounding characters into shared classes**. They report gains over baselines (the abstract gives no WER figure), and the system is used in call centres — [ISCA](https://www.isca-archive.org/interspeech_2023/verma23_interspeech.html)
- A two-stage transliteration approach (arXiv 2410.14709, 2024) maps several Indic scripts into Devanagari for a multilingual end-to-end ASR. The authors argue it cuts the number of modelling units and confusion between similar sounds — [arXiv 2410.14709](https://arxiv.org/html/2410.14709v1)
- Srivastava et al. 2019 use grapheme outputs for Hi-En code-switched end-to-end ASR — [arXiv 1906.09426](https://arxiv.org/pdf/1906.09426)

### Inferences
- Recommended design: a **shared unit inventory of about 500-1000 SentencePiece pieces**, trained on mixed native-script text (Devanagari + Bengali + Latin for English words), with balanced sampling per script so Latin pieces are not crowded out.
- An alternative worth testing as a controlled ablation: map Bengali script into Devanagari, or into a common Indic phonetic space, so Hindi and Bangla share units. Then transliterate back at output using the language ID.
- Avoid raw bytes for ASR. Devanagari and Bengali use 3 UTF-8 bytes per character, which roughly triples output length for a transducer. That is an inference; I found no paper comparing this.
- Normalise MUCS transcripts to one convention before training (see the gap below).

### Gaps
- OpenSLR 104 does not say which script the MUCS code-switched transcripts use (native+Latin vs all-native). I could not confirm this.
- I found no paper directly comparing romanised and native-script targets for Hinglish ASR WER.

## Public datasets (Hindi, Bangla, English, code-mixed) and licences

### Takeaway
Most core Indic sets are CC BY 4.0, which allows research and redistributing trained models with attribution. The MUCS code-switched data and OpenSLR 53 Bangla are CC BY-SA 4.0: share-alike may be argued to reach released weights, so check with legal or at least flag it. Several AI4Bharat sets are gated, and Kathbath and Shrutilipi have conflicting licence statements.

### Cited Findings
| Dataset | Content | Licence (as found) | Source |
|---|---|---|---|
| IndicVoices | 22 languages incl. hi, bn; 7.3k h (paper), about 23.7k h (later release); mostly extempore | CC BY 4.0 | [HF card](https://huggingface.co/datasets/ai4bharat/IndicVoices), [AIKosh](https://aikosh.indiaai.gov.in/home/datasets/details/indicvoices.html) |
| IndicVoices-R (TTS-oriented) | Bengali 111.99 h, Hindi also included | CC BY 4.0 | [AI4Bharat](https://ai4bharat.iitm.ac.in/indicvoices_r) |
| MUCS 2021 code-switched (SLR104) | Hi-En 95 h, Bn-En 53 h, spoken tutorials | **CC BY-SA 4.0** | [OpenSLR 104](https://www.openslr.org/104/) |
| OpenSLR 53 Large Bengali ASR | about 196k utterances, 13.6 GiB | **CC BY-SA 4.0** | [OpenSLR 53](https://www.openslr.org/53/) |
| FLEURS | 102 languages incl. hi, bn, en; about 12 h/language; read Wikipedia sentences | CC BY 4.0 | [FLEURS paper](https://arxiv.org/pdf/2205.12446), [HF README](https://huggingface.co/datasets/google/fleurs/blob/main/README.md?code=true) |
| Svarah | Indian-accented English | CC BY 4.0 (gated) | [HF](https://huggingface.co/datasets/ai4bharat/Svarah) |
| LAHAJA | 12.5 h multi-accent Hindi benchmark | CC BY 4.0 (gated) | [HF](https://huggingface.co/datasets/ai4bharat/Lahaja) |
| Kathbath | read speech, 12 Indic languages | Card says packaging CC0; a third-party newsletter says CC BY 4.0 (**conflict**); gated | [HF](https://huggingface.co/datasets/ai4bharat/Kathbath), [IITH newsletter](https://pr.iith.ac.in/newsletter/download/24/KID%2020250306.pdf) |
| Shrutilipi | about 6.4k h All India Radio news, 12 languages | AI4Bharat says packaging CC0 but **it does not own the AIR audio/text**; the newsletter says CC BY 4.0 (**conflict**) | [AI4Bharat](https://ai4bharat.iitm.ac.in/?p=1129), [IITH newsletter](https://pr.iith.ac.in/newsletter/download/24/KID%2020250306.pdf) |
| LibriSpeech (English) | 960 h | CC BY 4.0 | [sanoASR card](https://huggingface.co/ampixa/sanoasr) |
| IndicWhisper models | fine-tuned Whisper | MIT | [Vistaar](https://github.com/AI4Bharat/vistaar) |

### Inferences
- Clean licence core for a releasable model: IndicVoices + FLEURS + LibriSpeech + Svarah (all CC BY 4.0). Add Common Voice if CC0 is confirmed.
- Use MUCS and OpenSLR 53 (CC BY-SA) for training only if the project is willing to treat the released weights as possibly share-alike. Otherwise use MUCS only as an evaluation set.
- Shrutilipi is the largest Indic source, but rights in the underlying broadcast content are unclear. Treat it as research-only.

### Gaps
- **Common Voice licence (CC0)** and its Hindi/Bengali hours were not verified in this pass.
- Exact Hindi and Bangla hours in the current IndicVoices release were not found.
- The Kathbath and Shrutilipi conflicts are unresolved; read the licence files on the official pages.
- Hours for OpenSLR 53 are not stated on its page.

## Streaming latency and memory on mobile/wearable CPUs

### Takeaway
I found almost no published latency or memory figures for small ASR on watches or phones. The best proxies are: sanoASR 5M runs at 5.6x real time in a desktop browser with 320 ms chunks and about 470 ms to first output, and Moonshine has 5x lower compute than Whisper-tiny. Measure on the device ourselves, using user-perceived latency rather than RTF.

### Cited Findings
- sanoASR 5M streaming: 320 ms chunks with 128 frames of left context; the first chunk needs about 470 ms of audio. It runs at **5.6x real time on an i5-10400 desktop browser (WASM)**. The authors give no runtime RAM figures and did not test on phones — [sanoASR](https://huggingface.co/ampixa/sanoasr)
- Moonshine Tiny: about 5x less compute than Whisper tiny.en on 10 s clips — [arXiv 2410.15608](https://arxiv.org/abs/2410.15608)
- Shangguan et al. 2021 (arXiv 2104.02207) argue that model size, FLOPs and RTF correlate poorly with **user-perceived latency** on embedded devices, so that should be measured directly — [arXiv 2104.02207](https://arxiv.org/pdf/2104.02207v2)
- Google's streaming on-device RNN-T work (arXiv 2003.12710, 2020) defines endpointer latency (time to mic-close after speech ends) as a key metric — [arXiv 2003.12710](https://arxiv.org/pdf/2003.12710)
- Nemotron Speech Streaming (arXiv 2604.14493, 2026) is a cache-aware streaming conformer transducer. At about 600M parameters it is far above our budget, but in int4 it gets about 8.2% average streaming WER faster than real time on CPU, with 0.56 s algorithmic latency. Its RTFx is the inverse of RTF — [arXiv 2604.14493](https://arxiv.org/html/2604.14493v1)
- WhisperKit (arXiv 2507.10860) covers on-device real-time ASR on Apple hardware — [arXiv 2507.10860](https://arxiv.org/html/2507.10860v1) (not read in detail)

### Inferences
- Budget at roughly 15M parameters int8: about 15 MB of weights, and a few hundred million MACs per second of audio by scaling from sanoASR's 214M MACs/s at 5.5M. That should be within reach of the Apple Watch CPU or ANE via Core ML, but this is unverified and must be measured.
- Use chunks of about 320 ms with limited left context (cache-aware streaming) and report first-token latency, endpoint latency, peak RAM and battery use.

### Gaps
- I found no published ASR benchmarks on Apple Watch or Wear OS.
- I found no runtime memory figures for any model under 20M.
- I did not read the WhisperKit Apple Watch figures.
