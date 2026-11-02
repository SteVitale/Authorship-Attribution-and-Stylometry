# Datasets Used in the Papers of the Evolution Document

Group 12 · Human Language Technologies

This file lists, for every paper cited in *Authorship Attribution: How the Field Evolved*, the datasets used and the type of text they contain.

*AA* = authorship attribution (closed set of authors). *AV* = authorship verification (same author or not).

## 1. Overview

| # | Paper | Task | Datasets | Text type |
| :-- | :-- | :-- | :-- | :-- |
| 1 | Stamatatos (2009) | Survey | None (survey) | n/a |
| 2 | Fabien et al. (2020), BertAA | AA | Enron Email, IMDb / IMDb62, Blog Authorship | Emails, movie reviews, blog posts |
| 3 | Altakrori et al. (2021) | AA (topic confusion) | Extended Guardian (13 authors, 4 topics) | Newspaper opinion articles |
| 4 | Rivera-Soto et al. (2021), LUAR | AV / retrieval | Amazon reviews, fanfiction.net stories, Reddit comments | Reviews, fiction, social media |
| 5 | Wegmann et al. (2022) | Style representation (CAV) | Reddit conversations (100 subreddits); STEL data for evaluation | Social media; paraphrase sentences |
| 6 | Granados et al. (2011) | Text clustering | Not listed here | n/a |
| 7 | Stamatatos (2017), EACL | AA and AV | CCAT-10, Guardian, PAN-2014, PAN-2015 | News, opinion, essays, reviews, **novels** |
| 8 | Stamatatos (2018), JASIST | AA | A controlled corpus with varied topics and genres (likely CMCC) | Mixed genres |
| 9 | Halvani & Graner, POSNoise | AV | 7 English corpora, including **Gutenberg fiction** | Fiction, wiki talk, papers, chats, news, forum, Reddit |
| 10 | Barlas & Stamatatos (2020) | AA (cross-domain) | CMCC (21 authors) | Mixed genres and topics |
| 11 | Tyo et al. (2022 / 2023), VALLA | AA and AV | CCAT50, CMCC, Guardian, IMDb62, Blogs50, BlogsAll, PAN20/21, Amazon, **Gutenberg** | News to books |
| 12 | Rivera Soto et al. (2026), STEB | Style embeddings | 96 datasets, 7 languages | Very mixed |

## 2. Paper by paper

### 1. Stamatatos (2009), *A Survey of Modern Authorship Attribution Methods*
A survey. It does not run its own experiments, so there is no dataset to list.

### 2. Fabien et al. (2020), *BertAA*
Task: closed-set AA, in-domain. Models: `bert-base-cased` (512 tokens) and an ensemble with logistic regression on stylometric and character n-gram features. Baselines: word-level TF-IDF + logistic regression (with stemming and stop-word removal), stylometric features only, character n-grams only.

| Dataset | Text type | Details |
| :-- | :-- | :-- |
| Enron Email corpus (Klimt & Yang, 2004) | Business emails | "Sent" folders of about 160 employees. After removing emails under 10 tokens and those containing the sender's name: about 130,000 emails, 150 tokens on average. |
| IMDb Authorship Attribution corpus (Seroussi et al., 2014) | Movie reviews | 271,000 reviews by 22,116 authors, 12.3 texts per author, 121 tokens on average. Experiments use the top-N authors of the full corpus. |
| IMDb62 | Movie reviews | Subset of IMDb: 62 authors, 1,000 reviews each. |
| Blog Authorship Corpus (Schler et al., 2006) | Blog posts (blogger.com, up to 2004) | More than 680,000 posts by more than 19,000 authors, 35 posts per author on average. Shortest texts of the three. |

**Setup.** Top-N authors by number of texts, with N = 5, 10, 25, 50, 75, 100 (IMDb62 uses its fixed 62 authors). Stratified 20% test split.

### 3. Altakrori et al. (2021), *The Topic Confusion Task* (Findings of EMNLP 2021)
Task: closed-set AA under a new evaluation scenario where author–topic pairings are swapped between training and test.

| Dataset | Text type | Details |
| :-- | :-- | :-- |
| Extended Guardian dataset (curated by the authors from the original Guardian corpus of Stamatatos, 2013) | Newspaper opinion articles | 13 authors, 4 topics (Politics, Society, UK, World), 508 articles, about 39 articles per author, about 1,050 words per article. Table 1 of the paper lists 3,125,347 "words" in total, which does not match its own per-author and per-article figures (about 530K words); it may be a character count. Collected through the Guardian API, cleaned and balanced. |

**Models compared.** Linear SVM on stylometric features (371), character, word and POS n-grams, text-distortion masking (Stamatatos); frozen BERT / RoBERTa classifiers; author-profile BERT / RoBERTa (Barlas & Stamatatos). POS tagger: Stanford CoreNLP.

### 4. Rivera-Soto et al. (2021), *Learning Universal Authorship Representations* (LUAR)
Task: authorship verification as retrieval (metrics R@8 and MRR). Model: SBERT with attention-based aggregation, trained with a contrastive loss.

| Dataset | Text type | Details |
| :-- | :-- | :-- |
| Amazon reviews (Ni et al., 2019) | Product reviews | Authors with at least 100 reviews: 135K authors; 100K for training, 35K for evaluation. |
| Fanfiction (training set of PAN 2020, Bevendorff et al., 2020) | Short stories from fanfiction.net | 278,169 stories by 41,000 authors. Evaluation: 16,456 authors with exactly two stories each (one query, one target). |
| Reddit comments (Pushshift, Baumgartner et al., 2020) | Social media comments | Training: 1M authors with at least 100 comments. Evaluation set from Andrews & Bishop (2019), later than the training data. |

**Masking experiment.** Random subword masking while training on Amazon; the models are then tested on all three domains.

### 5. Wegmann, Schraagen & Nguyen (2022), *Same Author or Just Same Topic?* (RepL4NLP @ ACL 2022)
Task: training and evaluating style representations with contrastive authorship verification (CAV). Models: Siamese `bert-base-uncased`, `bert-base-cased`, `roberta-base` (Sentence-Transformers).

| Dataset | Text type | Details |
| :-- | :-- | :-- |
| Reddit sample from 2018, via ConvoKit | Conversations | 100 active English-language subreddits; 600 conversations per subreddit, each with at least 10 posts. Authors split 70 / 15 / 15 into train, dev and test. 210k / 45k / 45k tasks per content-control level (conversation, domain, none). |
| STEL (Wegmann & Nguyen, 2021) | Paraphrase sentence pairs | 1,830 tasks over four style dimensions: formal vs informal (815), complex vs simple (815), number substitution (100), contractions (100). Built from Rao & Tetreault (2018), Xu et al. (2016) and Yahoo! Answers (L6). |
| STEL-Or-Content | Same sentences, new task | Variation of STEL introduced in the paper, to test whether a model prefers style or content. |

### 6. Granados et al. (2011), text distortion for clustering
A text-clustering paper rather than an authorship paper; its datasets are not listed here.

### 7. Stamatatos (2017), *Authorship Attribution Using Text Distortion* (EACL 2017)
Method: `DV-MA` / `DV-SA` text distortion (frequent words from the BNC kept, other words masked), then linear SVM on character or token n-grams (AA) and the profile-based method of Potha & Stamatatos (AV).

| Dataset | Task | Text type | Details |
| :-- | :-- | :-- | :-- |
| CCAT-10 (subset of Reuters RCV1) | AA | Corporate and industrial news | 10 authors, 100 texts each, fixed train / test sets of equal size. Topic-specific: each author writes on consistent subjects. |
| Guardian | AA | Opinion articles and book reviews | 13 authors, 4 topics (politics, society, UK, world), plus book reviews. At most 10 texts per author per category. Used for cross-topic and cross-genre tests. |
| PAN-2014 (6 corpora) | AV | Dutch essays, Dutch reviews, English essays, **English novels**, Greek news, Spanish news | Each problem stays within one genre and topic. |
| PAN-2015 (4 corpora) | AV | Dutch (cross-genre), English and Greek (cross-topic), Spanish (mixed) | Documents in a problem can differ in genre and topic. |

**Reported outcome.** On CCAT-10 the unmasked baseline scored highest; distortion improved results on the cross-topic Guardian tests. The paper notes that masking is less useful when topics are consistently tied to specific authors.

### 8. Stamatatos (2018), *Masking Topic-Related Information to Enhance Authorship Attribution* (JASIST 69(3))
The abstract describes a **controlled corpus that includes a fine-grained range of topics and genres**, used for cross-topic, cross-genre and cross-topic-and-genre attribution, and also compares conversational and non-conversational genres. The abstract does not name the corpus; it is likely CMCC (see entry 11 for its size).

### 9. Halvani & Graner, *POSNoise* (arXiv 2020; ARES 2021)
Task: AV only, with six non-neural methods (COAV, OCCAV, NNCD, ProfileAV, SPATIUM, Unmasking). POS tagger: spaCy `en_core_web_lg`. Compared against `TextDistortion` (DV-SA, k = 170).

Seven English corpora, 4,742 verification cases in total (cases, not documents), author-disjoint 40 / 60 train / test partitions, balanced same-author and different-author cases.

| Corpus | Text type | Details |
| :-- | :-- | :-- |
| **Gutenberg** | **Fiction books** | 260 texts taken from the Webis Authorship Verification Corpus 2019 (Bevendorff et al.): fragments of fiction from Project Gutenberg. The paper gives 260 verification cases (104 train, 156 test), one known document per case, about 21,700 characters per document. |
| Wikipedia Sockpuppets | Wikipedia talk pages | 752 excerpts by 288 editors (non-sockpuppet subset of Solorio et al.). |
| ACL Anthology | Scientific papers | 466 excerpts from 233 single-author papers; two papers per author, about 12 years apart on average. |
| Perverted Justice | Chat logs | 738 logs from 260 offenders; slang and noise. |
| The Telegraph | News articles | 828 excerpts from 276 journalists, quotations removed. |
| Apricity | Forum posts | 1,395 posts from 284 users, from different subforums. |
| Reddit | Social news | 4,000 posts from 1,000 users, from unrelated subreddits (1,388 topics in total). |

**Topic-leakage check.** Topic classifiers (logistic regression) trained on AG News, BBC News and Yahoo! Answers Topic Classification, to measure how much topic remains after masking.

### 10. Barlas & Stamatatos (2020), *Cross-Domain Authorship Attribution Using Pre-trained Language Models*
Models: a multi-headed classifier on top of BERT, ELMo, ULMFiT, GPT-2. BertAA, LUAR and VALLA describe it as run on **CMCC (21 authors)**, for cross-topic and cross-genre attribution.

### 11. Tyo, Dhingra & Lipton, *VALLA* (arXiv 2022; IJCNLP-AACL 2023)
A benchmark comparing eight methods (including N-gram, PPM, BERT, pALM and a hierarchical LSTM). The paper reports 15 datasets, including distribution-shifted test sets. The nine base corpora are:

| Dataset | Text type | Task | Docs | Authors | Words | Avg words per doc | Splits available |
| :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- |
| CCAT50 | News | AA | 5k | 50 | 2.5M | 506 | iid |
| CMCC | Various genres and topics | AA | 756 | 21 | 454k | 601 | iid, cross-topic, cross-genre |
| Guardian | Opinion | AA | 444 | 13 | 467k | 1,052 | iid, cross-topic, cross-genre |
| IMDb62 | Reviews | AA | 62k | 62 | 21.6M | 349 | iid |
| Blogs50 | Blogs | AA | 66k | 50 | 8.1M | 122 | iid |
| BlogsAll | Blogs | AV | 520k | 14k | 121.6M | 233 | iid |
| PAN20 & PAN21 | Various | AV | 443k | 278k | 1.7B | 3,922 | iid, cross-topic, unseen authors |
| Amazon Reviews | Reviews | AV | 1.46M | 146k | 91.9M | 63 | iid, cross-topic |
| **Gutenberg Books** (new) | **Public-domain books** | AA and AV | 29k | 4.5k | 1.9B | 66,350 | iid, unseen authors |

The benchmark also includes other corpora from the literature (Enron, VeriDark, the cross-domain corpus of Overdorf & Greenstadt, and the topic-confusion splits of Altakrori et al.).

**Gutenberg dataset.** All single-author English texts from Project Gutenberg, almost 2 billion words, with a very long average document. Earlier uses of Gutenberg in the literature were small subsets (for example 6, 10, 14 or 20 authors).

### 12. Rivera Soto, Wegmann & Aggazzotti (2026), *STEB* (EMNLP 2026)
A benchmark of style embeddings: 96 openly available datasets in 7 languages (17 are non-English), organised in five evaluation task types, and scored with an operational and a definitional score. The paper groups the datasets by what they target:

| Group | Number of datasets |
| :-- | :-- |
| Authorial styles (idiolects, authorship tasks) | 58 |
| Registers | 12 |
| Demographics | 9 |
| Single linguistic features | 7 |
| Genres | 4 |
| Dialectal styles | 3 |
| Historical styles | 3 |

The full dataset list is in the paper's Appendix C. Examples include an Amazon retrieval task, PAN 2013–2015 verification data and STEL-Or-Content.
