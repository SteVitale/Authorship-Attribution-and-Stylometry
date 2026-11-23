# Authorship Attribution: How the Field Evolved

Group 12 · Human Language Technologies

This document tells the story of authorship attribution through the papers we are using. The idea is simple: every method solved one problem and created the next one. The first half reads like a story; the numbers are kept in the appendix at the end.

## 1. The story in one page

**1. We start with hand-made style features (2009).** Researchers counted function words (like “the”, “of”, “and”) and short character sequences. It worked well, but a doubt appeared early: no feature is purely “style”. The more words you count, the more topic words sneak in.

**2. Then neural networks arrive (2020).** Fine-tuning BERT removed the need for hand-made features and improved results. But it was only tested *in-domain*, where each author mostly writes about the same things. Nobody knew what the model was really learning.

**3. Evidence builds up that models often learn the topic, not the style (2021–22).** When two different authors talk about the same subject, the models get confused. Pre-trained models also tend to prefer content over style.

**4. First answer: remove the content from the input (masking).** Hide the topic words and keep the function words and punctuation. It is cheap and helps when the topic changes. But it can hurt when the *genre* changes, because function-word patterns shift across genres and masking removes helpful lexical cues. (A useful neural bridge: the LUAR paper tried adapting frequency masking to a neural model, found the thresholds hard to tune, and fell back on random subword masking).

**5. Second answer: teach the model to ignore content at training/inference time (content control).** Train with examples where the topic is identical (so the model can only rely on style), or normalise scores on target texts. It works, but it needs extra metadata (like conversation threads) or heavy computation.

**6. Big benchmarks then give a more humble picture (2022–26).** There is no single winner. Classical methods do better with little data, BERT-style models do better with a lot, and content-controlled models win on tests designed to be content-independent.

**7. Where our project could fit.** The project works on books. One possible direction is to test masking on both a classical model and a BERT model, to see whether it really helps when topic and genre change.

## 2. Paper by paper

Each card answers three questions: what does the paper propose, what problem does it solve, and why is it not enough.

### Step 1 · Classical stylometry

#### Stamatatos (2009), *A Survey of Modern Authorship Attribution Methods*

**What it proposes:** A big overview of the field. Authors are recognised through hand-made “style markers”: function words, character n-grams and part-of-speech tags. Methods are either *profile-based* (merge all of an author’s texts into one profile) or *instance-based* (treat each text chunk as a separate example, e.g. with an SVM or Burrows’ Delta).

**What it solves:** It turns attribution from literary analysis into a repeatable, automatic pipeline. It also gives practical advice: cut long texts into equal-sized chunks and keep the test set balanced across authors.

**Why it’s not enough:** Even character n-grams carry some content, so no feature set is purely stylistic. Counting more than a few hundred frequent words lets topic words in. Syntactic tools also make mistakes, especially on old or literary text.

**Possible role in our project:** This could be the basis for Pipeline A1 and for the chunking rule, to be agreed with the team.

### Step 2 · Neural encoders

#### Fabien et al. (2020), *BertAA: BERT Fine-Tuning for Authorship Attribution*

**What it proposes:** Fine-tune `bert-base-cased` with a simple classification layer on top, reading 512-token chunks. They also try an ensemble that adds classical style features.

**What it solves:** No more hand-crafted features. BERT clearly beats a word-level TF-IDF baseline on emails, blogs and movie reviews.

**Why it’s not enough:** It was tested only in-domain, where author and topic go together. On some authors it fails completely, sending all their texts to other authors. The ensemble reduces this problem. With less data per author, it also falls behind a syntax-aware CNN.

**Possible role in our project:** This could be the starting point for Pipeline B1, and a reason to report both accuracy and Macro-F1, to be agreed with the team.

### Step 3 · The diagnosis: style or topic?

#### Wegmann, Schraagen & Nguyen (2022), *Same Author or Just Same Topic?* (diagnostic part)

**What it proposes:** A test that forces a model to choose: match by *same style, different content* or by *same content, different style*. It also tests authorship models on pairs from the same Reddit conversation.

**What it shows:** Pre-trained RoBERTa picks style only about 5% of the time. A model fine-tuned with random negatives drops sharply when different authors talk about the same topic.

**Why it matters:** It proves that high scores can hide a topic shortcut.

#### Altakrori et al. (2021), *The Topic Confusion Task*, and Rivera-Soto et al. (2021), *LUAR*

**What they show:** Altakrori et al. swap the author–topic pairings between training and test. Neural models make many errors, while character n-grams with word masking hold up best. LUAR shows that authorship models do not transfer evenly across domains (Reddit, Amazon, fanfiction), and that training data must be chosen carefully.

**Possible role in our project:** This could be the starting point for a hypothesis: if B1 leans on topic, it may suffer when topic or genre shifts, unless the content is controlled.

### Step 4a · Fix at the input: hide the content

#### Stamatatos (2017), *Authorship Attribution Using Text Distortion* (based on Granados et al., 2011)

**What it proposes:** Keep only the *k* most frequent words (mostly function words) and punctuation. Replace every other word with asterisks. In the `DV-MA` version each character becomes `*`, so word length is preserved.

**What it solves:** The model sees the “skeleton” of the text, not its subject.

**Why it’s not enough:** The choice of *k* matters, and the method was designed for classical models, not for Transformers.

#### Stamatatos (2018), *Masking Topic-Related Information to Enhance Authorship Attribution*

**What it proposes:** A careful test of text distortion on a controlled corpus (CMCC) where topic and genre are varied separately.

**What it shows:** Masking helps a lot when the topic changes, but hurts when the genre changes. The lesson: removing content also removes some useful signal.

#### Halvani et al. (2020/2021), *POSNoise*

**What it proposes:** Instead of a frequency cutoff, use a POS tagger to replace nouns, main verbs, adjectives and adverbs with their POS tag. Function words and punctuation stay.

**What it solves:** A more targeted way to hide content, with no frequency cutoff to tune.

**Why it’s not enough:** It depends on the tagger being right, which is a major risk on old literary text. In the original paper it was tested only with classical (non-neural) verification methods.

#### A bridge to neural models: Rivera-Soto et al. (2021), *LUAR* (masking section)

The LUAR authors tried to adapt Stamatatos-style frequency masking to a neural model, but found it hard to pick the frequency thresholds. They used random masking of subwords during training instead, which gave only modest gains. (Similarly, `MSR` in STEB 2026 used probabilistic masking in training, but still scored low on strict sentence-level content independence). This makes our proposed B2 experiment a clean, direct test of `DV-MA` and `POSNoise` on a fine-tuned Transformer.

**Possible role in our project:** Pipelines A2 and B2 could test `DV-MA` (no tagger needed) and `POSNoise` (implemented via spaCy, tagger needed), comparing both classical and neural models on the exact same masked inputs.

### Step 4b · Fix at training time: make the model ignore content

#### Wegmann, Schraagen & Nguyen (2022), *Same Author or Just Same Topic?* (training part)

**What it proposes:** Train a Siamese RoBERTa with a triplet loss, where the “different author” example comes from the *same Reddit conversation*. Topic is then useless for the model.

**What it solves:** Much better behaviour on the style-vs-content test and on same-conversation pairs.

**Why it’s not enough:** It needs conversation threads, which do not exist for novels. Some style cases remain hard.

**Why it may not fit directly (our own inference):** Books have no thread structure, so input masking could be a practical alternative without metadata, a suggestion to discuss with the team. Later work (StyleDistance, 2025) tackles this with synthetic paraphrases.

#### Barlas & Stamatatos (2020), *Cross-Domain Authorship Attribution Using Pre-trained Language Models*

**What it proposes:** A frozen BERT or ELMo with one output head per author. Scores are then normalised using a set of unlabelled texts.

**What it solves:** Strong results across topics and genres, *if* the normalisation texts come from the target domain.

**Why it’s not enough:** It works worse when the normalisation texts come only from the training domain, and training one head per author is very slow.

### Step 5 · What the benchmarks say

#### Tyo, Dhingra & Lipton (2022), *On the State of the Art in Authorship Attribution and Verification* (VALLA)

**What it proposes:** A large comparison of methods on many datasets (including a large Project Gutenberg corpus).

**What it shows:** There is no overall winner. Character n-gram methods tend to win with little text per author, while BERT-based methods catch up once there is much more text.

**Why it matters for us:** The amount of text per author may matter more than the architecture.

#### Rivera Soto, Wegmann & Aggazzotti (2026), *STEB: Style Text Embedding Benchmark*

**What it proposes:** A benchmark of many style-embedding models on “operational” tasks (the usual attribution tasks) and “definitional” tasks (tasks that really require content independence).

**What it shows:** Contrastive models like LUAR lead on operational tasks, while content-controlled models lead on definitional ones. Zero-shot prompting of a large LLM did worse than LUAR on an Amazon retrieval test, and cost far more compute. For long documents, splitting into 512-token chunks and averaging works better than truncating.

**Possible role in our project:** It could support the chunking protocol and is a reminder that “better” depends on what you measure.

## 3. Where our project could fit (proposal)

In this proposal, all pipelines would use the same 512-token chunks and the same book-level splits, so the comparison is fair.

| Pipeline | Model | Input |
| :-- | :-- | :-- |
| **A1** | SVM / Logistic Regression on function words and character 3–5-grams | Raw text |
| **A2** | Same classical model | Masked text (`DV-MA` or `POSNoise`) |
| **B1** | BERT fine-tuned as in BertAA | Raw text |
| **B2** | BERT fine-tuned as in BertAA | Masked text (`DV-MA` or `POSNoise`) |

**Proposed question:** When topic or genre changes between train and test, does masking the content help, or does losing words (and tagger mistakes) hurt more? Note that B2 would be a new hypothesis for the project: the masking papers tested classical models, and LUAR is the only close neural precedent.

**To fill in:** how many words per author are in our corpus. This would show which data regime from VALLA applies, and therefore whether A or B is more likely to do better.

## 4. Appendix: the numbers

Figures for BertAA, Wegmann et al. and LUAR were rechecked against the original papers. The others come from the team’s earlier reading of the PDFs.

| Paper | Key numbers |
| :-- | :-- |
| Stamatatos (2009) | Function words: 100–675. Character n-grams (CNG): n = 3–5. Recommended chunk size: 200–1,000 words. |
| BertAA (2020) | +14.3% relative accuracy over TF-IDF (stop words removed). Blog, 10 authors: Macro-F1 56.7% → 61.4% with the ensemble, accuracy 65.4% → 62.4%. IMDb62: 93.0%, versus 96.2% for Syntax-CNN. |
| Wegmann et al. (2022) | Random-negative model: 0.78 on random pairs, 0.59 on same-conversation pairs. Pre-trained RoBERTa on STEL-Or-Content: 0.05. After content control: 0.68 on same-conversation pairs, 0.42 on STEL-Or-Content. |
| LUAR (2021) | Reddit-trained model transfers best (over 80% of in-domain recall@8 on the other two domains). Random subword masking, Amazon → Reddit recall@8: 23.7 → 26.4 (best setting). |
| Stamatatos (2018) on CMCC | Cross-topic: `DV-MA` 64.81% vs 45.05% (character 3-gram SVM) and 47.35% (PPM5). Cross-genre: `DV-MA` 33.00% vs 60.00% (PPM5). |
| pALM (2020) | Normalisation on target texts: BERT 80.03% cross-topic, 83.07% cross-genre; ELMo 84.52% cross-genre. Normalisation on training domain only: 68.52% and 74.21%. About 4 GPU days for 21 authors. |
| VALLA (2022) | 8 methods, 15 datasets. N-gram wins 5 of 7 attribution datasets (76.50% vs 66.71% average). N-gram best below about 50k words per author, BERT ahead above about 100k. Blogs50: 74.95% vs 72.28%. Gutenberg: 59.11% vs 57.69%. |
| STEB (2026) | 40 models, 96 datasets, 7 languages. Operational: LUAR-CRUD 50.82, STAR 50.75. Definitional: StyleDistance 56.06, CISR 48.64. STEL-Or-Content: StyleDistance 44.23, CISR 32.31, LUAR-CRUD 10.57. Amazon retrieval R@1: LUAR-CRUD 83.0% vs GPT-5.2 prompting 59.0%, at least 750× fewer TFLOPs. Chunk-and-pool AUC gains: +1.9 to +14.0. |

## 5. References

- Stamatatos (2009), *A Survey of Modern Authorship Attribution Methods*, JASIST.
- Fabien et al. (2020), *BertAA: BERT Fine-Tuning for Authorship Attribution*, ICON. https://aclanthology.org/2020.icon-main.16
- Altakrori et al. (2021), *The Topic Confusion Task*, EMNLP.
- Rivera-Soto et al. (2021), *Learning Universal Authorship Representations*, EMNLP. https://aclanthology.org/2021.emnlp-main.70
- Wegmann, Schraagen & Nguyen (2022), *Same Author or Just Same Topic?*, RepL4NLP @ ACL. https://aclanthology.org/2022.repl4nlp-1.26
- Granados et al. (2011), text distortion for clustering.
- Stamatatos (2017), *Authorship Attribution Using Text Distortion*, EACL. https://aclanthology.org/E17-1107/
- Stamatatos (2018), *Masking Topic-Related Information to Enhance Authorship Attribution*, JASIST 69(3). https://ideas.repec.org/a/bla/jinfst/v69y2018i3p461-473.html
- Halvani & Graner, *POSNoise*, arXiv:2005.06605 (ARES 2021). https://arxiv.org/pdf/2005.06605
- Barlas & Stamatatos (2020), *Cross-Domain Authorship Attribution Using Pre-trained Language Models*, AIAI.
- Tyo, Dhingra & Lipton (2022), *On the State of the Art in Authorship Attribution and Verification*.
- Rivera Soto, Wegmann & Aggazzotti (2026), *STEB: Style Text Embedding Benchmark*.
