# Sanskrit-to-English Neural Machine Translation

**Course:** Natural Language Understanding (NLU)  
**Student:** Mohshinsha Harunsha Shahmadar  
**Roll Number:** G25AIT1093  
**Email:** g25ait1093@iitj.ac.in

Fine-tuned [IndicTrans2](https://github.com/AI4Bharat/IndicTrans2) for Sanskrit (`san_Deva`) → English (`eng_Latn`) translation on the course parallel corpus.

## Repository contents

| File | Description |
|------|-------------|
| `G25AIT1093_NMT.ipynb` | Full pipeline: data loading, training, evaluation, inference, metrics |

Report (PDF) and `submission.csv` are submitted separately via the course ZIP portal.

## Approach

- **Base model:** `ai4bharat/indictrans2-indic-en-dist-200M`
- **Method:** Fine-tune the encoder–decoder Transformer on 10,000 training pairs
- **Decoding:** Beam search (width 5) with `no_repeat_ngram_size=3`
- **Preprocessing:** IndicProcessor + SentencePiece tokenization

## How to run

**Recommended:** Google Colab with a GPU runtime (T4 or better).

1. Open `G25AIT1093_NMT.ipynb` in Colab.
2. Run **Section 1** (install dependencies), then **restart the runtime**.
3. Run cells in order from dataset configuration through training.
4. After training, run evaluation and inference cells to produce `submission.csv`.

### Load a saved checkpoint (skip retraining)

If you have a fine-tuned `best_model/` folder from a previous run:

```python
MODEL_PATH = "/path/to/best_model"

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_PATH, trust_remote_code=True)
model.to(DEVICE)
model.eval()
```

Then run the inference cells (Sections 10–12 or 14 for a private test file).

### Private / in-class test file

1. Place the Sanskrit CSV in `data/` (e.g. `private_test_sa.csv`).
2. Uncomment and run **Section 14** in the notebook.
3. Export predictions as `submission.csv` (`Source_id`, `Sentence_en`, UTF-8).

## Development results

| Metric | Score |
|--------|-------|
| BLEU (NLTK, dev) | 0.119 |
| BERTScore F1 (dev, `rescale_with_baseline=True`) | 0.84 |
| Parameters | 211,780,608 |
| Test inference time | 258.7 s (1,000 sentences, beam 5) |

## Pre-trained models used (disclosure)

- **IndicTrans2** — `ai4bharat/indictrans2-indic-en-dist-200M`
- **IndicProcessor** — `indictranstoolkit`
- **BERTScore** — `bert-score` (DeBERTa backbone)

No external translation APIs are used.

## Dependencies

Installed via the first notebook cell: `transformers`, `datasets`, `accelerate`, `sentencepiece`, `nltk`, `bert-score`, `indictranstoolkit`, `matplotlib`, `peft`, and others (see notebook for pinned versions).

If Hugging Face model access requires authentication, set `HF_TOKEN` in Colab (**Secrets**) or your shell before running the notebook.

## Assignment compliance

- Only the provided parallel dataset is used for fine-tuning.
- Metrics: NLTK BLEU (default), BERTScore F1 with `rescale_with_baseline=True`, inference time, parameter count.
- Reproducible in a single `.ipynb` with installation steps included.
