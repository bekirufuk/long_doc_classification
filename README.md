# Custom Global-Local Attention Mappings for Long Document Classification

Research codebase accompanying the M.Sc. thesis **[Transformers Using Local Attention Mappings for Long Text Document Classification](https://gcris.iyte.edu.tr/entities/publication/6802e2a8-b594-46b3-8fa0-2437501bee93)** (İzmir Institute of Technology, Computer Engineering, December 2023).

Standard dense self-attention scales quadratically ($O(n^2)$) with sequence length, capping models like BERT at 512 tokens. Sparse-attention architectures such as **Longformer** and **BigBird** lift this ceiling to 4,096 tokens by combining local sliding-window attention with task-specific global tokens, but typically rely on heuristic positions (e.g., `[CLS]` only) or random global blocks.

This repository tests whether **corpus-level statistical token scoring—TF-IDF variants and Pointwise Mutual Information (PMI)—can guide deterministic global-attention selection** on multi-thousand-word USPTO patent descriptions.

---

## Architecture & Attention Strategies

![Model Architecture](docs/transformer_model_arc.jpg)

Given an input batch of up to 4,096 tokens, `src/utils/attention_mapper.py` builds binary `global_attention_mask` tensors (`1` = global token attending to/from the full document, `0` = local sliding-window attention) across eight strategies:

| Strategy | Script (`src/finetune/longformer/`) | Global Token Selection Mechanism |
| :--- | :--- | :--- |
| `vanilla` | `vanilla_train.py` | `[CLS]` token only (standard Longformer baseline) |
| `first_n` | `train_first_n.py` | Leading $N$ positional tokens + `[CLS]` |
| `random` | `train_with_random_mapping.py` | Uniformly sampled token indices matched in budget to statistical masks |
| `tfidf` | `train_with_tfidf.py` | Top-$k$ highest document TF-IDF token positions (punctuation/pad masked) |
| `unique_tfidf` | `train_with_unique_tfidf.py` | Deduplicated top TF-IDF vocabulary types per document |
| `expanded_tfidf` | `train_with_expanded_tfidf.py` | Top-50 unique TF-IDF anchors expanded with a $\pm 2$ neighboring context window |
| `label_tfidf` | `train_with_label_based_tfidf.py` | Class-discriminative TF-IDF priors computed per IPC section |
| `pmi` | `train_with_pmi.py` | Pointwise Mutual Information token-class association masks |

Additional baselines live under `src/finetune/bert/` (512-token truncated BERT) and `src/finetune/bigbird/` (standard BigBird and custom random block attention).

![Attention Map Comparison](docs/attention_comparison.jpg)

---

## Dataset: Refined USPTO Patents (8 IPC Sections)

Experiments run on 20 years of detailed patent descriptions sourced from [PatentsView](https://patentsview.org/download/detail_desc_text), filtered to documents exceeding BERT's 512-token limit while fitting the 4,096-token sparse window (`src/refiner/refine.py`):

| Corpus | Min Words | Max Words | Avg. Words | Avg. Unique Words |
| :--- | ---: | ---: | ---: | ---: |
| WIPO-alpha | 63 | 354,769 | 3,072 | 747 |
| CLEF-IP 2011 | 8 | 1,290,673 | 3,107 | 656 |
| **Refined Patents (this study)** | **509** | **4,078** | **1,908** | **440** |

Target classes correspond to the eight top-level **International Patent Classification (IPC)** sections (`A`–`H`), together with domain-specific anchor terms surfaced by the TF-IDF global-attention selector:

| IPC | Section Domain | Top Statistical Anchor Tokens Selected for Global Attention |
| :---: | :--- | :--- |
| **A** | Human Necessities | `tape`, `supplies`, `buttons` |
| **B** | Performing Operations; Transporting | `trimming`, `assembly`, `shaft` |
| **C** | Chemistry; Metallurgy | `dissolves`, `solvent`, `reaction` |
| **D** | Textiles; Paper | `fibre`, `layer`, `polyurethane` |
| **E** | Fixed Constructions | `housing`, `lever`, `latch` |
| **F** | Mechanical Engineering; Lighting; Heating | `mechanism`, `heat`, `liquid` |
| **G** | Physics | `conductive`, `signals`, `analog` |
| **H** | Electricity | `power`, `telephone`, `signal` |

### Summary of Findings

- Statistically selected global tokens (TF-IDF, window-expanded TF-IDF, and PMI) consistently isolate domain-defining technical vocabulary across all eight IPC sections without extra trainable parameters.
- Despite strong lexical selectivity, static statistical global masks yield classification accuracy comparable to—rather than decisively above—vanilla sliding-window Longformer on top-level 8-section IPC classification, indicating that multi-layer local window propagation combined with `[CLS]` pooling already captures coarse section-level semantics.
- The statistical masking framework remains modular and lightweight, making finer-grained hierarchical patent tasks (IPC class and subclass levels, where rare technical terms decide class boundaries) the natural regime for follow-up work.

---

## Repository Layout

```text
src/
├── main.py                  # CLI entry point to list configs and launch experiments
├── config/                  # Hyperparameter, dataset, model, and WandB YAML configs
├── refiner/                 # PatentsView TSV filtering and length-bound refinement
├── data_processer/          # Custom domain tokenizer training, TF-IDF, and PMI scoring
├── finetune/
│   ├── bert/                # 512-token BERT baseline
│   ├── bigbird/             # BigBird baseline and custom block-attention variants
│   └── longformer/          # 10 Longformer global-attention training & evaluation scripts
├── utils/
│   ├── attention_mapper.py  # Binary global_attention_mask generators (TF-IDF, PMI, window)
│   ├── evaluator.py         # Accuracy metric helpers
│   └── visualizer.py        # Attention matrix & log plotting utilities
└── tests/                   # Standalone sanity checks (SVM/NB baselines, mask shapes, CUDA)
```

---

## Setup & Usage

```bash
# Install dependencies (Python 3.9+ recommended; original experiments ran on CUDA with fp16)
pip install -r requirements.txt

# Inspect available experiments and active configuration (src/config/finetune.yml)
python -m src.main --list
python -m src.main --show-config

# Launch an experiment (for example, window-expanded unique TF-IDF Longformer)
python -m src.main --run longformer_expanded_tfidf
```

Raw PatentsView dumps are listed in `data/refined_patents/data_urls.txt` and processed via `src/refiner/refine.py` and `src/data_processer/process.py`.

---

## Citation & References

Full thesis text is archived on [İYTE GCRIS](https://gcris.iyte.edu.tr/entities/publication/6802e2a8-b594-46b3-8fa0-2437501bee93) and included in [`docs/Bekir-Ufuk-Haman-MSc-Thesis-2023.pdf`](docs/Bekir-Ufuk-Haman-MSc-Thesis-2023.pdf). You can also use GitHub's **Cite this repository** button (`CITATION.cff`).

1. I. Beltagy, M. E. Peters, and A. Cohan, *"Longformer: The Long-Document Transformer,"* arXiv:2004.05150, 2020.
2. M. Zaheer et al., *"Big Bird: Transformers for Longer Sequences,"* NeurIPS / arXiv:2007.14062, 2020.
