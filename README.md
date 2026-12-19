# DATA304 Final Project: Which Product Are These Reviews About?

Given five reviews of the same product, the system ranks 50,000 catalog items and returns ten distinct product IDs. The final submission scored **0.87702 Recall@10 on the public Kaggle leaderboard**.

## Reproduce the submission

Run the commands from the repository root in a fresh Python environment. The reference run used Python 3.13.9, PyTorch 2.11.0+cu128, Transformers 5.22.0, NumPy 2.5.4, SciPy 1.18.1, scikit-learn 1.9.1 and threadpoolctl 3.7.0 on an RTX 5070 Ti (16 GB). Install a CUDA build of PyTorch compatible with your GPU before installing the remaining dependencies.

```bash
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

1. Extract the three JSON files from the course dataset linked on page 1 of the project description into `dataset/`. Keep the original file order and contents.
2. **Final checkpoints.** Download `outputs.zip` from [Google Drive](https://drive.google.com/drive/folders/1jNDfuXGfNkmVlb2LbaTmBKhwhczoDPZg?usp=sharing). Extract the archive into the repository root, alongside `main.py`. It already contains the `outputs/` folder and both optional caches.
3. Check that `outputs/ckpt_meta/config.json` exists and that the directories match the layout below. Keep all tokenizer files, model configurations and the cross-encoder head. The MLM checkpoint is only needed for training. Both caches are optional. See [Reference files](#reference-files) for MD5 checksums.

```text
dataset/
    catalog.json
    train_gold.json
    test_queries.json
outputs/
    ckpt_dense/
        model.safetensors
        config.json
        dense_config.json
        tokenizer.json
        tokenizer_config.json
        doc_emb_7aece44c7c33.npy   (optional)
    ckpt_ce/
        model.safetensors
        config.json
        ce_config.json
        head.pt
        tokenizer.json
        tokenizer_config.json
    ckpt_meta/
        encoder.pt
        config.json
    ce_scores_test.npz             (optional)
```

Run the full prediction pipeline with the supplied weights.

```bash
bash run_all.sh
```

The script runs `python main.py predict`, which also works directly in PowerShell. It writes `outputs/submission.csv` and checks the query order, catalog membership and uniqueness of the ten product IDs in each of the 19,858 rows.

**Faster inference.** Leave the two optional cache files in place. The program still encodes the test queries and runs BM25 and metadata selection. If the cross-encoder weights, scoring head, ordered test reviews and sentence selection setting match, it reuses scores for each matching query–product pair regardless of candidate order. It scores only missing pairs and saves the updated shortlist scores. Use the supplied caches only with the original catalog in its original order.

**Full inference without caches.** In a fresh checkout, extract the three checkpoint directories without `ckpt_dense/doc_emb_7aece44c7c33.npy` and `ce_scores_test.npz`. Run the same command, `bash run_all.sh`. It rebuilds product embeddings and scores all selected candidates. On the reference GPU, prediction took about 83 minutes with product embeddings already available and no cached cross-encoder scores. Allow extra time to rebuild the embeddings.

### Reference files

The MD5 values below identify the files from the final local run. Paths are relative to `outputs/`. Different GPU kernels or library versions can change floating-point results and the order of close predictions.

| File | MD5 |
|---|---|
| `ckpt_dense/model.safetensors` | `1764a429243da769794c71c0464eff4d` |
| `ckpt_ce/model.safetensors` | `777b8fa0fc422d0baa2253dc43ff39b7` |
| `ckpt_ce/head.pt` | `f936c566fb402b416e690199268d159d` |
| `ckpt_meta/encoder.pt` | `f43164a61351cb84e8dd50ec326a2c46` |
| `ckpt_meta/config.json` | `03be55ecd1b85d2b5a2d79e993f16640` |
| `ckpt_dense/doc_emb_7aece44c7c33.npy` | `2a330309180d82c89d1cdc81b7258aec` |
| `ce_scores_test.npz` | `705fefc7fe67e5da266b60b0c19e105d` |
| `submission.csv` | `398c834ef13731e65cefaf93caaa863d` |

## Ranking method

1. **Hybrid retrieval.** Standardize the RoBERTa-large bi-encoder and BM25 scores separately over the catalog for each query. Keep the top 100 by `H = 0.85 z(dense) + 0.15 z(BM25)`.
2. **Metadata encoder.** Each review contributes its timestamp in days, log-transformed helpful vote count, rating, verified purchase flag and log-transformed cleaned text length. A shared MLP with ReLU maps the five features to 32 dimensions. One residual GCN layer on a complete graph with self-loops adds the transformed group mean to each review. Mean and max pooling followed by an MLP produce a normalized embedding.
3. **Shortlist.** For candidates with labeled reviews, average the cosine similarities over all ten three-review query subsets paired with all ten two-review labeled subsets. The adjustment is `delta = -5.142316 + 7.056579 × mean_cosine` (rounded). Other products receive zero adjustment. Keep the best 45 by `z_100(H) + delta`.
4. **Reranking.** The cross-encoder scores the 45 selected products. Standardize the cross-encoder and original hybrid scores within this shortlist and return the top ten by `0.7 z_45(CE) + 0.3 z_45(H) + delta`.

## Training from scratch

Use an empty working directory to keep the released weights separate. Existing checkpoints can cause stages to skip training. The first run downloads [FacebookAI/roberta-large](https://huggingface.co/FacebookAI/roberta-large).

```bash
python main.py all --work outputs_train
```

The stages run in the order `mlm`, `dense`, `ce` (including metadata training), then `predict`. The resulting file is `outputs_train/submission.csv`.

- **Data split.** Python, NumPy and PyTorch use seed 42. The last 2,000 queries in a seeded permutation of the 20,000 labeled queries are reserved for validation and calibration. The other 18,000 train the encoders.
- **Text models.** Domain MLM uses catalog text, training reviews from the 18,000 queries and unlabeled test reviews. The bi-encoder and cross-encoder start independently from this MLM checkpoint. The bi-encoder uses contrastive learning with leaf-category batches. The cross-encoder uses a listwise loss with one positive and five negatives sampled from the 45 highest-ranked incorrect products under dense retrieval.
- **Metadata.** The encoder learns from disjoint groups of three and two reviews of the same product using symmetric InfoNCE. Calibration uses the top 100 hybrid candidates for validation queries where the correct product is retrieved. The listwise objective gives weight 0.4 to examples with labeled reviews for the correct product and 0.6 to simulated examples without them. The two adjustment coefficients are averaged over ten fixed review splits. Validation metrics printed by the CE stage precede metadata selection and calibration.
- **Data use.** The pipeline uses only the course data and the pretrained backbone. It makes no external LLM calls. Each test query is matched independently against the catalog and labeled reviews.

## Baselines

Run each comparison independently from the repository root. The scripts write `val.txt` and `submission.csv` under `outputs_baseline/<script_name>/`. Back up previous results before rerunning. The two neural baselines load RoBERTa-large afresh.

| Method | Command |
|---|---|
| BM25 | `python baseline/bm25.py` |
| Pretrained dense retrieval without task training | `python baseline/dense_retrieval.py` |
| Dense retrieval fine-tuned with listwise learning to rank | `python baseline/fine_tuning_ltr.py` |

The validation scores are local measurements. Kaggle evaluates each prediction file separately.
