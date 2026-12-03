# Meguru CPU 1.54B の学習 / Training Meguru CPU 1.54B

- [`moe.py`](moe.py) — Looped MoE 本体 / Looped MoE model
- [`prepare_corpus.py`](prepare_corpus.py) — 日英コーパスの準備 / Japanese-English pretraining data preparation
- [`prepare_magpie.py`](prepare_magpie.py) — 回答部分だけを学習するSFTデータの準備 / Assistant-only SFT data preparation
- [`train_moe.py`](train_moe.py) — BF16、DDP、WSDを使った学習 / Training with BF16, DDP, and WSD

## 環境 / Environment

このディレクトリから実行します。公開モデルの学習には、BF16対応のRTX A6000を2枚と、CUDA対応のPyTorchを使いました。

Run the commands from this directory. The released model was trained with two BF16-capable RTX A6000 GPUs and a CUDA-enabled PyTorch installation.

```bash
python -m pip install -r requirements.txt
```

## コーパスの準備 / Prepare the datasets

公開モデルと同じトークナイザと、固定したデータセットのリビジョンを使います。追加70億トークンの準備では最初のコーパスを再現し、SHA-256の一致を確認してから続きの文書を処理します。学習データとチェックポイントは実行時に生成されます。

These commands reuse the released tokenizer and pin the dataset revisions. The continuation replays and checks the SHA-256 of the first corpus before processing the remaining documents. The commands generate the training data and checkpoints locally.

```bash
hf download alfredplpl/meguru-cpu-1p54b-magpie tokenizer.json \
  --revision fea9a890fbf71fbefc699075e5506a5141730e46 \
  --local-dir meguru-base
cp source-manifest.json meguru-base/manifest.json

python prepare_corpus.py --base-corpus meguru-base --finewiki \
  --output corpus-3b --train-ja-tokens 333333333
python prepare_corpus.py --continue-from corpus-3b \
  --output corpus-7b --train-ja-tokens 777777778
python prepare_magpie.py --tokenizer meguru-base/tokenizer.json \
  --revision 4f949e18cfa01d99abe6f92e5629157d69737e6d --output corpus-magpie
```

## 学習 / Train

最初の約30億トークンで学習し、その最終重みとAdamWの状態を引き継いで追加70億トークンを学習します。Magpie SFTは継続事前学習の最終重みから始め、オプティマイザを初期化します。

Train on the first 3 billion tokens, then carry the final weights and AdamW state into the 7-billion-token continuation. Magpie SFT loads the final pretrained weights and starts with a fresh optimizer.

```bash
OMP_NUM_THREADS=1 torchrun --standalone --nproc-per-node=2 train_moe.py \
  --corpus corpus-3b --output runs/meguru-3b \
  --parallel ddp --schedule wsd --layers 8 --loop-repeats 2 --experts 42 \
  --batch-size 8 --sequence-length 512 --activation-checkpointing --lr 3e-4

OMP_NUM_THREADS=1 torchrun --standalone --nproc-per-node=2 train_moe.py \
  --corpus corpus-7b --output runs/meguru-7b \
  --continue-pretraining-from runs/meguru-3b \
  --parallel ddp --schedule wsd --layers 8 --loop-repeats 2 --experts 42 \
  --batch-size 8 --sequence-length 512 --activation-checkpointing --lr 3e-4

OMP_NUM_THREADS=1 torchrun --standalone --nproc-per-node=2 train_moe.py \
  --corpus corpus-magpie --output runs/meguru-magpie --sft-base runs/meguru-7b \
  --parallel ddp --schedule wsd --layers 8 --loop-repeats 2 --experts 42 \
  --batch-size 4 --sequence-length 512 --activation-checkpointing --lr 2e-5 \
  --checkpoint-every 1500
```

`checkpoint.pt` には再開に必要なモデルとオプティマイザの状態、`model.pt` には推論用のBF16重み、`metrics.jsonl` には学習と検証の記録が入ります。同じ学習を再開するには、同じ引数で `--resume` を追加します。

`checkpoint.pt` holds the model and optimizer state for resuming, `model.pt` holds the BF16 inference weights, and `metrics.jsonl` records training and validation. To resume an interrupted phase, repeat its command with `--resume` added.
