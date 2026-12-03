"""Prepare Japanese Magpie conversations for assistant-only SFT."""

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer


DATASET = "llm-jp/magpie-sft-v1.0"
EOS = "<|endoftext|>"
CONTEXT = 512


def format_prompt(question):
    return f"### ユーザー\n{question}\n\n### アシスタント\n"


class ConversationFile:
    def __init__(self, root, split, context, eos, expected_tokens):
        self.rows = np.load(root / f"{split}.npy", mmap_mode="r", allow_pickle=False)
        self.eos = eos
        if self.rows.ndim != 2 or self.rows.shape[1] != context + 3:
            raise ValueError("Magpie data and model context lengths differ")
        self.counts = self.rows[:, 0].astype(np.int64) - self.rows[:, 1]
        if not len(self.rows) or self.counts.min() < 1 or self.counts.sum() != expected_tokens:
            raise ValueError(f"Unexpected assistant token count for {split}")

    def __len__(self):
        return len(self.rows)

    def target_count(self, indices):
        return int(self.counts[np.asarray(indices, dtype=np.int64)].sum())

    def batch(self, indices, device):
        if not len(indices):
            return torch.full((1, 1), self.eos, device=device), torch.full((1, 1), -100, device=device)
        rows = self.rows[indices]
        width = int(rows[:, 0].max()) - 1
        inputs = rows[:, 2:width + 2].astype(np.int64)
        targets = rows[:, 3:width + 3].astype(np.int64)
        positions = np.arange(1, width + 1)
        mask = (positions >= rows[:, 1, None]) & (positions < rows[:, 0, None])
        targets[~mask] = -100
        return torch.from_numpy(inputs).to(device), torch.from_numpy(targets).to(device)


def prepare(source, output, tokenizer, eos):
    splits = {"train": [], "validation": []}
    seen = set()
    skipped = truncated = duplicates = 0
    with source.open(encoding="utf-8") as stream:
        for line in stream:
            turns = json.loads(line)["conversations"]
            if [turn["role"] for turn in turns] != ["user", "assistant"]:
                raise ValueError("Unexpected Magpie conversation structure")
            question, answer = (turn["content"].strip() for turn in turns)
            if not question or not answer:
                skipped += 1
                continue
            prompt_key = hashlib.blake2b(question.encode(), digest_size=16).digest()
            pair_key = hashlib.blake2b(prompt_key + answer.encode(), digest_size=16).digest()
            if pair_key in seen:
                duplicates += 1
                continue
            seen.add(pair_key)
            prefix = tokenizer.encode(format_prompt(question)).ids
            room = CONTEXT + 1 - len(prefix)
            if room < 16:
                skipped += 1
                continue
            response = tokenizer.encode(answer).ids
            if len(response) >= room:
                response = response[:room]
                truncated += 1
            else:
                response.append(eos)
            split = "validation" if int.from_bytes(prompt_key[:8], "little") % 100 == 0 else "train"
            splits[split].append([len(prefix + response), len(prefix), *prefix, *response])

    stats = {}
    for split, examples in splits.items():
        if not examples:
            raise ValueError(f"No usable Magpie examples in {split}")
        rows = np.lib.format.open_memmap(output / f"{split}.npy", mode="w+", dtype="<u2",
                                         shape=(len(examples), CONTEXT + 3))
        for row, values in zip(rows, examples):
            row[:] = eos
            row[:len(values)] = values
        rows.flush()
        stats[split] = {"examples": len(examples),
                        "assistant_tokens": sum(row[0] - row[1] for row in examples)}
    return stats, {"skipped": skipped, "duplicate_pairs": duplicates, "truncated_answers": truncated}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, default=Path("corpus-1b/tokenizer.json"))
    parser.add_argument("--output", type=Path, default=Path("corpus-magpie"))
    parser.add_argument("--revision", help="Hugging Face dataset commit to use")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output exists: {args.output}")
    from huggingface_hub import HfApi, hf_hub_download

    revision = args.revision or HfApi().dataset_info(DATASET, token=False).sha
    source = Path(hf_hub_download(DATASET, "magpie-sft-v1.0.jsonl", repo_type="dataset",
                                  revision=revision, token=False))
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    eos = tokenizer.token_to_id(EOS)
    if eos is None or tokenizer.get_vocab_size() != 16_384:
        raise ValueError("Expected the 16,384-token pretraining tokenizer")
    with tempfile.TemporaryDirectory(prefix=".magpie-", dir=args.output.parent) as temp:
        output = Path(temp)
        stats, filtering = prepare(source, output, tokenizer, eos)
        manifest = {"dataset": DATASET, "revision": revision, "license": "Apache-2.0",
                    "mode": "assistant_sft", "vocab_size": tokenizer.get_vocab_size(), "eos_token_id": eos,
                    "context_length": CONTEXT, "splits": stats, "filtering": filtering,
                    "validation": "1% hash partition by stripped user prompt"}
        shutil.copyfile(args.tokenizer, output / "tokenizer.json")
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        output.rename(args.output)
    print(json.dumps(manifest), flush=True)


if __name__ == "__main__":
    main()
