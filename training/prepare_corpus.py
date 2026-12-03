"""Build a 1:8 Japanese-English token corpus for the MoE language model."""

import argparse
import hashlib
import itertools
import json
import shutil
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


SOURCES = {
    "ja": ("hotchpotch/fineweb-2-edu-japanese", "sample_10BT"),
    "en": ("HuggingFaceFW/fineweb-edu", "sample-10BT"),
}
FINEWIKI = "HuggingFaceFW/finewiki"
VOCAB_SIZE = 16_384
ENGLISH_RATIO = 8
EOS = "<|endoftext|>"


class Documents:
    """Deduplicate documents and reserve a stable validation split before BPE training."""

    def __init__(self, rows, *, seen=None, exclude_wikipedia=False, retain_validation=True):
        self.rows = iter(rows)
        self.seen = set() if seen is None else seen
        self.exclude_wikipedia = exclude_wikipedia
        self.retain_validation = retain_validation
        self.held_out = []

    def split(self):
        for row in self.rows:
            if self.exclude_wikipedia:
                hostname = urlsplit(row.get("url") or "").hostname or ""
                if hostname == "wikipedia.org" or hostname.endswith(".wikipedia.org"):
                    continue
            text = row["text"]
            if not text or len(text) > 100_000:
                continue
            text = text.strip()
            if len(text) < 80:
                continue
            digest = hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest()
            if digest in self.seen:
                continue
            self.seen.add(digest)
            validation = int.from_bytes(digest[:8], "little") % 100 < 3
            yield text, validation

    def training(self):
        for text, validation in self.split():
            if validation and self.retain_validation:
                self.held_out.append(text)
            if not validation:
                yield text

    def validation(self):
        yield from self.held_out
        for text, validation in self.split():
            if validation:
                yield text

    def close(self):
        close = getattr(self.rows, "close", None)
        if close is not None:
            close()


def build_tokenizer(documents):
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        special_tokens=[EOS],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tokenizer.train_from_iterator(documents, trainer)
    return tokenizer


def encoded_documents(tokenizer, documents):
    eos = tokenizer.token_to_id(EOS)
    while batch := list(itertools.islice(documents, 128)):
        for ids in tokenizer.encode_batch_fast(batch, add_special_tokens=False):
            yield [*ids.ids, eos]


def source_budgets(ja_budget, finewiki):
    wiki_ja = ja_budget // 10 if finewiki else 0
    budgets = {"ja": ja_budget - wiki_ja, "en": (ja_budget - wiki_ja) * ENGLISH_RATIO}
    if wiki_ja:
        budgets.update(wiki_ja=wiki_ja, wiki_en=wiki_ja * ENGLISH_RATIO)
    return budgets


def mix_documents(streams, budgets, eos, write, label):
    """Mix whole documents, trimming only when a source reaches its token limit."""
    counts = dict.fromkeys(budgets, 0)
    next_report = max(10_000_000, sum(budgets.values()) // 20)
    report_interval = next_report
    written = 0
    while counts != budgets:
        pending = [lang for lang in budgets if counts[lang] < budgets[lang]]
        lang = min(pending, key=lambda key: counts[key] / budgets[key])
        ids = next(streams[lang], None)
        if ids is None:
            raise RuntimeError(f"{label}: {lang} ran out after {counts[lang]:,} tokens")
        remaining = budgets[lang] - counts[lang]
        if len(ids) > remaining:
            ids = ids[:remaining]
            ids[-1] = eos
        write(np.asarray(ids, dtype="<u2").tobytes())
        counts[lang] += len(ids)
        written += len(ids)
        if written >= next_report:
            print(f"{label}: {written:,} tokens", flush=True)
            next_report += report_interval
    return counts


def write_mixture(path, streams, budgets, eos):
    with path.open("wb") as output:
        return mix_documents(streams, budgets, eos, output.write, path.name)


def language_counts(counts):
    return {lang: counts[lang] + counts.get(f"wiki_{lang}", 0) for lang in SOURCES}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("corpus"))
    parser.add_argument("--train-ja-tokens", type=int, default=10_000_000)
    parser.add_argument("--validation-ja-tokens", type=int, default=100_000)
    parser.add_argument("--base-corpus", type=Path, help="Reuse its tokenizer and FineWeb revisions")
    parser.add_argument("--continue-from", type=Path,
                        help="Replay and skip a previous training corpus, preserving its validation split")
    parser.add_argument("--finewiki", action="store_true", help="Use FineWiki for about 10%% of each language")
    args = parser.parse_args()
    if min(args.train_ja_tokens, args.validation_ja_tokens) < 1:
        parser.error("token budgets must be positive")
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    if args.continue_from and args.base_corpus:
        parser.error("--continue-from already selects the base tokenizer and source revisions")

    from datasets import load_dataset
    from huggingface_hub import HfApi

    api = HfApi()
    base_manifest = {}
    base_corpus = args.continue_from or args.base_corpus
    if base_corpus:
        base_manifest = json.loads((base_corpus / "manifest.json").read_text(encoding="utf-8"))
    if args.continue_from:
        if "continuation" in base_manifest:
            parser.error("--continue-from expects a corpus prepared from the start of the sources")
        args.finewiki = "wiki_ja" in base_manifest["sources"]
    keep_validation = not args.continue_from
    sources = {}
    documents = {}
    shared_seen = {lang: set() for lang in SOURCES}
    for lang, (repo, config) in SOURCES.items():
        original = base_manifest.get("sources", {}).get(lang)
        if original and (original["dataset"], original["config"]) != (repo, config):
            raise ValueError(f"Base corpus has an unexpected source for {lang}")
        revision = original["revision"] if original else api.dataset_info(repo, token=False).sha
        print(f"{lang}: {repo}, {config}, {revision}", flush=True)
        rows = load_dataset(repo, config, split="train", streaming=True, revision=revision, token=False,
                            columns=["text", "url"])
        documents[lang] = Documents(rows, seen=shared_seen[lang], exclude_wikipedia=args.finewiki,
                                    retain_validation=keep_validation)
        sources[lang] = {"dataset": repo, "config": config, "revision": revision, "license": "ODC-By 1.0"}
    if args.finewiki:
        previous = base_manifest.get("sources", {}).get("wiki_ja")
        revision = previous["revision"] if previous and previous["dataset"] == FINEWIKI else (
            api.dataset_info(FINEWIKI, token=False).sha
        )
        for lang in SOURCES:
            key = f"wiki_{lang}"
            print(f"{key}: {FINEWIKI}, {lang}, {revision}", flush=True)
            rows = load_dataset(
                FINEWIKI, lang, split="train", streaming=True, revision=revision,
                token=False, columns=["text", "url"],
            ).shuffle(seed=42, buffer_size=4_096)
            documents[key] = Documents(rows, seen=shared_seen[lang], retain_validation=keep_validation)
            sources[key] = {
                "dataset": FINEWIKI, "config": lang, "revision": revision,
                "license": "CC BY-SA 4.0 / GFDL", "shuffle_seed": 42, "shuffle_buffer_size": 4_096,
            }

    train_budgets = source_budgets(args.train_ja_tokens, args.finewiki)
    val_budgets = source_budgets(args.validation_ja_tokens, args.finewiki)
    training = {key: documents[key].training() for key in train_budgets}
    if base_corpus:
        tokenizer_path = base_corpus / "tokenizer.json"
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        if tokenizer.get_vocab_size() != VOCAB_SIZE or tokenizer.token_to_id(EOS) is None:
            raise ValueError("Base tokenizer must have 16,384 tokens and an EOS token")
        print(f"Reusing {tokenizer_path}", flush=True)
    else:
        samples = {lang: list(itertools.islice(training[lang], 4_000)) for lang in SOURCES}
        print("Training a shared byte-level BPE on Japanese and English training documents", flush=True)
        tokenizer = build_tokenizer(itertools.chain.from_iterable(samples.values()))
        training.update({lang: itertools.chain(samples[lang], training[lang]) for lang in SOURCES})

    eos = tokenizer.token_to_id(EOS)
    streams = {key: encoded_documents(tokenizer, texts) for key, texts in training.items()}
    continuation = None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".corpus-", dir=args.output.parent) as temp:
        output = Path(temp)
        if base_corpus:
            shutil.copyfile(tokenizer_path, output / "tokenizer.json")
        else:
            tokenizer.save(str(output / "tokenizer.json"))
        try:
            if args.continue_from:
                previous_counts = base_manifest["source_token_counts"]["train.bin"]
                if set(previous_counts) != set(streams) or sources != base_manifest["sources"]:
                    raise ValueError("Continuation sources differ from the previous corpus")
                with (base_corpus / "train.bin").open("rb") as existing:
                    expected = hashlib.file_digest(existing, "sha256").hexdigest()
                replay = hashlib.sha256()
                mix_documents(streams, previous_counts, eos, replay.update, "replay of previous corpus")
                if replay.hexdigest() != expected:
                    raise ValueError("Replay does not match the previous token file byte for byte")
                continuation = {"previous_corpus": str(base_corpus),
                                "previous_train_sha256": expected,
                                "previous_train_tokens": sum(previous_counts.values())}
                print("Verified previous corpus SHA-256; writing new training tokens", flush=True)
            train_counts = write_mixture(output / "train.bin", streams, train_budgets, eos)
            if args.continue_from:
                shutil.copyfile(base_corpus / "validation.bin", output / "validation.bin")
                val_counts = base_manifest["source_token_counts"]["validation.bin"]
            else:
                validation = {key: encoded_documents(tokenizer, documents[key].validation()) for key in val_budgets}
                val_counts = write_mixture(output / "validation.bin", validation, val_budgets, eos)
        finally:
            for source in documents.values():
                source.close()
        manifest = {
            "sources": sources,
            "token_dtype": "little-endian uint16",
            "vocab_size": tokenizer.get_vocab_size(),
            "eos_token_id": tokenizer.token_to_id(EOS),
            "validation": "3% hash partition of stripped text before tokenizer training",
            "train.bin": language_counts(train_counts),
            "validation.bin": language_counts(val_counts),
            "source_token_counts": {"train.bin": train_counts, "validation.bin": val_counts},
        }
        if continuation:
            manifest["continuation"] = continuation
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        output.rename(args.output)
    print(f"Wrote {args.output} with {sum(train_counts.values()):,} training tokens", flush=True)


if __name__ == "__main__":
    main()
