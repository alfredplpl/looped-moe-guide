"""Pretrain the MoE on the packed corpus using BF16 compute and FP32 AdamW."""

import argparse
import hashlib
import json
import math
import os
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_model_state_dict,
    get_state_dict,
    set_state_dict,
)
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

from moe import MoEConfig, MoELanguageModel
from prepare_magpie import ConversationFile


class TokenFile:
    def __init__(self, path, length, eos, expected_tokens):
        self.tokens = np.memmap(path, mode="r", dtype="<u2")
        self.length = length
        self.eos = eos
        if len(self.tokens) != expected_tokens or len(self.tokens) < 2:
            raise ValueError(f"Unexpected token count in {path}")

    def __len__(self):
        return math.ceil((len(self.tokens) - 1) / self.length)

    def target_count(self, indices):
        return int(np.minimum(self.length, len(self.tokens) - 1 - indices * self.length).sum())

    def batch(self, indices, device):
        size = max(1, len(indices))
        inputs = np.full((size, self.length), self.eos, dtype=np.int64)
        targets = np.full((size, self.length), -100, dtype=np.int64)
        for row, index in enumerate(indices):
            start = index * self.length
            span = self.tokens[start : start + self.length + 1]
            inputs[row, : len(span) - 1] = span[:-1]
            targets[row, : len(span) - 1] = span[1:]
        return torch.from_numpy(inputs).to(device), torch.from_numpy(targets).to(device)


def atomic_save(state, path):
    pending = path.with_suffix(".tmp")
    torch.save(state, pending)
    pending.replace(path)


def log_event(path, **event):
    with path.open("a", encoding="utf-8") as stream:
        print(json.dumps(event), file=stream)
    print(json.dumps(event), flush=True)


@torch.no_grad()
def evaluate(model, data, batch_size, rank, world, device, limit=None):
    model.eval()
    loss_sum = torch.zeros((), device=device, dtype=torch.float64)
    count = min(len(data), limit) if limit is not None else len(data)
    indices = np.linspace(0, len(data) - 1, num=count, dtype=np.int64)
    for start in range(0, count, batch_size * world):
        batch = indices[start : start + batch_size * world][rank::world]
        # FSDP must execute the same number of forward collectives on every rank.
        inputs, targets = data.batch(batch, device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits, _ = model(inputs)
            loss_sum += F.cross_entropy(logits.flatten(0, 1), targets.flatten(), reduction="sum")
    if world > 1:
        dist.all_reduce(loss_sum)
    model.train()
    return loss_sum.item() / data.target_count(indices)


def wsd_phases(total_steps):
    warmup = min(300, max(1, total_steps // 10))
    decay = min(math.ceil(total_steps * 0.1), total_steps - warmup)
    return warmup, total_steps - warmup - decay, decay


def learning_rate(step, total_steps, peak, schedule="cosine"):
    if schedule == "wsd":
        warmup, stable, decay = wsd_phases(total_steps)
        if step <= warmup:
            return peak * step / warmup
        if step <= warmup + stable:
            return peak
        progress = (step - warmup - stable) / decay
        return peak * (1 + math.cos(math.pi * progress)) / 2

    warmup = min(300, max(1, total_steps // 10))
    if step <= warmup:
        return peak * step / warmup
    progress = (step - warmup) / max(1, total_steps - warmup)
    return peak * (0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2)


def base_completion(run):
    log = run / "metrics.jsonl"
    if not log.is_file() or not (run / "model.pt").is_file() or not (run / "checkpoint.pt").is_file():
        return None
    events = [json.loads(line) for line in log.read_text().splitlines() if line.endswith("}")]
    if events and events[-1]["event"] == "complete":
        start, complete = events[0], events[-1]
        if start["event"] == "start" and start["steps"] == complete["step"]:
            return complete
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("corpus"))
    parser.add_argument("--output", type=Path, default=Path("runs/moe-1b"))
    parser.add_argument("--batch-size", type=int, default=8, help="Sequences per GPU")
    parser.add_argument("--experts", type=int, default=18, help="Routed experts per Transformer block")
    parser.add_argument("--layers", type=int, help="Number of independently parameterized blocks")
    parser.add_argument("--loop-repeats", type=int, default=1, help="Passes through the middle blocks")
    parser.add_argument("--activation-checkpointing", action="store_true",
                        help="Recompute each block's activations during backward to reduce GPU memory")
    parser.add_argument("--parallel", choices=("ddp", "fsdp"), default="ddp")
    parser.add_argument("--schedule", choices=("cosine", "wsd"), default="cosine")
    parser.add_argument("--sequence-length", type=int, default=512)
    parser.add_argument("--steps", type=int, help="Limit optimizer steps for short runs")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--checkpoint-every", type=int, default=1000)
    parser.add_argument("--resume", action="store_true")
    initialization = parser.add_mutually_exclusive_group()
    initialization.add_argument("--sft-base", type=Path, help="Initialize from a completed pretraining run")
    initialization.add_argument("--continue-pretraining-from", type=Path,
                                help="Start a new pretraining phase from a completed run's weights and optimizer")
    args = parser.parse_args()
    if min(args.batch_size, args.sequence_length, args.log_every, args.checkpoint_every) < 1:
        parser.error("batch size, sequence length and intervals must be positive")
    if args.steps is not None and args.steps < 1:
        parser.error("steps must be positive")
    if args.lr <= 0:
        parser.error("learning rate must be positive")
    if args.experts < MoEConfig().experts_per_token:
        parser.error("expert count must be at least the number of experts selected per token")
    if args.loop_repeats < 1 or (args.layers is not None and args.layers < 1):
        parser.error("layer and loop counts must be positive")
    if args.loop_repeats > 1 and args.layers is not None and args.layers < 5:
        parser.error("looped models require at least five independent blocks")
    if args.output.exists() and not args.resume:
        parser.error(f"output already exists: {args.output}. Use --resume or a new output path.")
    if not torch.cuda.is_available():
        parser.error("CUDA is unavailable")

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    fsdp = args.parallel == "fsdp"
    if fsdp and world < 2:
        parser.error("FSDP requires at least two torchrun processes")
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl", device_id=device)

    manifest_bytes = (args.corpus / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    layers = args.layers if args.layers is not None else (8 if args.loop_repeats > 1 else 12)
    config = MoEConfig(experts=args.experts, layers=layers, loop_repeats=args.loop_repeats)
    model_config = asdict(config)
    if args.loop_repeats == 1:
        # Preserve exact settings compatibility with existing training checkpoints.
        del model_config["loop_repeats"]
    if manifest["vocab_size"] != config.vocab_size or args.sequence_length > config.context_length:
        parser.error("corpus vocabulary and sequence length must fit the model")
    base_run = args.sft_base or args.continue_pretraining_from
    if base_run is not None:
        completed = base_completion(base_run)
        if completed is None:
            parser.error("The base pretraining run has not completed")
    if manifest.get("mode") == "assistant_sft":
        if args.sft_base is None:
            parser.error("SFT requires --sft-base")
        train, validation = (
            ConversationFile(args.corpus, split, args.sequence_length, manifest["eos_token_id"],
                             manifest["splits"][split]["assistant_tokens"])
            for split in ("train", "validation")
        )
    else:
        if args.sft_base is not None:
            parser.error("--sft-base requires an assistant SFT corpus")
        train, validation = (
            TokenFile(args.corpus / name, args.sequence_length, manifest["eos_token_id"],
                      sum(manifest[name].values()))
            for name in ("train.bin", "validation.bin")
        )
    order = np.random.default_rng(args.seed).permutation(len(train))
    global_batch = args.batch_size * world
    total_steps = math.ceil(len(train) / global_batch)
    if args.steps is not None:
        total_steps = min(total_steps, args.steps)
    settings = {
        "model": model_config, "seed": args.seed, "learning_rate": args.lr,
        "batch_size": args.batch_size, "world_size": world, "steps": total_steps,
        "sequence_length": args.sequence_length,
        "corpus_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
    }
    if args.activation_checkpointing:
        settings["activation_checkpointing"] = True
    if args.schedule == "wsd":
        warmup, stable, decay = wsd_phases(total_steps)
        settings["schedule"] = {"name": "wsd", "warmup": warmup, "stable": stable, "decay": decay}
    if fsdp:
        settings["parallel"] = "fsdp"
    if base_run is not None:
        base_key = "sft_base" if args.sft_base is not None else "pretraining_base"
        settings[base_key] = {"run": str(base_run.resolve()), "step": completed["step"],
                              "tokens": completed["tokens"]}

    torch.manual_seed(args.seed)
    with torch.device(device):
        model = MoELanguageModel(config, activation_checkpointing=args.activation_checkpointing)
    if args.sft_base is not None and not args.resume:
        base = torch.load(args.sft_base / "checkpoint.pt", mmap=True, map_location="cpu", weights_only=True)
        if (base["settings"]["model"] != model_config or base["step"] != completed["step"]
                or base["tokens"] != completed["tokens"]):
            raise ValueError("Final pretraining checkpoint does not match SFT configuration")
        model.load_state_dict(base["model"])
        del base
    total, active = model.parameter_counts()
    if fsdp:
        policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
        for block in model.blocks:
            fully_shard(block, mp_policy=policy)
        fully_shard(model, mp_policy=policy)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), fused=True)
    args.output.mkdir(parents=True, exist_ok=True)
    latest = args.output / "checkpoint.pt"
    log = args.output / "metrics.jsonl"
    full_state = StateDictOptions(full_state_dict=True, cpu_offload=True)
    start_step, tokens_seen = 0, 0
    if args.resume or args.continue_pretraining_from is not None:
        checkpoint_path = latest if args.resume else args.continue_pretraining_from / "checkpoint.pt"
        saved = torch.load(checkpoint_path, mmap=True, map_location="cpu", weights_only=True)
        if args.resume and saved["settings"] != settings:
            raise ValueError("Checkpoint settings differ from the requested run")
        if not args.resume and (saved["settings"]["model"] != model_config
                                or saved["step"] != completed["step"]
                                or saved["tokens"] != completed["tokens"]):
            raise ValueError("Final pretraining checkpoint does not match the continuation configuration")
        if fsdp:
            set_state_dict(
                model, optimizer, model_state_dict=saved["model"], optim_state_dict=saved["optimizer"],
                options=StateDictOptions(full_state_dict=True),
            )
        else:
            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
        if args.resume:
            start_step, tokens_seen = saved["step"], saved["tokens"]
        del saved
    wrapped = (
        DistributedDataParallel(model, device_ids=[device.index], gradient_as_bucket_view=True)
        if world > 1 and not fsdp else model
    )
    if rank == 0:
        log_event(log, event="resume" if args.resume else "start", step=start_step, tokens=tokens_seen,
                  gpu=torch.cuda.get_device_name(device), total_parameters=total,
                  active_parameters=active, logical_layers=config.logical_layers, **settings)
    if start_step == 0:
        initial_loss = evaluate(model, validation, args.batch_size, rank, world, device, limit=128)
        if rank == 0:
            log_event(log, event="validation", step=0, tokens=0, loss=initial_loss,
                      perplexity=math.exp(initial_loss), full_split=False)

    interval_start = time.monotonic()
    interval_tokens = tokens_seen
    interval_nll = torch.zeros((), device=device)
    interval_balance = torch.zeros((), device=device)
    interval_steps = 0
    for step in range(start_step + 1, total_steps + 1):
        indices = order[(step - 1) * global_batch : step * global_batch]
        local_indices = indices[rank::world]
        valid_tokens = train.target_count(indices)
        inputs, targets = train.batch(local_indices, device)
        lr = learning_rate(step, total_steps, args.lr, args.schedule)
        optimizer.param_groups[0]["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                            cache_enabled=not args.activation_checkpointing):
            logits, balance = wrapped(inputs)
            nll = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), reduction="sum")
            loss = nll * world / valid_tokens + config.balance_weight * balance
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        tokens_seen += valid_tokens
        interval_nll += nll.detach()
        interval_balance += balance.detach()
        interval_steps += 1

        checkpoint = step % args.checkpoint_every == 0 or step == total_steps
        if step % args.log_every == 0 or checkpoint:
            stats = torch.stack((interval_nll, interval_balance))
            if world > 1:
                dist.all_reduce(stats)
            nll_sum, balance_sum = stats.tolist()
            if rank == 0:
                processed = tokens_seen - interval_tokens
                log_event(log, event="train", step=step, tokens=tokens_seen, lr=lr,
                          train_loss=nll_sum / processed, balance_loss=balance_sum / (world * interval_steps),
                          tokens_per_second=round(processed / (time.monotonic() - interval_start)),
                          rank_zero_peak_reserved_gib=round(torch.cuda.max_memory_reserved(device) / 2**30, 2))
            interval_nll.zero_()
            interval_balance.zero_()
            interval_steps = 0
            interval_tokens = tokens_seen
            interval_start = time.monotonic()
        if checkpoint:
            if fsdp:
                model_state, optimizer_state = get_state_dict(model, optimizer, options=full_state)
            elif rank == 0:
                model_state, optimizer_state = model.state_dict(), optimizer.state_dict()
            if rank == 0:
                atomic_save({"settings": settings, "step": step, "tokens": tokens_seen,
                             "model": model_state, "optimizer": optimizer_state}, latest)
                del model_state, optimizer_state
            if world > 1:
                dist.barrier()
            val_loss = evaluate(model, validation, args.batch_size, rank, world, device,
                                limit=None if step == total_steps and args.steps is None else 128)
            if rank == 0:
                log_event(log, event="validation", step=step, tokens=tokens_seen, loss=val_loss,
                          perplexity=math.exp(val_loss),
                          full_split=step == total_steps and args.steps is None)
            interval_start = time.monotonic()

    if start_step == total_steps:
        val_loss = evaluate(model, validation, args.batch_size, rank, world, device,
                            limit=None if args.steps is None else 128)
        if rank == 0:
            log_event(log, event="validation", step=total_steps, tokens=tokens_seen, loss=val_loss,
                      perplexity=math.exp(val_loss), full_split=args.steps is None)

    if fsdp:
        weights = get_model_state_dict(model, options=full_state)
    elif rank == 0:
        weights = model.state_dict()
    if rank == 0:
        weights = {name: tensor.detach().to(device="cpu", dtype=torch.bfloat16)
                   for name, tensor in weights.items()}
        atomic_save({"config": model_config, "model": weights, "tokens": tokens_seen},
                    args.output / "model.pt")
        log_event(log, event="complete", step=total_steps, tokens=tokens_seen)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
