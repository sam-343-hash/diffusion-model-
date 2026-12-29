import argparse
import csv
import hashlib
import json
import math
import os
import random
import resource
import statistics
import time
import unicodedata
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from typing import Dict, List, Optional, Set, Tuple

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch
import torch.nn as nn
import torch.nn.functional as F

PAD_ID = 0
MASK_ID = 1
UNK_ID = 2
NUM_SPECIAL = 3
CHECKPOINT_VERSION = 4
LOG_ZERO = -1e9
MIN_GROUP_SIZE = 20
MIN_SCORABLE_POSITIONS = 4
COMPUTE_MATCH_TOLERANCE = 0
ALLOWED_MARKS_AFTER_MARK = {"\u0901", "\u0902", "\u0903"}
NUKTA = "\u093c"
CONFIDENCE_SOURCES = ("stored", "entropy", "probed", "probed_joint")
SELECTIONS = ("none", "threshold", "random")
UNITS = ("token", "word")
SCHEDULES = ("constant", "increasing")


def select_device(requested="auto"):
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def is_word_character(character):
    return unicodedata.category(character)[0] in ("L", "M", "N")


def script_of_text(text):
    devanagari_count = 0
    latin_count = 0
    for character in text:
        code_point = ord(character)
        if 0x0900 <= code_point <= 0x097F:
            devanagari_count += 1
        elif character.isascii() and character.isalpha():
            latin_count += 1
    total = devanagari_count + latin_count
    if total == 0:
        return "other"
    if devanagari_count / total >= 0.8:
        return "devanagari"
    if latin_count / total >= 0.8:
        return "roman"
    return "mixed"


def extract_words(text):
    words = []
    current = []
    for character in text:
        if is_word_character(character):
            current.append(character)
        elif current:
            words.append("".join(current))
            current = []
    if current:
        words.append("".join(current))
    return words


def has_invalid_marks(word):
    previous_was_mark = False
    previous_character = ""
    for character in word:
        is_mark = "\u0900" <= character <= "\u097f" and unicodedata.category(character) in ("Mc", "Mn")
        if is_mark:
            if not previous_character:
                return True
            if previous_was_mark and character not in ALLOWED_MARKS_AFTER_MARK and previous_character != NUKTA:
                return True
        previous_was_mark = is_mark
        previous_character = character
    return False


def word_spans(token_list, word_flags):
    spans = []
    start = None
    for index, token in enumerate(token_list):
        if word_flags[token]:
            if start is None:
                start = index
        elif start is not None:
            spans.append((start, index))
            start = None
    if start is not None:
        spans.append((start, len(token_list)))
    return spans


def auroc(scores, labels):
    positives = sum(labels)
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        return None
    order = sorted(range(len(scores)), key=lambda index: scores[index])
    ranks = [0.0] * len(scores)
    start = 0
    while start < len(order):
        end = start
        while end + 1 < len(order) and scores[order[end + 1]] == scores[order[start]]:
            end += 1
        average_rank = (start + end) / 2 + 1
        for position in range(start, end + 1):
            ranks[order[position]] = average_rank
        start = end + 1
    positive_rank_sum = sum(ranks[index] for index in range(len(labels)) if labels[index] == 1)
    return (positive_rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def mean_of(values):
    usable = [value for value in values if value is not None and not math.isnan(value)]
    if not usable:
        return float("nan")
    return sum(usable) / len(usable)


def paired_bootstrap(differences, resamples, seed):
    count = len(differences)
    if count < 2:
        return None
    generator = random.Random(seed)
    means = []
    for _ in range(resamples):
        total = 0.0
        for _ in range(count):
            total += differences[generator.randrange(count)]
        means.append(total / count)
    means.sort()
    lower = means[int(0.025 * resamples)]
    upper = means[min(resamples - 1, int(0.975 * resamples))]
    return sum(differences) / count, lower, upper


def parse_int_list(text):
    return [int(part) for part in text.split(",") if part.strip()]


def parse_name_list(text):
    return [part.strip() for part in text.split(",") if part.strip()]


def file_digest(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def lines_digest(lines):
    digest = hashlib.sha256()
    for line in lines:
        digest.update(line.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def write_csv(path, rows):
    if not rows:
        print(f"no rows to write for {path}")
        return
    field_names = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=field_names)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {path}")


@dataclass
class DataSettings:
    seq_len: int = 64
    min_chars: int = 8
    val_fraction: float = 0.05
    split_seed: int = 0
    min_lines: int = 200
    max_lines: int = 0


@dataclass
class PreparedData:
    train_lines: List[str]
    val_lines: List[str]
    raw_line_count: int
    unique_line_count: int
    file_sha256: str
    test_lines: List[str] = None
    train_records: List[dict] = None
    val_records: List[dict] = None
    test_records: List[dict] = None
    manifest_sha256: Optional[str] = None
    split_counts: Dict[str, int] = None
    split_digests: Dict[str, str] = None
    source_digests: Dict[str, str] = None
    source_group_digests: Dict[str, str] = None
    preprocessing_settings: Dict[str, object] = None


def prepare_data(path, settings):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"dataset file not found: {path}")
    with open(path, encoding="utf-8") as handle:
        raw_lines = [unicodedata.normalize("NFC", line.strip()) for line in handle]
    cleaned = [line[: settings.seq_len] for line in raw_lines if len(line) >= settings.min_chars]
    unique_lines = list(dict.fromkeys(cleaned))
    if len(unique_lines) < settings.min_lines:
        raise ValueError(
            f"dataset has {len(unique_lines)} usable unique lines, fewer than the required {settings.min_lines}"
        )
    ordering = random.Random(settings.split_seed)
    shuffled = unique_lines[:]
    ordering.shuffle(shuffled)
    if settings.max_lines > 0:
        shuffled = shuffled[: settings.max_lines]
    validation_count = max(1, int(len(shuffled) * settings.val_fraction))
    val_lines = shuffled[:validation_count]
    train_lines = shuffled[validation_count:]
    if len(train_lines) < settings.min_lines // 2:
        raise ValueError("too few training lines after the validation split")
    if set(train_lines) & set(val_lines):
        raise RuntimeError("training and validation lines overlap")
    return PreparedData(train_lines, val_lines, len(raw_lines), len(unique_lines), file_digest(path))


def prepare_manifest(path, settings):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"manifest not found: {path}")
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"row_id", "source_corpus", "source_group_id", "split", "text", "effective_model_view_sha256", "split_configuration"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"manifest must contain columns {sorted(required)}")
        records = list(reader)
    if not records:
        raise ValueError("manifest contains no records")
    seen_ids, seen_text, seen_views = set(), {}, {}
    group_splits = defaultdict(set)
    split_records = {"train": [], "dev": [], "test": []}
    sources = set()
    split_configs = set()
    for record in records:
        record_id = (record.get("row_id") or "").strip()
        source = (record.get("source_corpus") or "").strip()
        group_id = (record.get("source_group_id") or "").strip()
        split = (record.get("split") or "").strip().lower()
        text = (record.get("text") or "").strip()
        config = record.get("split_configuration") or ""
        if not record_id or not source or not group_id or split not in split_records or not text:
            raise ValueError("manifest has an empty ID/source/group/text or invalid split")
        if unicodedata.normalize("NFC", text) != text:
            raise ValueError(f"manifest text is not NFC: {record_id}")
        if record_id in seen_ids:
            raise ValueError(f"duplicate manifest ID: {record_id}")
        seen_ids.add(record_id)
        if len(text) < settings.min_chars:
            raise ValueError(f"manifest row {record_id} is shorter than min_chars")
        if text in seen_text:
            raise ValueError(f"duplicate normalized full text across rows {seen_text[text]} and {record_id}")
        seen_text[text] = record_id
        view = text[:settings.seq_len]
        view_hash = hashlib.sha256(view.encode("utf-8")).hexdigest()
        if record.get("effective_model_view_sha256") != view_hash:
            raise ValueError(f"effective model-view digest mismatch: {record_id}")
        if view in seen_views:
            raise ValueError(f"duplicate effective model view across rows {seen_views[view]} and {record_id}")
        seen_views[view] = record_id
        group_splits[(source, group_id)].add(split)
        record["row_id"], record["source_corpus"], record["source_group_id"] = record_id, source, group_id
        record["split"], record["text"], record["split_configuration"] = split, text, config
        split_configs.add(config)
        sources.add(source)
        split_records[split].append(record)
    for key, splits in group_splits.items():
        if len(splits) != 1:
            raise ValueError(f"source group appears in multiple splits: {key}")
    if len(split_configs) != 1:
        raise ValueError("manifest must use one documented split configuration")
    if any(not split_records[split] for split in split_records):
        raise ValueError("manifest must contain non-empty train, dev, and test splits")
    if settings.max_lines > 0:
        raise ValueError("--max-lines is not allowed with manifest mode")
    for source in sources:
        if any(not any(row["source_corpus"] == source for row in split_records[split]) for split in split_records):
            raise ValueError(f"source corpus {source} must be represented in train, dev, and test")
    split_lines = {split: [record["text"] for record in rows] for split, rows in split_records.items()}
    if len(split_lines["train"]) < settings.min_lines:
        raise ValueError("manifest train split has fewer than min_lines")
    digest = file_digest(path)
    counts = {split: len(rows) for split, rows in split_records.items()}
    digests = {split: lines_digest(split_lines[split]) for split in split_records}
    source_texts = defaultdict(list)
    for record in records:
        source_texts[record["source_corpus"]].append(record["text"])
    source_digests = {source: lines_digest(lines) for source, lines in source_texts.items()}
    group_records = defaultdict(list)
    for source, group_id in group_splits:
        group_records[f"{source}:{next(iter(group_splits[(source, group_id)]))}"].append(group_id)
    group_digests = {key: lines_digest(sorted(set(values))) for key, values in group_records.items()}
    prep = {"seq_len": settings.seq_len, "min_chars": settings.min_chars, "model_view": "NFC(text)[:seq_len]", "split_configuration": next(iter(split_configs))}
    return PreparedData(train_lines=split_lines["train"], val_lines=split_lines["dev"], raw_line_count=len(records), unique_line_count=len(seen_text), file_sha256=digest, test_lines=split_lines["test"], train_records=split_records["train"], val_records=split_records["dev"], test_records=split_records["test"], manifest_sha256=digest, split_counts=counts, split_digests=digests, source_digests=source_digests, source_group_digests=group_digests, preprocessing_settings=prep)


def load_prepared_data(args, settings):
    if getattr(args, "manifest", None):
        if args.data and os.path.abspath(args.data) != os.path.abspath(args.manifest):
            raise ValueError("in manifest mode --data and --manifest must identify the same file")
        return prepare_manifest(args.manifest, settings)
    if getattr(args, "real_benchmark", False):
        raise ValueError("real benchmark mode requires --manifest; refusing legacy train/validation fallback")
    return prepare_data(args.data, settings)


def build_symbols(train_lines):
    characters = sorted({character for line in train_lines for character in line})
    return ["<pad>", "<mask>", "<unk>"] + characters


def build_word_flags(symbols):
    return [False] * NUM_SPECIAL + [is_word_character(symbol) for symbol in symbols[NUM_SPECIAL:]]


def encode_lines(lines, stoi, seq_len):
    tokens = torch.full((len(lines), seq_len), PAD_ID, dtype=torch.long)
    for row, line in enumerate(lines):
        identifiers = [stoi.get(character, UNK_ID) for character in line[:seq_len]]
        tokens[row, : len(identifiers)] = torch.tensor(identifiers, dtype=torch.long)
    return tokens


def decode_tokens(token_list, symbols):
    return "".join(symbols[token] for token in token_list if token >= NUM_SPECIAL)


def load_variant_groups(path):
    if not path:
        return {}
    with open(path, encoding="utf-8") as handle:
        groups = json.load(handle)
    if not isinstance(groups, list) or not all(isinstance(group, list) for group in groups):
        raise ValueError("variants file must contain a JSON list of lists of spelling variants")
    mapping = defaultdict(set)
    for group in groups:
        normalised = {unicodedata.normalize("NFC", str(word)) for word in group}
        for word in normalised:
            mapping[word] |= normalised
    return dict(mapping)


@dataclass
class ModelConfig:
    vocab_size: int
    seq_len: int = 64
    hidden_size: int = 256
    num_heads: int = 4
    num_layers: int = 4
    dropout: float = 0.1


class TinyDLM(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=PAD_ID)
        self.position_embedding = nn.Embedding(config.seq_len, config.hidden_size)
        layer = nn.TransformerEncoderLayer(
            d_model=config.hidden_size,
            nhead=config.num_heads,
            dim_feedforward=4 * config.hidden_size,
            dropout=config.dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, config.num_layers, enable_nested_tensor=False)
        self.final_norm = nn.LayerNorm(config.hidden_size)
        self.output = nn.Linear(config.hidden_size, config.vocab_size)

    def forward(self, tokens):
        positions = torch.arange(tokens.size(1), device=tokens.device)
        hidden = self.token_embedding(tokens) + self.position_embedding(positions)
        hidden = self.encoder(hidden, src_key_padding_mask=tokens.eq(PAD_ID))
        return self.output(self.final_norm(hidden))


def corrupt_batch(tokens, generator, min_rate):
    batch_size, length = tokens.shape
    maskable = tokens.ne(PAD_ID) & tokens.ne(UNK_ID)
    rates = min_rate + (1.0 - min_rate) * torch.rand((batch_size, 1), generator=generator)
    draws = torch.rand((batch_size, length), generator=generator)
    rates = rates.to(tokens.device)
    draws = draws.to(tokens.device)
    masked = (draws < rates) & maskable
    scores = draws.masked_fill(~maskable, 2.0)
    forced = F.one_hot(scores.argmin(dim=1), length).bool()
    needs_forced = ~masked.any(dim=1, keepdim=True)
    masked = masked | (forced & needs_forced)
    noisy = tokens.masked_fill(masked, MASK_ID)
    return noisy, masked, rates, maskable


def diffusion_loss_terms(model, tokens, generator, min_rate):
    noisy, masked, rates, maskable = corrupt_batch(tokens, generator, min_rate)
    logits = model(noisy)
    masked_logits = logits[masked]
    masked_targets = tokens[masked]
    cross_entropy = F.cross_entropy(masked_logits, masked_targets, reduction="none")
    weights = (1.0 / rates).expand_as(tokens)[masked]
    return {
        "weighted_sum": (cross_entropy * weights).sum(),
        "cross_entropy_sum": cross_entropy.sum(),
        "correct": (masked_logits.argmax(dim=-1) == masked_targets).sum(),
        "masked_count": int(masked.sum()),
        "maskable_count": int(maskable.sum()),
    }


@torch.no_grad()
def evaluate_loss(model, tokens, device, batch_size, seed, min_rate):
    model.eval()
    generator = torch.Generator().manual_seed(seed)
    weighted_total = 0.0
    cross_entropy_total = 0.0
    correct_total = 0
    masked_total = 0
    maskable_total = 0
    for start in range(0, len(tokens), batch_size):
        batch = tokens[start : start + batch_size].to(device)
        terms = diffusion_loss_terms(model, batch, generator, min_rate)
        weighted_total += float(terms["weighted_sum"])
        cross_entropy_total += float(terms["cross_entropy_sum"])
        correct_total += int(terms["correct"])
        masked_total += terms["masked_count"]
        maskable_total += terms["maskable_count"]
    if masked_total == 0 or maskable_total == 0:
        raise ValueError("evaluation set has no scorable positions")
    return {
        "val_weighted_loss": weighted_total / maskable_total,
        "val_masked_cross_entropy": cross_entropy_total / masked_total,
        "val_masked_accuracy": correct_total / masked_total,
    }


def learning_rate_factor(step, warmup_steps, total_steps):
    if step < warmup_steps:
        return (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def save_checkpoint(path, model, config, symbols, settings, data, args, step, metrics, median_length):
    state = {
        "version": CHECKPOINT_VERSION,
        "model_state": {name: value.detach().cpu() for name, value in model.state_dict().items()},
        "model_config": asdict(config),
        "symbols": symbols,
        "data_settings": asdict(settings),
        "data_sha256": data.file_sha256,
        "val_digest": lines_digest(data.val_lines),
        "manifest_sha256": data.manifest_sha256,
        "split_counts": data.split_counts,
        "split_digests": data.split_digests,
        "source_digests": data.source_digests,
        "source_group_digests": data.source_group_digests,
        "preprocessing_settings": data.preprocessing_settings,
        "vocabulary_sha256": lines_digest(symbols),
        "preprocessing_fingerprint": hashlib.sha256(json.dumps(asdict(settings), sort_keys=True).encode("utf-8")).hexdigest(),
        "training_config": {name: getattr(args, name) for name in ("steps", "batch_size", "learning_rate", "weight_decay", "warmup_steps", "grad_clip", "hidden_size", "num_heads", "num_layers", "dropout", "min_mask_rate") if hasattr(args, name)},
        "seed": args.seed,
        "step": step,
        "best_dev_step": step,
        "metrics": metrics,
        "median_length": median_length,
    }
    temporary_path = path + ".tmp"
    torch.save(state, temporary_path)
    os.replace(temporary_path, path)


def load_checkpoint(path, device):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"checkpoint not found: {path}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("version") != CHECKPOINT_VERSION:
        raise ValueError(f"checkpoint version {state.get('version')} does not match expected {CHECKPOINT_VERSION}")
    config = ModelConfig(**state["model_config"])
    if len(state["symbols"]) != config.vocab_size:
        raise ValueError("checkpoint vocabulary size does not match its model configuration")
    model = TinyDLM(config)
    model.load_state_dict(state["model_state"])
    model.to(device)
    model.eval()
    return model, state


def data_settings_from_args(args):
    return DataSettings(
        seq_len=args.seq_len,
        min_chars=args.min_chars,
        val_fraction=args.val_fraction,
        split_seed=args.split_seed,
        min_lines=args.min_lines,
        max_lines=args.max_lines,
    )


def run_training(args):
    if not args.data and not getattr(args, "manifest", None):
        raise ValueError("--data or --manifest is required for training")
    checkpoint_parent = os.path.dirname(os.path.abspath(args.checkpoint))
    os.makedirs(checkpoint_parent, exist_ok=True)
    device = select_device(args.device)
    set_seed(args.seed)
    settings = data_settings_from_args(args)
    data = load_prepared_data(args, settings)
    symbols = build_symbols(data.train_lines)
    stoi = {symbol: index for index, symbol in enumerate(symbols)}
    train_tokens = encode_lines(data.train_lines, stoi, args.seq_len)
    val_tokens = encode_lines(data.val_lines, stoi, args.seq_len)
    lengths = sorted(len(line) for line in data.train_lines)
    median_length = lengths[len(lengths) // 2]
    config = ModelConfig(
        vocab_size=len(symbols),
        seq_len=args.seq_len,
        hidden_size=args.hidden_size,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        dropout=args.dropout,
    )
    model = TinyDLM(config).to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(f"device={device} parameters={parameter_count / 1e6:.2f}M vocabulary={len(symbols)}")
    print(f"python={__import__('platform').python_version()} torch={torch.__version__}")
    test_count = len(data.test_lines or [])
    print(f"lines: raw={data.raw_line_count} unique={data.unique_line_count} train={len(data.train_lines)} dev={len(data.val_lines)} test={test_count}")
    if data.manifest_sha256:
        print(f"manifest_sha256={data.manifest_sha256} split_counts={data.split_counts}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: learning_rate_factor(step, args.warmup_steps, args.steps)
    )
    generator = torch.Generator().manual_seed(args.seed)
    best_loss = float("inf")
    last_path = args.checkpoint + ".last"
    started = time.perf_counter()
    for step in range(1, args.steps + 1):
        model.train()
        indices = torch.randint(0, len(train_tokens), (args.batch_size,), generator=generator)
        batch = train_tokens[indices].to(device)
        terms = diffusion_loss_terms(model, batch, generator, args.min_mask_rate)
        loss = terms["weighted_sum"] / max(1, terms["maskable_count"])
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        scheduler.step()
        if step == 1 or step % args.log_every == 0:
            elapsed = time.perf_counter() - started
            print(f"step {step} train_weighted_loss {loss.item():.4f} lr {scheduler.get_last_lr()[0]:.2e} elapsed {elapsed:.0f}s", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            metrics = evaluate_loss(model, val_tokens, device, args.batch_size, args.seed + 1, args.min_mask_rate)
            print(f"step {step} " + " ".join(f"{name} {value:.4f}" for name, value in metrics.items()), flush=True)
            metrics["dev_weighted_loss"] = metrics.pop("val_weighted_loss")
            metrics["dev_masked_cross_entropy"] = metrics.pop("val_masked_cross_entropy")
            metrics["dev_masked_accuracy"] = metrics.pop("val_masked_accuracy")
            save_checkpoint(last_path, model, config, symbols, settings, data, args, step, metrics, median_length)
            if metrics["dev_weighted_loss"] < best_loss:
                best_loss = metrics["dev_weighted_loss"]
                save_checkpoint(args.checkpoint, model, config, symbols, settings, data, args, step, metrics, median_length)
                print(f"saved best checkpoint to {args.checkpoint}", flush=True)
    training_seconds = time.perf_counter() - started
    peak_memory = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if os.uname().sysname == "Darwin":
        peak_memory_bytes = int(peak_memory)
    else:
        peak_memory_bytes = int(peak_memory * 1024)
    print(f"training_wall_seconds={training_seconds:.3f} peak_rss_bytes={peak_memory_bytes}", flush=True)


@dataclass(frozen=True)
class SamplerConfig:
    name: str
    steps: int = 16
    selection: str = "none"
    unit: str = "token"
    confidence_source: str = "stored"
    threshold: float = 0.0
    budget: int = 0
    max_remasks: int = 1
    extra_passes: int = 1
    probe_fraction: float = 0.5
    schedule: str = "constant"
    variant_aware: bool = False

    def validate(self):
        if self.steps < 1:
            raise ValueError("steps must be at least 1")
        if self.selection not in SELECTIONS:
            raise ValueError(f"selection must be one of {SELECTIONS}")
        if self.unit not in UNITS:
            raise ValueError(f"unit must be one of {UNITS}")
        if self.confidence_source not in CONFIDENCE_SOURCES:
            raise ValueError(f"confidence_source must be one of {CONFIDENCE_SOURCES}")
        if self.schedule not in SCHEDULES:
            raise ValueError(f"schedule must be one of {SCHEDULES}")
        if self.extra_passes < 1:
            raise ValueError("extra_passes must be at least 1")
        if self.max_remasks < 0 or self.budget < 0:
            raise ValueError("budget and max_remasks must be non-negative")
        if not 0.0 < self.probe_fraction <= 1.0:
            raise ValueError("probe_fraction must be in (0, 1]")
        if self.confidence_source == "probed_joint" and self.unit != "word":
            raise ValueError("probed_joint confidence requires word-level units")
        if self.variant_aware and self.confidence_source != "probed_joint":
            raise ValueError("variant-aware confidence requires probed_joint confidence")


@dataclass(frozen=True)
class Unit:
    positions: Tuple[int, ...]
    span: Optional[Tuple[int, int]]


class EvaluationCounter:
    def __init__(self):
        self.network_calls = 0
        self.sequence_evaluations = 0


@dataclass
class GenerationResult:
    tokens: List[int]
    first_step: List[int]
    first_token: List[int]
    first_probability: List[float]
    first_entropy_confidence: List[float]
    final_probability: List[float]
    final_entropy_confidence: List[float]
    remask_counts: List[int]
    round_unit_counts: List[int]
    units_remasked: int
    positions_remasked: int
    network_calls: int
    sequence_evaluations: int
    idle_evaluations: int
    first_true_probability: List[float] = None
    final_true_probability: List[float] = None
    target_sequence_evaluations: int = 0
    active_steps: int = 0
    stochastic_repeats_per_step: str = ""
    dropout_probability_variance: float = float("nan")


class DiffusionSampler:
    def __init__(self, model, device, symbols, word_flags, variant_groups):
        self.model = model.eval()
        self.device = device
        self.symbols = symbols
        self.stoi = {symbol: index for index, symbol in enumerate(symbols)}
        self.word_flags = word_flags
        self.variant_groups = variant_groups
        self.entropy_scale = max(math.log(max(len(symbols) - NUM_SPECIAL, 2)), 1e-9)
        special_mask = torch.zeros(len(symbols), dtype=torch.bool)
        special_mask[:NUM_SPECIAL] = True
        self.special_mask = special_mask.to(device)

    @torch.no_grad()
    def predict(self, batch_tokens, counter):
        logits = self.model(batch_tokens)
        logits = logits.masked_fill(self.special_mask, LOG_ZERO)
        counter.network_calls += 1
        counter.sequence_evaluations += batch_tokens.size(0)
        return F.log_softmax(logits, dim=-1)

    def read_prediction(self, log_probabilities):
        probabilities = log_probabilities.exp()
        top_probability, top_token = probabilities.max(dim=-1)
        entropy = -(probabilities * log_probabilities).sum(dim=-1)
        entropy_confidence = (1.0 - entropy / self.entropy_scale).clamp(0.0, 1.0)
        return top_token.tolist(), top_probability.tolist(), entropy_confidence.tolist()

    def build_units(self, config, token_list, generated, remask_counts):
        limit = config.max_remasks
        length = len(token_list)
        if config.unit == "token":
            return [
                Unit((position,), None)
                for position in range(length)
                if generated[position] and token_list[position] != MASK_ID and remask_counts[position] < limit
            ]
        units = []
        for start, end in word_spans(token_list, self.word_flags):
            left_open = start > 0 and token_list[start - 1] == MASK_ID
            right_open = end < length and token_list[end] == MASK_ID
            if left_open or right_open:
                continue
            generated_positions = [position for position in range(start, end) if generated[position]]
            if not generated_positions:
                continue
            if any(remask_counts[position] >= limit for position in generated_positions):
                continue
            units.append(Unit(tuple(generated_positions), (start, end)))
        return units

    def variant_candidates(self, unit, token_list):
        start, end = unit.span
        word = "".join(self.symbols[token] for token in token_list[start:end])
        group = self.variant_groups.get(word)
        if not group:
            return []
        generated_offsets = [position - start for position in unit.positions]
        generated_offset_set = set(generated_offsets)
        candidates = []
        for variant in sorted(group):
            if variant == word or len(variant) != len(word):
                continue
            if any(character not in self.stoi for character in variant):
                continue
            if any(variant[offset] != word[offset] for offset in range(len(word)) if offset not in generated_offset_set):
                continue
            identifiers = [self.stoi[variant[offset]] for offset in generated_offsets]
            candidates.append(torch.tensor(identifiers, dtype=torch.long, device=self.device))
        return candidates

    @torch.no_grad()
    def probe_confidences(self, units, tokens, token_list, config, counter):
        rows = []
        if config.confidence_source == "probed":
            row_ids = []
            position_ids = []
            token_ids = []
            owners = []
            for unit_index, unit in enumerate(units):
                for position in unit.positions:
                    row = tokens.clone()
                    row[position] = MASK_ID
                    rows.append(row)
                    row_ids.append(len(rows) - 1)
                    position_ids.append(position)
                    token_ids.append(token_list[position])
                    owners.append(unit_index)
            log_probabilities = self.predict(torch.stack(rows), counter)
            gathered = log_probabilities[
                torch.tensor(row_ids, device=self.device),
                torch.tensor(position_ids, device=self.device),
                torch.tensor(token_ids, device=self.device),
            ].exp().tolist()
            values = [1.0] * len(units)
            for owner, probability in zip(owners, gathered):
                values[owner] = min(values[owner], probability)
            return values
        for unit in units:
            row = tokens.clone()
            row[list(unit.positions)] = MASK_ID
            rows.append(row)
        log_probabilities = self.predict(torch.stack(rows), counter)
        values = []
        for row_index, unit in enumerate(units):
            positions = torch.tensor(unit.positions, dtype=torch.long, device=self.device)
            current_ids = torch.tensor([token_list[position] for position in unit.positions], dtype=torch.long, device=self.device)
            scores = [log_probabilities[row_index, positions, current_ids].sum()]
            if config.variant_aware:
                for variant_ids in self.variant_candidates(unit, token_list):
                    scores.append(log_probabilities[row_index, positions, variant_ids].sum())
            values.append(torch.logsumexp(torch.stack(scores), dim=0).exp().clamp(max=1.0))
        return torch.stack(values).tolist()

    def select_units(self, config, step, tokens, token_list, generated, remask_counts,
                     current_probability, current_entropy, counter, rng, forced_counts):
        if config.selection == "none":
            return []
        if config.selection == "threshold" and (config.threshold <= 0.0 or config.budget <= 0):
            return []
        forced_count = 0
        if config.selection == "random":
            if forced_counts is None or step >= len(forced_counts):
                return []
            forced_count = forced_counts[step]
            if forced_count <= 0:
                return []
        units = self.build_units(config, token_list, generated, remask_counts)
        if not units:
            return []
        if config.selection == "random":
            return rng.sample(units, min(forced_count, len(units)))
        progress = (step + 1) / config.steps if config.schedule == "increasing" else 1.0
        threshold = config.threshold * progress
        if config.confidence_source in ("stored", "entropy"):
            values = current_entropy if config.confidence_source == "entropy" else current_probability
            scored = [(min(values[position] for position in unit.positions), index) for index, unit in enumerate(units)]
        else:
            stored = sorted(
                (min(current_probability[position] for position in unit.positions), index)
                for index, unit in enumerate(units)
            )
            shortlist_size = max(1, math.ceil(config.probe_fraction * len(units)))
            shortlist = [index for _, index in stored[:shortlist_size]]
            probed = self.probe_confidences([units[index] for index in shortlist], tokens, token_list, config, counter)
            scored = list(zip(probed, shortlist))
        qualifying = sorted(item for item in scored if item[0] < threshold)
        return [units[index] for _, index in qualifying[: config.budget]]

    @torch.no_grad()
    def generate_mc_dropout(self, reference_tokens, generated_mask, config, target_sequence_evaluations, seed=0):
        if target_sequence_evaluations <= 0:
            raise ValueError("MC-dropout control requires a positive sequence-evaluation budget")
        if config.selection != "none":
            raise ValueError("MC-dropout control must use ordinary denoising without remasking")
        length = reference_tokens.numel()
        generated = [bool(value) for value in generated_mask.tolist()]
        token_list = reference_tokens.tolist()
        for position in range(length):
            if generated[position]:
                token_list[position] = MASK_ID
        tokens = torch.tensor(token_list, dtype=torch.long, device=self.device)
        if target_sequence_evaluations < 2:
            raise RuntimeError("MC-dropout control needs at least two productive sequence evaluations")
        active_count = min(config.steps, sum(generated), target_sequence_evaluations // 2)
        active_steps = list(range(active_count))
        remaining = sum(generated)
        for _ in active_steps:
            steps_left = active_count - len([value for value in active_steps if value < _])
            if remaining <= 0:
                raise RuntimeError("MC-dropout schedule allocated an inactive step")
            remaining -= math.ceil(remaining / steps_left)
        if remaining:
            raise RuntimeError("MC-dropout active-step schedule left masked positions unfilled")
        base, extra = divmod(target_sequence_evaluations, active_count)
        repeats = [base + int(index < extra) for index in range(active_count)]
        if min(repeats) < 2:
            raise RuntimeError("MC-dropout budget cannot provide repeated predictions at every active step")
        counter = EvaluationCounter()
        nan = float("nan")
        first_step = [-1] * length
        first_token = [-1] * length
        first_probability = [nan] * length
        first_entropy = [nan] * length
        final_probability = [nan] * length
        final_entropy = [nan] * length
        first_true_probability = [nan] * length
        final_true_probability = [nan] * length
        current_probability = [nan] * length
        current_entropy = [nan] * length
        first_true_probability = [nan] * length
        final_true_probability = [nan] * length
        remask_counts = [0] * length
        model_states = [(module, module.training) for module in self.model.modules()]
        dropout_modules = [module for module in self.model.modules() if isinstance(module, nn.Dropout)]
        dropout_layers = [module for module in self.model.modules() if isinstance(module, nn.TransformerEncoderLayer)]
        if not dropout_modules:
            raise RuntimeError("model has no dropout modules; MC-dropout variance cannot be estimated")
        variance_values = []

        def commit(positions, prediction, probability, entropy_confidence, true_probability, step):
            for position in positions:
                value = prediction[position]
                if first_step[position] < 0:
                    first_step[position] = step
                    first_token[position] = value
                    first_probability[position] = probability[position]
                    first_entropy[position] = entropy_confidence[position]
                    first_true_probability[position] = true_probability[position]
                token_list[position] = value
                current_probability[position] = probability[position]
                current_entropy[position] = entropy_confidence[position]
                final_probability[position] = probability[position]
                final_entropy[position] = entropy_confidence[position]
                final_true_probability[position] = true_probability[position]
            if positions:
                index = torch.tensor(positions, dtype=torch.long, device=self.device)
                values = torch.tensor([prediction[position] for position in positions], dtype=torch.long, device=self.device)
                tokens[index] = values

        try:
            self.model.eval()
            for module in dropout_layers:
                module.training = True
            for module in dropout_modules:
                module.train(True)
            rng_devices = [self.device.index] if self.device.type == "cuda" and self.device.index is not None else []
            with torch.random.fork_rng(devices=rng_devices):
                torch.manual_seed(seed)
                if self.device.type == "cuda":
                    torch.cuda.manual_seed_all(seed)
                for active_index, step in enumerate(active_steps):
                    masked_positions = [position for position in range(length) if token_list[position] == MASK_ID]
                    if not masked_positions:
                        raise RuntimeError("active-step schedule contains a step with no masked positions")
                    samples = []
                    for _ in range(repeats[active_index]):
                        logits = self.model(tokens.unsqueeze(0))
                        logits = logits.masked_fill(self.special_mask, LOG_ZERO)
                        probabilities = F.softmax(logits, dim=-1)
                        samples.append(probabilities)
                        counter.network_calls += 1
                        counter.sequence_evaluations += 1
                    stack = torch.cat(samples, dim=0)
                    mean_probabilities = stack.mean(dim=0)
                    if len(samples) > 1:
                        variance_values.append(float(stack.var(dim=0, unbiased=False).mean().item()))
                    else:
                        variance_values.append(0.0)
                    log_probabilities = mean_probabilities.clamp_min(1e-30).log()
                    prediction, probability, entropy_confidence = self.read_prediction(log_probabilities)
                    true_probability = mean_probabilities.gather(1, reference_tokens.to(self.device).unsqueeze(1)).squeeze(1).tolist()
                    steps_left = len(active_steps) - active_index
                    commit_count = math.ceil(len(masked_positions) / steps_left)
                    ranked = sorted(masked_positions, key=lambda position: -probability[position])
                    commit(ranked[:commit_count], prediction, probability, entropy_confidence, true_probability, step)
        finally:
            for module, was_training in model_states:
                module.training = was_training
        if counter.sequence_evaluations != target_sequence_evaluations:
            raise RuntimeError(f"MC-dropout used {counter.sequence_evaluations} sequence evaluations; target was {target_sequence_evaluations}")
        if not any(value > 1e-12 for value in variance_values):
            raise RuntimeError("MC-dropout probability variance collapsed to zero")
        if MASK_ID in token_list:
            raise RuntimeError("MC-dropout control finished with masked positions remaining")
        if any(token_list[position] in (MASK_ID, PAD_ID, UNK_ID) for position in range(length) if generated[position]):
            raise RuntimeError("MC-dropout control emitted a special token in a generated position")
        if any(token_list[position] != int(reference_tokens[position]) for position in range(length) if not generated[position]):
            raise RuntimeError("MC-dropout control changed visible context")
        return GenerationResult(tokens=token_list, first_step=first_step, first_token=first_token, first_probability=first_probability, first_entropy_confidence=first_entropy, final_probability=final_probability, final_entropy_confidence=final_entropy, remask_counts=remask_counts, round_unit_counts=[0] * config.steps, units_remasked=0, positions_remasked=0, network_calls=counter.network_calls, sequence_evaluations=counter.sequence_evaluations, idle_evaluations=0, first_true_probability=first_true_probability, final_true_probability=final_true_probability, target_sequence_evaluations=target_sequence_evaluations, active_steps=len(active_steps), stochastic_repeats_per_step=",".join(str(value) for value in repeats), dropout_probability_variance=statistics.mean(variance_values) if variance_values else 0.0)

    @torch.no_grad()
    def generate(self, reference_tokens, generated_mask, config, seed=0, forced_counts=None, target_network_calls=None):
        config.validate()
        length = reference_tokens.numel()
        generated = [bool(value) for value in generated_mask.tolist()]
        token_list = reference_tokens.tolist()
        for position in range(length):
            if generated[position]:
                token_list[position] = MASK_ID
        tokens = torch.tensor(token_list, dtype=torch.long, device=self.device)
        counter = EvaluationCounter()
        rng = random.Random(seed)
        nan = float("nan")
        first_step = [-1] * length
        first_token = [-1] * length
        first_probability = [nan] * length
        first_entropy = [nan] * length
        current_probability = [nan] * length
        current_entropy = [nan] * length
        first_true_probability = [nan] * length
        final_true_probability = [nan] * length
        remask_counts = [0] * length
        round_unit_counts = []
        units_remasked = 0
        positions_remasked = 0

        def commit(positions, prediction, probability, entropy_confidence, true_probability, step):
            for position in positions:
                value = prediction[position]
                if first_step[position] < 0:
                    first_step[position] = step
                    first_token[position] = value
                    first_probability[position] = probability[position]
                    first_entropy[position] = entropy_confidence[position]
                    first_true_probability[position] = true_probability[position]
                final_true_probability[position] = true_probability[position]
                token_list[position] = value
                current_probability[position] = probability[position]
                current_entropy[position] = entropy_confidence[position]
            if positions:
                index = torch.tensor(positions, dtype=torch.long, device=self.device)
                values = torch.tensor([prediction[position] for position in positions], dtype=torch.long, device=self.device)
                tokens[index] = values

        for step in range(config.steps):
            masked_positions = [position for position in range(length) if token_list[position] == MASK_ID]
            if masked_positions:
                steps_left = config.steps - step
                commit_count = math.ceil(len(masked_positions) / steps_left)
                log_probabilities = self.predict(tokens.unsqueeze(0), counter)[0]
                prediction, probability, entropy_confidence = self.read_prediction(log_probabilities)
                true_probability = log_probabilities.gather(1, reference_tokens.to(self.device).unsqueeze(1)).squeeze(1).exp().tolist()
                ranked = sorted(masked_positions, key=lambda position: -probability[position])
                commit(ranked[:commit_count], prediction, probability, entropy_confidence, true_probability, step)
            selected = self.select_units(
                config, step, tokens, token_list, generated, remask_counts,
                current_probability, current_entropy, counter, rng, forced_counts,
            )
            round_unit_counts.append(len(selected))
            if not selected:
                continue
            positions = sorted({position for unit in selected for position in unit.positions})
            for position in positions:
                token_list[position] = MASK_ID
                remask_counts[position] += 1
            tokens[torch.tensor(positions, dtype=torch.long, device=self.device)] = MASK_ID
            units_remasked += len(selected)
            positions_remasked += len(positions)
            pending = positions
            for pass_index in range(config.extra_passes):
                log_probabilities = self.predict(tokens.unsqueeze(0), counter)[0]
                prediction, probability, entropy_confidence = self.read_prediction(log_probabilities)
                true_probability = log_probabilities.gather(1, reference_tokens.to(self.device).unsqueeze(1)).squeeze(1).exp().tolist()
                passes_left = config.extra_passes - pass_index
                take_count = math.ceil(len(pending) / passes_left)
                ranked = sorted(pending, key=lambda position: -probability[position])
                chosen = ranked[:take_count]
                commit(chosen, prediction, probability, entropy_confidence, true_probability, step)
                chosen_set = set(chosen)
                pending = [position for position in pending if position not in chosen_set]
                if not pending:
                    break
        if MASK_ID in token_list:
            raise RuntimeError("sampler finished with masked positions remaining")
        idle_evaluations = 0
        if target_network_calls is not None:
            if counter.network_calls > target_network_calls:
                raise RuntimeError(
                    f"sampler used {counter.network_calls} network calls, above the target of {target_network_calls}"
                )
            while counter.network_calls < target_network_calls:
                self.predict(tokens.unsqueeze(0), counter)
                idle_evaluations += 1
        return GenerationResult(
            tokens=token_list,
            first_step=first_step,
            first_token=first_token,
            first_probability=first_probability,
            first_entropy_confidence=first_entropy,
            final_probability=current_probability,
            final_entropy_confidence=current_entropy,
            remask_counts=remask_counts,
            round_unit_counts=round_unit_counts,
            units_remasked=units_remasked,
            positions_remasked=positions_remasked,
            network_calls=counter.network_calls,
            sequence_evaluations=counter.sequence_evaluations,
            idle_evaluations=idle_evaluations,
            first_true_probability=first_true_probability,
            final_true_probability=final_true_probability,
        )


def build_method_registry(args):
    common = dict(
        steps=args.denoise_steps,
        selection="threshold",
        threshold=args.threshold,
        budget=args.budget,
        max_remasks=args.max_remasks,
        extra_passes=args.extra_passes,
        probe_fraction=args.probe_fraction,
        schedule=args.schedule,
    )
    registry = {
        "baseline": SamplerConfig(name="baseline", steps=args.denoise_steps),
        "cgr_token_stored": SamplerConfig(name="cgr_token_stored", unit="token", confidence_source="stored", **common),
        "cgr_word_stored": SamplerConfig(name="cgr_word_stored", unit="word", confidence_source="stored", **common),
        "cgr_token_entropy": SamplerConfig(name="cgr_token_entropy", unit="token", confidence_source="entropy", **common),
        "cgr_token_probed": SamplerConfig(name="cgr_token_probed", unit="token", confidence_source="probed", **common),
        "cgr_word_probed": SamplerConfig(name="cgr_word_probed", unit="word", confidence_source="probed", **common),
        "cgr_word_probed_joint": SamplerConfig(name="cgr_word_probed_joint", unit="word", confidence_source="probed_joint", **common),
        "cgr_word_probed_joint_variant": SamplerConfig(
            name="cgr_word_probed_joint_variant", unit="word", confidence_source="probed_joint", variant_aware=True, **common
        ),
    }
    return registry


def random_control_config(config):
    return replace(
        config,
        name=f"random_matched__{config.name}",
        selection="random",
        confidence_source="stored",
        variant_aware=False,
    )


def forward_call_control_config(config, target_network_calls, generated_count):
    steps = max(1, min(target_network_calls, generated_count))
    return SamplerConfig(name=f"forward_call_idle_matched__{config.name}", steps=steps)


def verify_compute_match(cgr_calls, control_calls, label, tolerance=COMPUTE_MATCH_TOLERANCE):
    if abs(cgr_calls - control_calls) > tolerance:
        raise RuntimeError(
            f"compute match failed for {label}: CGR used {cgr_calls} network calls, "
            f"control used {control_calls}, tolerance {tolerance}"
        )


@dataclass
class Context:
    device: object
    model: object
    state: dict
    symbols: List[str]
    stoi: Dict[str, int]
    word_flags: List[bool]
    data: Optional[PreparedData]
    variant_groups: Dict[str, Set[str]]
    sampler: DiffusionSampler


def build_context(args, need_data):
    device = select_device(args.device)
    model, state = load_checkpoint(args.checkpoint, device)
    symbols = state["symbols"]
    data = None
    if need_data:
        if not args.data and not getattr(args, "manifest", None):
            raise ValueError("--data or --manifest is required and must match the file used for training")
        settings = DataSettings(**state["data_settings"])
        data = load_prepared_data(args, settings)
        if data.manifest_sha256:
            if state.get("manifest_sha256") != data.manifest_sha256:
                raise ValueError("manifest hash differs from the manifest bound to this checkpoint")
            if data.split_counts != state.get("split_counts") or data.split_digests != state.get("split_digests"):
                raise ValueError("manifest split counts or digests differ from the checkpoint")
            if data.source_group_digests != state.get("source_group_digests") or data.preprocessing_settings != state.get("preprocessing_settings"):
                raise ValueError("source-group split digests or preprocessing settings differ from the checkpoint")
        elif state.get("manifest_sha256"):
            raise ValueError("checkpoint requires manifest mode; refusing legacy data fallback")
        elif lines_digest(data.val_lines) != state["val_digest"]:
            raise ValueError("the dataset file or split differs from the one used for training")
    variant_groups = load_variant_groups(getattr(args, "variants_file", None))
    word_flags = build_word_flags(symbols)
    sampler = DiffusionSampler(model, device, symbols, word_flags, variant_groups)
    stoi = {symbol: index for index, symbol in enumerate(symbols)}
    return Context(device, model, state, symbols, stoi, word_flags, data, variant_groups, sampler)


def run_evaluate(args):
    context = build_context(args, need_data=True)
    seq_len = context.state["model_config"]["seq_len"]
    split = args.eval_split
    if split == "test" and not context.data.manifest_sha256:
        raise ValueError("test evaluation requires a manifest-bound checkpoint")
    lines = context.data.test_lines if split == "test" else context.data.val_lines
    if not lines:
        raise ValueError(f"checkpoint data has no {split} split")
    tokens = encode_lines(lines, context.stoi, seq_len)
    metrics = evaluate_loss(context.model, tokens, context.device, args.batch_size, args.seed + 1, args.min_mask_rate)
    print(f"device={context.device} checkpoint_step={context.state['step']} eval_split={split} examples={len(lines)}")
    for name, value in metrics.items():
        print(f"{name} {value:.4f}")
    print("weighted loss is a single-draw Monte Carlo estimate with mask rate truncated to [min_mask_rate, 1]; it is not a published-comparable perplexity")


def evaluation_records(data, split):
    if split == "test":
        if not data.manifest_sha256 or not data.test_records:
            raise ValueError("test benchmark requires manifest records")
        return data.test_records
    if split == "dev":
        if data.manifest_sha256:
            return data.val_records
        return [{"row_id": f"legacy:{index}", "source_corpus": "legacy", "script": script_of_text(text), "text": text} for index, text in enumerate(data.val_lines)]
    raise ValueError("evaluation split must be dev or test")


def run_sampling(args):
    context = build_context(args, need_data=False)
    registry = build_method_registry(args)
    if args.method not in registry:
        raise ValueError(f"unknown method {args.method}; choose from {sorted(registry)}")
    config = registry[args.method]
    if config.variant_aware and not context.variant_groups:
        raise ValueError("variant-aware sampling requires --variants-file")
    seq_len = context.state["model_config"]["seq_len"]
    length = min(seq_len, args.length if args.length > 0 else context.state["median_length"])
    reference = torch.full((seq_len,), PAD_ID, dtype=torch.long)
    generated_mask = torch.zeros(seq_len, dtype=torch.bool)
    generated_mask[:length] = True
    for index in range(args.count):
        result = context.sampler.generate(reference, generated_mask, config, seed=args.seed + index)
        print(f"{decode_tokens(result.tokens, context.symbols)}   [network_calls={result.network_calls} remasked_positions={result.positions_remasked}]")


def choose_generated_mask(scorable, mask_rate, seed, record_id):
    key = hashlib.sha256(f"{seed}:{record_id}".encode("utf-8")).digest()
    generator_seed = int.from_bytes(key[:8], "big") % (2 ** 63 - 1)
    generator = torch.Generator().manual_seed(generator_seed)
    draws = torch.rand(scorable.shape, generator=generator)
    scorable_cpu = scorable.cpu()
    mask = (draws < mask_rate) & scorable_cpu
    if not bool(mask.any()):
        mask[int(draws.masked_fill(~scorable_cpu, 2.0).argmin())] = True
    return mask


@dataclass
class ScoringContext:
    symbols: List[str]
    word_flags: List[bool]
    train_words: Set[str]
    variant_groups: Dict[str, Set[str]]


def span_text(tokens, start, end, symbols):
    return "".join(symbols[token] for token in tokens[start:end])


def words_equivalent(first_word, second_word, variant_groups):
    if first_word == second_word:
        return True
    return second_word in variant_groups.get(first_word, ()) or first_word in variant_groups.get(second_word, ())


def word_quality(output_tokens, reference_tokens, generated_positions, scoring):
    generated_set = set(generated_positions)
    output_spans = word_spans(output_tokens, scoring.word_flags)
    reference_spans = word_spans(reference_tokens, scoring.word_flags)
    touched_output = [span for span in output_spans if any(position in generated_set for position in range(*span))]
    touched_reference = [span for span in reference_spans if any(position in generated_set for position in range(*span))]
    output_words = [span_text(output_tokens, start, end, scoring.symbols) for start, end in touched_output]
    reference_words = [span_text(reference_tokens, start, end, scoring.symbols) for start, end in touched_reference]
    output_lookup = set(output_spans)
    exact_matches = 0
    equivalent_matches = 0
    for (start, end), reference_word in zip(touched_reference, reference_words):
        if (start, end) not in output_lookup:
            continue
        output_word = span_text(output_tokens, start, end, scoring.symbols)
        if output_word == reference_word:
            exact_matches += 1
            equivalent_matches += 1
        elif words_equivalent(reference_word, output_word, scoring.variant_groups):
            equivalent_matches += 1
    touched_count = len(touched_reference)
    return {
        "touched_words": touched_count,
        "output_oov_words": sum(1 for word in output_words if word not in scoring.train_words),
        "reference_oov_words": sum(1 for word in reference_words if word not in scoring.train_words),
        "invalid_mark_words": sum(1 for word in output_words if has_invalid_marks(word)),
        "reference_invalid_mark_words": sum(1 for word in reference_words if has_invalid_marks(word)),
        "word_accuracy": exact_matches / touched_count if touched_count else float("nan"),
        "variant_word_accuracy": equivalent_matches / touched_count if touched_count else float("nan"),
    }


def method_family(name):
    if name == "baseline":
        return "baseline"
    if name.startswith("random_matched__"):
        return "random_control"
    if name.startswith("forward_call_idle_matched__"):
        return "forward_call_idle_control"
    if name.startswith("compute_matched_mc_dropout__"):
        return "productive_mc_dropout_control"
    return "cgr"


def matching_mode(name, idle_evaluations):
    if method_family(name) != "forward_call_idle_control":
        return "not_applicable"
    return "padded_idle" if idle_evaluations > 0 else "scheduled"


def method_parent(name):
    if "__" in name:
        return name.split("__", 1)[1]
    return name


def score_run(result, reference_list, generated_positions, scoring, meta, config, seconds, paired_network_calls=None):
    count = len(generated_positions)
    first_correct = [int(result.first_token[position] == reference_list[position]) for position in generated_positions]
    final_correct = [int(result.tokens[position] == reference_list[position]) for position in generated_positions]
    flips = sum(1 for position in generated_positions if result.first_token[position] != result.tokens[position])
    final_ce = mean_of([-math.log(max(result.final_true_probability[position], 1e-30)) for position in generated_positions])
    first_ce = mean_of([-math.log(max(result.first_true_probability[position], 1e-30)) for position in generated_positions])
    position_rows = []
    for offset, position in enumerate(generated_positions):
        position_rows.append({
            "seed": meta["seed"],
            "item_index": meta["item_index"],
            "training_seed": meta.get("training_seed", ""),
            "record_id": meta.get("record_id", ""),
            "source_corpus": meta.get("source_corpus", ""),
            "script": meta["script"],
            "method": config.name,
            "position": position,
            "first_commit_step": result.first_step[position],
            "first_probability": result.first_probability[position],
            "first_entropy_confidence": result.first_entropy_confidence[position],
            "first_correct": first_correct[offset],
            "final_probability": result.final_probability[position],
            "final_correct": final_correct[offset],
            "first_true_probability": result.first_true_probability[position],
            "final_true_probability": result.final_true_probability[position],
            "remask_count": result.remask_counts[position],
            "flipped": int(result.first_token[position] != result.tokens[position]),
        })
    quality = word_quality(result.tokens, reference_list, generated_positions, scoring)
    item_row = {
        "seed": meta["seed"],
        "item_index": meta["item_index"],
        "training_seed": meta.get("training_seed", ""),
        "record_id": meta.get("record_id", ""),
        "source_corpus": meta.get("source_corpus", ""),
        "script": meta["script"],
        "method": config.name,
        "family": method_family(config.name),
        "parent": method_parent(config.name),
        "denoise_steps": config.steps,
        "threshold": config.threshold,
        "unit": config.unit,
        "confidence_source": config.confidence_source,
        "generated_positions": count,
        "macro_accuracy": sum(final_correct) / count,
        "micro_accuracy": sum(final_correct) / count,
        "correct_masked_characters": sum(final_correct),
        "scored_masked_characters": count,
        "first_commit_accuracy": sum(first_correct) / count,
        "masked_character_cross_entropy": final_ce,
        "first_commit_cross_entropy": first_ce,
        "target_sequence_evaluations": result.target_sequence_evaluations,
        "actual_sequence_evaluations": result.sequence_evaluations,
        "sequence_evaluation_mismatch": result.sequence_evaluations - result.target_sequence_evaluations if result.target_sequence_evaluations else float("nan"),
        "active_steps": result.active_steps,
        "stochastic_repeats_per_step": result.stochastic_repeats_per_step,
        "dropout_probability_variance": result.dropout_probability_variance,
        "network_calls": result.network_calls,
        "sequence_evaluations": result.sequence_evaluations,
        "idle_evaluations": result.idle_evaluations,
        "paired_network_calls": float("nan") if paired_network_calls is None else paired_network_calls,
        "call_mismatch": float("nan") if paired_network_calls is None else result.network_calls - paired_network_calls,
        "matching_mode": matching_mode(config.name, result.idle_evaluations),
        "units_remasked": result.units_remasked,
        "positions_remasked": result.positions_remasked,
        "flipped_positions": flips,
        "seconds": seconds,
    }
    item_row.update(quality)
    item_row["oov_excess"] = quality["output_oov_words"] - quality["reference_oov_words"]
    item_row["invalid_mark_excess"] = quality["invalid_mark_words"] - quality["reference_invalid_mark_words"]
    return item_row, position_rows


ITEM_METRICS = [
    "macro_accuracy", "micro_accuracy", "masked_character_cross_entropy", "first_commit_accuracy", "first_commit_cross_entropy", "network_calls", "sequence_evaluations", "idle_evaluations",
    "call_mismatch", "units_remasked",
    "positions_remasked", "flipped_positions", "oov_excess", "invalid_mark_excess", "word_accuracy",
    "variant_word_accuracy", "seconds",
]


def summarise_methods(item_rows):
    groups = defaultdict(list)
    for row in item_rows:
        groups[(row["method"], "all")].append(row)
        groups[(row["method"], row["script"])].append(row)
    summary = []
    for (method, script), rows in sorted(groups.items()):
        entry = {"method": method, "script": script, "item_runs": len(rows)}
        for metric in ITEM_METRICS:
            entry[metric] = mean_of([row[metric] for row in rows])
        entry["micro_accuracy"] = sum(row["correct_masked_characters"] for row in rows) / max(1, sum(row["scored_masked_characters"] for row in rows))
        summary.append(entry)
    return summary


def per_item_means(item_rows, method, metric, script):
    collected = defaultdict(list)
    for row in item_rows:
        if row["method"] != method:
            continue
        if script != "all" and row["script"] != script:
            continue
        value = row[metric]
        if value is None or math.isnan(value):
            continue
        collected[row["item_index"]].append(value)
    return {index: sum(values) / len(values) for index, values in collected.items()}


def compare_methods(item_rows, candidate, reference, metric, script, resamples, seed):
    candidate_values = per_item_means(item_rows, candidate, metric, script)
    reference_values = per_item_means(item_rows, reference, metric, script)
    shared = sorted(set(candidate_values) & set(reference_values))
    differences = [candidate_values[index] - reference_values[index] for index in shared]
    outcome = paired_bootstrap(differences, resamples, seed)
    row = {"candidate": candidate, "reference": reference, "metric": metric, "script": script, "items": len(shared)}
    if outcome is None:
        row.update({"mean_difference": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")})
    else:
        row.update({"mean_difference": outcome[0], "ci_low": outcome[1], "ci_high": outcome[2]})
    return row


def comparison_plan(method_names):
    plan = []
    names = set(method_names)
    for name in method_names:
        if method_family(name) != "cgr":
            continue
        plan.append((name, "baseline", "macro_accuracy"))
        for control_prefix in ("random_matched__", "forward_call_idle_matched__", "compute_matched_mc_dropout__"):
            control = control_prefix + name
            if control in names:
                plan.append((name, control, "macro_accuracy"))
        if "_word_" in name:
            token_counterpart = name.replace("_word_", "_token_", 1)
            if token_counterpart in names:
                plan.append((name, token_counterpart, "oov_excess"))
                plan.append((name, token_counterpart, "invalid_mark_excess"))
        if name.endswith("_variant"):
            raw_counterpart = name[: -len("_variant")]
            if raw_counterpart in names:
                plan.append((name, raw_counterpart, "macro_accuracy"))
                plan.append((name, raw_counterpart, "variant_word_accuracy"))
                plan.append((name, raw_counterpart, "positions_remasked"))
    return plan


def confidence_analysis(position_rows, method, script):
    rows = [row for row in position_rows if row["method"] == method and (script == "all" or row["script"] == script)]
    if not rows:
        return None
    scores = [row["first_probability"] for row in rows]
    labels = [row["first_correct"] for row in rows]
    count = len(rows)
    result = {
        "method": method,
        "script": script,
        "positions": count,
        "first_commit_accuracy": sum(labels) / count,
        "lowest_decile_positions": 0,
        "lowest_decile_accuracy": float("nan"),
        "remaining_accuracy": float("nan"),
        "auroc": float("nan"),
    }
    if count >= MIN_GROUP_SIZE:
        order = sorted(range(count), key=lambda index: (scores[index], index))
        low_count = max(1, math.ceil(0.1 * count))
        low = order[:low_count]
        rest = order[low_count:]
        result["lowest_decile_positions"] = low_count
        result["lowest_decile_accuracy"] = sum(labels[index] for index in low) / len(low)
        if rest:
            result["remaining_accuracy"] = sum(labels[index] for index in rest) / len(rest)
    area = auroc(scores, labels)
    if area is not None and count >= MIN_GROUP_SIZE:
        result["auroc"] = area
    return result


def step_analysis(position_rows, method):
    grouped = defaultdict(list)
    for row in position_rows:
        if row["method"] == method:
            grouped[row["first_commit_step"]].append(row)
    entries = []
    for step in sorted(grouped):
        rows = grouped[step]
        entries.append({
            "method": method,
            "first_commit_step": step,
            "positions": len(rows),
            "first_commit_accuracy": mean_of([row["first_correct"] for row in rows]),
            "mean_first_probability": mean_of([row["first_probability"] for row in rows]),
        })
    return entries


def bin_analysis(position_rows, method, script, edges):
    entries = []
    rows = [row for row in position_rows if row["method"] == method and (script == "all" or row["script"] == script)]
    for low, high in zip(edges[:-1], edges[1:]):
        members = [row for row in rows if low <= row["first_probability"] < high]
        entries.append({
            "method": method,
            "script": script,
            "bin_low": low,
            "bin_high": min(high, 1.0),
            "positions": len(members),
            "first_commit_accuracy": mean_of([row["first_correct"] for row in members]),
        })
    return entries


def format_number(value):
    if isinstance(value, float) and math.isnan(value):
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def run_benchmark(args):
    if not 0.0 < args.mask_rate <= 1.0:
        raise ValueError("--mask-rate must be in (0, 1]")
    if args.real_benchmark and not args.manifest:
        raise ValueError("--real-benchmark requires --manifest; refusing legacy train/validation mode")
    benchmark_started = time.perf_counter()
    context = build_context(args, need_data=True)
    registry = build_method_registry(args)
    selected_names = parse_name_list(args.methods)
    cgr_configs = []
    for name in selected_names:
        if name not in registry or name == "baseline":
            raise ValueError(f"unknown or reserved method {name}; choose from {sorted(registry)}")
        config = registry[name]
        if config.variant_aware and not context.variant_groups:
            raise ValueError(f"{name} requires --variants-file")
        cgr_configs.append(config)
    baseline_config = registry["baseline"]
    seeds = parse_int_list(args.seeds)
    if not seeds:
        raise ValueError("--seeds must list at least one seed")
    if args.eval_split == "test" and not context.data.manifest_sha256:
        raise ValueError("test benchmark requires manifest mode; refusing validation fallback")
    seq_len = context.state["model_config"]["seq_len"]
    records = evaluation_records(context.data, args.eval_split)
    eval_lines = [record["text"] for record in records]
    eval_tokens = encode_lines(eval_lines, context.stoi, seq_len)
    items = []
    dropped = 0
    for index, record in enumerate(records):
        tokens = eval_tokens[index]
        scorable = tokens.ne(PAD_ID) & tokens.ne(UNK_ID)
        if int(scorable.sum()) < MIN_SCORABLE_POSITIONS:
            dropped += 1
            continue
        items.append((index, record, tokens, scorable, script_of_text(record["text"])))
    if len(items) > args.max_items:
        selected = []
        source_groups = defaultdict(list)
        for item in items:
            source_groups[item[1]["source_corpus"]].append(item)
        sources = sorted(source_groups)
        while len(selected) < args.max_items:
            progressed = False
            for source in sources:
                if source_groups[source] and len(selected) < args.max_items:
                    selected.append(source_groups[source].pop(0))
                    progressed = True
            if not progressed:
                break
        items = selected
    if not items:
        raise ValueError(f"no {args.eval_split} items are usable for benchmarking")
    masks_by_seed = {seed: {} for seed in seeds}
    mask_rows = []
    for seed in seeds:
        for index, record, tokens, scorable, script in items:
            mask = choose_generated_mask(scorable, args.mask_rate, seed, record["row_id"])
            masks_by_seed[seed][index] = mask
            mask_rows.append({
                "mask_seed": seed,
                "item_index": index,
                "record_id": record["row_id"],
                "source_corpus": record["source_corpus"],
                "masked_positions": ",".join(str(position) for position, flag in enumerate(mask.tolist()) if flag),
            })
    script_counts = defaultdict(int)
    for item in items:
        script_counts[item[4]] += 1
    print(f"device={context.device} items={len(items)} dropped_short={dropped} scripts={dict(script_counts)} seeds={seeds}")
    print("script labels come from character ranges only; the roman group cannot separate English from Hinglish")
    train_words = {word for line in context.data.train_lines for word in extract_words(line)}
    scoring = ScoringContext(context.symbols, context.word_flags, train_words, context.variant_groups)
    item_rows = []
    position_rows = []
    observed_forwards = {"calls": 0, "sequence_evaluations": 0}

    def count_model_forward(module, inputs, output):
        observed_forwards["calls"] += 1
        observed_forwards["sequence_evaluations"] += int(inputs[0].size(0))

    forward_hook = context.model.register_forward_hook(count_model_forward)

    def execute(config, tokens, mask, meta, run_seed, forced_counts=None, target_network_calls=None, paired_network_calls=None):
        started = time.perf_counter()
        calls_before = observed_forwards["calls"]
        sequences_before = observed_forwards["sequence_evaluations"]
        result = context.sampler.generate(
            tokens, mask, config, seed=run_seed, forced_counts=forced_counts, target_network_calls=target_network_calls
        )
        observed_calls = observed_forwards["calls"] - calls_before
        observed_sequences = observed_forwards["sequence_evaluations"] - sequences_before
        if observed_calls != result.network_calls or observed_sequences != result.sequence_evaluations:
            raise RuntimeError(f"forward-hook counts disagree with sampler counters for {config.name} on {meta['record_id']}")
        seconds = time.perf_counter() - started
        reference_list = tokens.tolist()
        generated_positions = [position for position, flag in enumerate(mask.tolist()) if flag]
        item_row, rows = score_run(
            result, reference_list, generated_positions, scoring, meta, config, seconds, paired_network_calls
        )
        item_row["hook_network_calls"] = observed_calls
        item_row["hook_sequence_evaluations"] = observed_sequences
        item_row["hook_verified"] = True
        item_rows.append(item_row)
        position_rows.extend(rows)
        return result

    for seed in seeds:
        for done, (index, record, tokens, scorable, script) in enumerate(items, start=1):
            mask = masks_by_seed[seed][index]
            meta = {"seed": seed, "training_seed": context.state["seed"], "item_index": index, "record_id": record["row_id"], "source_corpus": record["source_corpus"], "script": script}
            run_seed = seed * 1_000_003 + index
            execute(baseline_config, tokens, mask, meta, run_seed)
            for config in cgr_configs:
                result = execute(config, tokens, mask, meta, run_seed)
                if args.no_controls:
                    continue
                execute(
                    random_control_config(config), tokens, mask, meta, run_seed + 7919,
                    forced_counts=result.round_unit_counts, paired_network_calls=result.network_calls,
                )
                control_config = forward_call_control_config(config, result.network_calls, int(mask.sum()))
                control_result = execute(
                    control_config, tokens, mask, meta, run_seed,
                    target_network_calls=result.network_calls, paired_network_calls=result.network_calls,
                )
                verify_compute_match(
                    result.network_calls, control_result.network_calls,
                    f"{config.name} item {index} seed {seed}", args.compute_match_tolerance,
                )
            if done % 50 == 0:
                print(f"seed {seed}: {done}/{len(items)} items", flush=True)
    forward_hook.remove()
    os.makedirs(args.output_dir, exist_ok=True)
    prefix = os.path.join(args.output_dir, args.output_prefix)
    write_csv(prefix + "_mask_manifest.csv", mask_rows)
    write_csv(prefix + "_item_results.csv", item_rows)
    write_csv(prefix + "_position_results.csv", position_rows)
    write_csv(prefix + "_compute_matching.csv", [{key: row[key] for key in ("training_seed", "seed", "item_index", "record_id", "source_corpus", "method", "family", "network_calls", "sequence_evaluations", "idle_evaluations", "paired_network_calls", "call_mismatch", "matching_mode", "hook_network_calls", "hook_sequence_evaluations", "hook_verified", "seconds")} for row in item_rows])
    summary = summarise_methods(item_rows)
    write_csv(prefix + "_summary.csv", summary)
    source_groups = defaultdict(list)
    for row in item_rows:
        source_groups[(row["method"], row["source_corpus"])].append(row)
    source_summary = []
    for (method, source), rows in sorted(source_groups.items()):
        source_summary.append({
            "method": method,
            "source_corpus": source,
            "item_runs": len(rows),
            "macro_accuracy": mean_of([row["macro_accuracy"] for row in rows]),
            "micro_accuracy": sum(row["correct_masked_characters"] for row in rows) / max(1, sum(row["scored_masked_characters"] for row in rows)),
            "first_commit_accuracy": mean_of([row["first_commit_accuracy"] for row in rows]),
            "network_calls": mean_of([row["network_calls"] for row in rows]),
            "sequence_evaluations": mean_of([row["sequence_evaluations"] for row in rows]),
            "idle_evaluations": mean_of([row["idle_evaluations"] for row in rows]),
            "positions_remasked": mean_of([row["positions_remasked"] for row in rows]),
            "seconds": mean_of([row["seconds"] for row in rows]),
        })
    write_csv(prefix + "_source_summary.csv", source_summary)
    method_names = []
    for row in item_rows:
        if row["method"] not in method_names:
            method_names.append(row["method"])
    scripts_to_report = ["all"] + [name for name, count in sorted(script_counts.items()) if count >= 10]
    comparisons = []
    for script in scripts_to_report:
        for candidate, reference, metric in comparison_plan(method_names):
            comparisons.append(compare_methods(item_rows, candidate, reference, metric, script, args.bootstrap_resamples, args.seed))
    write_csv(prefix + "_comparisons.csv", comparisons)
    analyses = []
    bins = []
    steps = []
    for method in method_names:
        for script in scripts_to_report:
            analysis = confidence_analysis(position_rows, method, script)
            if analysis is not None:
                analyses.append(analysis)
            bins.extend(bin_analysis(position_rows, method, script, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0000001]))
        steps.extend(step_analysis(position_rows, method))
    write_csv(prefix + "_confidence_analysis.csv", analyses)
    write_csv(prefix + "_confidence_bins.csv", bins)
    write_csv(prefix + "_confidence_by_step.csv", steps)
    print("\nsummary (script=all)")
    for row in summary:
        if row["script"] == "all":
            print(
                f"{row['method']:<48} macro_acc={format_number(row['macro_accuracy'])} micro_acc={format_number(row['micro_accuracy'])} "
                f"first_acc={format_number(row['first_commit_accuracy'])} calls={format_number(row['network_calls'])} "
                f"remasked={format_number(row['positions_remasked'])} flips={format_number(row['flipped_positions'])} "
                f"idle={format_number(row['idle_evaluations'])} call_mismatch={format_number(row['call_mismatch'])}"
            )
    control_rows = [row for row in item_rows if row["family"] == "forward_call_control"]
    if control_rows:
        padded = sum(1 for row in control_rows if row["matching_mode"] == "padded_idle")
        print(
            f"\nforward-call-matched controls: {len(control_rows) - padded} of {len(control_rows)} runs matched through the "
            f"decoding schedule alone, {padded} needed idle forward passes (outputs discarded) to reach the CGR call count"
        )
    print("\nH-A confidence analysis (script=all, first-commit probability vs first-commit correctness)")
    for row in analyses:
        if row["script"] == "all":
            print(
                f"{row['method']:<48} n={row['positions']} acc={format_number(row['first_commit_accuracy'])} "
                f"lowest10%={format_number(row['lowest_decile_accuracy'])} rest={format_number(row['remaining_accuracy'])} "
                f"auroc={format_number(row['auroc'])}"
            )
    print("\npaired comparisons (script=all, candidate minus reference, bootstrap 95% interval over items)")
    for row in comparisons:
        if row["script"] == "all":
            print(
                f"{row['candidate']} vs {row['reference']} [{row['metric']}] items={row['items']} "
                f"diff={format_number(row['mean_difference'])} ci=({format_number(row['ci_low'])}, {format_number(row['ci_high'])})"
            )
    print("\nnote: seeds change masks and random-control draws only; one trained model is evaluated, so intervals do not cover training variance")
    peak_memory = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_memory_bytes = int(peak_memory) if os.uname().sysname == "Darwin" else int(peak_memory * 1024)
    print(f"benchmark_wall_seconds={time.perf_counter() - benchmark_started:.3f} peak_rss_bytes={peak_memory_bytes}", flush=True)


def write_smoke_corpus(path):
    roman_subjects = ["main", "hum", "tum", "woh", "aap", "ram"]
    roman_times = ["kal", "aaj", "parso", "subah", "raat"]
    roman_places = ["college", "school", "market", "office", "ghar", "mandir"]
    roman_verbs = ["gaya tha", "gayi thi", "jaunga", "jayenge", "ja raha hoon"]
    devanagari_subjects = ["मैं", "हम", "तुम", "वह", "आप", "राम"]
    devanagari_times = ["कल", "आज", "परसों", "सुबह", "रात"]
    devanagari_places = ["कॉलेज", "स्कूल", "बाज़ार", "दफ़्तर", "घर", "मंदिर"]
    devanagari_verbs = ["गया था", "गयी थी", "जाऊँगा", "जाएँगे", "जा रहा हूँ"]
    lines = []
    for subject in roman_subjects:
        for time_word in roman_times:
            for place in roman_places:
                for verb in roman_verbs:
                    lines.append(f"{subject} {time_word} {place} {verb}")
    for subject in devanagari_subjects:
        for time_word in devanagari_times:
            for place in devanagari_places:
                for verb in devanagari_verbs:
                    lines.append(f"{subject} {time_word} {place} {verb}")
    for index, subject in enumerate(roman_subjects):
        for time_word in roman_times:
            for place_index, place in enumerate(devanagari_places):
                lines.append(f"{subject} {time_word} {place} {roman_verbs[(index + place_index) % len(roman_verbs)]}")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    return len(lines)


def check_baseline_equivalence(context, seq_len):
    val_tokens = encode_lines(context.data.val_lines, context.stoi, seq_len)
    tokens = val_tokens[0]
    scorable = tokens.ne(PAD_ID) & tokens.ne(UNK_ID)
    mask = choose_generated_mask(scorable, 0.5, 0, 0)
    baseline = SamplerConfig(name="baseline", steps=8)
    reference = context.sampler.generate(tokens, mask, baseline, seed=0)
    disabled = []
    for unit, source in (("token", "stored"), ("token", "probed"), ("word", "stored"), ("word", "probed_joint")):
        disabled.append(replace(baseline, name=f"zero_threshold_{unit}_{source}", selection="threshold", unit=unit,
                                confidence_source=source, threshold=0.0, budget=4, max_remasks=2))
        disabled.append(replace(baseline, name=f"zero_budget_{unit}_{source}", selection="threshold", unit=unit,
                                confidence_source=source, threshold=0.9, budget=0, max_remasks=2))
    for config in disabled:
        result = context.sampler.generate(tokens, mask, config, seed=0)
        if result.tokens != reference.tokens or result.network_calls != reference.network_calls:
            raise RuntimeError(f"{config.name} is not equivalent to the baseline sampler")
    aggressive = replace(baseline, name="aggressive", selection="threshold", threshold=1.01, budget=64, max_remasks=2, extra_passes=2)
    for unit, source in (("token", "stored"), ("token", "probed"), ("word", "stored"), ("word", "probed"), ("word", "probed_joint")):
        config = replace(aggressive, unit=unit, confidence_source=source)
        result = context.sampler.generate(tokens, mask, config, seed=0)
        if max(result.remask_counts) > config.max_remasks:
            raise RuntimeError("a position was remasked more often than max_remasks")
    print("baseline-equivalence and termination checks passed")


def check_compute_matching(context, seq_len, output_dir, tolerance=COMPUTE_MATCH_TOLERANCE, item_limit=6):
    val_tokens = encode_lines(context.data.val_lines, context.stoi, seq_len)
    forward_sizes = []
    handle = context.model.register_forward_hook(lambda module, inputs, output: forward_sizes.append(int(inputs[0].size(0))))
    base = SamplerConfig(name="baseline", steps=8)
    profiles = {
        "aggressive": dict(threshold=1.01, budget=64, max_remasks=2, extra_passes=2),
        "moderate": dict(threshold=0.9, budget=4, max_remasks=2, extra_passes=1),
    }
    variants = (("token", "stored"), ("word", "stored"), ("token", "entropy"),
                ("token", "probed"), ("word", "probed"), ("word", "probed_joint"))
    rows = []
    try:
        for item_index in range(min(item_limit, len(val_tokens))):
            tokens = val_tokens[item_index]
            scorable = tokens.ne(PAD_ID) & tokens.ne(UNK_ID)
            mask = choose_generated_mask(scorable, 0.5, 0, item_index)
            generated_count = int(mask.sum())
            for profile_name, profile in profiles.items():
                for unit, source in variants:
                    config = replace(base, name=f"{profile_name}_{unit}_{source}", selection="threshold",
                                     unit=unit, confidence_source=source, **profile)
                    forward_sizes.clear()
                    cgr = context.sampler.generate(tokens, mask, config, seed=0)
                    cgr_hook_calls = len(forward_sizes)
                    control_config = forward_call_control_config(config, cgr.network_calls, generated_count)
                    forward_sizes.clear()
                    control = context.sampler.generate(
                        tokens, mask, control_config, seed=0, target_network_calls=cgr.network_calls
                    )
                    control_hook_calls = len(forward_sizes)
                    forward_sizes.clear()
                    steps_only = context.sampler.generate(
                        tokens, mask, SamplerConfig(name="steps_only", steps=cgr.network_calls), seed=0
                    )
                    steps_only_hook_calls = len(forward_sizes)
                    label = f"item {item_index} {config.name}"
                    if cgr_hook_calls != cgr.network_calls or control_hook_calls != control.network_calls:
                        raise RuntimeError(f"{label}: counted network calls differ from observed model invocations")
                    verify_compute_match(cgr_hook_calls, control_hook_calls, label, tolerance)
                    if steps_only_hook_calls != min(cgr.network_calls, generated_count):
                        raise RuntimeError(f"{label}: unexpected call count for the configured-steps-only baseline")
                    rows.append({
                        "item_index": item_index,
                        "method": config.name,
                        "generated_positions": generated_count,
                        "cgr_network_calls": cgr_hook_calls,
                        "cgr_sequence_evaluations": cgr.sequence_evaluations,
                        "control_configured_steps": control_config.steps,
                        "control_network_calls": control_hook_calls,
                        "control_idle_evaluations": control.idle_evaluations,
                        "control_sequence_evaluations": control.sequence_evaluations,
                        "steps_only_network_calls": steps_only_hook_calls,
                        "call_difference": control_hook_calls - cgr_hook_calls,
                        "matching_mode": matching_mode(control_config.name, control.idle_evaluations),
                    })
    finally:
        handle.remove()
    write_csv(os.path.join(output_dir, "smoke_compute_matching.csv"), rows)
    padded = sum(1 for row in rows if row["matching_mode"] == "padded_idle")
    short = sum(1 for row in rows if row["steps_only_network_calls"] < row["cgr_network_calls"])
    print(f"forward-call matching: {len(rows)} CGR/control pairs, tolerance {tolerance} network calls, "
          f"{len(rows) - padded} matched by schedule, {padded} needed idle padding, "
          f"{short} would have been under-matched by configured steps alone")
    for row in rows:
        if row["item_index"] == 0:
            print(
                f"  item 0 {row['method']:<28} generated={row['generated_positions']:<3} cgr_calls={row['cgr_network_calls']:<3} "
                f"control_steps={row['control_configured_steps']:<3} control_calls={row['control_network_calls']:<3} "
                f"idle={row['control_idle_evaluations']:<3} steps_only_calls={row['steps_only_network_calls']:<3} "
                f"mode={row['matching_mode']}"
            )
    return rows


def run_smoke(args):
    os.makedirs(args.output_dir, exist_ok=True)
    corpus_path = os.path.join(args.output_dir, "smoke_corpus.txt")
    checkpoint_path = os.path.join(args.output_dir, "smoke_dlm.pt")
    line_count = write_smoke_corpus(corpus_path)
    print(f"wrote synthetic template corpus with {line_count} lines; it only tests the pipeline and says nothing about Hindi")
    shared = ["--data", corpus_path, "--checkpoint", checkpoint_path, "--device", args.device, "--min-lines", "100"]
    main(["train", *shared, "--steps", "60", "--batch-size", "16", "--hidden-size", "64", "--num-layers", "2",
          "--num-heads", "2", "--eval-every", "30", "--log-every", "20", "--warmup-steps", "10"])
    main(["evaluate", *shared])
    main(["sample", *shared, "--count", "2", "--method", "cgr_token_stored", "--threshold", "0.9"])
    main(["benchmark", *shared, "--max-items", "12", "--seeds", "0", "--denoise-steps", "8", "--threshold", "0.9",
          "--methods", "cgr_token_stored,cgr_word_stored,cgr_token_probed", "--bootstrap-resamples", "100",
          "--output-dir", args.output_dir, "--output-prefix", "smoke"])
    context_args = argparse.Namespace(device=args.device, checkpoint=checkpoint_path, data=corpus_path, variants_file=None)
    context = build_context(context_args, need_data=True)
    check_baseline_equivalence(context, context.state["model_config"]["seq_len"])
    check_compute_matching(context, context.state["model_config"]["seq_len"], args.output_dir)
    expected = ["smoke_item_results.csv", "smoke_position_results.csv", "smoke_summary.csv", "smoke_comparisons.csv",
                "smoke_confidence_analysis.csv", "smoke_confidence_bins.csv", "smoke_confidence_by_step.csv",
                "smoke_compute_matching.csv"]
    missing = [name for name in expected if not os.path.isfile(os.path.join(args.output_dir, name))]
    if missing:
        raise RuntimeError(f"smoke test did not produce: {missing}")
    print("smoke test passed")


def add_data_arguments(parser):
    parser.add_argument("--data", default=None)
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--min-chars", type=int, default=8)
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--min-lines", type=int, default=200)
    parser.add_argument("--max-lines", type=int, default=0)


def add_common_arguments(parser):
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoint", default="tiny_dlm.pt")
    parser.add_argument("--output-dir", default=".")
    parser.add_argument("--min-mask-rate", type=float, default=0.05)


def add_sampler_arguments(parser):
    parser.add_argument("--denoise-steps", type=int, default=16)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--budget", type=int, default=4)
    parser.add_argument("--max-remasks", type=int, default=2)
    parser.add_argument("--extra-passes", type=int, default=1)
    parser.add_argument("--probe-fraction", type=float, default=0.5)
    parser.add_argument("--schedule", choices=SCHEDULES, default="constant")
    parser.add_argument("--variants-file", default=None)


def build_parser():
    parser = argparse.ArgumentParser(description="Tiny character-level masked diffusion LM with confidence-guided remasking")
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    add_common_arguments(train)
    add_data_arguments(train)
    train.add_argument("--steps", type=int, default=6000)
    train.add_argument("--batch-size", type=int, default=32)
    train.add_argument("--learning-rate", type=float, default=3e-4)
    train.add_argument("--weight-decay", type=float, default=0.01)
    train.add_argument("--warmup-steps", type=int, default=200)
    train.add_argument("--grad-clip", type=float, default=1.0)
    train.add_argument("--hidden-size", type=int, default=256)
    train.add_argument("--num-heads", type=int, default=4)
    train.add_argument("--num-layers", type=int, default=4)
    train.add_argument("--dropout", type=float, default=0.1)
    train.add_argument("--eval-every", type=int, default=1000)
    train.add_argument("--log-every", type=int, default=100)
    evaluate = commands.add_parser("evaluate")
    add_common_arguments(evaluate)
    add_data_arguments(evaluate)
    evaluate.add_argument("--batch-size", type=int, default=64)
    evaluate.add_argument("--eval-split", choices=("dev", "test"), default="dev")
    sample = commands.add_parser("sample")
    add_common_arguments(sample)
    add_data_arguments(sample)
    add_sampler_arguments(sample)
    sample.add_argument("--method", default="baseline")
    sample.add_argument("--count", type=int, default=5)
    sample.add_argument("--length", type=int, default=0)
    benchmark = commands.add_parser("benchmark")
    add_common_arguments(benchmark)
    add_data_arguments(benchmark)
    add_sampler_arguments(benchmark)
    benchmark.add_argument("--methods", default="cgr_token_stored,cgr_word_stored")
    benchmark.add_argument("--seeds", default="0,1,2")
    benchmark.add_argument("--mask-rate", type=float, default=0.5)
    benchmark.add_argument("--max-items", type=int, default=200)
    benchmark.add_argument("--output-prefix", default="bench")
    benchmark.add_argument("--bootstrap-resamples", type=int, default=2000)
    benchmark.add_argument("--no-controls", action="store_true")
    benchmark.add_argument("--compute-match-tolerance", type=int, default=COMPUTE_MATCH_TOLERANCE)
    benchmark.add_argument("--eval-split", choices=("dev", "test"), default="dev")
    benchmark.add_argument("--real-benchmark", action="store_true")
    smoke = commands.add_parser("smoke")
    smoke.add_argument("--device", default="auto")
    smoke.add_argument("--output-dir", default="smoke_output")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    handlers = {
        "train": run_training,
        "evaluate": run_evaluate,
        "sample": run_sampling,
        "benchmark": run_benchmark,
        "smoke": run_smoke,
    }
    handlers[args.command](args)


if __name__ == "__main__":
    main()
