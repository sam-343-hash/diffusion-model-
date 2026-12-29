import argparse
import csv
import hashlib
import json
import os
import sqlite3
import sys
import tempfile
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import tiny_dlmver2 as dlm

METHODS = ["cgr_token_stored", "cgr_word_stored", "cgr_token_entropy", "cgr_token_probed", "cgr_word_probed", "cgr_word_probed_joint"]
EXPECTED_METHOD_ROWS = 25


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default=str(ROOT / "data" / "group_modelview_v2_manifest.csv"))
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--training-seed", type=int, required=True)
    parser.add_argument("--mask-seed", type=int, required=True)
    parser.add_argument("--eval-split", choices=("dev", "test"), default="test")
    parser.add_argument("--max-items", type=int, default=1686)
    parser.add_argument("--output-root", default=str(ROOT))
    return parser.parse_args()


def csv_atomic(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with tempfile.NamedTemporaryFile("w", newline="", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def open_db(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=FULL")
    connection.execute("CREATE TABLE IF NOT EXISTS items (training_seed INTEGER NOT NULL, mask_seed INTEGER NOT NULL, record_id TEXT NOT NULL, method TEXT NOT NULL, payload TEXT NOT NULL, PRIMARY KEY (training_seed, mask_seed, record_id, method))")
    connection.execute("CREATE TABLE IF NOT EXISTS positions (training_seed INTEGER NOT NULL, mask_seed INTEGER NOT NULL, record_id TEXT NOT NULL, method TEXT NOT NULL, position INTEGER NOT NULL, payload TEXT NOT NULL, PRIMARY KEY (training_seed, mask_seed, record_id, method, position))")
    connection.execute("CREATE TABLE IF NOT EXISTS masks (mask_seed INTEGER NOT NULL, record_id TEXT NOT NULL, source_corpus TEXT NOT NULL, item_index INTEGER NOT NULL, masked_positions TEXT NOT NULL, PRIMARY KEY (mask_seed, record_id))")
    connection.commit()
    return connection


def load_payloads(connection, table, seed, mask_seed, record_id=None):
    if record_id is None:
        rows = connection.execute(f"SELECT payload FROM {table} WHERE training_seed=? AND mask_seed=? ORDER BY record_id,method", (seed, mask_seed))
    else:
        rows = connection.execute(f"SELECT payload FROM {table} WHERE training_seed=? AND mask_seed=? AND record_id=? ORDER BY method", (seed, mask_seed, record_id))
    return [json.loads(row[0]) for row in rows]


def item_is_complete(connection, training_seed, mask_seed, record_id):
    row = connection.execute("SELECT COUNT(*) FROM items WHERE training_seed=? AND mask_seed=? AND record_id=?", (training_seed, mask_seed, record_id)).fetchone()
    return row[0] == EXPECTED_METHOD_ROWS


def main():
    args = parse_args()
    manifest_path = Path(args.manifest).resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    output_root = Path(args.output_root).resolve()
    commands = [sys.executable, str(Path(__file__).resolve()), "--manifest", str(manifest_path), "--checkpoint", str(checkpoint_path), "--training-seed", str(args.training_seed), "--mask-seed", str(args.mask_seed), "--eval-split", args.eval_split, "--max-items", str(args.max_items), "--output-root", str(output_root)]
    cell_name = f"train{args.training_seed}_mask{args.mask_seed}_{args.eval_split}"
    cell_dir = output_root / "results" / cell_name
    cell_dir.mkdir(parents=True, exist_ok=True)
    (cell_dir / "command.json").write_text(json.dumps({"argv": commands, "manifest": str(manifest_path), "checkpoint": str(checkpoint_path), "frozen_settings": {"threshold": 0.4, "budget": 1, "denoise_steps": 16, "max_remasks": 1, "extra_passes": 1, "mask_rate": 0.5}}, indent=2) + "\n", encoding="utf-8")
    command_args = ["benchmark", "--manifest", str(manifest_path), "--checkpoint", str(checkpoint_path), "--real-benchmark", "--device", "cpu", "--eval-split", args.eval_split, "--seed", str(args.mask_seed), "--max-items", str(args.max_items), "--denoise-steps", "16", "--threshold", "0.4", "--budget", "1", "--max-remasks", "1", "--extra-passes", "1", "--mask-rate", "0.5", "--methods", ",".join(METHODS)]
    cli = dlm.build_parser().parse_args(command_args)
    context = dlm.build_context(cli, need_data=True)
    if context.state["seed"] != args.training_seed:
        raise ValueError(f"checkpoint training seed {context.state['seed']} does not match requested {args.training_seed}")
    registry = dlm.build_method_registry(cli)
    records = dlm.evaluation_records(context.data, args.eval_split)
    eval_lines = [row["text"] for row in records]
    eval_tokens = dlm.encode_lines(eval_lines, context.stoi, context.state["model_config"]["seq_len"])
    candidates = []
    for index, record in enumerate(records):
        token_row = eval_tokens[index]
        scorable = token_row.ne(dlm.PAD_ID) & token_row.ne(dlm.UNK_ID)
        if int(scorable.sum()) >= dlm.MIN_SCORABLE_POSITIONS:
            candidates.append((index, record, token_row, scorable, dlm.script_of_text(record["text"])))
    if len(candidates) > args.max_items:
        selected = []
        source_groups = defaultdict(list)
        for item in candidates:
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
        candidates = selected
    if not candidates:
        raise ValueError("no scorable records in selected split")
    connection = open_db(output_root / "results" / "robustness.sqlite")
    mask_manifest = []
    mask_by_id = {}
    for index, record, token_row, scorable, script in candidates:
        mask = dlm.choose_generated_mask(scorable, cli.mask_rate, args.mask_seed, record["row_id"])
        mask_by_id[record["row_id"]] = mask
        row = {"mask_seed": args.mask_seed, "item_index": index, "record_id": record["row_id"], "source_corpus": record["source_corpus"], "masked_positions": ",".join(str(position) for position, flag in enumerate(mask.tolist()) if flag)}
        mask_manifest.append(row)
        connection.execute("INSERT OR REPLACE INTO masks(mask_seed,record_id,source_corpus,item_index,masked_positions) VALUES(?,?,?,?,?)", (args.mask_seed, record["row_id"], record["source_corpus"], index, row["masked_positions"]))
    connection.commit()
    csv_atomic(cell_dir / "mask_manifest.csv", mask_manifest)
    train_words = {word for line in context.data.train_lines for word in dlm.extract_words(line)}
    scoring = dlm.ScoringContext(context.symbols, context.word_flags, train_words, context.variant_groups)
    observed = {"calls": 0, "sequences": 0}

    def hook(module, inputs, output):
        observed["calls"] += 1
        observed["sequences"] += int(inputs[0].size(0))

    handle = context.model.register_forward_hook(hook)
    total = len(candidates)
    started = time.perf_counter()
    for done, (index, record, token_row, scorable, script) in enumerate(candidates, 1):
        record_id = record["row_id"]
        if item_is_complete(connection, args.training_seed, args.mask_seed, record_id):
            continue
        mask = mask_by_id[record_id]
        meta = {"seed": args.mask_seed, "training_seed": args.training_seed, "item_index": index, "record_id": record_id, "source_corpus": record["source_corpus"], "script": script}
        key_seed = int(hashlib.sha256(f"{args.mask_seed}:{record_id}".encode()).hexdigest()[:16], 16) % (2 ** 31 - 1)
        pending_items = []
        pending_positions = []
        baseline_config = registry["baseline"]

        def run(config, mode="standard", forced_counts=None, target_calls=None, target_seq=None, paired_calls=None):
            before_calls, before_sequences = observed["calls"], observed["sequences"]
            clock = time.perf_counter()
            if mode == "mc":
                result = context.sampler.generate_mc_dropout(token_row, mask, config, target_seq, seed=key_seed + 104729)
            else:
                result = context.sampler.generate(token_row, mask, config, seed=key_seed, forced_counts=forced_counts, target_network_calls=target_calls)
            calls = observed["calls"] - before_calls
            sequences = observed["sequences"] - before_sequences
            if calls != result.network_calls or sequences != result.sequence_evaluations:
                raise RuntimeError(f"independent hook mismatch for {config.name} on {record_id}")
            item, positions = dlm.score_run(result, token_row.tolist(), [position for position, value in enumerate(mask.tolist()) if value], scoring, meta, config, time.perf_counter() - clock, paired_calls)
            item["hook_network_calls"] = calls
            item["hook_sequence_evaluations"] = sequences
            item["hook_verified"] = True
            if mode == "mc":
                item["target_sequence_evaluations"] = target_seq
                item["actual_sequence_evaluations"] = sequences
                item["sequence_evaluation_mismatch"] = sequences - target_seq
                item["active_steps"] = result.active_steps
                item["stochastic_repeats_per_step"] = result.stochastic_repeats_per_step
                if item["sequence_evaluation_mismatch"] != 0:
                    raise RuntimeError(f"MC-dropout sequence-evaluation mismatch for {config.name} on {record_id}")
            pending_items.append(item)
            pending_positions.extend(positions)
            return result

        run(baseline_config)
        for name in METHODS:
            config = registry[name]
            cgr = run(config)
            run(dlm.random_control_config(config), forced_counts=cgr.round_unit_counts, paired_calls=cgr.network_calls)
            idle_config = dlm.forward_call_control_config(config, cgr.network_calls, int(mask.sum()))
            run(idle_config, target_calls=cgr.network_calls, paired_calls=cgr.network_calls)
            mc_config = replace(baseline_config, name=f"compute_matched_mc_dropout__{name}", selection="none")
            run(mc_config, mode="mc", target_seq=cgr.sequence_evaluations, paired_calls=cgr.network_calls)
        if len(pending_items) != EXPECTED_METHOD_ROWS:
            raise RuntimeError(f"expected {EXPECTED_METHOD_ROWS} method rows but constructed {len(pending_items)}")
        connection.execute("BEGIN IMMEDIATE")
        connection.execute("DELETE FROM items WHERE training_seed=? AND mask_seed=? AND record_id=?", (args.training_seed, args.mask_seed, record_id))
        connection.execute("DELETE FROM positions WHERE training_seed=? AND mask_seed=? AND record_id=?", (args.training_seed, args.mask_seed, record_id))
        for row in pending_items:
            connection.execute("INSERT INTO items VALUES(?,?,?,?,?)", (args.training_seed, args.mask_seed, record_id, row["method"], json.dumps(row, ensure_ascii=False, allow_nan=True)))
        for row in pending_positions:
            connection.execute("INSERT INTO positions VALUES(?,?,?,?,?,?)", (args.training_seed, args.mask_seed, record_id, row["method"], row["position"], json.dumps(row, ensure_ascii=False, allow_nan=True)))
        connection.commit()
        if done % 10 == 0 or done == total:
            print(f"train={args.training_seed} mask={args.mask_seed}: {done}/{total} records; completed cells persist in SQLite", flush=True)
    handle.remove()
    expected_ids = {record["row_id"] for _, record, _, _, _ in candidates}
    item_rows = [row for row in load_payloads(connection, "items", args.training_seed, args.mask_seed) if row["record_id"] in expected_ids]
    position_rows = [row for row in load_payloads(connection, "positions", args.training_seed, args.mask_seed) if row["record_id"] in expected_ids]
    if len(item_rows) != total * EXPECTED_METHOD_ROWS:
        raise RuntimeError(f"incomplete item export: {len(item_rows)} expected {total * EXPECTED_METHOD_ROWS}")
    if not all(row["hook_verified"] for row in item_rows):
        raise RuntimeError("hook verification failed in cell")
    mask_rows = mask_manifest
    csv_atomic(cell_dir / "item_results.csv", item_rows)
    csv_atomic(cell_dir / "position_results.csv", position_rows)
    compute_rows = [{key: row.get(key, "") for key in ("training_seed", "seed", "item_index", "record_id", "source_corpus", "method", "family", "network_calls", "sequence_evaluations", "idle_evaluations", "target_sequence_evaluations", "actual_sequence_evaluations", "sequence_evaluation_mismatch", "active_steps", "stochastic_repeats_per_step", "dropout_probability_variance", "paired_network_calls", "call_mismatch", "matching_mode", "hook_network_calls", "hook_sequence_evaluations", "hook_verified", "seconds")} for row in item_rows]
    csv_atomic(cell_dir / "compute_budget_verification.csv", compute_rows)
    summary = dlm.summarise_methods(item_rows)
    csv_atomic(cell_dir / "summary.csv", summary)
    source_groups = defaultdict(list)
    for row in item_rows:
        source_groups[(row["method"], row["source_corpus"])].append(row)
    source_summary = []
    for (method, source), rows in sorted(source_groups.items()):
        source_summary.append({"method": method, "source_corpus": source, "item_runs": len(rows), "macro_accuracy": dlm.mean_of([r["macro_accuracy"] for r in rows]), "micro_accuracy": sum(r["correct_masked_characters"] for r in rows) / sum(r["scored_masked_characters"] for r in rows), "network_calls": dlm.mean_of([r["network_calls"] for r in rows]), "sequence_evaluations": dlm.mean_of([r["sequence_evaluations"] for r in rows]), "idle_evaluations": dlm.mean_of([r["idle_evaluations"] for r in rows]), "seconds": dlm.mean_of([r["seconds"] for r in rows])})
    csv_atomic(cell_dir / "source_summary.csv", source_summary)
    elapsed = time.perf_counter() - started
    (cell_dir / "cell_complete.json").write_text(json.dumps({"training_seed": args.training_seed, "mask_seed": args.mask_seed, "split": args.eval_split, "items": total, "item_method_rows": len(item_rows), "position_rows": len(position_rows), "wall_seconds": elapsed, "frozen_settings": {"threshold": 0.4, "budget": 1, "denoise_steps": 16, "max_remasks": 1, "extra_passes": 1, "mask_rate": 0.5}, "sequence_budget_match": True}, indent=2) + "\n", encoding="utf-8")
    print(f"completed {cell_name} items={total} item_rows={len(item_rows)} position_rows={len(position_rows)} wall_seconds={elapsed:.3f}", flush=True)
    connection.close()


if __name__ == "__main__":
    main()
