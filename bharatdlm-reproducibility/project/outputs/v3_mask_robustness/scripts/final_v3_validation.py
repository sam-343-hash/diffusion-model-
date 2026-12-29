import csv
import hashlib
import json
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import tiny_dlmver2 as dlm
RESULTS = ROOT / "results"
TRAINING_SEEDS = (13, 21, 42)
MASK_SEEDS = (202, 303, 404, 505, 606)
EXPECTED_METHODS = {"baseline", "cgr_token_stored", "cgr_word_stored", "cgr_token_entropy", "cgr_token_probed", "cgr_word_probed", "cgr_word_probed_joint"}
EXPECTED_CELLS = {(training_seed, mask_seed) for training_seed in TRAINING_SEEDS for mask_seed in MASK_SEEDS}


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def file_sha256(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            hasher.update(block)
    return hasher.hexdigest()


def expected_masks(manifest_path, checkpoint_path):
    methods = ("cgr_token_stored", "cgr_word_stored", "cgr_token_entropy", "cgr_token_probed", "cgr_word_probed", "cgr_word_probed_joint")
    args = ["benchmark", "--manifest", str(manifest_path), "--checkpoint", str(checkpoint_path), "--real-benchmark", "--device", "cpu", "--eval-split", "test", "--seed", "202", "--max-items", "1686", "--denoise-steps", "16", "--threshold", "0.4", "--budget", "1", "--max-remasks", "1", "--extra-passes", "1", "--mask-rate", "0.5", "--methods", ",".join(methods)]
    cli = dlm.build_parser().parse_args(args)
    context = dlm.build_context(cli, need_data=True)
    records = dlm.evaluation_records(context.data, "test")
    tokens = dlm.encode_lines([row["text"] for row in records], context.stoi, context.state["model_config"]["seq_len"])
    candidates = []
    for index, record in enumerate(records):
        token_row = tokens[index]
        scorable = token_row.ne(dlm.PAD_ID) & token_row.ne(dlm.UNK_ID)
        if int(scorable.sum()) >= dlm.MIN_SCORABLE_POSITIONS:
            candidates.append((index, record, token_row, scorable))
    if len(candidates) > 1686:
        selected = []
        groups = defaultdict(list)
        for candidate in candidates:
            groups[candidate[1]["source_corpus"]].append(candidate)
        sources = sorted(groups)
        while len(selected) < 1686:
            progressed = False
            for source in sources:
                if groups[source] and len(selected) < 1686:
                    selected.append(groups[source].pop(0))
                    progressed = True
            if not progressed:
                break
        candidates = selected
    assert len(candidates) == 1686
    masks = {}
    candidate_ids = {}
    for mask_seed in MASK_SEEDS:
        mask_map = {}
        for index, record, token_row, scorable in candidates:
            mask = dlm.choose_generated_mask(scorable, 0.5, mask_seed, record["row_id"])
            positions = ",".join(str(position) for position, flag in enumerate(mask.tolist()) if flag)
            mask_map[record["row_id"]] = {"masked_positions": positions, "item_index": str(index), "source_corpus": record["source_corpus"]}
        masks[mask_seed] = mask_map
        candidate_ids[mask_seed] = set(mask_map)
    return masks, candidate_ids


def main():
    audit = json.loads((ROOT / "reports" / "DATA_LEAKAGE_CHECKPOINT_AUDIT.json").read_text())
    manifest = ROOT / "data" / "group_modelview_v2_manifest.csv"
    manifest_sha = file_sha256(manifest)
    assert manifest_sha == audit["manifest_sha256"]
    assert audit["record_counts"] == {"train": 30338, "test": 1686, "dev": 1686}
    assert audit["parent_group_cross_split_collisions"] == 0
    assert audit["full_text_cross_split_collisions"] == 0
    assert audit["nfc_first64_model_view_cross_split_collisions"] == 0
    assert len(audit["checkpoint_audits"]) == 3
    for seed in TRAINING_SEEDS:
        checkpoint = ROOT / "models" / f"seed{seed}.pt"
        checkpoint_audit = audit["checkpoint_audits"][str(seed)]
        assert checkpoint.is_file() and file_sha256(checkpoint) == checkpoint_audit["sha256"]
        assert checkpoint_audit["manifest_sha256"] == manifest_sha
    deterministic_masks, expected_ids_by_mask = expected_masks(manifest, ROOT / "models" / "seed13.pt")
    cells = []
    ids_by_cell = {}
    mask_maps = {}
    method_names = None
    totals = Counter()
    connection = sqlite3.connect(RESULTS / "robustness.sqlite")
    observed_cells = set()
    for path in sorted(RESULTS.glob("train*_mask*_test/cell_complete.json")):
        info = json.loads(path.read_text())
        observed_cells.add((int(info["training_seed"]), int(info["mask_seed"])))
    assert observed_cells == EXPECTED_CELLS
    for mask_seed in MASK_SEEDS:
        same_mask = []
        for training_seed in TRAINING_SEEDS:
            cell = RESULTS / f"train{training_seed}_mask{mask_seed}_test"
            info = json.loads((cell / "cell_complete.json").read_text())
            assert info["split"] == "test"
            assert int(info["items"]) == 1686
            assert int(info["item_method_rows"]) == 42150
            assert int(info["training_seed"]) == training_seed and int(info["mask_seed"]) == mask_seed
            assert info["frozen_settings"] == {"threshold": 0.4, "budget": 1, "denoise_steps": 16, "max_remasks": 1, "extra_passes": 1, "mask_rate": 0.5}
            command = json.loads((cell / "command.json").read_text())
            assert Path(command["manifest"]).resolve() == manifest.resolve()
            assert Path(command["checkpoint"]).resolve() == (ROOT / "models" / f"seed{training_seed}.pt").resolve()
            assert command["frozen_settings"] == info["frozen_settings"]
            items = read_csv(cell / "item_results.csv")
            masks = read_csv(cell / "mask_manifest.csv")
            budget = read_csv(cell / "compute_budget_verification.csv")
            assert len(items) == 42150
            item_keys = [(row["record_id"], row["method"]) for row in items]
            assert len(set(item_keys)) == len(item_keys)
            ids = {row["record_id"] for row in items}
            assert len(ids) == 1686
            mask_ids = {row["record_id"] for row in masks}
            assert len(masks) == 1686 and mask_ids == ids
            assert all(int(row["mask_seed"]) == mask_seed for row in masks)
            current_methods = {row["method"] for row in items}
            if method_names is None:
                method_names = current_methods
            assert current_methods == method_names
            assert len(current_methods) == 25
            counts_by_method = Counter(row["method"] for row in items)
            assert all(counts_by_method[method] == 1686 for method in current_methods)
            assert EXPECTED_METHODS <= current_methods
            assert all(int(row["network_calls"]) == int(row["hook_network_calls"]) for row in items)
            assert all(int(row["sequence_evaluations"]) == int(row["hook_sequence_evaluations"]) for row in items)
            assert all(row["hook_verified"] == "True" for row in items)
            assert len(budget) == len(items) and all(row["hook_verified"] == "True" for row in budget)
            budget_by_key = {(row["record_id"], row["method"]): row for row in budget}
            assert len(budget_by_key) == len(budget)
            for row in items:
                hook_row = budget_by_key[(row["record_id"], row["method"])]
                assert int(hook_row["network_calls"]) == int(row["hook_network_calls"])
                assert int(hook_row["sequence_evaluations"]) == int(row["hook_sequence_evaluations"])
            mc = [row for row in items if row["family"] == "productive_mc_dropout_control"]
            idle = [row for row in items if row["family"] == "forward_call_idle_control"]
            random = [row for row in items if row["family"] == "random_control"]
            cgr = [row for row in items if row["family"] == "cgr"]
            assert len(mc) == len(idle) == len(random) == len(cgr) == 1686 * 6
            cgr_methods = {row["method"] for row in cgr}
            assert len(cgr_methods) == 6 and cgr_methods <= EXPECTED_METHODS
            assert {row["parent"] for row in random} == cgr_methods
            assert {row["parent"] for row in idle} == cgr_methods
            assert {row["parent"] for row in mc} == cgr_methods
            assert all(int(row["target_sequence_evaluations"]) == int(row["actual_sequence_evaluations"]) == int(row["sequence_evaluations"]) for row in mc)
            assert all(int(row["sequence_evaluation_mismatch"]) == 0 and float(row["dropout_probability_variance"]) > 0 for row in mc)
            assert all(float(row["units_remasked"]) == 0 and float(row["positions_remasked"]) == 0 for row in mc)
            items_by_key = {(row["record_id"], row["method"]): row for row in items}
            for row in random:
                parent = items_by_key[(row["record_id"], row["parent"])]
                assert float(row["units_remasked"]) == float(parent["units_remasked"])
            for row in mc:
                parent = items_by_key[(row["record_id"], row["parent"])]
                assert int(row["target_sequence_evaluations"]) == int(parent["sequence_evaluations"])
            for row in idle:
                assert int(row["network_calls"]) == int(row["paired_network_calls"])
            positions_path = cell / "position_results.csv"
            position_counts = Counter()
            baseline_positions = {}
            last_pair = None
            current_positions = []
            last_position = -1
            last_order = None
            position_rows = 0
            def close_position_group(pair, values):
                if pair is None:
                    return
                record_id, method = pair
                current = tuple(values)
                if method == "baseline":
                    baseline_positions[record_id] = current
                else:
                    assert record_id in baseline_positions and current == baseline_positions[record_id]
            with positions_path.open(newline="", encoding="utf-8") as stream:
                for row in csv.DictReader(stream):
                    pair = (row["record_id"], row["method"])
                    position = int(row["position"])
                    order = (*pair, position)
                    assert last_order is None or order >= last_order
                    if pair != last_pair:
                        close_position_group(last_pair, current_positions)
                        last_pair = pair
                        current_positions = []
                        last_position = -1
                    assert position > last_position
                    current_positions.append(position)
                    last_position = position
                    position_counts[pair] += 1
                    position_rows += 1
                    totals["position_rows"] += 1
                    last_order = order
            close_position_group(last_pair, current_positions)
            expected_counts = {(row["record_id"], row["method"]): int(row["scored_masked_characters"]) for row in items}
            assert position_counts == expected_counts
            id_placeholders = ",".join("?" for _ in ids)
            db_item_count = connection.execute(f"SELECT COUNT(*) FROM items WHERE training_seed=? AND mask_seed=? AND record_id IN ({id_placeholders})", (training_seed, mask_seed, *ids)).fetchone()[0]
            db_position_count = connection.execute(f"SELECT COUNT(*) FROM positions WHERE training_seed=? AND mask_seed=? AND record_id IN ({id_placeholders})", (training_seed, mask_seed, *ids)).fetchone()[0]
            assert db_item_count == len(items) and db_position_count == position_rows
            db_ids = {row[0] for row in connection.execute(f"SELECT DISTINCT record_id FROM items WHERE training_seed=? AND mask_seed=? AND record_id IN ({id_placeholders})", (training_seed, mask_seed, *ids))}
            assert db_ids == ids
            ids_by_cell[(training_seed, mask_seed)] = ids
            one_mask_map = {row["record_id"]: row["masked_positions"] for row in masks}
            assert ids == expected_ids_by_mask[mask_seed]
            for row in masks:
                expected = deterministic_masks[mask_seed][row["record_id"]]
                assert row["masked_positions"] == expected["masked_positions"]
                assert row["item_index"] == expected["item_index"]
                assert row["source_corpus"] == expected["source_corpus"]
            same_mask.append(one_mask_map)
            totals["item_method_rows"] += len(items)
            totals["mc_controls"] += len(mc)
            totals["idle_diagnostics"] += len(idle)
            totals["random_controls"] += len(random)
            totals["network_calls"] += sum(int(row["network_calls"]) for row in budget)
            totals["sequence_evaluations"] += sum(int(row["sequence_evaluations"]) for row in budget)
            cells.append({"training_seed": training_seed, "mask_seed": mask_seed, "test_records": len(ids), "item_method_rows": len(items), "position_rows": position_rows, "method_count": len(current_methods), "mc_controls": len(mc), "random_controls": len(random), "idle_diagnostics": len(idle), "wall_seconds": info.get("wall_seconds")})
        assert same_mask[0] == same_mask[1] == same_mask[2]
        mask_maps[mask_seed] = same_mask[0]
    assert len({frozenset(ids) for ids in ids_by_cell.values()}) == 1
    assert len(mask_maps) == 5 and all(len(mapping) == 1686 for mapping in mask_maps.values())
    assert totals["item_method_rows"] == 15 * 42150
    assert totals["mc_controls"] == totals["idle_diagnostics"] == totals["random_controls"] == 15 * 10116
    assert totals["position_rows"] == sum(int(json.loads((RESULTS / f"train{seed}_mask{mask}_test" / "cell_complete.json").read_text())["position_rows"]) for seed, mask in EXPECTED_CELLS)
    ledger_item_rows = connection.execute("SELECT COUNT(*) FROM items").fetchone()[0]
    ledger_position_rows = connection.execute("SELECT COUNT(*) FROM positions").fetchone()[0]
    ledger_mask_rows = connection.execute("SELECT COUNT(*) FROM masks").fetchone()[0]
    assert ledger_item_rows == totals["item_method_rows"] + 300
    with manifest.open(newline="", encoding="utf-8") as stream:
        dev_ids = [row["row_id"] for row in csv.DictReader(stream) if row["split"] == "dev"]
    placeholders = ",".join("?" for _ in dev_ids)
    dev_positions = connection.execute(f"SELECT COUNT(*) FROM positions WHERE training_seed=13 AND mask_seed=202 AND record_id IN ({placeholders})", dev_ids).fetchone()[0]
    dev_item_rows = connection.execute(f"SELECT COUNT(*) FROM items WHERE training_seed=13 AND mask_seed=202 AND record_id IN ({placeholders})", dev_ids).fetchone()[0]
    assert dev_item_rows == 300
    assert ledger_position_rows == totals["position_rows"] + dev_positions
    assert ledger_mask_rows == 5 * 1686 + 12
    test_log = (ROOT / "logs" / "safeguard_tests.log").read_text()
    assert "Ran 14 tests" in test_log and "OK" in test_log
    totals["completed_cell_count"] = 15
    totals["mask_seed_count"] = 5
    totals["ledger_item_rows_including_dev"] = ledger_item_rows
    totals["ledger_position_rows_including_dev"] = ledger_position_rows
    totals["ledger_mask_rows_including_dev"] = ledger_mask_rows
    totals["forward_call_equality_is_not_total_compute_equality"] = True
    validation = {"status": "all_15_cells_validated", "completed_cells": cells, "training_seeds": list(TRAINING_SEEDS), "mask_seeds": list(MASK_SEEDS), "method_names": sorted(method_names), "totals": dict(totals), "test_record_ids_identical_across_cells": True, "mask_manifests_match_seed_and_record_ids": True, "mask_manifests_identical_across_training_seeds_per_mask_seed": True, "all_mc_budgets_exact_and_variance_positive": True, "all_forward_hooks_verified_and_counters_match": True, "mc_no_remasking": True, "random_remasking_schedules_match_paired_cgr": True, "manifest_leakage_audit_zero_collisions": True, "safeguard_tests_passed": 14}
    connection.close()
    output = ROOT / "reports" / "FINAL_RESULTS_VALIDATION.json"
    output.write_text(json.dumps(validation, indent=2) + "\n")
    (ROOT / "logs" / "final_validation.log").write_text(json.dumps(validation, indent=2) + "\n")
    print(json.dumps(validation, indent=2))


if __name__ == "__main__":
    main()
