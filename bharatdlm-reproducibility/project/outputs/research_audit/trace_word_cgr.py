import argparse
import csv
import json
import sys
from pathlib import Path

import torch


PROJECT = Path(__file__).resolve().parents[2]
OUTPUTS = PROJECT / "outputs"
V3 = OUTPUTS / "v3_mask_robustness"
SOURCE = V3 / "tiny_dlmver2.py"
sys.path.insert(0, str(SOURCE.parent))
import tiny_dlmver2 as dlm


def main():
    args = dlm.build_parser().parse_args([
        "benchmark", "--checkpoint", str(OUTPUTS / "v2" / "models" / "seed13.pt"),
        "--device", "cpu", "--manifest", str(OUTPUTS / "v2" / "data" / "group_modelview_v2_manifest.csv"),
        "--eval-split", "test", "--seed", "202", "--max-items", "3", "--threshold", "0.4",
        "--budget", "1", "--denoise-steps", "16", "--max-remasks", "1", "--extra-passes", "1",
    ])
    context = dlm.build_context(args, need_data=False)
    manifest = {}
    with (OUTPUTS / "v2" / "data" / "group_modelview_v2_manifest.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["split"] == "test":
                manifest[row["row_id"]] = row
    masks = []
    with (V3 / "results" / "train13_mask202_test" / "mask_manifest.csv").open(newline="", encoding="utf-8") as stream:
        masks = list(csv.DictReader(stream))
    selected = []
    for source in ("IndicCorpV2", "PHINC"):
        selected.extend([row for row in masks if row["source_corpus"] == source][:4])
    registry = dlm.build_method_registry(args)
    reports = []
    for item in selected:
        record = manifest[item["record_id"]]
        seq_len = int(context.state["model_config"]["seq_len"])
        reference = dlm.encode_lines([record["text"]], context.stoi, seq_len)[0]
        generated_mask = torch.zeros(seq_len, dtype=torch.bool)
        positions = [int(value) for value in item["masked_positions"].split(",") if value]
        generated_mask[positions] = True
        record_results = {"training_seed": 13, "mask_seed": 202, "item_index": int(item["item_index"]), "record_id": item["record_id"], "source_corpus": item["source_corpus"], "initial_masked_positions": positions, "methods": {}}
        for method_name in ("cgr_word_stored", "cgr_word_probed", "cgr_word_probed_joint"):
            config = registry[method_name]
            captured = []
            original_select = context.sampler.select_units
            original_probe = context.sampler.probe_confidences
            current_probe = {"units": None, "scores": None}

            def trace_probe(units, tokens, token_list, active_config, counter):
                scores = original_probe(units, tokens, token_list, active_config, counter)
                current_probe["units"] = list(units)
                current_probe["scores"] = list(scores)
                return scores

            def describe(unit, token_list):
                return {"positions": list(unit.positions), "current_text": "".join(context.symbols[token] for token in token_list[unit.span[0]:unit.span[1]]) if unit.span else context.symbols[token_list[unit.positions[0]]]}

            def trace_select(active_config, step, tokens, token_list, generated, remask_counts, current_probability, current_entropy, counter, rng, forced_counts):
                units = context.sampler.build_units(active_config, token_list, generated, remask_counts)
                stored_source = current_entropy if active_config.confidence_source == "entropy" else current_probability
                if active_config.confidence_source in ("stored", "entropy"):
                    scored = [(min(stored_source[position] for position in unit.positions), index) for index, unit in enumerate(units)]
                elif active_config.confidence_source in ("probed", "probed_joint"):
                    shortlist_order = sorted((min(current_probability[position] for position in unit.positions), index) for index, unit in enumerate(units))
                    shortlist_size = max(1, __import__("math").ceil(active_config.probe_fraction * len(units)))
                    shortlist = [index for _, index in shortlist_order[:shortlist_size]]
                    current_probe["units"] = None
                    current_probe["scores"] = None
                    chosen_units = original_select(active_config, step, tokens, token_list, generated, remask_counts, current_probability, current_entropy, counter, rng, forced_counts)
                    probe_units = current_probe["units"] or []
                    probe_scores = current_probe["scores"] or []
                    score_by_signature = {(unit.positions, unit.span): score for unit, score in zip(probe_units, probe_scores)}
                    scored = [(score_by_signature[(units[index].positions, units[index].span)], index) for index in shortlist if (units[index].positions, units[index].span) in score_by_signature]
                    threshold = active_config.threshold * ((step + 1) / active_config.steps if active_config.schedule == "increasing" else 1.0)
                    ranked = sorted(scored)
                    captured.append({"step": step, "threshold": threshold, "candidates": [{**describe(units[index], token_list), "score": score} for score, index in ranked], "qualifying_ranked": [{**describe(units[index], token_list), "score": score} for score, index in ranked if score < threshold], "selected": [describe(unit, token_list) for unit in chosen_units]})
                    return chosen_units
                selected_units = original_select(active_config, step, tokens, token_list, generated, remask_counts, current_probability, current_entropy, counter, rng, forced_counts)
                ranked = sorted(scored)
                threshold = active_config.threshold * ((step + 1) / active_config.steps if active_config.schedule == "increasing" else 1.0)
                captured.append({"step": step, "threshold": threshold, "candidates": [{**describe(units[index], token_list), "score": score} for score, index in ranked], "qualifying_ranked": [{**describe(units[index], token_list), "score": score} for score, index in ranked if score < threshold], "selected": [describe(unit, token_list) for unit in selected_units]})
                return selected_units

            context.sampler.probe_confidences = trace_probe
            context.sampler.select_units = trace_select
            result = context.sampler.generate(reference, generated_mask, config, seed=202 * 1_000_003 + int(item["item_index"]))
            context.sampler.select_units = original_select
            context.sampler.probe_confidences = original_probe
            record_results["methods"][method_name] = {"round_unit_counts": result.round_unit_counts, "remasked_units": result.units_remasked, "remasked_positions": result.positions_remasked, "network_calls": result.network_calls, "sequence_evaluations": result.sequence_evaluations, "trace": captured}
        reports.append(record_results)
    destination = Path(__file__).resolve().parent / "METHOD_TRACE_DIAGNOSTICS.json"
    destination.write_text(json.dumps(reports, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote actual-checkpoint method traces for {len(reports)} records to {destination}")


if __name__ == "__main__":
    main()
