import argparse
import re
import sys

import torch

import tiny_dlmver2 as dlm


def reconstruct(context, text, config, seed):
    matches = list(re.finditer(r"\[([^\[\]]+)\]", text))
    if len(matches) != 1 or "[" in text.replace(matches[0].group(0), "") or "]" in text.replace(matches[0].group(0), ""):
        raise ValueError("enter exactly one non-empty masked span in square brackets")
    match = matches[0]
    visible = text[:match.start()] + text[match.end():]
    masked_text = match.group(1)
    characters = list(visible[:match.start()] + masked_text + visible[match.start():])
    start = match.start()
    end = start + len(masked_text)
    sequence_length = context.state["model_config"]["seq_len"]
    if len(characters) > sequence_length:
        raise ValueError(f"input has {len(characters)} characters; checkpoint limit is {sequence_length}")
    tokens = torch.full((sequence_length,), dlm.PAD_ID, dtype=torch.long)
    token_ids = [context.stoi.get(character, dlm.UNK_ID) for character in characters]
    tokens[:len(token_ids)] = torch.tensor(token_ids, dtype=torch.long)
    generated_mask = torch.zeros(sequence_length, dtype=torch.bool)
    generated_mask[start:end] = True
    result = context.sampler.generate(tokens, generated_mask, config, seed=seed)
    return dlm.decode_tokens(result.tokens, context.symbols), result.network_calls


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="models/seed13.pt")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--method", choices=("baseline", "cgr_word_stored"), default="cgr_word_stored")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--denoise-steps", type=int, default=16)
    parser.add_argument("--threshold", type=float, default=0.4)
    parser.add_argument("--budget", type=int, default=1)
    parser.add_argument("--max-remasks", type=int, default=1)
    parser.add_argument("--extra-passes", type=int, default=1)
    args = parser.parse_args()
    context = dlm.build_context(
        argparse.Namespace(device=args.device, checkpoint=args.checkpoint, variants_file=None),
        need_data=False,
    )
    if args.method == "baseline":
        config = dlm.SamplerConfig(name="baseline", steps=args.denoise_steps)
    else:
        config = dlm.SamplerConfig(
            name="cgr_word_stored",
            unit="word",
            confidence_source="stored",
            steps=args.denoise_steps,
            selection="threshold",
            threshold=args.threshold,
            budget=args.budget,
            max_remasks=args.max_remasks,
            extra_passes=args.extra_passes,
        )
    print("BharatDLM masked-text demo; use one [masked span], or type quit.")
    print(f"Checkpoint: {args.checkpoint} | method: {args.method} | device: {context.device}")
    for line in sys.stdin:
        text = line.rstrip("\n")
        if text.strip().lower() in {"quit", "exit"}:
            break
        if not text:
            continue
        try:
            output, calls = reconstruct(context, text, config, args.seed)
            print(f"Output: {output}  [network calls={calls}]")
        except ValueError as error:
            print(f"Input error: {error}")


if __name__ == "__main__":
    main()
