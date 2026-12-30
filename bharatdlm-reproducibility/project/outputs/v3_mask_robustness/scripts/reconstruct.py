import argparse
import sys
import unicodedata
from pathlib import Path

import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
import tiny_dlmver2 as dlm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps", "auto"), default="cpu")
    parser.add_argument("--text", required=True)
    parser.add_argument("--mask-start", type=int, required=True)
    parser.add_argument("--mask-end", type=int, required=True)
    parser.add_argument("--denoise-steps", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    text = unicodedata.normalize("NFC", args.text)
    if not text:
        raise ValueError("--text must be non-empty")
    if text != args.text:
        raise ValueError("--text must already be NFC-normalized so mask offsets stay unambiguous")
    device = dlm.select_device(args.device)
    model, state = dlm.load_checkpoint(args.checkpoint, device)
    seq_len = state["model_config"]["seq_len"]
    if len(text) > seq_len:
        raise ValueError(f"text has {len(text)} codepoints, exceeding checkpoint seq_len={seq_len}")
    if args.mask_start < 0 or args.mask_end <= args.mask_start or args.mask_end > len(text):
        raise ValueError("mask offsets must define a non-empty [start, end) span inside the text")
    symbols = state["symbols"]
    stoi = {symbol: index for index, symbol in enumerate(symbols)}
    sampler = dlm.DiffusionSampler(model, device, symbols, dlm.build_word_flags(symbols), {})
    reference = dlm.encode_lines([text], stoi, seq_len)[0]
    generated_mask = torch.zeros(seq_len, dtype=torch.bool)
    generated_mask[args.mask_start:args.mask_end] = True
    config = dlm.SamplerConfig(name="baseline", steps=args.denoise_steps)
    result = sampler.generate(reference, generated_mask, config, seed=args.seed)
    masked = list(text)
    masked[args.mask_start:args.mask_end] = ["□"] * (args.mask_end - args.mask_start)
    print(f"Input: {text}")
    print(f"Masked: {''.join(masked)}")
    print(f"Reconstructed: {dlm.decode_tokens(result.tokens, symbols)}")
    print(f"[network_calls={result.network_calls} remasked_positions={result.positions_remasked}]")


if __name__ == "__main__":
    main()
