"""Run one side of a greedy-generation comparison in a fresh process."""

import json
import sys
from pathlib import Path

from vllm import LLM, SamplingParams


def main(model, output):
    llm = LLM(
        model=model,
        dtype="bfloat16",
        enforce_eager=True,
        seed=0,
        max_model_len=512,
        max_num_seqs=4,
        gpu_memory_utilization=0.6,
    )
    prompts = [
        "The capital of France is",
        "The first four prime numbers are",
        "1 + 1 =",
        "Hello, my name is",
    ]
    params = SamplingParams(temperature=0, max_tokens=16, ignore_eos=True)
    results = llm.generate(prompts, params, use_tqdm=False)
    ids = [list(result.outputs[0].token_ids) for result in results]
    if [len(row) for row in ids] != [16] * len(prompts):
        raise RuntimeError("Expected 16 output tokens per prompt")
    Path(output).write_text(json.dumps(ids), encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:])
