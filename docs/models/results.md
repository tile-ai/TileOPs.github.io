# Results

The serving run sends the same requests to one engine twice: once with TileOPs' model and once with the engine's own. This page shows the latest run that passed.

## Qwen3.8-27B in SGLang 1.0.1

Run on 2027-01-01 at TileOPs [`be0ffcb1`](https://github.com/tile-ai/TileOPs/commit/be0ffcb10ac217c4681610014ee1b9abebe50dc3), one NVIDIA H200, bfloat16, one request at a time.

### Speed

Each time is the median of five requests. TTFT is the time to the first token, and TPOT is the time per later token.

| Scenario | Prompt / output tokens | TTFT (ms) | SGLang TTFT (ms) | TPOT (ms) | SGLang TPOT (ms) | Request (ms) | SGLang request (ms) | Speedup |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| chat-short | 1,020 / 129 | 87.2 | 96.9 | 13.0 | 14.6 | 1,751 | 1,962 | **1.12×** |
| chat-long | 6,909 / 350 | 530 | 544 | 13.1 | 14.7 | 5,101 | 5,666 | **1.11×** |
| chat-xlong | 27,367 / 597 | 2,277 | 2,412 | 13.4 | 15.0 | 10,259 | 11,341 | **1.11×** |
| coding-agent | 68,000 / 247 | 6,421 | 6,818 | 14.0 | 15.6 | 9,853 | 10,660 | **1.08×** |

### Correctness

12 of 12 checks passed. SGLang's own model scores every token of each TileOPs answer; a token fails when its log-probability is more than 0.25 below the first choice.

| Check | Prompt tokens | Output tokens | Result |
| --- | ---: | ---: | --- |
| capital | 24 | 8 | pass |
| arithmetic | 26 | 174 | pass |
| zh-sky | 21 | 41 | pass |
| code-fib | 31 | 76 | pass |
| needle-8k | 8,192 | 9 | pass |
| page-63 | 63 | 130 | pass |
| page-64 | 64 | 130 | pass |
| page-65 | 65 | 130 | pass |
| chat-short | 1,020 | 129 | pass |
| chat-long | 6,909 | 350 | pass |
| chat-xlong | 27,367 | 597 | pass |
| coding-agent | 68,000 | 247 | pass |

### Environment

CUDA 13.2, PyTorch 2.15.0, TileLang 0.1.16, driver 610.57.04. Peak GPU memory: 58.68 GiB with TileOPs, 59.53 GiB with SGLang's own model.
