### In SGLang

[Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) on [SGLang 1.0.1](https://github.com/sgl-project/sglang), 2026\-01\-01, TileOPs [`01234567`](https://github.com/tile-ai/TileOPs/commit/0123456789abcdef0123456789abcdef01234567), one NVIDIA H200, bfloat16, one request at a time. [Workflow run](https://github.com/tile-ai/TileOPs/actions/runs/1234567890).

CUDA 13.2, TileLang 0.1.11\+test, PyTorch 2.13.0\+cu132, driver 999.99.99.

Image `ghcr.io/tile-ai/tileops-dev:test`.

| Server | Weights (GiB) | KV cache (GiB) | Peak GPU (GiB) | Ready (s) |
| --- | ---: | ---: | ---: | ---: |
| TileOPs | 51.10 | 5.00 | 58.68 | 284 |
| SGLang's own model | 50.16 | 5.00 | 59.53 | 93 |

#### Latency

**TTFT** is time to first token: from sending the request to the first token arriving back.
**TPOT** is time per output token: the rest of the request divided by the tokens that arrived after that first one.
**Request** is the whole of it, prompt and output together.

All three are measured at the client, so each includes the request's own overhead as well as the time on the device.

Every time is in milliseconds, the median of 5 requests. `Tokens` is the scenario's prompt length and its output length. The speedup is SGLang's request time divided by ours.

<figure class="perf-chart">
<svg viewBox="0 0 578 109" width="578" height="109" role="img" aria-label="Request time per scenario, TileOPs against SGLang. Each scenario is scaled to its own slower bar, so the lengths compare within a row and not between rows." xmlns="http://www.w3.org/2000/svg">
<rect x="0" y="2" width="7" height="7" rx="2" fill="var(--tf-chart-s1)"/>
<text x="10" y="9" class="perf-chart-legend" fill="var(--tf-chart-ink)">TileOPs</text>
<rect x="57.199999999999996" y="2" width="7" height="7" rx="2" fill="var(--tf-chart-s2)"/>
<text x="67.19999999999999" y="9" class="perf-chart-legend" fill="var(--tf-chart-ink)">SGLang</text>
<text x="0" y="29" class="perf-chart-label" fill="var(--tf-chart-ink)">chat-short</text>
<rect x="112" y="19" width="350.0" height="12" rx="2" fill="var(--tf-chart-s1)"/>
<text x="467.0" y="29" class="perf-chart-value" fill="var(--tf-chart-ink)">1,751 ms</text>
<text x="457.0" y="29" class="perf-chart-badge" text-anchor="end">1.12×</text>
<rect x="112" y="35" width="392.0" height="12" rx="2" fill="var(--tf-chart-s2)"/>
<text x="509.0" y="45" class="perf-chart-value" fill="var(--tf-chart-ink)">1,962 ms</text>
<text x="0" y="73" class="perf-chart-label" fill="var(--tf-chart-ink)">chat-long</text>
<rect x="112" y="63" width="352.9" height="12" rx="2" fill="var(--tf-chart-s1)"/>
<text x="469.9" y="73" class="perf-chart-value" fill="var(--tf-chart-ink)">5,101 ms</text>
<text x="459.9" y="73" class="perf-chart-badge" text-anchor="end">1.11×</text>
<rect x="112" y="79" width="392.0" height="12" rx="2" fill="var(--tf-chart-s2)"/>
<text x="509.0" y="89" class="perf-chart-value" fill="var(--tf-chart-ink)">5,666 ms</text>
</svg>
<figcaption>Request time per scenario, TileOPs against SGLang. Each scenario is scaled to its own slower bar, so the lengths compare within a row and not between rows.</figcaption>
</figure>

<div class="datatable serving">
<table>
<thead>
<tr><th rowspan="2">Scenario</th><th rowspan="2" class="colsep">Tokens</th><th colspan="2">TTFT (ms)</th><th colspan="2">TPOT (ms)</th><th colspan="2">Request (ms)</th><th rowspan="2" class="colsep-l">Speedup</th></tr>
<tr><th class="subhead">ours</th><th class="subhead">SGLang</th><th class="subhead">ours</th><th class="subhead">SGLang</th><th class="subhead">ours</th><th class="subhead">SGLang</th></tr>
</thead>
<tbody>
<tr><td class="wl-name"><code>chat-short</code></td><td class="colsep">1,020/129</td><td>87.2</td><td>96.9</td><td>13.0</td><td>14.6</td><td>1,751</td><td>1,962</td><td class="colsep-l"><strong>1.12×</strong></td></tr>
<tr><td class="wl-name"><code>chat-long</code></td><td class="colsep">6,909/350</td><td>530</td><td>544</td><td>13.1</td><td>14.7</td><td>5,101</td><td>5,666</td><td class="colsep-l"><strong>1.11×</strong></td></tr>
</tbody>
</table>
</div>

Not measured: `coding-agent`: fewer than three valid requests.

#### Accuracy

**5 / 6 checks passed.**

SGLang's own model scores every token TileOPs produced. A check fails on a token it scores more than 0.25 below its own first choice, and also when an answer is missing the string the case looks for or stops short.

`Off top-1` counts the tokens that were not that first choice. `Max gap` is the largest of their log-probability gaps.

<div class="datatable serving">
<table>
<thead>
<tr><th>Check</th><th class="colsep">Kind</th><th>Prompt tokens</th><th>Output tokens</th><th>Off top-1</th><th>Max gap</th><th class="colsep-l">Result</th></tr>
</thead>
<tbody>
<tr><td class="wl-name"><code>capital</code></td><td class="colsep">case</td><td>24</td><td>8</td><td>0</td><td>0.000</td><td class="colsep-l">pass</td></tr>
<tr><td class="wl-name"><code>page-65</code></td><td class="colsep">case</td><td>65</td><td>130</td><td>3</td><td>0.026</td><td class="colsep-l">pass</td></tr>
<tr><td class="wl-name"><code>needle-8k</code></td><td class="colsep">case</td><td>8,192</td><td>9</td><td>0</td><td>0.000</td><td class="colsep-l">pass</td></tr>
<tr><td class="wl-name"><code>code-fib</code></td><td class="colsep">case</td><td>31</td><td>76</td><td>1</td><td>0.080</td><td class="colsep-l">pass</td></tr>
<tr><td class="wl-name"><code>chat-short</code></td><td class="colsep">scenario</td><td>1,020</td><td>129</td><td>0</td><td>0.000</td><td class="colsep-l">pass</td></tr>
<tr><td class="wl-name"><code>chat-long</code></td><td class="colsep">scenario</td><td>6,909</td><td>350</td><td>7</td><td>0.410</td><td class="colsep-l check-fail">fail</td></tr>
</tbody>
</table>
</div>

#### Generation

What the run actually got back, not a sample picked afterwards. The chat template's turn markers are stripped from both sides, and a long one is cut at 1,400 characters and marked as an excerpt. Otherwise this is the text the model emitted, shown rather than rendered: a code fence it wrote appears as the fence it wrote.

<div class="gen-cases">
<div class="gen-case gen-hue-1"><div class="gen-head"><span class="gen-id">capital</span><span class="gen-meta">24 prompt tokens &rarr; 8 generated</span></div><div class="gen-turn gen-prompt"><span class="gen-role">Prompt</span><div class="gen-text">What is the capital of France? Answer in one sentence.</div></div><div class="gen-turn gen-answer"><span class="gen-role">Answer</span><div class="gen-text">The capital of France is Paris.</div></div></div>
<div class="gen-case gen-hue-2"><div class="gen-head"><span class="gen-id">needle-8k</span><span class="gen-meta">8,192 prompt tokens &rarr; 9 generated</span></div><div class="gen-turn gen-prompt"><span class="gen-role">Prompt</span><span class="gen-note">folded</span><details class="gen-long"><summary><span class="gen-caret"></span>2,999 characters, one marker buried in them — show the prompt</summary><div class="gen-text">documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation. documentation.</div></details></div><div class="gen-turn gen-answer"><span class="gen-role">Answer</span><div class="gen-text">7391-KESTREL</div></div></div>
<div class="gen-case gen-hue-3"><div class="gen-head"><span class="gen-id">code-fib</span><span class="gen-meta">31 prompt tokens &rarr; 76 generated</span></div><div class="gen-turn gen-prompt"><span class="gen-role">Prompt</span><div class="gen-text">Write a Python function returning the n-th Fibonacci number.</div></div><div class="gen-turn gen-answer"><span class="gen-role">Answer</span><div class="gen-text">```python&#10;def fib(n):&#10;    a, b = 0, 1&#10;    for _ in range(n):&#10;        a, b = b, a + b&#10;    return a&#10;```</div></div></div>
</div>
