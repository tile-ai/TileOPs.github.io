# Qwen3.8

The Qwen3.8-27B text decoder composed from the public TileOPs ops. It ships as Hugging Face
`model_type` `qwen3_5`; [Qwen3.6-27B](https://huggingface.co/Qwen/Qwen3.6-27B) and
[Qwen3.5-27B](https://huggingface.co/Qwen/Qwen3.5-27B) have the same architecture and tensor
names, so their checkpoints load as well.

!!! info "At a glance"

    **Module** [`tileops.models.qwen3_8`](https://github.com/tile-ai/TileOPs/tree/main/src/tileops/models/qwen3_8) ·
    **Classes** `Qwen3_8ForCausalLM`, `Qwen3_8Config` ·
    **Inputs** text

    **Checkpoints** [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) ·
    [Qwen3.6-27B](https://huggingface.co/Qwen/Qwen3.6-27B) ·
    [Qwen3.5-27B](https://huggingface.co/Qwen/Qwen3.5-27B)

## Using it

```python
from tileops.models.qwen3_8 import Qwen3_8ForCausalLM

model = Qwen3_8ForCausalLM.from_pretrained("/path/to/Qwen3.8-27B", max_seq_len=4096)
tokens = model.generate(prompt_ids, max_new_tokens=128)
```

The class takes the shared constructor options and adds none of its own. They are documented
in the [Models API](../api/models.md#tileops.models._causal_lm.CausalLM).

## Model architecture

64 layers, of two kinds. What separates them is only how a layer looks across positions: one keeps a cache of everything it has seen, the other folds the past into a state of fixed size. Around that choice the layers are the same — the same residual running through, the same two normalisations, the same MLP.

<figure class="diagram">
<svg viewBox="0 0 783.5 415" width="783.5" height="415" role="img" aria-label="Qwen3.8-27B decoder: embedding, 16 repeats of three Gated DeltaNet layers and one gated attention layer, a final fused add and norm, and the LM head; beside it the four steps inside one layer and the residual they add into" xmlns="http://www.w3.org/2000/svg">
<defs><marker id="dg-arrow" viewBox="0 0 12 12" refX="9.4" refY="6" markerWidth="4.6" markerHeight="4.6" orient="auto" markerUnits="strokeWidth"><path d="M1 1.2 L10.5 6 L1 10.8 Q3.6 6 1 1.2 Z" fill="var(--tf-diagram-edge)"/></marker></defs>
<text x="0" y="11" class="dg-head" text-anchor="start" fill="var(--tf-diagram-ink)">Decoder stack</text>
<rect x="0" y="34" width="292.25" height="40" rx="4" fill="var(--tf-diagram-wash-1)" stroke="var(--tf-chart-s1)" stroke-width="1"/>
<rect x="0" y="34" width="3.5" height="40" rx="1.75" fill="var(--tf-chart-s1)"/>
<text x="15" y="51.0" class="dg-label" fill="var(--tf-diagram-ink)">Embedding</text>
<text x="15" y="66.0" class="dg-op" fill="var(--tf-chart-s1)">x = W_embed[ids] · 248,320 × 5,120</text>
<line x1="146.125" y1="74" x2="146.125" y2="92" stroke="var(--tf-diagram-edge)" stroke-width="2.1" stroke-linecap="round" marker-end="url(#dg-arrow)"/>
<rect x="12" y="92" width="268.25" height="34" rx="4" fill="var(--tf-diagram-wash-2)" stroke="var(--tf-chart-s2)" stroke-width="1"/>
<rect x="12" y="92" width="3.5" height="34" rx="1.75" fill="var(--tf-chart-s2)"/>
<text x="27" y="106.0" class="dg-label" fill="var(--tf-diagram-ink)">Gated DeltaNet layer</text>
<text x="27" y="121.0" class="dg-op" fill="var(--tf-chart-s2)">linear_attention</text>
<line x1="146.125" y1="126" x2="146.125" y2="137" stroke="var(--tf-diagram-edge)" stroke-width="2.1" stroke-linecap="round" marker-end="url(#dg-arrow)"/>
<rect x="12" y="137" width="268.25" height="34" rx="4" fill="var(--tf-diagram-wash-2)" stroke="var(--tf-chart-s2)" stroke-width="1"/>
<rect x="12" y="137" width="3.5" height="34" rx="1.75" fill="var(--tf-chart-s2)"/>
<text x="27" y="151.0" class="dg-label" fill="var(--tf-diagram-ink)">Gated DeltaNet layer</text>
<text x="27" y="166.0" class="dg-op" fill="var(--tf-chart-s2)">linear_attention</text>
<line x1="146.125" y1="171" x2="146.125" y2="182" stroke="var(--tf-diagram-edge)" stroke-width="2.1" stroke-linecap="round" marker-end="url(#dg-arrow)"/>
<rect x="12" y="182" width="268.25" height="34" rx="4" fill="var(--tf-diagram-wash-2)" stroke="var(--tf-chart-s2)" stroke-width="1"/>
<rect x="12" y="182" width="3.5" height="34" rx="1.75" fill="var(--tf-chart-s2)"/>
<text x="27" y="196.0" class="dg-label" fill="var(--tf-diagram-ink)">Gated DeltaNet layer</text>
<text x="27" y="211.0" class="dg-op" fill="var(--tf-chart-s2)">linear_attention</text>
<line x1="146.125" y1="216" x2="146.125" y2="227" stroke="var(--tf-diagram-edge)" stroke-width="2.1" stroke-linecap="round" marker-end="url(#dg-arrow)"/>
<rect x="12" y="227" width="268.25" height="34" rx="4" fill="var(--tf-diagram-wash-4)" stroke="var(--tf-chart-s4)" stroke-width="1"/>
<rect x="12" y="227" width="3.5" height="34" rx="1.75" fill="var(--tf-chart-s4)"/>
<text x="27" y="241.0" class="dg-label" fill="var(--tf-diagram-ink)">Gated attention layer</text>
<text x="27" y="256.0" class="dg-op" fill="var(--tf-chart-s4)">full_attention</text>
<rect x="0" y="82" width="292.25" height="189" rx="6" fill="none" stroke="var(--tf-diagram-rule)" stroke-width="1" stroke-dasharray="5 3"/>
<text x="302.25" y="180.5" class="dg-mult" text-anchor="start" fill="var(--tf-diagram-ink)">× 16</text>
<line x1="146.125" y1="271" x2="146.125" y2="289" stroke="var(--tf-diagram-edge)" stroke-width="2.1" stroke-linecap="round" marker-end="url(#dg-arrow)"/>
<rect x="0" y="289" width="292.25" height="40" rx="4" fill="var(--tf-diagram-wash-3)" stroke="var(--tf-chart-s3)" stroke-width="1"/>
<rect x="0" y="289" width="3.5" height="40" rx="1.75" fill="var(--tf-chart-s3)"/>
<text x="15" y="306.0" class="dg-label" fill="var(--tf-diagram-ink)">Fused add + RMSNorm</text>
<text x="15" y="321.0" class="dg-op" fill="var(--tf-chart-s3)">h = rmsnorm(residual + x) * (1 + w)</text>
<line x1="146.125" y1="329" x2="146.125" y2="347" stroke="var(--tf-diagram-edge)" stroke-width="2.1" stroke-linecap="round" marker-end="url(#dg-arrow)"/>
<rect x="0" y="347" width="292.25" height="40" rx="4" fill="var(--tf-diagram-wash-1)" stroke="var(--tf-chart-s1)" stroke-width="1"/>
<rect x="0" y="347" width="3.5" height="40" rx="1.75" fill="var(--tf-chart-s1)"/>
<text x="15" y="364.0" class="dg-label" fill="var(--tf-diagram-ink)">LM head</text>
<text x="15" y="379.0" class="dg-op" fill="var(--tf-chart-s1)">logits = h · W_head → fp32</text>
<text x="146.125" y="403" class="dg-note" text-anchor="middle" fill="var(--tf-diagram-ink)">logits of the last token</text>
<text x="350.25" y="11" class="dg-head" text-anchor="start" fill="var(--tf-diagram-ink)">Inside one layer</text>
<rect x="380.25" y="46" width="407.25" height="40" rx="4" fill="var(--tf-diagram-wash-3)" stroke="var(--tf-chart-s3)" stroke-width="1"/>
<rect x="380.25" y="46" width="3.5" height="40" rx="1.75" fill="var(--tf-chart-s3)"/>
<text x="395.25" y="63.0" class="dg-label" fill="var(--tf-diagram-ink)">Fused add + RMSNorm</text>
<text x="395.25" y="78.0" class="dg-op" fill="var(--tf-chart-s3)">residual += x · h = rmsnorm(residual) * (1 + w)</text>
<line x1="583.875" y1="86" x2="583.875" y2="109" stroke="var(--tf-diagram-edge)" stroke-width="2.1" stroke-linecap="round" marker-end="url(#dg-arrow)"/>
<rect x="380.25" y="112" width="407.25" height="40" rx="4" fill="var(--tf-diagram-wash-2)" stroke="var(--tf-chart-s2)" stroke-width="1"/>
<rect x="380.25" y="112" width="3.5" height="40" rx="1.75" fill="var(--tf-chart-s2)"/>
<text x="395.25" y="129.0" class="dg-label" fill="var(--tf-diagram-ink)">Token mixer</text>
<text x="395.25" y="144.0" class="dg-op" fill="var(--tf-chart-s2)">Gated DeltaNet (Fig. 3) or gated attention (Fig. 2)</text>
<line x1="583.875" y1="152" x2="583.875" y2="175" stroke="var(--tf-diagram-edge)" stroke-width="2.1" stroke-linecap="round" marker-end="url(#dg-arrow)"/>
<rect x="380.25" y="178" width="407.25" height="40" rx="4" fill="var(--tf-diagram-wash-3)" stroke="var(--tf-chart-s3)" stroke-width="1"/>
<rect x="380.25" y="178" width="3.5" height="40" rx="1.75" fill="var(--tf-chart-s3)"/>
<text x="395.25" y="195.0" class="dg-label" fill="var(--tf-diagram-ink)">Fused add + RMSNorm</text>
<text x="395.25" y="210.0" class="dg-op" fill="var(--tf-chart-s3)">residual += mixer_out · h = rmsnorm(residual) * (1 + w)</text>
<line x1="583.875" y1="218" x2="583.875" y2="241" stroke="var(--tf-diagram-edge)" stroke-width="2.1" stroke-linecap="round" marker-end="url(#dg-arrow)"/>
<rect x="380.25" y="244" width="407.25" height="42" rx="4" fill="var(--tf-diagram-wash-1)" stroke="var(--tf-chart-s1)" stroke-width="1"/>
<rect x="380.25" y="244" width="3.5" height="42" rx="1.75" fill="var(--tf-chart-s1)"/>
<text x="395.25" y="262.0" class="dg-label" fill="var(--tf-diagram-ink)">SwiGLU MLP</text>
<text x="395.25" y="277.0" class="dg-op" fill="var(--tf-chart-s1)">h = silu(h · W_gate) * (h · W_up) · out = h · W_down</text>
<path d="M362.25 38 V198.0" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"/>
<path d="M362.25 66.0 H376.25" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#dg-arrow)"/>
<path d="M362.25 198.0 H376.25" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#dg-arrow)"/>
<text x="380.25" y="306" class="dg-note" text-anchor="start" fill="var(--tf-diagram-ink)">x to the layer above; the line on the left is the residual, carried in and out</text>
</svg>
<figcaption>The stack. Three Gated DeltaNet layers to every gated attention layer, repeated 16 times. Inside a layer the residual is carried forward and each normalisation adds into it, so a layer ends without a separate add. <a href="https://github.com/tile-ai/TileOPs/blob/main/src/tileops/models/_components/hybrid_decoder.py"><code>hybrid_decoder.py</code></a></figcaption>
</figure>

### The gated attention layer

16 of the layers mix this way. A single product yields q, k, v and an output gate at once — the gate's rows sit in the second half of each head's `q_proj` in the checkpoint, so they ride along at no extra cost.

<figure class="diagram">
<svg viewBox="0 0 744 883" width="744" height="883" role="img" aria-label="Gated attention layer as a dataflow: one projection splitting into q, k, v and a gate; q and k normalised and rotated in one fused kernel; k and v written to the paged cache the attention reads; the attention output multiplied by the sigmoid of the gate; and a projection back" xmlns="http://www.w3.org/2000/svg">
<defs><marker id="fl-arrow" viewBox="0 0 12 12" refX="9.6" refY="6" markerWidth="4.4" markerHeight="4.4" orient="auto" markerUnits="strokeWidth"><path d="M1 1.2 L10.6 6 L1 10.8 Q3.7 6 1 1.2 Z" fill="var(--tf-diagram-edge)"/></marker></defs>
<text x="0" y="14" class="dg-head" text-anchor="start" fill="var(--tf-diagram-ink)">GATED ATTENTION LAYER · 16 OF THE 64</text>
<text x="0" y="36" class="dg-edge" text-anchor="start" fill="var(--tf-diagram-ink)">x  [T, 5,120] bf16</text>
<rect x="0" y="48" width="470" height="68" rx="6" fill="var(--tf-diagram-wash-1)" stroke="var(--tf-chart-s1)" stroke-width="1.4"/>
<rect x="0" y="48" width="4.5" height="68" rx="2.25" fill="var(--tf-chart-s1)"/>
<text x="20" y="72" class="dg-label" fill="var(--tf-diagram-ink)">Project</text>
<text x="450" y="72" class="dg-op" text-anchor="end" fill="var(--tf-chart-s1)">GEMMFwdOp</text>
<text x="20" y="98" class="dg-math" fill="var(--tf-diagram-ink)">qkvg = x · W_qkvg                   W: [5120, 14336]</text>
<path d="M131.60000000000002 116 L131.60000000000002 164" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
<path d="M58 164 H520" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
<path d="M131.60000000000002 164 L131.60000000000002 164" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
<path d="M58 164 V178" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
<rect x="63" y="165" width="58.4" height="15" rx="3" fill="var(--tf-diagram-fill)" opacity="0.95"/>
<text x="67" y="176" class="dg-edge" fill="var(--tf-diagram-ink)">q  6,144</text>
<path d="M208 164 V178" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
<rect x="213" y="182" width="58.4" height="15" rx="3" fill="var(--tf-diagram-fill)" opacity="0.95"/>
<text x="217" y="193" class="dg-edge" fill="var(--tf-diagram-ink)">k  1,024</text>
<path d="M486 164 V178" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
<rect x="491" y="199" width="58.4" height="15" rx="3" fill="var(--tf-diagram-fill)" opacity="0.95"/>
<text x="495" y="210" class="dg-edge" fill="var(--tf-diagram-ink)">v  1,024</text>
<path d="M520 164 V178" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
<rect x="525" y="216" width="77.3" height="15" rx="3" fill="var(--tf-diagram-fill)" opacity="0.95"/>
<text x="529" y="227" class="dg-edge" fill="var(--tf-diagram-ink)">gate  6,144</text>
<rect x="0" y="224" width="469.20000000000005" height="112" rx="6" fill="var(--tf-diagram-wash-3)" stroke="var(--tf-chart-s3)" stroke-width="1.4"/>
<rect x="0" y="224" width="4.5" height="112" rx="2.25" fill="var(--tf-chart-s3)"/>
<text x="20" y="248" class="dg-label" fill="var(--tf-diagram-ink)">Norm and rotate q, k</text>
<text x="449.20000000000005" y="248" class="dg-op" text-anchor="end" fill="var(--tf-chart-s3)">FusedQKNormRoPEFwdOp</text>
<text x="20" y="274" class="dg-math" fill="var(--tf-diagram-ink)">q = mrope(rmsnorm(q) * (1 + w_q), pos)</text>
<text x="20" y="295" class="dg-math" fill="var(--tf-diagram-ink)">k = mrope(rmsnorm(k) * (1 + w_k), pos)    dims 0:64 of 256</text>
<text x="20" y="322" class="dg-fused" fill="var(--tf-chart-s3)">fused: rmsnorm q, k · mrope · written in place</text>
<path d="M58 178 L58 224" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<path d="M208 178 L208 224" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="196" y="390" width="300.2" height="68" rx="6" fill="var(--tf-diagram-wash-2)" stroke="var(--tf-chart-s2)" stroke-width="1.4"/>
<rect x="196" y="390" width="4.5" height="68" rx="2.25" fill="var(--tf-chart-s2)"/>
<text x="216" y="414" class="dg-label" fill="var(--tf-diagram-ink)">Write k, v</text>
<text x="476.2" y="414" class="dg-op" text-anchor="end" fill="var(--tf-chart-s2)">PagedKVCacheWriteFwdOp</text>
<text x="216" y="440" class="dg-math" fill="var(--tf-diagram-ink)">cache.k[slot], cache.v[slot] = k, v</text>
<path d="M243.98400000000004 336 L243.98400000000004 390" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="247.98400000000004" y="356.0" width="14.3" height="15" rx="3" fill="var(--tf-diagram-fill)" opacity="0.95"/>
<text x="251.98400000000004" y="367.0" class="dg-edge" fill="var(--tf-diagram-ink)">k</text>
<path d="M486 178 V364 H456.2 V390" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="0" y="512" width="461.8" height="89" rx="6" fill="var(--tf-diagram-wash-2)" stroke="var(--tf-chart-s2)" stroke-width="1.4"/>
<rect x="0" y="512" width="4.5" height="89" rx="2.25" fill="var(--tf-chart-s2)"/>
<text x="20" y="536" class="dg-label" fill="var(--tf-diagram-ink)">Causal grouped-query attention</text>
<text x="441.8" y="536" class="dg-op" text-anchor="end" fill="var(--tf-chart-s2)">GQAPagedFwdOp</text>
<text x="20" y="562" class="dg-math" fill="var(--tf-diagram-ink)">o = softmax(q · cache.k.T * 256**-0.5 + causal) · cache.v</text>
<text x="20" y="583" class="dg-math" fill="var(--tf-diagram-ink)">24 query heads over 4 kv heads, pages of 64 rows</text>
<path d="M56.304 336 V364 H58 V512" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="66" y="351" width="83.6" height="15" rx="3" fill="var(--tf-diagram-fill)" opacity="0.95"/>
<text x="70" y="362" class="dg-edge" fill="var(--tf-diagram-ink)">q  [24, 256]</text>
<rect x="556" y="384" width="188" height="54" rx="7" fill="none" stroke="var(--tf-diagram-rule)" stroke-width="1.6" stroke-dasharray="6 4"/>
<text x="650.0" y="406" class="dg-label" text-anchor="middle" fill="var(--tf-diagram-ink)">KV cache</text>
<text x="650.0" y="423" class="dg-edge" text-anchor="middle" fill="var(--tf-diagram-ink)">bf16 [pages, 64, 4, 256]</text>
<path d="M496.2 424.0 L556 411.0" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<path d="M650.0 438 H507.8 V560.95 H461.8" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" stroke-dasharray="5 4" marker-end="url(#fl-arrow)"/>
<rect x="0" y="655" width="476.6" height="68" rx="6" fill="var(--tf-diagram-wash-4)" stroke="var(--tf-chart-s4)" stroke-width="1.4"/>
<rect x="0" y="655" width="4.5" height="68" rx="2.25" fill="var(--tf-chart-s4)"/>
<text x="20" y="679" class="dg-label" fill="var(--tf-diagram-ink)">Gate the output</text>
<text x="456.6" y="679" class="dg-op" text-anchor="end" fill="var(--tf-chart-s4)">SigmoidFwdOp, MulFwdOp</text>
<text x="20" y="705" class="dg-math" fill="var(--tf-diagram-ink)">o = o * sigmoid(gate)                elementwise, 6144 wide</text>
<path d="M138.54 601 L138.54 655" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="142.54" y="621.0" width="89.89999999999999" height="15" rx="3" fill="var(--tf-diagram-fill)" opacity="0.95"/>
<text x="146.54" y="632.0" class="dg-edge" fill="var(--tf-diagram-ink)">o  [T, 6,144]</text>
<path d="M520 178 V627 H416.6 V655" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="0" y="777" width="470" height="68" rx="6" fill="var(--tf-diagram-wash-1)" stroke="var(--tf-chart-s1)" stroke-width="1.4"/>
<rect x="0" y="777" width="4.5" height="68" rx="2.25" fill="var(--tf-chart-s1)"/>
<text x="20" y="801" class="dg-label" fill="var(--tf-diagram-ink)">Project back</text>
<text x="450" y="801" class="dg-op" text-anchor="end" fill="var(--tf-chart-s1)">GEMMFwdOp</text>
<text x="20" y="827" class="dg-math" fill="var(--tf-diagram-ink)">out = o · W_o                        W: [6144, 5120]</text>
<path d="M142.98 723 L142.98 777" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<text x="0" y="871" class="dg-edge" text-anchor="start" fill="var(--tf-diagram-ink)">out  [T, 5,120] bf16 → the layer's second add-and-norm</text>
</svg>
<figcaption>A gated attention layer. Shapes are for one token, `T` the tokens in the call; `·` is a matrix product and `*` is elementwise. <a href="https://github.com/tile-ai/TileOPs/blob/main/src/tileops/models/_components/gated_attention.py"><code>gated_attention.py</code></a></figcaption>
</figure>

### The Gated DeltaNet layer

The other 48. In place of a cache that grows with the sequence it keeps a recurrent state of fixed size, so what a token costs here does not depend on how far into the sequence it arrives.

<figure class="diagram">
<svg viewBox="0 0 744 859" width="744" height="859" role="img" aria-label="Gated DeltaNet layer as a dataflow: one projection splitting into the convolution input and the gates b, a and z; a causal depthwise convolution advancing a convolution state; the gated delta rule over a fixed-size recurrent state; a gated RMSNorm; and a projection back" xmlns="http://www.w3.org/2000/svg">
<defs><marker id="fl-arrow" viewBox="0 0 12 12" refX="9.6" refY="6" markerWidth="4.4" markerHeight="4.4" orient="auto" markerUnits="strokeWidth"><path d="M1 1.2 L10.6 6 L1 10.8 Q3.7 6 1 1.2 Z" fill="var(--tf-diagram-edge)"/></marker></defs>
<text x="0" y="14" class="dg-head" text-anchor="start" fill="var(--tf-diagram-ink)">GATED DELTANET LAYER · 48 OF THE 64</text>
<text x="0" y="36" class="dg-edge" text-anchor="start" fill="var(--tf-diagram-ink)">x  [T, 5,120] bf16</text>
<rect x="0" y="48" width="470" height="68" rx="6" fill="var(--tf-diagram-wash-1)" stroke="var(--tf-chart-s1)" stroke-width="1.4"/>
<rect x="0" y="48" width="4.5" height="68" rx="2.25" fill="var(--tf-chart-s1)"/>
<text x="20" y="72" class="dg-label" fill="var(--tf-diagram-ink)">Project</text>
<text x="450" y="72" class="dg-op" text-anchor="end" fill="var(--tf-chart-s1)">GEMMFwdOp</text>
<text x="20" y="98" class="dg-math" fill="var(--tf-diagram-ink)">proj = x · W_in                     W: [5120, 16480]</text>
<path d="M131.60000000000002 116 L131.60000000000002 164" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
<path d="M58 164 H546" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
<path d="M131.60000000000002 164 L131.60000000000002 164" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
<path d="M58 164 V178" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
<rect x="63" y="165" width="102.5" height="15" rx="3" fill="var(--tf-diagram-fill)" opacity="0.95"/>
<text x="67" y="176" class="dg-edge" fill="var(--tf-diagram-ink)">conv in  10,240</text>
<path d="M494 164 V178" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
<rect x="499" y="182" width="58.4" height="15" rx="3" fill="var(--tf-diagram-fill)" opacity="0.95"/>
<text x="503" y="193" class="dg-edge" fill="var(--tf-diagram-ink)">z  6,144</text>
<path d="M520 164 V178" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
<rect x="525" y="199" width="39.5" height="15" rx="3" fill="var(--tf-diagram-fill)" opacity="0.95"/>
<text x="529" y="210" class="dg-edge" fill="var(--tf-diagram-ink)">b  48</text>
<path d="M546 164 V178" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
<rect x="551" y="216" width="39.5" height="15" rx="3" fill="var(--tf-diagram-fill)" opacity="0.95"/>
<text x="555" y="227" class="dg-edge" fill="var(--tf-diagram-ink)">a  48</text>
<rect x="0" y="230" width="461.8" height="91" rx="6" fill="var(--tf-diagram-wash-2)" stroke="var(--tf-chart-s2)" stroke-width="1.4"/>
<rect x="0" y="230" width="4.5" height="91" rx="2.25" fill="var(--tf-chart-s2)"/>
<text x="20" y="254" class="dg-label" fill="var(--tf-diagram-ink)">Causal depthwise convolution</text>
<text x="441.8" y="254" class="dg-op" text-anchor="end" fill="var(--tf-chart-s2)">CausalConv1dFwdOp</text>
<text x="20" y="280" class="dg-math" fill="var(--tf-diagram-ink)">conv_in = silu(conv1d(conv_in, w, conv_state))    width 4</text>
<text x="20" y="307" class="dg-fused" fill="var(--tf-chart-s2)">fused: conv · silu · conv state advanced</text>
<path d="M58 178 L58 230" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="0" y="379" width="470" height="175" rx="6" fill="var(--tf-diagram-wash-2)" stroke="var(--tf-chart-s2)" stroke-width="1.4"/>
<rect x="0" y="379" width="4.5" height="175" rx="2.25" fill="var(--tf-chart-s2)"/>
<text x="20" y="403" class="dg-label" fill="var(--tf-diagram-ink)">Gated delta rule</text>
<text x="450" y="403" class="dg-op" text-anchor="end" fill="var(--tf-chart-s2)">GDNFwdOp</text>
<text x="20" y="429" class="dg-math" fill="var(--tf-diagram-ink)">beta  = sigmoid(b)</text>
<text x="20" y="450" class="dg-math" fill="var(--tf-diagram-ink)">alpha = exp(-exp(A_log) * softplus(a + dt_bias))</text>
<text x="20" y="471" class="dg-math" fill="var(--tf-diagram-ink)">S     = alpha * S * (I - beta * outer(k,k))</text>
<text x="20" y="492" class="dg-math" fill="var(--tf-diagram-ink)">              + beta * outer(v,k)</text>
<text x="20" y="513" class="dg-math" fill="var(--tf-diagram-ink)">o     = S · q * 128**-0.5</text>
<text x="20" y="540" class="dg-fused" fill="var(--tf-chart-s2)">fused: l2norm q,k · sigmoid b · decay · delta rule · state</text>
<path d="M64.652 321 L64.652 379" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="68.652" y="343.0" width="178.1" height="15" rx="3" fill="var(--tf-diagram-fill)" opacity="0.95"/>
<text x="72.652" y="354.0" class="dg-edge" fill="var(--tf-diagram-ink)">q 2,048 · k 2,048 · v 6,144</text>
<path d="M520 178 V353 H320 V379" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<path d="M546 178 V353 H390 V379" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="578" y="409" width="166" height="54" rx="7" fill="none" stroke="var(--tf-diagram-rule)" stroke-width="1.6" stroke-dasharray="6 4"/>
<text x="661.0" y="431" class="dg-label" text-anchor="middle" fill="var(--tf-diagram-ink)">Recurrent state</text>
<text x="661.0" y="448" class="dg-edge" text-anchor="middle" fill="var(--tf-diagram-ink)">fp32 [48, 128, 128]</text>
<path d="M470 449.0 L578 436.0" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="0" y="608" width="491.40000000000003" height="91" rx="6" fill="var(--tf-diagram-wash-3)" stroke="var(--tf-chart-s3)" stroke-width="1.4"/>
<rect x="0" y="608" width="4.5" height="91" rx="2.25" fill="var(--tf-chart-s3)"/>
<text x="20" y="632" class="dg-label" fill="var(--tf-diagram-ink)">Gated RMSNorm</text>
<text x="471.40000000000003" y="632" class="dg-op" text-anchor="end" fill="var(--tf-chart-s3)">RMSNormGatedFwdOp</text>
<text x="20" y="658" class="dg-math" fill="var(--tf-diagram-ink)">o = rmsnorm(o) * silu(z)             per value head, 128 wide</text>
<text x="20" y="685" class="dg-fused" fill="var(--tf-chart-s3)">fused: rmsnorm · silu gate · norm before gate</text>
<path d="M131.60000000000002 554 L131.60000000000002 608" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="135.60000000000002" y="574.0" width="89.89999999999999" height="15" rx="3" fill="var(--tf-diagram-fill)" opacity="0.95"/>
<text x="139.60000000000002" y="585.0" class="dg-edge" fill="var(--tf-diagram-ink)">o  [T, 6,144]</text>
<path d="M494 178 V580 H431.40000000000003 V608" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="0" y="753" width="470" height="68" rx="6" fill="var(--tf-diagram-wash-1)" stroke="var(--tf-chart-s1)" stroke-width="1.4"/>
<rect x="0" y="753" width="4.5" height="68" rx="2.25" fill="var(--tf-chart-s1)"/>
<text x="20" y="777" class="dg-label" fill="var(--tf-diagram-ink)">Project back</text>
<text x="450" y="777" class="dg-op" text-anchor="end" fill="var(--tf-chart-s1)">GEMMFwdOp</text>
<text x="20" y="803" class="dg-math" fill="var(--tf-diagram-ink)">out = o · W_out                      W: [6144, 5120]</text>
<path d="M137.592 699 L137.592 753" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<text x="0" y="847" class="dg-edge" text-anchor="start" fill="var(--tf-diagram-ink)">out  [T, 5,120] bf16 → the layer's second add-and-norm</text>
</svg>
<figcaption>A Gated DeltaNet layer. `S` is the recurrent state, one 128×128 matrix per value head; `·` is a matrix product and `*` is elementwise. The decay, the gates, the L2 normalisation of q and k and the state write all happen inside the one kernel. <a href="https://github.com/tile-ai/TileOPs/blob/main/src/tileops/models/_components/gated_delta_net.py"><code>gated_delta_net.py</code></a></figcaption>
</figure>

Qwen3.6-27B and Qwen3.5-27B carry the same configuration down to the field — the layer count, the order the two kinds alternate in, the head counts and the widths — so these figures describe all three checkpoints equally.

## Performance

<!-- serving-results -->
