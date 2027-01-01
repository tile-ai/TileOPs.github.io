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
<svg viewBox="0 0 744 897" width="744" height="897" role="img" aria-label="Gated attention layer as a dataflow: one projection splitting into q, k, v and a gate; q and k normalised and rotated in one fused kernel; k and v written to the paged cache the attention reads; the attention output multiplied by the sigmoid of the gate; and a projection back" xmlns="http://www.w3.org/2000/svg">
<defs><marker id="fl-arrow" viewBox="0 0 12 12" refX="9.6" refY="6" markerWidth="4.4" markerHeight="4.4" orient="auto" markerUnits="strokeWidth"><path d="M1 1.2 L10.6 6 L1 10.8 Q3.7 6 1 1.2 Z" fill="var(--tf-diagram-edge)"/></marker></defs>
<text x="0" y="14" class="dg-head" text-anchor="start" fill="var(--tf-diagram-ink)">GATED ATTENTION LAYER · 16 OF THE 64</text>
<rect x="0" y="62" width="470" height="68" rx="6" fill="var(--tf-diagram-wash-1)" stroke="var(--tf-chart-s1)" stroke-width="1.4"/>
<rect x="0" y="62" width="4.5" height="68" rx="2.25" fill="var(--tf-chart-s1)"/>
<text x="20" y="86" class="dg-label" fill="var(--tf-diagram-ink)">Project</text>
<text x="450" y="86" class="dg-op" text-anchor="end" fill="var(--tf-chart-s1)">GEMMFwdOp</text>
<text x="20" y="112" class="dg-math" fill="var(--tf-diagram-ink)">qkvg = x · W_qkvg                   W: [5120, 14336]</text>
<path d="M131.60000000000002 30 V62" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<text x="141.60000000000002" y="34" class="dg-edge" text-anchor="start" fill="var(--tf-diagram-ink)">x  [T, 5,120] bf16</text>
<path d="M131.60000000000002 133 L131.60000000000002 178" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
<path d="M58 178 H520" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
<path d="M131.60000000000002 178 L131.60000000000002 178" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
<path d="M58 178 V192" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
<rect x="63" y="179" width="58.4" height="15" rx="3" fill="var(--tf-diagram-fill)" opacity="0.95"/>
<text x="67" y="190" class="dg-edge" fill="var(--tf-diagram-ink)">q  6,144</text>
<path d="M208 178 V192" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
<rect x="213" y="196" width="58.4" height="15" rx="3" fill="var(--tf-diagram-fill)" opacity="0.95"/>
<text x="217" y="207" class="dg-edge" fill="var(--tf-diagram-ink)">k  1,024</text>
<path d="M486 178 V192" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
<rect x="491" y="213" width="58.4" height="15" rx="3" fill="var(--tf-diagram-fill)" opacity="0.95"/>
<text x="495" y="224" class="dg-edge" fill="var(--tf-diagram-ink)">v  1,024</text>
<path d="M520 178 V192" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
<rect x="525" y="230" width="77.3" height="15" rx="3" fill="var(--tf-diagram-fill)" opacity="0.95"/>
<text x="529" y="241" class="dg-edge" fill="var(--tf-diagram-ink)">gate  6,144</text>
<rect x="0" y="238" width="469.20000000000005" height="112" rx="6" fill="var(--tf-diagram-wash-3)" stroke="var(--tf-chart-s3)" stroke-width="1.4"/>
<rect x="0" y="238" width="4.5" height="112" rx="2.25" fill="var(--tf-chart-s3)"/>
<text x="20" y="262" class="dg-label" fill="var(--tf-diagram-ink)">Norm and rotate q, k</text>
<text x="449.20000000000005" y="262" class="dg-op" text-anchor="end" fill="var(--tf-chart-s3)">FusedQKNormRoPEFwdOp</text>
<text x="20" y="288" class="dg-math" fill="var(--tf-diagram-ink)">q = mrope(rmsnorm(q) * (1 + w_q), pos)</text>
<text x="20" y="309" class="dg-math" fill="var(--tf-diagram-ink)">k = mrope(rmsnorm(k) * (1 + w_k), pos)    dims 0:64 of 256</text>
<text x="20" y="336" class="dg-fused" fill="var(--tf-chart-s3)">fused: rmsnorm q, k · mrope · written in place</text>
<path d="M58 195 L58 238" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<path d="M208 195 L208 238" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="196" y="404" width="300.2" height="68" rx="6" fill="var(--tf-diagram-wash-2)" stroke="var(--tf-chart-s2)" stroke-width="1.4"/>
<rect x="196" y="404" width="4.5" height="68" rx="2.25" fill="var(--tf-chart-s2)"/>
<text x="216" y="428" class="dg-label" fill="var(--tf-diagram-ink)">Write k, v</text>
<text x="476.2" y="428" class="dg-op" text-anchor="end" fill="var(--tf-chart-s2)">PagedKVCacheWriteFwdOp</text>
<text x="216" y="454" class="dg-math" fill="var(--tf-diagram-ink)">cache.k[slot], cache.v[slot] = k, v</text>
<path d="M243.98400000000004 353 L243.98400000000004 404" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="247.98400000000004" y="371.5" width="14.3" height="15" rx="3" fill="var(--tf-diagram-fill)" opacity="0.95"/>
<text x="251.98400000000004" y="382.5" class="dg-edge" fill="var(--tf-diagram-ink)">k</text>
<path d="M486 195 V378 H456.2 V404" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="0" y="526" width="461.8" height="89" rx="6" fill="var(--tf-diagram-wash-2)" stroke="var(--tf-chart-s2)" stroke-width="1.4"/>
<rect x="0" y="526" width="4.5" height="89" rx="2.25" fill="var(--tf-chart-s2)"/>
<text x="20" y="550" class="dg-label" fill="var(--tf-diagram-ink)">Causal grouped-query attention</text>
<text x="441.8" y="550" class="dg-op" text-anchor="end" fill="var(--tf-chart-s2)">GQAPagedFwdOp</text>
<text x="20" y="576" class="dg-math" fill="var(--tf-diagram-ink)">o = softmax(q · cache.k.T * 256**-0.5 + causal) · cache.v</text>
<text x="20" y="597" class="dg-math" fill="var(--tf-diagram-ink)">24 query heads over 4 kv heads, pages of 64 rows</text>
<path d="M56.304 353 V378 H58 V526" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="66" y="365" width="83.6" height="15" rx="3" fill="var(--tf-diagram-fill)" opacity="0.95"/>
<text x="70" y="376" class="dg-edge" fill="var(--tf-diagram-ink)">q  [24, 256]</text>
<rect x="556" y="411.0" width="188" height="54" rx="7" fill="none" stroke="var(--tf-diagram-rule)" stroke-width="1.6" stroke-dasharray="6 4"/>
<text x="650.0" y="433.0" class="dg-label" text-anchor="middle" fill="var(--tf-diagram-ink)">KV cache</text>
<text x="650.0" y="450.0" class="dg-edge" text-anchor="middle" fill="var(--tf-diagram-ink)">bf16 [pages, 64, 4, 256]</text>
<path d="M499.2 438.0 L556 438.0" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<path d="M647.0 465.0 V650.0 H461.8 V570.5" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" stroke-dasharray="5 4" marker-end="url(#fl-arrow)"/>
<rect x="0" y="669" width="476.6" height="68" rx="6" fill="var(--tf-diagram-wash-4)" stroke="var(--tf-chart-s4)" stroke-width="1.4"/>
<rect x="0" y="669" width="4.5" height="68" rx="2.25" fill="var(--tf-chart-s4)"/>
<text x="20" y="693" class="dg-label" fill="var(--tf-diagram-ink)">Gate the output</text>
<text x="456.6" y="693" class="dg-op" text-anchor="end" fill="var(--tf-chart-s4)">SigmoidFwdOp, MulFwdOp</text>
<text x="20" y="719" class="dg-math" fill="var(--tf-diagram-ink)">o = o * sigmoid(gate)                elementwise, 6144 wide</text>
<path d="M138.54 618 L138.54 669" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="142.54" y="636.5" width="89.89999999999999" height="15" rx="3" fill="var(--tf-diagram-fill)" opacity="0.95"/>
<text x="146.54" y="647.5" class="dg-edge" fill="var(--tf-diagram-ink)">o  [T, 6,144]</text>
<path d="M520 195 V641 H416.6 V669" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="0" y="791" width="470" height="68" rx="6" fill="var(--tf-diagram-wash-1)" stroke="var(--tf-chart-s1)" stroke-width="1.4"/>
<rect x="0" y="791" width="4.5" height="68" rx="2.25" fill="var(--tf-chart-s1)"/>
<text x="20" y="815" class="dg-label" fill="var(--tf-diagram-ink)">Project back</text>
<text x="450" y="815" class="dg-op" text-anchor="end" fill="var(--tf-chart-s1)">GEMMFwdOp</text>
<text x="20" y="841" class="dg-math" fill="var(--tf-diagram-ink)">out = o · W_o                        W: [6144, 5120]</text>
<path d="M142.98 740 L142.98 791" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<text x="0" y="885" class="dg-edge" text-anchor="start" fill="var(--tf-diagram-ink)">out  [T, 5,120] bf16 → the layer's second add-and-norm</text>
</svg>
<figcaption>A gated attention layer. Shapes are for one token, `T` the tokens in the call; `·` is a matrix product and `*` is elementwise. <a href="https://github.com/tile-ai/TileOPs/blob/main/src/tileops/models/_components/gated_attention.py"><code>gated_attention.py</code></a></figcaption>
</figure>

Written out, with $M$ the causal mask and $\odot$ elementwise:

$$
o \;=\; \operatorname{softmax}\!\left(\frac{q\,K^{\top}}{\sqrt{256}} + M\right) V
\;\odot\; \sigma(g)
$$

### The Gated DeltaNet layer

The other 48. In place of a cache that grows with the sequence it keeps a recurrent state of fixed size, so what a token costs here does not depend on how far into the sequence it arrives.

<figure class="diagram">
<svg viewBox="0 0 744 873" width="744" height="873" role="img" aria-label="Gated DeltaNet layer as a dataflow: one projection splitting into the convolution input and the gates b, a and z; a causal depthwise convolution advancing a convolution state; the gated delta rule over a fixed-size recurrent state; a gated RMSNorm; and a projection back" xmlns="http://www.w3.org/2000/svg">
<defs><marker id="fl-arrow" viewBox="0 0 12 12" refX="9.6" refY="6" markerWidth="4.4" markerHeight="4.4" orient="auto" markerUnits="strokeWidth"><path d="M1 1.2 L10.6 6 L1 10.8 Q3.7 6 1 1.2 Z" fill="var(--tf-diagram-edge)"/></marker></defs>
<text x="0" y="14" class="dg-head" text-anchor="start" fill="var(--tf-diagram-ink)">GATED DELTANET LAYER · 48 OF THE 64</text>
<rect x="0" y="62" width="470" height="68" rx="6" fill="var(--tf-diagram-wash-1)" stroke="var(--tf-chart-s1)" stroke-width="1.4"/>
<rect x="0" y="62" width="4.5" height="68" rx="2.25" fill="var(--tf-chart-s1)"/>
<text x="20" y="86" class="dg-label" fill="var(--tf-diagram-ink)">Project</text>
<text x="450" y="86" class="dg-op" text-anchor="end" fill="var(--tf-chart-s1)">GEMMFwdOp</text>
<text x="20" y="112" class="dg-math" fill="var(--tf-diagram-ink)">proj = x · W_in                     W: [5120, 16480]</text>
<path d="M131.60000000000002 30 V62" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<text x="141.60000000000002" y="34" class="dg-edge" text-anchor="start" fill="var(--tf-diagram-ink)">x  [T, 5,120] bf16</text>
<path d="M131.60000000000002 133 L131.60000000000002 178" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
<path d="M58 178 H546" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
<path d="M131.60000000000002 178 L131.60000000000002 178" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
<path d="M58 178 V192" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
<rect x="63" y="179" width="102.5" height="15" rx="3" fill="var(--tf-diagram-fill)" opacity="0.95"/>
<text x="67" y="190" class="dg-edge" fill="var(--tf-diagram-ink)">conv in  10,240</text>
<path d="M494 178 V192" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
<rect x="499" y="196" width="58.4" height="15" rx="3" fill="var(--tf-diagram-fill)" opacity="0.95"/>
<text x="503" y="207" class="dg-edge" fill="var(--tf-diagram-ink)">z  6,144</text>
<path d="M520 178 V192" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
<rect x="525" y="213" width="39.5" height="15" rx="3" fill="var(--tf-diagram-fill)" opacity="0.95"/>
<text x="529" y="224" class="dg-edge" fill="var(--tf-diagram-ink)">b  48</text>
<path d="M546 178 V192" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
<rect x="551" y="230" width="39.5" height="15" rx="3" fill="var(--tf-diagram-fill)" opacity="0.95"/>
<text x="555" y="241" class="dg-edge" fill="var(--tf-diagram-ink)">a  48</text>
<rect x="0" y="244" width="461.8" height="91" rx="6" fill="var(--tf-diagram-wash-2)" stroke="var(--tf-chart-s2)" stroke-width="1.4"/>
<rect x="0" y="244" width="4.5" height="91" rx="2.25" fill="var(--tf-chart-s2)"/>
<text x="20" y="268" class="dg-label" fill="var(--tf-diagram-ink)">Causal depthwise convolution</text>
<text x="441.8" y="268" class="dg-op" text-anchor="end" fill="var(--tf-chart-s2)">CausalConv1dFwdOp</text>
<text x="20" y="294" class="dg-math" fill="var(--tf-diagram-ink)">conv_in = silu(conv1d(conv_in, w, conv_state))    width 4</text>
<text x="20" y="321" class="dg-fused" fill="var(--tf-chart-s2)">fused: conv · silu · conv state advanced</text>
<path d="M58 195 L58 244" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="0" y="393" width="470" height="175" rx="6" fill="var(--tf-diagram-wash-2)" stroke="var(--tf-chart-s2)" stroke-width="1.4"/>
<rect x="0" y="393" width="4.5" height="175" rx="2.25" fill="var(--tf-chart-s2)"/>
<text x="20" y="417" class="dg-label" fill="var(--tf-diagram-ink)">Gated delta rule</text>
<text x="450" y="417" class="dg-op" text-anchor="end" fill="var(--tf-chart-s2)">GDNFwdOp</text>
<text x="20" y="443" class="dg-math" fill="var(--tf-diagram-ink)">beta  = sigmoid(b)</text>
<text x="20" y="464" class="dg-math" fill="var(--tf-diagram-ink)">alpha = exp(-exp(A_log) * softplus(a + dt_bias))</text>
<text x="20" y="485" class="dg-math" fill="var(--tf-diagram-ink)">S     = alpha * S * (I - beta * outer(k,k))</text>
<text x="20" y="506" class="dg-math" fill="var(--tf-diagram-ink)">              + beta * outer(v,k)</text>
<text x="20" y="527" class="dg-math" fill="var(--tf-diagram-ink)">o     = S · q * 128**-0.5</text>
<text x="20" y="554" class="dg-fused" fill="var(--tf-chart-s2)">fused: l2norm q,k · sigmoid b · decay · delta rule · state</text>
<path d="M64.652 338 L64.652 393" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="68.652" y="358.5" width="178.1" height="15" rx="3" fill="var(--tf-diagram-fill)" opacity="0.95"/>
<text x="72.652" y="369.5" class="dg-edge" fill="var(--tf-diagram-ink)">q 2,048 · k 2,048 · v 6,144</text>
<path d="M520 195 V367 H320 V393" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<path d="M546 195 V367 H390 V393" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="578" y="423" width="166" height="54" rx="7" fill="none" stroke="var(--tf-diagram-rule)" stroke-width="1.6" stroke-dasharray="6 4"/>
<text x="661.0" y="445" class="dg-label" text-anchor="middle" fill="var(--tf-diagram-ink)">Recurrent state</text>
<text x="661.0" y="462" class="dg-edge" text-anchor="middle" fill="var(--tf-diagram-ink)">fp32 [48, 128, 128]</text>
<path d="M473 463.0 L578 450.0" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="0" y="622" width="491.40000000000003" height="91" rx="6" fill="var(--tf-diagram-wash-3)" stroke="var(--tf-chart-s3)" stroke-width="1.4"/>
<rect x="0" y="622" width="4.5" height="91" rx="2.25" fill="var(--tf-chart-s3)"/>
<text x="20" y="646" class="dg-label" fill="var(--tf-diagram-ink)">Gated RMSNorm</text>
<text x="471.40000000000003" y="646" class="dg-op" text-anchor="end" fill="var(--tf-chart-s3)">RMSNormGatedFwdOp</text>
<text x="20" y="672" class="dg-math" fill="var(--tf-diagram-ink)">o = rmsnorm(o) * silu(z)             per value head, 128 wide</text>
<text x="20" y="699" class="dg-fused" fill="var(--tf-chart-s3)">fused: rmsnorm · silu gate · norm before gate</text>
<path d="M131.60000000000002 571 L131.60000000000002 622" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="135.60000000000002" y="589.5" width="89.89999999999999" height="15" rx="3" fill="var(--tf-diagram-fill)" opacity="0.95"/>
<text x="139.60000000000002" y="600.5" class="dg-edge" fill="var(--tf-diagram-ink)">o  [T, 6,144]</text>
<path d="M494 195 V594 H431.40000000000003 V622" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="0" y="767" width="470" height="68" rx="6" fill="var(--tf-diagram-wash-1)" stroke="var(--tf-chart-s1)" stroke-width="1.4"/>
<rect x="0" y="767" width="4.5" height="68" rx="2.25" fill="var(--tf-chart-s1)"/>
<text x="20" y="791" class="dg-label" fill="var(--tf-diagram-ink)">Project back</text>
<text x="450" y="791" class="dg-op" text-anchor="end" fill="var(--tf-chart-s1)">GEMMFwdOp</text>
<text x="20" y="817" class="dg-math" fill="var(--tf-diagram-ink)">out = o · W_out                      W: [6144, 5120]</text>
<path d="M137.592 716 L137.592 767" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<text x="0" y="861" class="dg-edge" text-anchor="start" fill="var(--tf-diagram-ink)">out  [T, 5,120] bf16 → the layer's second add-and-norm</text>
</svg>
<figcaption>A Gated DeltaNet layer. `S` is the recurrent state, one 128×128 matrix per value head; `·` is a matrix product and `*` is elementwise. The decay, the gates, the L2 normalisation of q and k and the state write all happen inside the one kernel. <a href="https://github.com/tile-ai/TileOPs/blob/main/src/tileops/models/_components/gated_delta_net.py"><code>gated_delta_net.py</code></a></figcaption>
</figure>

Written out, per value head, with $S_t$ the $128\times128$ state after token $t$:

$$
\beta_t = \sigma(b_t),
\qquad
\alpha_t = \exp\!\bigl(-e^{A_{\log}}\operatorname{softplus}(a_t + \delta)\bigr)
$$

$$
S_t = \alpha_t\, S_{t-1}\bigl(I - \beta_t\, k_t k_t^{\top}\bigr) + \beta_t\, v_t k_t^{\top},
\qquad
o_t = \frac{S_t\, q_t}{\sqrt{128}}
$$

Qwen3.6-27B and Qwen3.5-27B carry the same configuration down to the field — the layer count, the order the two kinds alternate in, the head counts and the widths — so these figures describe all three checkpoints equally.

## Performance

<!-- serving-results -->
