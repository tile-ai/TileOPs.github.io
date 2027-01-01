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
<svg viewBox="0 0 700 703" width="700" height="703" role="img" aria-label="Gated attention layer as a dataflow: one projection splitting into q, k, v and a gate; q and k normalised and rotated in one fused kernel; k and v written to the paged cache the attention reads; the attention output multiplied by the sigmoid of the gate; and a projection back" xmlns="http://www.w3.org/2000/svg">
<defs><marker id="fl-arrow" viewBox="0 0 12 12" refX="9.4" refY="6" markerWidth="4.6" markerHeight="4.6" orient="auto" markerUnits="strokeWidth"><path d="M1 1.2 L10.5 6 L1 10.8 Q3.6 6 1 1.2 Z" fill="var(--tf-diagram-edge)"/></marker></defs>
<text x="0" y="12" class="dg-head" text-anchor="start" fill="var(--tf-diagram-ink)">Gated attention layer · 16 of the 64</text>
<text x="0" y="32" class="dg-edge" text-anchor="start" fill="var(--tf-diagram-ink)">x  [T, 5,120] bf16</text>
<rect x="0" y="46" width="470" height="60" rx="5" fill="var(--tf-diagram-wash-1)" stroke="var(--tf-chart-s1)" stroke-width="1.2"/>
<rect x="0" y="46" width="4" height="60" rx="2" fill="var(--tf-chart-s1)"/>
<text x="18" y="67" class="dg-label" fill="var(--tf-diagram-ink)">Project</text>
<text x="452" y="67" class="dg-op" text-anchor="end" fill="var(--tf-chart-s1)">GEMMFwdOp</text>
<text x="18" y="90" class="dg-math" fill="var(--tf-diagram-ink)">qkvg = x · W_qkvg                  W: [5120, 14336]</text>
<path d="M140 106 V128" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"/>
<path d="M60 128 H494" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"/>
<path d="M60 128 V148" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<text x="68" y="146" class="dg-edge" text-anchor="start" fill="var(--tf-diagram-ink)">q  6,144</text>
<path d="M206 128 V148" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<text x="214" y="146" class="dg-edge" text-anchor="start" fill="var(--tf-diagram-ink)">k  1,024</text>
<path d="M472 128 V148" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<text x="480" y="162" class="dg-edge" text-anchor="start" fill="var(--tf-diagram-ink)">v  1,024</text>
<path d="M494 128 V148" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<text x="502" y="178" class="dg-edge" text-anchor="start" fill="var(--tf-diagram-ink)">gate  6,144</text>
<rect x="0" y="162" width="423.59999999999997" height="100" rx="5" fill="var(--tf-diagram-wash-3)" stroke="var(--tf-chart-s3)" stroke-width="1.2"/>
<rect x="0" y="162" width="4" height="100" rx="2" fill="var(--tf-chart-s3)"/>
<text x="18" y="183" class="dg-label" fill="var(--tf-diagram-ink)">Norm and rotate q, k</text>
<text x="405.59999999999997" y="183" class="dg-op" text-anchor="end" fill="var(--tf-chart-s3)">FusedQKNormRoPEFwdOp</text>
<text x="18" y="206" class="dg-math" fill="var(--tf-diagram-ink)">q = mrope(rmsnorm(q) * (1 + w_q), pos)</text>
<text x="18" y="225" class="dg-math" fill="var(--tf-diagram-ink)">k = mrope(rmsnorm(k) * (1 + w_k), pos)   dims 0:64 of 256</text>
<text x="14" y="249" class="dg-fused" fill="var(--tf-chart-s3)">one kernel: RMSNorm q, k · MRoPE · written in place</text>
<rect x="176" y="302" width="281.5" height="60" rx="5" fill="var(--tf-diagram-wash-2)" stroke="var(--tf-chart-s2)" stroke-width="1.2"/>
<rect x="176" y="302" width="4" height="60" rx="2" fill="var(--tf-chart-s2)"/>
<text x="194" y="323" class="dg-label" fill="var(--tf-diagram-ink)">Write k, v</text>
<text x="439.5" y="323" class="dg-op" text-anchor="end" fill="var(--tf-chart-s2)">PagedKVCacheWriteFwdOp</text>
<text x="194" y="346" class="dg-math" fill="var(--tf-diagram-ink)">cache.k[slot], cache.v[slot] = k, v</text>
<path d="M60 262 V388" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="65" y="284" width="73.19999999999999" height="11" rx="2" fill="var(--tf-diagram-fill)" opacity="0.92"/>
<text x="68" y="292" class="dg-edge" text-anchor="start" fill="var(--tf-diagram-ink)">q  [24, 256]</text>
<path d="M206 262 V302" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="211" y="274" width="11.6" height="11" rx="2" fill="var(--tf-diagram-fill)" opacity="0.92"/>
<text x="214" y="282" class="dg-edge" text-anchor="start" fill="var(--tf-diagram-ink)">k</text>
<path d="M472 148 V286 H300 V302" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<path d="M494 148 V512" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"/>
<rect x="0" y="398" width="423.59999999999997" height="79" rx="5" fill="var(--tf-diagram-wash-2)" stroke="var(--tf-chart-s2)" stroke-width="1.2"/>
<rect x="0" y="398" width="4" height="79" rx="2" fill="var(--tf-chart-s2)"/>
<text x="18" y="419" class="dg-label" fill="var(--tf-diagram-ink)">Causal grouped-query attention</text>
<text x="405.59999999999997" y="419" class="dg-op" text-anchor="end" fill="var(--tf-chart-s2)">GQAPagedFwdOp</text>
<text x="18" y="442" class="dg-math" fill="var(--tf-diagram-ink)">o = softmax(q · cache.k.T * 256**-0.5 + causal) · cache.v</text>
<text x="18" y="461" class="dg-math" fill="var(--tf-diagram-ink)">24 query heads over 4 kv heads, pages of 64 rows</text>
<rect x="518" y="298" width="182" height="48" rx="6" fill="none" stroke="var(--tf-diagram-rule)" stroke-width="1.6" stroke-dasharray="6 4"/>
<text x="609.0" y="314" class="dg-label" text-anchor="middle" fill="var(--tf-diagram-ink)">KV cache</text>
<text x="609.0" y="328" class="dg-edge" text-anchor="middle" fill="var(--tf-diagram-ink)">bf16 [pages, 64, 4, 256]</text>
<path d="M452 322 H518" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<path d="M609.0 350 V429 H423.59999999999997" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" stroke-dasharray="4 3" marker-end="url(#fl-arrow)"/>
<rect x="0" y="513" width="470" height="60" rx="5" fill="var(--tf-diagram-wash-4)" stroke="var(--tf-chart-s4)" stroke-width="1.2"/>
<rect x="0" y="513" width="4" height="60" rx="2" fill="var(--tf-chart-s4)"/>
<text x="18" y="534" class="dg-label" fill="var(--tf-diagram-ink)">Gate the output</text>
<text x="452" y="534" class="dg-op" text-anchor="end" fill="var(--tf-chart-s4)">SigmoidFwdOp, MulFwdOp</text>
<text x="18" y="557" class="dg-math" fill="var(--tf-diagram-ink)">o = o * sigmoid(gate)               elementwise, 6144 wide</text>
<path d="M140 477 V513" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="145" y="491" width="78.8" height="11" rx="2" fill="var(--tf-diagram-fill)" opacity="0.92"/>
<text x="148" y="499" class="dg-edge" text-anchor="start" fill="var(--tf-diagram-ink)">o  [T, 6,144]</text>
<path d="M494 512 V493 H410 V513" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="499" y="484" width="28.4" height="11" rx="2" fill="var(--tf-diagram-fill)" opacity="0.92"/>
<text x="502" y="492" class="dg-edge" text-anchor="start" fill="var(--tf-diagram-ink)">gate</text>
<rect x="0" y="609" width="470" height="60" rx="5" fill="var(--tf-diagram-wash-1)" stroke="var(--tf-chart-s1)" stroke-width="1.2"/>
<rect x="0" y="609" width="4" height="60" rx="2" fill="var(--tf-chart-s1)"/>
<text x="18" y="630" class="dg-label" fill="var(--tf-diagram-ink)">Project back</text>
<text x="452" y="630" class="dg-op" text-anchor="end" fill="var(--tf-chart-s1)">GEMMFwdOp</text>
<text x="18" y="653" class="dg-math" fill="var(--tf-diagram-ink)">out = o · W_o                      W: [6144, 5120]</text>
<path d="M140 573 V609" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<text x="0" y="691" class="dg-edge" text-anchor="start" fill="var(--tf-diagram-ink)">out  [T, 5,120] bf16 → the layer's second add-and-norm</text>
</svg>
<figcaption>A gated attention layer. Shapes are for one token, `T` the tokens in the call; `·` is a matrix product and `*` is elementwise. <a href="https://github.com/tile-ai/TileOPs/blob/main/src/tileops/models/_components/gated_attention.py"><code>gated_attention.py</code></a></figcaption>
</figure>

### The Gated DeltaNet layer

The other 48. In place of a cache that grows with the sequence it keeps a recurrent state of fixed size, so what a token costs here does not depend on how far into the sequence it arrives.

<figure class="diagram">
<svg viewBox="0 0 700 672" width="700" height="672" role="img" aria-label="Gated DeltaNet layer as a dataflow: one projection splitting into the convolution input and the gates b, a and z; a causal depthwise convolution advancing a convolution state; the gated delta rule over a fixed-size recurrent state; a gated RMSNorm; and a projection back" xmlns="http://www.w3.org/2000/svg">
<defs><marker id="fl-arrow" viewBox="0 0 12 12" refX="9.4" refY="6" markerWidth="4.6" markerHeight="4.6" orient="auto" markerUnits="strokeWidth"><path d="M1 1.2 L10.5 6 L1 10.8 Q3.6 6 1 1.2 Z" fill="var(--tf-diagram-edge)"/></marker></defs>
<text x="0" y="12" class="dg-head" text-anchor="start" fill="var(--tf-diagram-ink)">Gated DeltaNet layer · 48 of the 64</text>
<text x="0" y="32" class="dg-edge" text-anchor="start" fill="var(--tf-diagram-ink)">x  [T, 5,120] bf16</text>
<rect x="0" y="46" width="470" height="60" rx="5" fill="var(--tf-diagram-wash-1)" stroke="var(--tf-chart-s1)" stroke-width="1.2"/>
<rect x="0" y="46" width="4" height="60" rx="2" fill="var(--tf-chart-s1)"/>
<text x="18" y="67" class="dg-label" fill="var(--tf-diagram-ink)">Project</text>
<text x="452" y="67" class="dg-op" text-anchor="end" fill="var(--tf-chart-s1)">GEMMFwdOp</text>
<text x="18" y="90" class="dg-math" fill="var(--tf-diagram-ink)">proj = x · W_in                    W: [5120, 16480]</text>
<path d="M140 106 V128" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"/>
<path d="M60 128 H532" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"/>
<path d="M60 128 V148" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<text x="68" y="146" class="dg-edge" text-anchor="start" fill="var(--tf-diagram-ink)">conv in  10,240</text>
<path d="M492 128 V148" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<text x="500" y="146" class="dg-edge" text-anchor="start" fill="var(--tf-diagram-ink)">z  6,144</text>
<path d="M512 128 V148" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<text x="520" y="162" class="dg-edge" text-anchor="start" fill="var(--tf-diagram-ink)">b  48</text>
<path d="M532 128 V148" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<text x="540" y="178" class="dg-edge" text-anchor="start" fill="var(--tf-diagram-ink)">a  48</text>
<rect x="0" y="162" width="416.8" height="81" rx="5" fill="var(--tf-diagram-wash-2)" stroke="var(--tf-chart-s2)" stroke-width="1.2"/>
<rect x="0" y="162" width="4" height="81" rx="2" fill="var(--tf-chart-s2)"/>
<text x="18" y="183" class="dg-label" fill="var(--tf-diagram-ink)">Causal depthwise convolution</text>
<text x="398.8" y="183" class="dg-op" text-anchor="end" fill="var(--tf-chart-s2)">CausalConv1dFwdOp</text>
<text x="18" y="206" class="dg-math" fill="var(--tf-diagram-ink)">conv_in = silu(conv1d(conv_in, w, conv_state))   width 4</text>
<text x="14" y="230" class="dg-fused" fill="var(--tf-chart-s2)">one kernel: conv · SiLU · conv state advanced</text>
<text x="10" y="273" class="dg-edge" text-anchor="start" fill="var(--tf-diagram-ink)">q  2,048      k  2,048      v  6,144</text>
<path d="M60 243 V287" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<path d="M512 148 V313 H470" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<path d="M532 148 V313 H470" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="0" y="287" width="470" height="138" rx="5" fill="var(--tf-diagram-wash-2)" stroke="var(--tf-chart-s2)" stroke-width="1.2"/>
<rect x="0" y="287" width="4" height="138" rx="2" fill="var(--tf-chart-s2)"/>
<text x="18" y="308" class="dg-label" fill="var(--tf-diagram-ink)">Gated delta rule</text>
<text x="452" y="308" class="dg-op" text-anchor="end" fill="var(--tf-chart-s2)">GDNFwdOp</text>
<text x="18" y="331" class="dg-math" fill="var(--tf-diagram-ink)">beta  = sigmoid(b)</text>
<text x="18" y="350" class="dg-math" fill="var(--tf-diagram-ink)">alpha = exp(-exp(A_log) * softplus(a + dt_bias))</text>
<text x="18" y="369" class="dg-math" fill="var(--tf-diagram-ink)">S     = alpha * S * (I - beta * outer(k,k)) + beta * outer(v,k)</text>
<text x="18" y="388" class="dg-math" fill="var(--tf-diagram-ink)">o     = S · q * 128**-0.5</text>
<text x="14" y="412" class="dg-fused" fill="var(--tf-chart-s2)">one kernel: l2norm q, k · sigmoid b · decay · delta rule · state written</text>
<rect x="556" y="349" width="144" height="48" rx="6" fill="none" stroke="var(--tf-diagram-rule)" stroke-width="1.6" stroke-dasharray="6 4"/>
<text x="628.0" y="365" class="dg-label" text-anchor="middle" fill="var(--tf-diagram-ink)">Recurrent state</text>
<text x="628.0" y="379" class="dg-edge" text-anchor="middle" fill="var(--tf-diagram-ink)">fp32 [48, 128, 128]</text>
<path d="M470 373 H556" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="0" y="461" width="470" height="81" rx="5" fill="var(--tf-diagram-wash-3)" stroke="var(--tf-chart-s3)" stroke-width="1.2"/>
<rect x="0" y="461" width="4" height="81" rx="2" fill="var(--tf-chart-s3)"/>
<text x="18" y="482" class="dg-label" fill="var(--tf-diagram-ink)">Gated RMSNorm</text>
<text x="452" y="482" class="dg-op" text-anchor="end" fill="var(--tf-chart-s3)">RMSNormGatedFwdOp</text>
<text x="18" y="505" class="dg-math" fill="var(--tf-diagram-ink)">o = rmsnorm(o) * silu(z)           per value head, 128 wide</text>
<text x="14" y="529" class="dg-fused" fill="var(--tf-chart-s3)">one kernel: RMSNorm · SiLU gate · norm before gate</text>
<path d="M140 425 V461" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="145" y="441" width="78.8" height="11" rx="2" fill="var(--tf-diagram-fill)" opacity="0.92"/>
<text x="148" y="449" class="dg-edge" text-anchor="start" fill="var(--tf-diagram-ink)">o  [T, 6,144]</text>
<path d="M492 148 V489 H470" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="0" y="578" width="470" height="60" rx="5" fill="var(--tf-diagram-wash-1)" stroke="var(--tf-chart-s1)" stroke-width="1.2"/>
<rect x="0" y="578" width="4" height="60" rx="2" fill="var(--tf-chart-s1)"/>
<text x="18" y="599" class="dg-label" fill="var(--tf-diagram-ink)">Project back</text>
<text x="452" y="599" class="dg-op" text-anchor="end" fill="var(--tf-chart-s1)">GEMMFwdOp</text>
<text x="18" y="622" class="dg-math" fill="var(--tf-diagram-ink)">out = o · W_out                    W: [6144, 5120]</text>
<path d="M140 542 V578" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<text x="0" y="660" class="dg-edge" text-anchor="start" fill="var(--tf-diagram-ink)">out  [T, 5,120] bf16 → the layer's second add-and-norm</text>
</svg>
<figcaption>A Gated DeltaNet layer. `S` is the recurrent state, one 128×128 matrix per value head; `·` is a matrix product and `*` is elementwise. The decay, the gates, the L2 normalisation of q and k and the state write all happen inside the one kernel. <a href="https://github.com/tile-ai/TileOPs/blob/main/src/tileops/models/_components/gated_delta_net.py"><code>gated_delta_net.py</code></a></figcaption>
</figure>

Qwen3.6-27B and Qwen3.5-27B carry the same configuration down to the field — the layer count, the order the two kinds alternate in, the head counts and the widths — so these figures describe all three checkpoints equally.

## Performance

<!-- serving-results -->
