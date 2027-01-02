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

The same class loads all three checkpoints — Qwen3.8-27B, Qwen3.6-27B and Qwen3.5-27B.
They share an architecture and tensor names, so only the path changes:

```python
model = Qwen3_8ForCausalLM.from_pretrained("/path/to/Qwen3.6-27B", max_seq_len=4096)
model = Qwen3_8ForCausalLM.from_pretrained("/path/to/Qwen3.5-27B", max_seq_len=4096)
```

The class takes the shared constructor options and adds none of its own. They are documented
in the [Models API](../api/models/index.md#tileops.models._causal_lm.CausalLM).

## Model architecture

64 layers, of two kinds. What separates them is only how a layer looks across positions: one keeps a cache of everything it has seen, the other folds the past into a state of fixed size. Around that choice the layers are the same — the same residual running through, the same two normalisations, the same MLP.

<figure class="diagram">
<div class="diagram-scroll">
<svg viewBox="0 0 560 702" width="560" height="702" style="--drawing-width: 28rem" role="img" aria-label="The Qwen3.8-27B decoder: an embedding, 16 repeats of three Gated DeltaNet layers and one gated attention layer, a final fused add and norm, and the LM head" xmlns="http://www.w3.org/2000/svg">
<defs><marker id="fl-arrow" viewBox="0 0 14 12" refX="12.4" refY="6" markerWidth="6.4" markerHeight="5.5" orient="auto" markerUnits="strokeWidth"><path d="M0.6 0.8 L13.4 6 L0.6 11.2 Q4.2 6 0.6 0.8 Z" fill="var(--tf-diagram-edge)"/></marker></defs>
<text x="0" y="14" class="dg-head" text-anchor="start" fill="var(--tf-diagram-ink)">DECODER STACK</text>
<rect x="0" y="64" width="396" height="46" rx="6" fill="var(--tf-diagram-wash-1)" stroke="var(--tf-chart-s1)" stroke-width="1.4"/>
<rect x="0" y="64" width="4.5" height="46" rx="2.25" fill="var(--tf-chart-s1)"/>
<text x="20" y="92.0" class="dg-label" fill="var(--tf-diagram-ink)">Embedding</text>
<text x="376" y="92.0" class="dg-op" text-anchor="end" fill="var(--tf-chart-s1)">EmbeddingFwdOp</text>
<path d="M198.0 44 V64" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<text x="153.9" y="34" class="dg-edge" text-anchor="start" fill="var(--tf-diagram-ink)">token ids  [T]</text>
<rect x="14" y="152" width="368" height="46" rx="6" fill="var(--tf-diagram-wash-2)" stroke="var(--tf-chart-s2)" stroke-width="1.4"/>
<rect x="14" y="152" width="4.5" height="46" rx="2.25" fill="var(--tf-chart-s2)"/>
<text x="34" y="180.0" class="dg-label" fill="var(--tf-diagram-ink)">Gated DeltaNet layer</text>
<text x="362" y="180.0" class="dg-op" text-anchor="end" fill="var(--tf-chart-s2)">linear_attention</text>
<rect x="14" y="228" width="368" height="46" rx="6" fill="var(--tf-diagram-wash-2)" stroke="var(--tf-chart-s2)" stroke-width="1.4"/>
<rect x="14" y="228" width="4.5" height="46" rx="2.25" fill="var(--tf-chart-s2)"/>
<text x="34" y="256.0" class="dg-label" fill="var(--tf-diagram-ink)">Gated DeltaNet layer</text>
<text x="362" y="256.0" class="dg-op" text-anchor="end" fill="var(--tf-chart-s2)">linear_attention</text>
<path d="M198.0 201 L198.0 228" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="14" y="304" width="368" height="46" rx="6" fill="var(--tf-diagram-wash-2)" stroke="var(--tf-chart-s2)" stroke-width="1.4"/>
<rect x="14" y="304" width="4.5" height="46" rx="2.25" fill="var(--tf-chart-s2)"/>
<text x="34" y="332.0" class="dg-label" fill="var(--tf-diagram-ink)">Gated DeltaNet layer</text>
<text x="362" y="332.0" class="dg-op" text-anchor="end" fill="var(--tf-chart-s2)">linear_attention</text>
<path d="M198.0 277 L198.0 304" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="14" y="380" width="368" height="46" rx="6" fill="var(--tf-diagram-wash-4)" stroke="var(--tf-chart-s4)" stroke-width="1.4"/>
<rect x="14" y="380" width="4.5" height="46" rx="2.25" fill="var(--tf-chart-s4)"/>
<text x="34" y="408.0" class="dg-label" fill="var(--tf-diagram-ink)">Gated attention layer</text>
<text x="362" y="408.0" class="dg-op" text-anchor="end" fill="var(--tf-chart-s4)">full_attention</text>
<path d="M198.0 353 L198.0 380" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<path d="M198.0 113 L198.0 152" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="0" y="138" width="396" height="302" rx="8" fill="none" stroke="var(--tf-diagram-rule)" stroke-width="1.4" stroke-dasharray="6 4"/>
<text x="410" y="287.0" class="dg-mult" fill="var(--tf-diagram-ink)">× 16</text>
<text x="410" y="303.0" class="dg-note" fill="var(--tf-diagram-ink)">64 layers</text>
<rect x="0" y="480" width="396" height="46" rx="6" fill="var(--tf-diagram-wash-3)" stroke="var(--tf-chart-s3)" stroke-width="1.4"/>
<rect x="0" y="480" width="4.5" height="46" rx="2.25" fill="var(--tf-chart-s3)"/>
<text x="20" y="508.0" class="dg-label" fill="var(--tf-diagram-ink)">Fused add + RMSNorm</text>
<text x="376" y="508.0" class="dg-op" text-anchor="end" fill="var(--tf-chart-s3)">FusedAddRMSNormFwdOp</text>
<path d="M198.0 429 L198.0 480" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="0" y="586" width="396" height="46" rx="6" fill="var(--tf-diagram-wash-1)" stroke="var(--tf-chart-s1)" stroke-width="1.4"/>
<rect x="0" y="586" width="4.5" height="46" rx="2.25" fill="var(--tf-chart-s1)"/>
<text x="20" y="614.0" class="dg-label" fill="var(--tf-diagram-ink)">LM head</text>
<text x="376" y="614.0" class="dg-op" text-anchor="end" fill="var(--tf-chart-s1)">GEMMFwdOp</text>
<path d="M198.0 529 L198.0 586" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="137.3" y="550.5" width="121.39999999999999" height="15" rx="3" fill="var(--tf-diagram-fill)" opacity="0.95"/>
<text x="141.3" y="561.5" class="dg-edge" fill="var(--tf-diagram-ink)">h[-1:]  [1, 5,120]</text>
<path d="M198.0 635 V666" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<text x="119.25" y="682" class="dg-edge" text-anchor="start" fill="var(--tf-diagram-ink)">logits  [1, 248,320] fp32</text>
</svg>
</div>
<figcaption>The stack. Three Gated DeltaNet layers to every gated attention layer, repeated 16 times. <a href="https://github.com/tile-ai/TileOPs/blob/main/src/tileops/models/_components/hybrid_decoder.py"><code>hybrid_decoder.py</code></a></figcaption>
</figure>

A box is one op. Where an op fuses several steps — the add with the norm, the q/k norm with the rotation, the SiLU and product with the GEMM — the box stays whole, because that is what runs as one kernel; where two ops follow each other, they are two boxes.

Every layer has the same steps around its mixer. The residual is carried from layer to layer and each normalisation adds into it, so a layer ends without a separate add.

<figure class="diagram">
<div class="diagram-scroll">
<svg viewBox="0 0 560 540" width="560" height="540" style="--drawing-width: 28rem" role="img" aria-label="Inside one layer: a fused add and norm, the token mixer, a second fused add and norm, and the SwiGLU MLP as its two projections, with the residual carried down the left and added into by both norms" xmlns="http://www.w3.org/2000/svg">
<defs><marker id="fl-arrow" viewBox="0 0 14 12" refX="12.4" refY="6" markerWidth="6.4" markerHeight="5.5" orient="auto" markerUnits="strokeWidth"><path d="M0.6 0.8 L13.4 6 L0.6 11.2 Q4.2 6 0.6 0.8 Z" fill="var(--tf-diagram-edge)"/></marker></defs>
<text x="0" y="14" class="dg-head" text-anchor="start" fill="var(--tf-diagram-ink)">INSIDE ONE LAYER</text>
<rect x="56" y="64" width="396" height="46" rx="6" fill="var(--tf-diagram-wash-3)" stroke="var(--tf-chart-s3)" stroke-width="1.4"/>
<rect x="56" y="64" width="4.5" height="46" rx="2.25" fill="var(--tf-chart-s3)"/>
<text x="76" y="92.0" class="dg-label" fill="var(--tf-diagram-ink)">Fused add + RMSNorm</text>
<text x="432" y="92.0" class="dg-op" text-anchor="end" fill="var(--tf-chart-s3)">FusedAddRMSNormFwdOp</text>
<path d="M174.8 44 V64" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<text x="105.50000000000001" y="34" class="dg-edge" text-anchor="start" fill="var(--tf-diagram-ink)">x from the layer below</text>
<rect x="56" y="154" width="396" height="46" rx="6" fill="var(--tf-diagram-wash-2)" stroke="var(--tf-chart-s2)" stroke-width="1.4"/>
<rect x="56" y="154" width="4.5" height="46" rx="2.25" fill="var(--tf-chart-s2)"/>
<text x="76" y="182.0" class="dg-label" fill="var(--tf-diagram-ink)">Token mixer</text>
<text x="432" y="182.0" class="dg-op" text-anchor="end" fill="var(--tf-chart-s2)">Gated DeltaNet or gated attention</text>
<path d="M174.8 113 L174.8 154" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="167.65" y="126.5" width="14.3" height="15" rx="3" fill="var(--tf-diagram-fill)" opacity="0.95"/>
<text x="171.65" y="137.5" class="dg-edge" fill="var(--tf-diagram-ink)">h</text>
<rect x="56" y="244" width="396" height="46" rx="6" fill="var(--tf-diagram-wash-3)" stroke="var(--tf-chart-s3)" stroke-width="1.4"/>
<rect x="56" y="244" width="4.5" height="46" rx="2.25" fill="var(--tf-chart-s3)"/>
<text x="76" y="272.0" class="dg-label" fill="var(--tf-diagram-ink)">Fused add + RMSNorm</text>
<text x="432" y="272.0" class="dg-op" text-anchor="end" fill="var(--tf-chart-s3)">FusedAddRMSNormFwdOp</text>
<path d="M174.8 203 L174.8 244" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="142.45000000000002" y="216.5" width="64.69999999999999" height="15" rx="3" fill="var(--tf-diagram-fill)" opacity="0.95"/>
<text x="146.45000000000002" y="227.5" class="dg-edge" fill="var(--tf-diagram-ink)">mixer out</text>
<rect x="56" y="334" width="400.5" height="46" rx="6" fill="var(--tf-diagram-wash-1)" stroke="var(--tf-chart-s1)" stroke-width="1.4"/>
<rect x="56" y="334" width="4.5" height="46" rx="2.25" fill="var(--tf-chart-s1)"/>
<text x="76" y="362.0" class="dg-label" fill="var(--tf-diagram-ink)">Gate and up projection</text>
<text x="436.5" y="362.0" class="dg-op" text-anchor="end" fill="var(--tf-chart-s1)">GEMMFwdOp(silu_and_mul)</text>
<path d="M174.8 293 L174.8 334" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="167.65" y="306.5" width="14.3" height="15" rx="3" fill="var(--tf-diagram-fill)" opacity="0.95"/>
<text x="171.65" y="317.5" class="dg-edge" fill="var(--tf-diagram-ink)">h</text>
<rect x="56" y="424" width="396" height="46" rx="6" fill="var(--tf-diagram-wash-1)" stroke="var(--tf-chart-s1)" stroke-width="1.4"/>
<rect x="56" y="424" width="4.5" height="46" rx="2.25" fill="var(--tf-chart-s1)"/>
<text x="76" y="452.0" class="dg-label" fill="var(--tf-diagram-ink)">Down projection</text>
<text x="432" y="452.0" class="dg-op" text-anchor="end" fill="var(--tf-chart-s1)">GEMMFwdOp</text>
<path d="M176.14999999999998 383 L176.14999999999998 424" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="137.49999999999997" y="396.5" width="77.3" height="15" rx="3" fill="var(--tf-diagram-fill)" opacity="0.95"/>
<text x="141.49999999999997" y="407.5" class="dg-edge" fill="var(--tf-diagram-ink)">[T, 17,408]</text>
<path d="M174.8 473 V504" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<text x="171.65" y="520" class="dg-edge" text-anchor="start" fill="var(--tf-diagram-ink)">x</text>
<path d="M34 56 V504" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<path d="M37 87.0 L56 87.0" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<path d="M37 267.0 L56 267.0" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<text x="8.8" y="46" class="dg-edge" text-anchor="start" fill="var(--tf-diagram-ink)">residual</text>
<text x="8.8" y="520" class="dg-edge" text-anchor="start" fill="var(--tf-diagram-ink)">residual</text>
</svg>
</div>
<figcaption>Inside one layer. A layer returns two things — the MLP's output and the residual — so the figure leaves by two edges. Each norm adds its input into the residual and reads the result back.</figcaption>
</figure>

The ops the stack and its layers are made of, in the order a token meets them.
{ .table-caption }

| No. | Op | What it computes |
| ---: | --- | --- |
| 1 | `EmbeddingFwdOp` | $x = W_{\text{embed}}[\text{ids}]$ &nbsp; with $W_{\text{embed}} \in \mathbb{R}^{248320 \times 5120}$ |
| 2 | `FusedAddRMSNormFwdOp` | $r \leftarrow r + x$, &nbsp; $h = \operatorname{RMSNorm}(r) \odot (1 + w)$ &nbsp; one kernel; $r$ is the residual. The first layer has none yet and uses `RMSNormFwdOp`, taking the embeddings as $r$ |
| 3 | `GEMMFwdOp(silu_and_mul)` | $h \leftarrow \operatorname{SiLU}(h\,W_{\text{gate}}) \odot (h\,W_{\text{up}})$ &nbsp; $5120 \to 17408$. One op: the gate and up weights are packed into one matrix, and the SiLU and the product that follow it run inside the same GEMM |
| 4 | `GEMMFwdOp` | $\text{out} = h\,W_{\text{down}}$ &nbsp; $17408 \to 5120$ |
| 5 | `GEMMFwdOp` | $\text{logits} = h\,W_{\text{head}}$ &nbsp; $5120 \to 248320$, in fp32, for the last token only |

### The gated attention layer

16 of the layers mix this way. The output gate's rows sit in the second half of each head's `q_proj` in the checkpoint, so one set of weights yields q, k, v and the gate. A single-token call projects all four in one product; a longer one projects the gate separately, so that q and k stay contiguous for the norm that rewrites them in place.

<figure class="diagram">
<div class="diagram-scroll">
<svg viewBox="0 0 700 721" width="700" height="721" style="--drawing-width: 35rem" role="img" aria-label="Gated attention layer as a dataflow: one projection splitting into q, k, v and a gate; q and k normalised and rotated in one fused kernel; k and v written to the paged cache the attention reads; the attention output multiplied by the sigmoid of the gate; and a projection back" xmlns="http://www.w3.org/2000/svg">
<defs><marker id="fl-arrow" viewBox="0 0 14 12" refX="12.4" refY="6" markerWidth="6.4" markerHeight="5.5" orient="auto" markerUnits="strokeWidth"><path d="M0.6 0.8 L13.4 6 L0.6 11.2 Q4.2 6 0.6 0.8 Z" fill="var(--tf-diagram-edge)"/></marker></defs>
<text x="0" y="14" class="dg-head" text-anchor="start" fill="var(--tf-diagram-ink)">GATED ATTENTION LAYER · 16 OF THE 64</text>
<rect x="0" y="64" width="364" height="46" rx="6" fill="var(--tf-diagram-wash-1)" stroke="var(--tf-chart-s1)" stroke-width="1.4"/>
<rect x="0" y="64" width="4.5" height="46" rx="2.25" fill="var(--tf-chart-s1)"/>
<text x="20" y="92.0" class="dg-label" fill="var(--tf-diagram-ink)">Project q, k, v, gate</text>
<text x="344" y="92.0" class="dg-op" text-anchor="end" fill="var(--tf-chart-s1)">GEMMFwdOp</text>
<path d="M109.2 44 V64" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<text x="52.50000000000001" y="34" class="dg-edge" text-anchor="start" fill="var(--tf-diagram-ink)">x  [T, 5,120] bf16</text>
<path d="M109.2 113 L109.2 156" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
<path d="M109.2 156 H472" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
<path d="M109.2 156 V170" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
<rect x="114.2" y="157" width="58.4" height="15" rx="3" fill="var(--tf-diagram-fill)" opacity="0.95"/>
<text x="118.2" y="168" class="dg-edge" fill="var(--tf-diagram-ink)">q  6,144</text>
<path d="M232 156 V170" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
<rect x="237" y="174" width="58.4" height="15" rx="3" fill="var(--tf-diagram-fill)" opacity="0.95"/>
<text x="241" y="185" class="dg-edge" fill="var(--tf-diagram-ink)">k  1,024</text>
<path d="M396 156 V170" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
<path d="M472 156 V170" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
<rect x="0" y="213" width="364" height="46" rx="6" fill="var(--tf-diagram-wash-3)" stroke="var(--tf-chart-s3)" stroke-width="1.4"/>
<rect x="0" y="213" width="4.5" height="46" rx="2.25" fill="var(--tf-chart-s3)"/>
<text x="20" y="241.0" class="dg-label" fill="var(--tf-diagram-ink)">Norm and rotate q, k</text>
<text x="344" y="241.0" class="dg-op" text-anchor="end" fill="var(--tf-chart-s3)">FusedQKNormRoPEFwdOp</text>
<path d="M109.2 170 L109.2 213" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<path d="M232 170 L232 213" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="150" y="311" width="302.2" height="46" rx="6" fill="var(--tf-diagram-wash-2)" stroke="var(--tf-chart-s2)" stroke-width="1.4"/>
<rect x="150" y="311" width="4.5" height="46" rx="2.25" fill="var(--tf-chart-s2)"/>
<text x="170" y="339.0" class="dg-label" fill="var(--tf-diagram-ink)">Write k, v</text>
<text x="432.2" y="339.0" class="dg-op" text-anchor="end" fill="var(--tf-chart-s2)">PagedKVCacheWriteFwdOp</text>
<path d="M225.68 262 L225.68 311" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="187.03" y="279.5" width="77.3" height="15" rx="3" fill="var(--tf-diagram-fill)" opacity="0.95"/>
<text x="191.03" y="290.5" class="dg-edge" fill="var(--tf-diagram-ink)">k  [4, 256]</text>
<path d="M396 170 L396 311" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="366.8" y="250.42000000000002" width="58.4" height="15" rx="3" fill="var(--tf-diagram-fill)" opacity="0.95"/>
<text x="370.8" y="261.42" class="dg-edge" fill="var(--tf-diagram-ink)">v  1,024</text>
<rect x="0" y="409" width="390.3" height="46" rx="6" fill="var(--tf-diagram-wash-2)" stroke="var(--tf-chart-s2)" stroke-width="1.4"/>
<rect x="0" y="409" width="4.5" height="46" rx="2.25" fill="var(--tf-chart-s2)"/>
<text x="20" y="437.0" class="dg-label" fill="var(--tf-diagram-ink)">Causal grouped-query attention</text>
<text x="370.3" y="437.0" class="dg-op" text-anchor="end" fill="var(--tf-chart-s2)">GQAPagedFwdOp</text>
<path d="M109.2 262 L109.2 409" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="508" y="307.0" width="192" height="54" rx="7" fill="none" stroke="var(--tf-diagram-rule)" stroke-width="1.6" stroke-dasharray="6 4"/>
<text x="604.0" y="329.0" class="dg-label" text-anchor="middle" fill="var(--tf-diagram-ink)">KV cache</text>
<text x="604.0" y="346.0" class="dg-edge" text-anchor="middle" fill="var(--tf-diagram-ink)">bf16 [pages, 64, 4, 256]</text>
<path d="M455.2 334.0 L508 334.0" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<path d="M601.0 361.0 V432.0 H390.3" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" stroke-dasharray="5 4" marker-end="url(#fl-arrow)"/>
<rect x="0" y="507" width="364" height="46" rx="6" fill="var(--tf-diagram-wash-4)" stroke="var(--tf-chart-s4)" stroke-width="1.4"/>
<rect x="0" y="507" width="4.5" height="46" rx="2.25" fill="var(--tf-chart-s4)"/>
<text x="20" y="535.0" class="dg-label" fill="var(--tf-diagram-ink)">Gate the output</text>
<text x="344" y="535.0" class="dg-op" text-anchor="end" fill="var(--tf-chart-s4)">SigmoidFwdOp, MulFwdOp</text>
<path d="M117.09 458 L117.09 507" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="72.14000000000001" y="475.5" width="89.89999999999999" height="15" rx="3" fill="var(--tf-diagram-fill)" opacity="0.95"/>
<text x="76.14000000000001" y="486.5" class="dg-edge" fill="var(--tf-diagram-ink)">o  [T, 6,144]</text>
<path d="M472 170 V530.0 H364" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="433.35" y="213.4" width="77.3" height="15" rx="3" fill="var(--tf-diagram-fill)" opacity="0.95"/>
<text x="437.35" y="224.4" class="dg-edge" fill="var(--tf-diagram-ink)">gate  6,144</text>
<rect x="0" y="605" width="364" height="46" rx="6" fill="var(--tf-diagram-wash-1)" stroke="var(--tf-chart-s1)" stroke-width="1.4"/>
<rect x="0" y="605" width="4.5" height="46" rx="2.25" fill="var(--tf-chart-s1)"/>
<text x="20" y="633.0" class="dg-label" fill="var(--tf-diagram-ink)">Project back</text>
<text x="344" y="633.0" class="dg-op" text-anchor="end" fill="var(--tf-chart-s1)">GEMMFwdOp</text>
<path d="M109.2 556 L109.2 605" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<path d="M109.2 654 V685" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<text x="46.2" y="701" class="dg-edge" text-anchor="start" fill="var(--tf-diagram-ink)">out  [T, 5,120] bf16</text>
</svg>
</div>
<figcaption>A gated attention layer. Each box is one op; the table below gives what each computes. <a href="https://github.com/tile-ai/TileOPs/blob/main/src/tileops/models/_components/gated_attention.py"><code>gated_attention.py</code></a></figcaption>
</figure>


What each step of a gated attention layer computes, for one token. $W$ are the
checkpoint's weights, $\odot$ is elementwise, and $\sigma$ the logistic function.
{ .table-caption }

| No. | Op | What it computes |
| ---: | --- | --- |
| 1 | `GEMMFwdOp` | $\begin{bmatrix}q & k & v & g\end{bmatrix} = x\,W_{qkvg}$ &nbsp; with $W \in \mathbb{R}^{5120 \times 14336}$, split $6144 \mid 1024 \mid 1024 \mid 6144$ |
| 2 | `FusedQKNormRoPEFwdOp` | $q \leftarrow \operatorname{MRoPE}\bigl(\operatorname{RMSNorm}(q) \odot (1 + w_q)\bigr)$, and the same for $k$ &nbsp; one kernel, written in place, rotating dims $0{:}64$ of $256$ |
| 3 | `PagedKVCacheWriteFwdOp` | $K[\text{slot}], V[\text{slot}] \leftarrow k, v$ &nbsp; pages of 64 rows |
| 4 | `GQAPagedFwdOp` | $o = \operatorname{softmax}\!\left(q\,K^{\top} / \sqrt{256} + M\right) V$ &nbsp; with $M$ the causal mask, 24 query heads over 4 kv heads |
| 5 | `SigmoidFwdOp`, `MulFwdOp` | $o \leftarrow o \odot \sigma(g)$ &nbsp; elementwise, 6144 wide |
| 6 | `GEMMFwdOp` | $\text{out} = o\,W_o$ &nbsp; with $W_o \in \mathbb{R}^{6144 \times 5120}$ |

### The Gated DeltaNet layer

The other 48. In place of a cache that grows with the sequence it keeps a recurrent state of fixed size, so what a token costs here does not depend on how far into the sequence it arrives.

<figure class="diagram">
<div class="diagram-scroll">
<svg viewBox="0 0 700 659" width="700" height="659" style="--drawing-width: 35rem" role="img" aria-label="Gated DeltaNet layer as a dataflow: one projection splitting into the convolution input and the gates b, a and z; a causal depthwise convolution advancing a convolution state; the gated delta rule over a fixed-size recurrent state; a gated RMSNorm; and a projection back" xmlns="http://www.w3.org/2000/svg">
<defs><marker id="fl-arrow" viewBox="0 0 14 12" refX="12.4" refY="6" markerWidth="6.4" markerHeight="5.5" orient="auto" markerUnits="strokeWidth"><path d="M0.6 0.8 L13.4 6 L0.6 11.2 Q4.2 6 0.6 0.8 Z" fill="var(--tf-diagram-edge)"/></marker></defs>
<text x="0" y="14" class="dg-head" text-anchor="start" fill="var(--tf-diagram-ink)">GATED DELTANET LAYER · 48 OF THE 64</text>
<rect x="0" y="64" width="400" height="46" rx="6" fill="var(--tf-diagram-wash-1)" stroke="var(--tf-chart-s1)" stroke-width="1.4"/>
<rect x="0" y="64" width="4.5" height="46" rx="2.25" fill="var(--tf-chart-s1)"/>
<text x="20" y="92.0" class="dg-label" fill="var(--tf-diagram-ink)">Project the mixer's inputs</text>
<text x="380" y="92.0" class="dg-op" text-anchor="end" fill="var(--tf-chart-s1)">GEMMFwdOp</text>
<path d="M120.0 44 V64" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<text x="63.300000000000004" y="34" class="dg-edge" text-anchor="start" fill="var(--tf-diagram-ink)">x  [T, 5,120] bf16</text>
<path d="M120.0 113 L120.0 156" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
<path d="M120.0 156 H522" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
<path d="M120.0 156 V170" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
<rect x="125.0" y="157" width="102.5" height="15" rx="3" fill="var(--tf-diagram-fill)" opacity="0.95"/>
<text x="129.0" y="168" class="dg-edge" fill="var(--tf-diagram-ink)">conv in  10,240</text>
<path d="M422 156 V170" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
<path d="M472 156 V170" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
<path d="M522 156 V170" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
<rect x="0" y="217" width="403.5" height="46" rx="6" fill="var(--tf-diagram-wash-2)" stroke="var(--tf-chart-s2)" stroke-width="1.4"/>
<rect x="0" y="217" width="4.5" height="46" rx="2.25" fill="var(--tf-chart-s2)"/>
<text x="20" y="245.0" class="dg-label" fill="var(--tf-diagram-ink)">Causal depthwise convolution</text>
<text x="383.5" y="245.0" class="dg-op" text-anchor="end" fill="var(--tf-chart-s2)">CausalConv1dFwdOp</text>
<path d="M120.0 170 L120.0 217" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="0" y="347" width="400" height="46" rx="6" fill="var(--tf-diagram-wash-2)" stroke="var(--tf-chart-s2)" stroke-width="1.4"/>
<rect x="0" y="347" width="4.5" height="46" rx="2.25" fill="var(--tf-chart-s2)"/>
<text x="20" y="375.0" class="dg-label" fill="var(--tf-diagram-ink)">Gated delta rule</text>
<text x="380" y="375.0" class="dg-op" text-anchor="end" fill="var(--tf-chart-s2)">GDNFwdOp</text>
<path d="M121.05 266 L121.05 347" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="32.0" y="293.02" width="178.1" height="15" rx="3" fill="var(--tf-diagram-fill)" opacity="0.95"/>
<text x="36.0" y="304.02" class="dg-edge" fill="var(--tf-diagram-ink)">q 2,048 · k 2,048 · v 6,144</text>
<path d="M422 170 V360.8 H400" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="402.25" y="201.16" width="39.5" height="15" rx="3" fill="var(--tf-diagram-fill)" opacity="0.95"/>
<text x="406.25" y="212.16" class="dg-edge" fill="var(--tf-diagram-ink)">b  48</text>
<path d="M472 170 V378.28 H400" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="452.25" y="217.15279999999998" width="39.5" height="15" rx="3" fill="var(--tf-diagram-fill)" opacity="0.95"/>
<text x="456.25" y="228.15279999999998" class="dg-edge" fill="var(--tf-diagram-ink)">a  48</text>
<rect x="556" y="409" width="144" height="54" rx="7" fill="none" stroke="var(--tf-diagram-rule)" stroke-width="1.6" stroke-dasharray="6 4"/>
<text x="628.0" y="431" class="dg-label" text-anchor="middle" fill="var(--tf-diagram-ink)">Recurrent state</text>
<text x="628.0" y="448" class="dg-edge" text-anchor="middle" fill="var(--tf-diagram-ink)">fp32 [48, 128, 128]</text>
<path d="M315.0 393 V436.0 H556" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="254.3" y="403.2" width="121.39999999999999" height="15" rx="3" fill="var(--tf-diagram-fill)" opacity="0.95"/>
<text x="258.3" y="414.2" class="dg-edge" fill="var(--tf-diagram-ink)">read, then written</text>
<rect x="0" y="445" width="400" height="46" rx="6" fill="var(--tf-diagram-wash-3)" stroke="var(--tf-chart-s3)" stroke-width="1.4"/>
<rect x="0" y="445" width="4.5" height="46" rx="2.25" fill="var(--tf-chart-s3)"/>
<text x="20" y="473.0" class="dg-label" fill="var(--tf-diagram-ink)">Gated RMSNorm</text>
<text x="380" y="473.0" class="dg-op" text-anchor="end" fill="var(--tf-chart-s3)">RMSNormGatedFwdOp</text>
<path d="M120.0 396 L120.0 445" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="75.05000000000001" y="413.5" width="89.89999999999999" height="15" rx="3" fill="var(--tf-diagram-fill)" opacity="0.95"/>
<text x="79.05000000000001" y="424.5" class="dg-edge" fill="var(--tf-diagram-ink)">o  [T, 6,144]</text>
<path d="M522 170 V468.0 H400" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="492.8" y="210.68" width="58.4" height="15" rx="3" fill="var(--tf-diagram-fill)" opacity="0.95"/>
<text x="496.8" y="221.68" class="dg-edge" fill="var(--tf-diagram-ink)">z  6,144</text>
<rect x="0" y="543" width="400" height="46" rx="6" fill="var(--tf-diagram-wash-1)" stroke="var(--tf-chart-s1)" stroke-width="1.4"/>
<rect x="0" y="543" width="4.5" height="46" rx="2.25" fill="var(--tf-chart-s1)"/>
<text x="20" y="571.0" class="dg-label" fill="var(--tf-diagram-ink)">Project back</text>
<text x="380" y="571.0" class="dg-op" text-anchor="end" fill="var(--tf-chart-s1)">GEMMFwdOp</text>
<path d="M120.0 494 L120.0 543" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<path d="M120.0 592 V623" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<text x="57.0" y="639" class="dg-edge" text-anchor="start" fill="var(--tf-diagram-ink)">out  [T, 5,120] bf16</text>
</svg>
</div>
<figcaption>A Gated DeltaNet layer. Each box is one op; the table below gives what each computes. <a href="https://github.com/tile-ai/TileOPs/blob/main/src/tileops/models/_components/gated_delta_net.py"><code>gated_delta_net.py</code></a></figcaption>
</figure>


What each step of a Gated DeltaNet layer computes, per value head, with $S_t$ the
$128 \times 128$ state after token $t$ and $\delta$ the `dt_bias`.
{ .table-caption }

| No. | Op | What it computes |
| ---: | --- | --- |
| 1 | `GEMMFwdOp` | $\begin{bmatrix}c & z & b & a\end{bmatrix} = x\,W_{\text{in}}$ &nbsp; with $W \in \mathbb{R}^{5120 \times 16480}$, split $10240 \mid 6144 \mid 48 \mid 48$ |
| 2 | `CausalConv1dFwdOp`, `CausalConv1dUpdateFwdOp` | $c \leftarrow \operatorname{SiLU}\bigl(\operatorname{conv1d}(c, w)\bigr)$ &nbsp; width 4 over a carried conv state — the first op on a prefill, the second on a decode step — then split into $q \mid k \mid v$ |
| 3 | `GDNFwdOp` | $\beta_t = \sigma(b_t)$, &nbsp; $\alpha_t = \exp\!\bigl(-e^{A_{\log}} \operatorname{softplus}(a_t + \delta)\bigr)$ |
| | | $S_t = \alpha_t\, S_{t-1}\bigl(I - \beta_t\, k_t k_t^{\top}\bigr) + \beta_t\, v_t k_t^{\top}$ &nbsp; the state, written in place |
| | | $o_t = S_t\, q_t / \sqrt{128}$ &nbsp; with $q$ and $k$ L2-normalised inside `GDNFwdOp` |
| 4 | `RMSNormGatedFwdOp` | $o \leftarrow \operatorname{RMSNorm}(o) \odot w \odot \operatorname{SiLU}(z)$ &nbsp; per value head, 128 wide, normalised before the gate. This scale is $w$, not the $1 + w$ the decoder's norms use |
| 5 | `GEMMFwdOp` | $\text{out} = o\,W_{\text{out}}$ &nbsp; with $W_{\text{out}} \in \mathbb{R}^{6144 \times 5120}$ |

Qwen3.6-27B and Qwen3.5-27B read back to the same config: the same layer count, the same order the two kinds alternate in, the same head counts and widths. These figures describe all three checkpoints.

## Performance

[Serving benchmark results](../benchmarks/models/qwen3-8.md): latency, accuracy checks and generated text, from the latest nightly run that published.
