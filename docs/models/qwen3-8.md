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
in the [Models API](../api/models.md#tileops.models._causal_lm.CausalLM).

## Model architecture

64 layers, of two kinds. What separates them is only how a layer looks across positions: one keeps a cache of everything it has seen, the other folds the past into a state of fixed size. Around that choice the layers are the same — the same residual running through, the same two normalisations, the same MLP.

<figure class="diagram">
<svg viewBox="0 0 470 648" width="470" height="648" role="img" aria-label="The Qwen3.8-27B decoder: an embedding, 16 repeats of three Gated DeltaNet layers and one gated attention layer, a final fused add and norm, and the LM head" xmlns="http://www.w3.org/2000/svg">
<defs><marker id="fl-arrow" viewBox="0 0 14 12" refX="12.4" refY="6" markerWidth="6.4" markerHeight="5.5" orient="auto" markerUnits="strokeWidth"><path d="M0.6 0.8 L13.4 6 L0.6 11.2 Q4.2 6 0.6 0.8 Z" fill="var(--tf-diagram-edge)"/></marker></defs>
<text x="16" y="14" class="dg-head" text-anchor="start" fill="var(--tf-diagram-ink)">DECODER STACK</text>
<rect x="16" y="62" width="352" height="46" rx="6" fill="var(--tf-diagram-wash-1)" stroke="var(--tf-chart-s1)" stroke-width="1.4"/>
<rect x="16" y="62" width="4.5" height="46" rx="2.25" fill="var(--tf-chart-s1)"/>
<text x="36" y="90.0" class="dg-label" fill="var(--tf-diagram-ink)">Embedding</text>
<text x="348" y="90.0" class="dg-op" text-anchor="end" fill="var(--tf-chart-s1)">EmbeddingFwdOp</text>
<path d="M192.0 30 V62" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<text x="202.0" y="34" class="dg-edge" text-anchor="start" fill="var(--tf-diagram-ink)">token ids  [T]</text>
<rect x="16" y="150" width="352" height="46" rx="6" fill="var(--tf-diagram-wash-2)" stroke="var(--tf-chart-s2)" stroke-width="1.4"/>
<rect x="16" y="150" width="4.5" height="46" rx="2.25" fill="var(--tf-chart-s2)"/>
<text x="36" y="178.0" class="dg-label" fill="var(--tf-diagram-ink)">Gated DeltaNet layer</text>
<text x="348" y="178.0" class="dg-op" text-anchor="end" fill="var(--tf-chart-s2)">linear_attention</text>
<rect x="16" y="226" width="352" height="46" rx="6" fill="var(--tf-diagram-wash-2)" stroke="var(--tf-chart-s2)" stroke-width="1.4"/>
<rect x="16" y="226" width="4.5" height="46" rx="2.25" fill="var(--tf-chart-s2)"/>
<text x="36" y="254.0" class="dg-label" fill="var(--tf-diagram-ink)">Gated DeltaNet layer</text>
<text x="348" y="254.0" class="dg-op" text-anchor="end" fill="var(--tf-chart-s2)">linear_attention</text>
<path d="M192.0 199 L192.0 226" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="16" y="302" width="352" height="46" rx="6" fill="var(--tf-diagram-wash-2)" stroke="var(--tf-chart-s2)" stroke-width="1.4"/>
<rect x="16" y="302" width="4.5" height="46" rx="2.25" fill="var(--tf-chart-s2)"/>
<text x="36" y="330.0" class="dg-label" fill="var(--tf-diagram-ink)">Gated DeltaNet layer</text>
<text x="348" y="330.0" class="dg-op" text-anchor="end" fill="var(--tf-chart-s2)">linear_attention</text>
<path d="M192.0 275 L192.0 302" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="16" y="378" width="352" height="46" rx="6" fill="var(--tf-diagram-wash-4)" stroke="var(--tf-chart-s4)" stroke-width="1.4"/>
<rect x="16" y="378" width="4.5" height="46" rx="2.25" fill="var(--tf-chart-s4)"/>
<text x="36" y="406.0" class="dg-label" fill="var(--tf-diagram-ink)">Gated attention layer</text>
<text x="348" y="406.0" class="dg-op" text-anchor="end" fill="var(--tf-chart-s4)">full_attention</text>
<path d="M192.0 351 L192.0 378" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<path d="M192.0 111 L192.0 150" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="4" y="138" width="376" height="298" rx="8" fill="none" stroke="var(--tf-diagram-rule)" stroke-width="1.4" stroke-dasharray="6 4"/>
<text x="394" y="285.0" class="dg-mult" fill="var(--tf-diagram-ink)">× 16</text>
<text x="394" y="301.0" class="dg-note" fill="var(--tf-diagram-ink)">64 layers</text>
<rect x="16" y="476" width="356.4" height="46" rx="6" fill="var(--tf-diagram-wash-3)" stroke="var(--tf-chart-s3)" stroke-width="1.4"/>
<rect x="16" y="476" width="4.5" height="46" rx="2.25" fill="var(--tf-chart-s3)"/>
<text x="36" y="504.0" class="dg-label" fill="var(--tf-diagram-ink)">Fused add + RMSNorm</text>
<text x="352.4" y="504.0" class="dg-op" text-anchor="end" fill="var(--tf-chart-s3)">FusedAddRMSNormFwdOp</text>
<path d="M192.0 427 L192.0 476" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="16" y="564" width="352" height="46" rx="6" fill="var(--tf-diagram-wash-1)" stroke="var(--tf-chart-s1)" stroke-width="1.4"/>
<rect x="16" y="564" width="4.5" height="46" rx="2.25" fill="var(--tf-chart-s1)"/>
<text x="36" y="592.0" class="dg-label" fill="var(--tf-diagram-ink)">LM head</text>
<text x="348" y="592.0" class="dg-op" text-anchor="end" fill="var(--tf-chart-s1)">GEMMFwdOp</text>
<path d="M192.0 525 L192.0 564" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="196.0" y="537.5" width="89.89999999999999" height="15" rx="3" fill="var(--tf-diagram-fill)" opacity="0.95"/>
<text x="200.0" y="548.5" class="dg-edge" fill="var(--tf-diagram-ink)">h  [T, 5,120]</text>
<text x="16" y="636" class="dg-edge" text-anchor="start" fill="var(--tf-diagram-ink)">logits  [1, 248,320] fp32</text>
</svg>
<figcaption>The stack. Three Gated DeltaNet layers to every gated attention layer, repeated 16 times. <a href="https://github.com/tile-ai/TileOPs/blob/main/src/tileops/models/_components/hybrid_decoder.py"><code>hybrid_decoder.py</code></a></figcaption>
</figure>

Every layer has the same four steps around its mixer. The residual is carried from layer to layer and each normalisation adds into it, so a layer ends without a separate add.

<figure class="diagram">
<svg viewBox="0 0 560 416" width="560" height="416" role="img" aria-label="Inside one layer: a fused add and norm, the token mixer, a second fused add and norm, and the SwiGLU MLP, with the residual carried down the left and added into by both norms" xmlns="http://www.w3.org/2000/svg">
<defs><marker id="fl-arrow" viewBox="0 0 14 12" refX="12.4" refY="6" markerWidth="6.4" markerHeight="5.5" orient="auto" markerUnits="strokeWidth"><path d="M0.6 0.8 L13.4 6 L0.6 11.2 Q4.2 6 0.6 0.8 Z" fill="var(--tf-diagram-edge)"/></marker></defs>
<text x="0" y="14" class="dg-head" text-anchor="start" fill="var(--tf-diagram-ink)">INSIDE ONE LAYER</text>
<rect x="54" y="62" width="420" height="46" rx="6" fill="var(--tf-diagram-wash-3)" stroke="var(--tf-chart-s3)" stroke-width="1.4"/>
<rect x="54" y="62" width="4.5" height="46" rx="2.25" fill="var(--tf-chart-s3)"/>
<text x="74" y="90.0" class="dg-label" fill="var(--tf-diagram-ink)">Fused add + RMSNorm</text>
<text x="454" y="90.0" class="dg-op" text-anchor="end" fill="var(--tf-chart-s3)">FusedAddRMSNormFwdOp</text>
<path d="M171.60000000000002 30 V62" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<text x="181.60000000000002" y="34" class="dg-edge" text-anchor="start" fill="var(--tf-diagram-ink)">x from the layer below</text>
<rect x="54" y="152" width="420" height="46" rx="6" fill="var(--tf-diagram-wash-2)" stroke="var(--tf-chart-s2)" stroke-width="1.4"/>
<rect x="54" y="152" width="4.5" height="46" rx="2.25" fill="var(--tf-chart-s2)"/>
<text x="74" y="180.0" class="dg-label" fill="var(--tf-diagram-ink)">Token mixer</text>
<text x="454" y="180.0" class="dg-op" text-anchor="end" fill="var(--tf-chart-s2)">Gated DeltaNet or gated attention</text>
<path d="M201.0 111 L201.0 152" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="205.0" y="124.5" width="14.3" height="15" rx="3" fill="var(--tf-diagram-fill)" opacity="0.95"/>
<text x="209.0" y="135.5" class="dg-edge" fill="var(--tf-diagram-ink)">h</text>
<rect x="54" y="242" width="420" height="46" rx="6" fill="var(--tf-diagram-wash-3)" stroke="var(--tf-chart-s3)" stroke-width="1.4"/>
<rect x="54" y="242" width="4.5" height="46" rx="2.25" fill="var(--tf-chart-s3)"/>
<text x="74" y="270.0" class="dg-label" fill="var(--tf-diagram-ink)">Fused add + RMSNorm</text>
<text x="454" y="270.0" class="dg-op" text-anchor="end" fill="var(--tf-chart-s3)">FusedAddRMSNormFwdOp</text>
<path d="M201.0 201 L201.0 242" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="205.0" y="214.5" width="64.69999999999999" height="15" rx="3" fill="var(--tf-diagram-fill)" opacity="0.95"/>
<text x="209.0" y="225.5" class="dg-edge" fill="var(--tf-diagram-ink)">mixer out</text>
<rect x="54" y="332" width="420" height="46" rx="6" fill="var(--tf-diagram-wash-1)" stroke="var(--tf-chart-s1)" stroke-width="1.4"/>
<rect x="54" y="332" width="4.5" height="46" rx="2.25" fill="var(--tf-chart-s1)"/>
<text x="74" y="360.0" class="dg-label" fill="var(--tf-diagram-ink)">SwiGLU MLP</text>
<text x="454" y="360.0" class="dg-op" text-anchor="end" fill="var(--tf-chart-s1)">GEMMFwdOp ×2</text>
<path d="M201.0 291 L201.0 332" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="205.0" y="304.5" width="14.3" height="15" rx="3" fill="var(--tf-diagram-fill)" opacity="0.95"/>
<text x="209.0" y="315.5" class="dg-edge" fill="var(--tf-diagram-ink)">h</text>
<text x="54" y="404" class="dg-edge" text-anchor="start" fill="var(--tf-diagram-ink)">x to the layer above, with the residual beside it</text>
<path d="M18 44 V265.0" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
<path d="M21 85.0 L54 85.0" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<path d="M21 265.0 L54 265.0" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<text x="6" y="38" class="dg-note" text-anchor="start" fill="var(--tf-diagram-ink)">residual</text>
</svg>
<figcaption>Inside one layer. `GEMMFwdOp ×2` is the SwiGLU MLP's gate-up product and its down projection.</figcaption>
</figure>

| Op | What it computes |
| --- | --- |
| `EmbeddingFwdOp` | $x = W_{\text{embed}}[\text{ids}]$ &nbsp; with $W_{\text{embed}} \in \mathbb{R}^{248320 \times 5120}$ |
| `FusedAddRMSNormFwdOp` | $r \leftarrow r + x$, &nbsp; $h = \operatorname{RMSNorm}(r) \odot (1 + w)$ &nbsp; one kernel; $r$ is the residual |
| `GEMMFwdOp` ×2 | $h \leftarrow \operatorname{SiLU}(h\,W_{\text{gate}}) \odot (h\,W_{\text{up}})$, &nbsp; $\text{out} = h\,W_{\text{down}}$ &nbsp; $5120 \to 17408 \to 5120$; the gate and up products are one fused GEMM |
| `GEMMFwdOp` | $\text{logits} = h\,W_{\text{head}}$ &nbsp; $5120 \to 248320$, in fp32, for the last token only |

### The gated attention layer

16 of the layers mix this way. A single product yields q, k, v and an output gate at once — the gate's rows sit in the second half of each head's `q_proj` in the checkpoint, so they ride along at no extra cost.

<figure class="diagram">
<svg viewBox="0 0 700 674" width="700" height="674" role="img" aria-label="Gated attention layer as a dataflow: one projection splitting into q, k, v and a gate; q and k normalised and rotated in one fused kernel; k and v written to the paged cache the attention reads; the attention output multiplied by the sigmoid of the gate; and a projection back" xmlns="http://www.w3.org/2000/svg">
<defs><marker id="fl-arrow" viewBox="0 0 14 12" refX="12.4" refY="6" markerWidth="6.4" markerHeight="5.5" orient="auto" markerUnits="strokeWidth"><path d="M0.6 0.8 L13.4 6 L0.6 11.2 Q4.2 6 0.6 0.8 Z" fill="var(--tf-diagram-edge)"/></marker></defs>
<text x="0" y="14" class="dg-head" text-anchor="start" fill="var(--tf-diagram-ink)">GATED ATTENTION LAYER · 16 OF THE 64</text>
<rect x="0" y="62" width="400" height="46" rx="6" fill="var(--tf-diagram-wash-1)" stroke="var(--tf-chart-s1)" stroke-width="1.4"/>
<rect x="0" y="62" width="4.5" height="46" rx="2.25" fill="var(--tf-chart-s1)"/>
<text x="20" y="90.0" class="dg-label" fill="var(--tf-diagram-ink)">Project q, k, v, gate</text>
<text x="380" y="90.0" class="dg-op" text-anchor="end" fill="var(--tf-chart-s1)">GEMMFwdOp</text>
<path d="M112.00000000000001 30 V62" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<text x="122.00000000000001" y="34" class="dg-edge" text-anchor="start" fill="var(--tf-diagram-ink)">x  [T, 5,120] bf16</text>
<path d="M112.00000000000001 111 L112.00000000000001 154" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
<path d="M54 154 H466" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
<path d="M112.00000000000001 154 L112.00000000000001 154" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
<path d="M54 154 V168" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
<rect x="59" y="155" width="58.4" height="15" rx="3" fill="var(--tf-diagram-fill)" opacity="0.95"/>
<text x="63" y="166" class="dg-edge" fill="var(--tf-diagram-ink)">q  6,144</text>
<path d="M186 154 V168" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
<rect x="191" y="172" width="58.4" height="15" rx="3" fill="var(--tf-diagram-fill)" opacity="0.95"/>
<text x="195" y="183" class="dg-edge" fill="var(--tf-diagram-ink)">k  1,024</text>
<path d="M432 154 V168" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
<rect x="437" y="189" width="14.3" height="15" rx="3" fill="var(--tf-diagram-fill)" opacity="0.95"/>
<text x="441" y="200" class="dg-edge" fill="var(--tf-diagram-ink)">v</text>
<path d="M466 154 V168" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
<rect x="471" y="206" width="33.2" height="15" rx="3" fill="var(--tf-diagram-fill)" opacity="0.95"/>
<text x="475" y="217" class="dg-edge" fill="var(--tf-diagram-ink)">gate</text>
<rect x="0" y="214" width="364.0" height="46" rx="6" fill="var(--tf-diagram-wash-3)" stroke="var(--tf-chart-s3)" stroke-width="1.4"/>
<rect x="0" y="214" width="4.5" height="46" rx="2.25" fill="var(--tf-chart-s3)"/>
<text x="20" y="242.0" class="dg-label" fill="var(--tf-diagram-ink)">Norm and rotate q, k</text>
<text x="344.0" y="242.0" class="dg-op" text-anchor="end" fill="var(--tf-chart-s3)">FusedQKNormRoPEFwdOp</text>
<path d="M54 171 L54 214" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<path d="M186 171 L186 214" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="150" y="312" width="302.2" height="46" rx="6" fill="var(--tf-diagram-wash-2)" stroke="var(--tf-chart-s2)" stroke-width="1.4"/>
<rect x="150" y="312" width="4.5" height="46" rx="2.25" fill="var(--tf-chart-s2)"/>
<text x="170" y="340.0" class="dg-label" fill="var(--tf-diagram-ink)">Write k, v</text>
<text x="432.2" y="340.0" class="dg-op" text-anchor="end" fill="var(--tf-chart-s2)">PagedKVCacheWriteFwdOp</text>
<path d="M200.20000000000002 263 L200.20000000000002 312" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="204.20000000000002" y="280.5" width="14.3" height="15" rx="3" fill="var(--tf-diagram-fill)" opacity="0.95"/>
<text x="208.20000000000002" y="291.5" class="dg-edge" fill="var(--tf-diagram-ink)">k</text>
<path d="M432 171 L432 312" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="0" y="410" width="400" height="46" rx="6" fill="var(--tf-diagram-wash-2)" stroke="var(--tf-chart-s2)" stroke-width="1.4"/>
<rect x="0" y="410" width="4.5" height="46" rx="2.25" fill="var(--tf-chart-s2)"/>
<text x="20" y="438.0" class="dg-label" fill="var(--tf-diagram-ink)">Causal grouped-query attention</text>
<text x="380" y="438.0" class="dg-op" text-anchor="end" fill="var(--tf-chart-s2)">GQAPagedFwdOp</text>
<path d="M50.96000000000001 263 L50.96000000000001 410" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="54.96000000000001" y="329.5" width="83.6" height="15" rx="3" fill="var(--tf-diagram-fill)" opacity="0.95"/>
<text x="58.96000000000001" y="340.5" class="dg-edge" fill="var(--tf-diagram-ink)">q  [24, 256]</text>
<rect x="502" y="308.0" width="198" height="54" rx="7" fill="none" stroke="var(--tf-diagram-rule)" stroke-width="1.6" stroke-dasharray="6 4"/>
<text x="601.0" y="330.0" class="dg-label" text-anchor="middle" fill="var(--tf-diagram-ink)">KV cache</text>
<text x="601.0" y="347.0" class="dg-edge" text-anchor="middle" fill="var(--tf-diagram-ink)">bf16 [pages, 64, 4, 256]</text>
<path d="M455.2 335.0 L502 335.0" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<path d="M598.0 362.0 V433.0 H400" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" stroke-dasharray="5 4" marker-end="url(#fl-arrow)"/>
<rect x="0" y="508" width="400" height="46" rx="6" fill="var(--tf-diagram-wash-4)" stroke="var(--tf-chart-s4)" stroke-width="1.4"/>
<rect x="0" y="508" width="4.5" height="46" rx="2.25" fill="var(--tf-chart-s4)"/>
<text x="20" y="536.0" class="dg-label" fill="var(--tf-diagram-ink)">Gate the output</text>
<text x="380" y="536.0" class="dg-op" text-anchor="end" fill="var(--tf-chart-s4)">SigmoidFwdOp, MulFwdOp</text>
<path d="M120.0 459 L120.0 508" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="124.0" y="476.5" width="89.89999999999999" height="15" rx="3" fill="var(--tf-diagram-fill)" opacity="0.95"/>
<text x="128.0" y="487.5" class="dg-edge" fill="var(--tf-diagram-ink)">o  [T, 6,144]</text>
<path d="M466 171 V531.0 H400" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="0" y="606" width="400" height="46" rx="6" fill="var(--tf-diagram-wash-1)" stroke="var(--tf-chart-s1)" stroke-width="1.4"/>
<rect x="0" y="606" width="4.5" height="46" rx="2.25" fill="var(--tf-chart-s1)"/>
<text x="20" y="634.0" class="dg-label" fill="var(--tf-diagram-ink)">Project back</text>
<text x="380" y="634.0" class="dg-op" text-anchor="end" fill="var(--tf-chart-s1)">GEMMFwdOp</text>
<path d="M120.0 557 L120.0 606" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="124.0" y="574.5" width="102.5" height="15" rx="3" fill="var(--tf-diagram-fill)" opacity="0.95"/>
<text x="128.0" y="585.5" class="dg-edge" fill="var(--tf-diagram-ink)">out  [T, 5,120]</text>
</svg>
<figcaption>A gated attention layer. Each box is one op; the table below gives what each computes. <a href="https://github.com/tile-ai/TileOPs/blob/main/src/tileops/models/_components/gated_attention.py"><code>gated_attention.py</code></a></figcaption>
</figure>

What each step computes, for one token. $W$ are the checkpoint's weights, $\odot$ is
elementwise, and $\sigma$ the logistic function.

| Op | What it computes |
| --- | --- |
| `GEMMFwdOp` | $\begin{bmatrix}q & k & v & g\end{bmatrix} = x\,W_{qkvg}$ &nbsp; with $W \in \mathbb{R}^{5120 \times 14336}$, split $6144 \mid 1024 \mid 1024 \mid 6144$ |
| `FusedQKNormRoPEFwdOp` | $q \leftarrow \operatorname{MRoPE}\bigl(\operatorname{RMSNorm}(q) \odot (1 + w_q)\bigr)$, and the same for $k$ &nbsp; one kernel, written in place, rotating dims $0{:}64$ of $256$ |
| `PagedKVCacheWriteFwdOp` | $K[\text{slot}], V[\text{slot}] \leftarrow k, v$ &nbsp; pages of 64 rows |
| `GQAPagedFwdOp` | $o = \operatorname{softmax}\!\left(q\,K^{\top} / \sqrt{256} + M\right) V$ &nbsp; with $M$ the causal mask, 24 query heads over 4 kv heads |
| `SigmoidFwdOp`, `MulFwdOp` | $o \leftarrow o \odot \sigma(g)$ &nbsp; elementwise, 6144 wide |
| `GEMMFwdOp` | $\text{out} = o\,W_o$ &nbsp; with $W_o \in \mathbb{R}^{6144 \times 5120}$ |

### The Gated DeltaNet layer

The other 48. In place of a cache that grows with the sequence it keeps a recurrent state of fixed size, so what a token costs here does not depend on how far into the sequence it arrives.

<figure class="diagram">
<svg viewBox="0 0 700 584" width="700" height="584" role="img" aria-label="Gated DeltaNet layer as a dataflow: one projection splitting into the convolution input and the gates b, a and z; a causal depthwise convolution advancing a convolution state; the gated delta rule over a fixed-size recurrent state; a gated RMSNorm; and a projection back" xmlns="http://www.w3.org/2000/svg">
<defs><marker id="fl-arrow" viewBox="0 0 14 12" refX="12.4" refY="6" markerWidth="6.4" markerHeight="5.5" orient="auto" markerUnits="strokeWidth"><path d="M0.6 0.8 L13.4 6 L0.6 11.2 Q4.2 6 0.6 0.8 Z" fill="var(--tf-diagram-edge)"/></marker></defs>
<text x="0" y="14" class="dg-head" text-anchor="start" fill="var(--tf-diagram-ink)">GATED DELTANET LAYER · 48 OF THE 64</text>
<rect x="0" y="62" width="400" height="46" rx="6" fill="var(--tf-diagram-wash-1)" stroke="var(--tf-chart-s1)" stroke-width="1.4"/>
<rect x="0" y="62" width="4.5" height="46" rx="2.25" fill="var(--tf-chart-s1)"/>
<text x="20" y="90.0" class="dg-label" fill="var(--tf-diagram-ink)">Project the mixer's inputs</text>
<text x="380" y="90.0" class="dg-op" text-anchor="end" fill="var(--tf-chart-s1)">GEMMFwdOp</text>
<path d="M112.00000000000001 30 V62" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<text x="122.00000000000001" y="34" class="dg-edge" text-anchor="start" fill="var(--tf-diagram-ink)">x  [T, 5,120] bf16</text>
<path d="M112.00000000000001 111 L112.00000000000001 154" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
<path d="M54 154 H482" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
<path d="M112.00000000000001 154 L112.00000000000001 154" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
<path d="M54 154 V168" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
<rect x="59" y="155" width="102.5" height="15" rx="3" fill="var(--tf-diagram-fill)" opacity="0.95"/>
<text x="63" y="166" class="dg-edge" fill="var(--tf-diagram-ink)">conv in  10,240</text>
<path d="M430 154 V168" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
<rect x="435" y="172" width="14.3" height="15" rx="3" fill="var(--tf-diagram-fill)" opacity="0.95"/>
<text x="439" y="183" class="dg-edge" fill="var(--tf-diagram-ink)">z</text>
<path d="M456 154 V168" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
<rect x="461" y="189" width="14.3" height="15" rx="3" fill="var(--tf-diagram-fill)" opacity="0.95"/>
<text x="465" y="200" class="dg-edge" fill="var(--tf-diagram-ink)">b</text>
<path d="M482 154 V168" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
<rect x="487" y="206" width="14.3" height="15" rx="3" fill="var(--tf-diagram-fill)" opacity="0.95"/>
<text x="491" y="217" class="dg-edge" fill="var(--tf-diagram-ink)">a</text>
<rect x="0" y="218" width="403.5" height="46" rx="6" fill="var(--tf-diagram-wash-2)" stroke="var(--tf-chart-s2)" stroke-width="1.4"/>
<rect x="0" y="218" width="4.5" height="46" rx="2.25" fill="var(--tf-chart-s2)"/>
<text x="20" y="246.0" class="dg-label" fill="var(--tf-diagram-ink)">Causal depthwise convolution</text>
<text x="383.5" y="246.0" class="dg-op" text-anchor="end" fill="var(--tf-chart-s2)">CausalConv1dFwdOp</text>
<path d="M54 171 L54 218" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="0" y="320" width="400" height="46" rx="6" fill="var(--tf-diagram-wash-2)" stroke="var(--tf-chart-s2)" stroke-width="1.4"/>
<rect x="0" y="320" width="4.5" height="46" rx="2.25" fill="var(--tf-chart-s2)"/>
<text x="20" y="348.0" class="dg-label" fill="var(--tf-diagram-ink)">Gated delta rule</text>
<text x="380" y="348.0" class="dg-op" text-anchor="end" fill="var(--tf-chart-s2)">GDNFwdOp</text>
<path d="M64.56 267 L64.56 320" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="68.56" y="286.5" width="178.1" height="15" rx="3" fill="var(--tf-diagram-fill)" opacity="0.95"/>
<text x="72.56" y="297.5" class="dg-edge" fill="var(--tf-diagram-ink)">q 2,048 · k 2,048 · v 6,144</text>
<path d="M453 168 V294 H270 V320" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<path d="M482 171 V294 H330 V320" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="518" y="316.0" width="182" height="54" rx="7" fill="none" stroke="var(--tf-diagram-rule)" stroke-width="1.6" stroke-dasharray="6 4"/>
<text x="609.0" y="338.0" class="dg-label" text-anchor="middle" fill="var(--tf-diagram-ink)">Recurrent state</text>
<text x="609.0" y="355.0" class="dg-edge" text-anchor="middle" fill="var(--tf-diagram-ink)">fp32 [48, 128, 128]</text>
<path d="M403 343.0 L518 343.0" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="0" y="418" width="400" height="46" rx="6" fill="var(--tf-diagram-wash-3)" stroke="var(--tf-chart-s3)" stroke-width="1.4"/>
<rect x="0" y="418" width="4.5" height="46" rx="2.25" fill="var(--tf-chart-s3)"/>
<text x="20" y="446.0" class="dg-label" fill="var(--tf-diagram-ink)">Gated RMSNorm</text>
<text x="380" y="446.0" class="dg-op" text-anchor="end" fill="var(--tf-chart-s3)">RMSNormGatedFwdOp</text>
<path d="M120.0 369 L120.0 418" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="124.0" y="386.5" width="89.89999999999999" height="15" rx="3" fill="var(--tf-diagram-fill)" opacity="0.95"/>
<text x="128.0" y="397.5" class="dg-edge" fill="var(--tf-diagram-ink)">o  [T, 6,144]</text>
<path d="M430 171 V441.0 H400" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="0" y="516" width="400" height="46" rx="6" fill="var(--tf-diagram-wash-1)" stroke="var(--tf-chart-s1)" stroke-width="1.4"/>
<rect x="0" y="516" width="4.5" height="46" rx="2.25" fill="var(--tf-chart-s1)"/>
<text x="20" y="544.0" class="dg-label" fill="var(--tf-diagram-ink)">Project back</text>
<text x="380" y="544.0" class="dg-op" text-anchor="end" fill="var(--tf-chart-s1)">GEMMFwdOp</text>
<path d="M120.0 467 L120.0 516" fill="none" stroke="var(--tf-diagram-edge)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#fl-arrow)"/>
<rect x="124.0" y="484.5" width="102.5" height="15" rx="3" fill="var(--tf-diagram-fill)" opacity="0.95"/>
<text x="128.0" y="495.5" class="dg-edge" fill="var(--tf-diagram-ink)">out  [T, 5,120]</text>
</svg>
<figcaption>A Gated DeltaNet layer. Each box is one op; the table below gives what each computes. <a href="https://github.com/tile-ai/TileOPs/blob/main/src/tileops/models/_components/gated_delta_net.py"><code>gated_delta_net.py</code></a></figcaption>
</figure>

What each step computes, per value head, with $S_t$ the $128 \times 128$ state after
token $t$ and $\delta$ the `dt_bias`.

| Op | What it computes |
| --- | --- |
| `GEMMFwdOp` | $\begin{bmatrix}c & z & b & a\end{bmatrix} = x\,W_{\text{in}}$ &nbsp; with $W \in \mathbb{R}^{5120 \times 16480}$, split $10240 \mid 6144 \mid 48 \mid 48$ |
| `CausalConv1dFwdOp` | $c \leftarrow \operatorname{SiLU}\bigl(\operatorname{conv1d}(c, w)\bigr)$ &nbsp; width 4 over a carried conv state, then split into $q \mid k \mid v$ |
| `GDNFwdOp` | $\beta_t = \sigma(b_t)$, &nbsp; $\alpha_t = \exp\!\bigl(-e^{A_{\log}} \operatorname{softplus}(a_t + \delta)\bigr)$ |
| | $S_t = \alpha_t\, S_{t-1}\bigl(I - \beta_t\, k_t k_t^{\top}\bigr) + \beta_t\, v_t k_t^{\top}$ &nbsp; the state, written in place |
| | $o_t = S_t\, q_t / \sqrt{128}$ &nbsp; with $q$ and $k$ L2-normalised inside the same kernel |
| `RMSNormGatedFwdOp` | $o \leftarrow \operatorname{RMSNorm}(o) \odot \operatorname{SiLU}(z)$ &nbsp; per value head, 128 wide, normalised before the gate |
| `GEMMFwdOp` | $\text{out} = o\,W_{\text{out}}$ &nbsp; with $W_{\text{out}} \in \mathbb{R}^{6144 \times 5120}$ |

Qwen3.6-27B and Qwen3.5-27B carry the same configuration down to the field — the layer count, the order the two kinds alternate in, the head counts and the widths — so these figures describe all three checkpoints equally.

## Performance

<!-- serving-results -->
