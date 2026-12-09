# ML Design I — Cross-Market LLM Ad Ranking and Distillation Using ESCI

**Scope:** Semantic relevance transfer, with no real click supervision  
**Application:** Cold-start sponsored product marketplaces  
**Document type:** Step-by-step technical study notes and applied science experiment design

**IMPORTANT NOTE**: For V1 of this project, we will only focus on the relevance generation based distillation and not Permutation generation, we can add this layer later. 

## 0. Reading guide and central distinction

This document reconstructs the initial RankGPT-inspired design from the supplied ML design and our subsequent discussion. It describes the proposed teacher, data preparation, training, pseudo-label generation, student distillation, calibration, auction integration and evaluation. Where the original document leaves implementation details open, recommended choices and corrections are explicitly identified.

**This version has no observed click labels.** It learns semantic relevance and relative preferences. A score bounded between zero and one is not automatically an expected click-through rate (eCTR). Any click or revenue estimates from the auction simulator are synthetic. The companion document, `02_CTR_Behavioral_Cross_Market_Ads_Ranking.md`, introduces real behavioral supervision.

All numerical model outputs and experimental outcomes shown as examples are illustrative, not measured results.

## 1. The business problem

Suppose a mature advertising marketplace has a production auction score:

$$
s_i=\theta_1 b_i\,eCTR_i+\theta_2 eCTR_i-\theta_3 pIrrel_i
$$

- $b_i$: advertiser bid, usually a maximum cost per click (CPC).
- $eCTR_i$: predicted probability of a click at a defined exposure context or reference position.
- $pIrrel_i$: predicted probability that a product is irrelevant to the query.
- $\theta_1,\theta_2,\theta_3$: policy weights governing monetization, engagement and shopper experience.

The first term is a bid-weighted click potential, not necessarily collected revenue: actual payment may be a critical bid or another auction-specific price.

In a new marketplace, we may have queries, products, advertiser bids and retrieval candidates, but not enough impressions, clicks or locally annotated examples to train reliable market-specific models. Mature-market models may also suffer from shifts in language, regional brands and query intent.

The idea is to leverage a large multilingual pretrained model offline, then compress its knowledge into a smaller student that can run in a real-time auction. With ESCI alone, the student replaces the missing semantic quality signal, not a genuine behavioral CTR model.

### 1.1 Research hypotheses

1. Pretrained multilingual LLMs transfer semantic relevance knowledge across markets better than conventional source-only models.
2. Limited local annotations can improve a source-trained teacher.
3. Teacher-generated supervision on unlabeled local queries can improve a compact student beyond direct small-model fine-tuning.
4. Absolute irrelevance estimates and relative preferences may be complementary.
5. A small student can preserve useful quality while satisfying an online latency budget.

These are hypotheses to test, not conclusions.

### 1.2 End-to-end pipeline

```mermaid
flowchart TD
    A[US ESCI relevance annotations] --> C[Multilingual LLM teacher adaptation]
    B[Small local annotated seed] --> C
    C --> D[Frozen teacher]
    E[Unlabeled local query-product slates] --> D
    D --> F[Pointwise relevance distributions]
    D --> G[Listwise permutations]
    F --> H[Compact student distillation]
    G --> H
    H --> I[Held-out local relevance calibration]
    I --> J[Quality and pIrrel predictions]
    K[Advertiser bids] --> L[Eligibility and auction]
    J --> L
    L --> M[Independent synthetic replay and latency evaluation]
```

## 2. Step 1 — Construct the dataset

### 2.1 ESCI data

Use the Amazon Shopping Queries Dataset (ESCI). Its examples associate a query with a candidate product and a human relevance judgment. Product metadata includes titles and may include descriptions, bullet points, brands and colors. Locale identifies the source distribution.

| Label | Meaning | Example for “men's running shoes” | Graded gain |
|---|---|---|---:|
| E | Exact | Men's Nike running shoes | 1.00 |
| S | Substitute | Men's walking shoes | 0.10 |
| C | Complement | Running shoe insoles | 0.01 |
| I | Irrelevant | Formal leather shoes | 0.00 |

These gains are the convention adopted by the original design, not probabilities of clicking or a universal ads policy. Complements may need different treatment depending on the advertising surface.

The source design uses US as a mature-market proxy, and ES (Spain/Spanish) and JP (Japan/Japanese) as cold-start proxies. ES is not actual Mexican shopper data; neither JP nor ES should be interpreted as a claim that the real marketplace is immature.

| Locale | Role | Approx. train queries in source design | Approx. test queries |
|---|---|---:|---:|
| US | Source | 74,888 | 22,458 |
| ES | Target | 11,336 | 3,844 |
| JP | Target | 13,460 | 4,667 |

Verify the exact counts and product joins against the downloaded dataset version. ESCI contains no advertiser bids, impression-level clicks, actual auction outcomes or observed CTR targets for this experiment.

### 2.2 Cold-start split and leakage hygiene

Keep the official test queries untouched. Within each target-market training split, allocate disjoint query groups:

| Pool | Use |
|---|---|
| Local seed | Nested subsets of 50, 100, 200 and 500 labeled queries (plus zero-label regime). |
| Development | Model selection, loss weights and stopping. |
| Calibration | Approximately 100 queries, expanded if necessary for reliable estimates. |
| Unlabeled distillation | Remaining queries; strip all relevance labels before teacher inference. |
| Test | Official held-out queries, used only for final reporting. |

Use query-level rather than random row-level splits. Normalize query text to check duplicates. Consider a separate product/brand holdout and audit cross-locale duplicates. Pretraining contamination cannot be ruled out solely by enforcing these dataset splits.

### 2.3 Running example and serialization

For query `men's running shoes`, suppose the candidate slate contains:

| ID | Title | Label |
|---|---|---|
| A | Nike men's running shoes | E |
| B | Adidas men's walking shoes | S |
| C | Running shoe insoles | C |
| D | Men's formal leather shoes | I |

A raw pointwise record might look like:

```json
{
  "query_id": "q001",
  "locale": "us",
  "query": "men's running shoes",
  "product_id": "A",
  "product_title": "Nike men's running shoes",
  "product_brand": "Nike",
  "esci_label": "E"
}
```

The label is a target, never part of the input. Serialize query and product attributes consistently, cap the token budget (initially 256–384), preserve important attributes during truncation, and retain the local-language query and title.

## 3. Step 2 — Adapt the offline teacher

The original design proposes Qwen3-8B or Llama-3.1-8B-Instruct. For a compute-conscious independent project, start with a suitable multilingual model of approximately 1–3B parameters and treat an 8B teacher as a capacity ablation. The teacher is not deployed in the online auction.

The original document specifies the desired outputs and QLoRA but does not fully define how both outputs are learned. The following is a concrete proposed implementation using two SFT tasks on a shared decoder.

### 3.1 Task A: Pointwise relevance SFT

The objective is to determine the absolute relationship between a query and an individual product.

**System prompt**

```text
You are a search advertising relevance model. Classify the product's
relationship to the query using exactly one label:
E = exact match; S = substitute; C = complement; I = irrelevant.
Return only the label.
```

**User prompt**

```text
Query: men's running shoes
Product title: Nike men's running shoes
Brand: Nike
```

**Assistant target**

```text
E
```

For formal shoes the target is `I`; for insoles it is `C`. Use the same chat template in training and inference. During assistant-only SFT, mask prompt/padding labels with `-100`. The ordinary causal language modeling loss supervises the assistant answer:

$$
L_{point}=-\log P_\psi(y_i\mid q,a_i)
$$

This expression assumes a single label token. For a multi-token answer the loss is the sum over answer tokens. Verify exact tokenizer behavior at the assistant boundary; otherwise use explicit classifier heads or score complete label sequences.

### 3.2 Extracting pointwise probabilities

After training, do not merely call `generate()` and save the winning class. Run a forward pass and inspect the logits at the next-token prediction boundary.

```python
# One unpadded prompt ending at the assistant answer boundary.
# class_token_ids must be verified for this exact tokenizer/template.
with torch.inference_mode():
    logits = model(**inputs).logits[0, -1].float()
    probs = logits[class_token_ids].softmax(dim=-1)
# class_token_ids ordered E, S, C, I
p_irrel = probs[3]
gains = probs.new_tensor([1.0, 0.1, 0.01, 0.0])
quality = (probs * gains).sum()
```

Suppose the label logits are `[3.8, 1.7, 0.5, 0.1]`. Restricted softmax gives approximately `[0.845, 0.103, 0.031, 0.021]`.

We derive two distinct outputs from that distribution:

$$
p_T^{irrel}=P_T(I\mid q,a)
$$

$$
q_T=\mathbb E[g(Y)\mid q,a]=P_T(E)+0.1P_T(S)+0.01P_T(C)
$$

Here, $p_T^{irrel}\approx 0.021$ and $q_T\approx 0.855$.

Restricted softmax is a model probability estimate conditional on the permitted labels. It is not guaranteed calibrated. The expected gain is a semantic utility score, not eCTR.

### 3.3 Task B: Listwise permutation generation

Inspired by RankGPT, provide the full candidate slate and ask the teacher to order candidates by relevance, rather than classifying each in isolation.

**System prompt**

```text
Rank the candidate products by their relevance to the shopper's query.
Use every product ID once. Return only an ordered list of IDs.
Ignore advertiser bids.
```

**User prompt**

```text
Query: men's running shoes
[1] Men's formal leather shoes
[2] Running shoe insoles
[3] Nike men's running shoes
[4] Adidas men's walking shoes
```

**Assistant target**

```text
[3] > [4] > [2] > [1]
```

Train using next-token cross-entropy across the answer tokens:

$$
L_{list}=-\sum_t\log P_\psi(y_t\mid X,y_{<t})
$$

ESCI provides grades, not a unique order among products with the same grade. For equal-grade products, randomize admissible tie order across examples or use a tie-aware pairwise/partial-order objective. Do not manufacture a fixed human preference between tied products.

For longer slates, the source design uses RankGPT-style overlapping windows of 20 candidates, stride 10, processed from the back toward the front. Record duplicate IDs, missing IDs, refusals and order sensitivity; retries and deterministic fallback should be logged, not counted as successful teacher outputs.

### 3.4 Multi-task QLoRA

Mix pointwise and listwise examples in one training run, distinguished by the task instruction. A conceptual objective is:

$$
L_T=\lambda_pL_{point}+\lambda_lL_{list}
$$

Control sampling proportions and loss normalization (listwise targets contain more tokens). Both tasks update the same LoRA adapters; the pretrained base is frozen. Start with rank 16, alpha 32, learning rate $2\times10^{-4}$, 1–2 epochs, bf16 compute where supported, and tune on development data. These are starter configurations, not verified optima.

Pointwise-only training is a crucial ablation. If the listwise component does not improve held-out ranking or business simulation, omit it.

## 4. Step 3 — Measure teacher cross-market transfer

Run the original five-regime ladder separately for ES and JP:

| Regime | Method | Supervision |
|---|---|---|
| R0 | Conventional small multilingual cross-encoder | US only |
| R1 | Zero-shot LLM teacher | No task fine-tuning |
| R2 | Few-shot prompting | 2–4 local demonstrations |
| R3 | QLoRA teacher | US only |
| R4 | QLoRA teacher | US + nested local labeled seeds |

Keep the evaluation slates, gain convention, prompts and evaluation procedure consistent. For R1/R2 the pointwise and permutation outputs come from prompting, not a learned CTR head.

Train a small student directly on the same US + local labels, without pseudo-labels, as a strong control. Compare teacher and student at every seed size. Repeat seed sampling where feasible; report paired query-bootstrap confidence intervals.

## 5. Step 4 — Generate local pseudo-labels

Freeze the chosen teacher. For each unlabeled target-market query, perform two offline passes:

1. **Pointwise:** score each candidate and save its four-class distribution and derived quality/irrelevance scores.
2. **Listwise:** rank the whole candidate slate and save the order or preferences.

For the Japanese query `メンズ ランニングシューズ` (men's running shoes), example outputs might be:

| Product | Teacher rank | Expected gain | pIrrel |
|---|---:|---:|---:|
| ASICS running shoes | 1 | 0.91 | 0.01 |
| Mizuno running shoes | 2 | 0.85 | 0.02 |
| Running insoles | 3 | 0.08 | 0.15 |
| Formal shoes | 4 | 0.01 | 0.94 |

This shows why absolute irrelevance and relative rank are different. A listwise teacher always returns a first candidate, even if all candidates are irrelevant. Absolute relevance provides a mechanism to reject the entire slate.

With 10,000 local queries and 20 candidates each, we have 200,000 pointwise examples and at most $10,000\times\binom{20}{2}=1.9$ million preference pairs. These are correlated teacher-derived comparisons, not 1.9 million independent human judgments.

Example cached record:

```json
{
  "query_id": "jp_001",
  "locale": "jp",
  "query": "メンズ ランニングシューズ",
  "product_id": "A",
  "product_title": "ASICS running shoes",
  "teacher_relevance_probs": [0.905, 0.05, 0.035, 0.01],
  "teacher_rank": 1,
  "teacher_p_irrel": 0.01,
  "teacher_quality": 0.91035
}
```

Save checkpoint and prompt hashes, model version, candidate order, decoding settings, failures and confidence. Batch pointwise scoring and use offline generation for permutations. vLLM can be evaluated for the generation pipeline; check support for the specific probability extraction method or use standard model forward passes.

## 6. Step 5 — Distill into a compact student

### 6.1 Architecture

The original design proposes a small multilingual encoder (mmBERT-family or another suitable cross-encoder) or a compact decoder reranker. Start with a cross-encoder for single-pass prediction.

```mermaid
flowchart TD
    A[Query + product metadata] --> B[Shared multilingual cross-encoder]
    B --> C[Pooled hidden vector h]
    C --> D[Rank/quality logit]
    C --> E[Irrelevance logit]
    D --> F[Bounded semantic quality]
    E --> G[Irrelevance probability]
```

$$
h_i=Encoder_\phi(q,a_i),\quad z_i^r=w_r^Th_i+b_r,\quad z_i^I=w_I^Th_i+b_I
$$

The encoder sees one query-ad pair at a time; a batch of 20 pairs corresponds to one slate. It does not see other products' attributes unless explicitly supplied. It cannot reproduce all list-dependent preferences (e.g., diversity or redundancy) of a full-slate teacher. This is a representational limitation, not just a loss issue.

### 6.2 RankNet loss

Suppose teacher prefers A > B > C > D, but student scores are A=0.4, B=0.8, C=0.3, D=0.5. For A preferred to B:

$$
L_{AB}=\log(1+\exp(z_B-z_A))=\log(1+e^{0.4})\approx0.913
$$

The gradient increases A's score and decreases B's score. Average over valid preference pairs:

$$
L_{rank}=\frac1{|\mathcal P|}\sum_{(i,j)\in\mathcal P}\log(1+\exp(z_j^r-z_i^r))
$$

RankNet is invariant to a shared additive shift, but **not** to scaling the logits. Both operations can preserve ordering; scaling nevertheless changes the loss. A raw rank logit can be negative or have arbitrary offsets and is unsuitable as a direct bid multiplier.

### 6.3 Absolute irrelevance distillation

If the teacher's $pIrrel=0.94$ and the student predicts 0.60, use a Bernoulli KL divergence or equivalent soft-label BCE:

$$
L_I=D_{KL}(\mathrm{Bern}(p_T^I)\parallel\mathrm{Bern}(\sigma(z_S^I)))
$$

$$
BCE(p_S,p_T)=-p_T\log p_S-(1-p_T)\log(1-p_S)
$$

The teacher's uncertainty is retained. If temperature distillation is used, soften teacher and student consistently and validate temperature; the initial implementation can simply use $T=1$.

### 6.4 Quality matching and combined loss

The source document suggests MSE matching teacher quality logits. An implementation clarification is necessary because a listwise permutation does not itself define a numerical teacher logit. Prefer a meaningful pointwise target such as the expected ESCI gain:

$$
L_q=\frac1M\sum_i(\sigma(z_i^r)-q_{T,i})^2
$$

$$
L_S=\lambda_l L_{rank}+\lambda_I L_I+\lambda_q L_q
$$

The absolute quality loss anchors a bid-compatible positive score. A different design is to distill all four relevance probabilities with categorical KL and compute $q$ and $pIrrel$ from one head, ensuring their consistency. Compare this with the original two-head design rather than assuming it is superior.

```python
# Illustrative one-slate loss; ordered pairs from teacher, excluding ties.
import torch
import torch.nn.functional as F

def student_loss(rank_logits, irrel_logits, teacher_quality,
                 teacher_irrel, preferred, dispreferred):
    if preferred.numel():
        rank = F.softplus(rank_logits[dispreferred]
                          - rank_logits[preferred]).mean()
    else:
        rank = rank_logits.sum() * 0.0
    irrel = F.binary_cross_entropy_with_logits(
        irrel_logits.float(), teacher_irrel.float())
    quality = F.mse_loss(rank_logits.float().sigmoid(),
                         teacher_quality.float())
    return rank + irrel + quality  # tune weights on development data
```

Train with grouped query batches, dynamic padding or length bucketing, mixed precision, and initial encoder LR 3e-5–5e-5 for 2–3 epochs. Use gradient accumulation if slate batches exceed memory. Track loss components, validation metrics and seeds. Mixing real source/local labels with teacher labels is an additional control; it helps anchor supervision when pseudo-labels are imperfect.

### 6.5 Required student ablations

| Variant | Purpose |
|---|---|
| Direct supervised student | Does distillation outperform direct US + seed training? |
| RankNet only | Measures relative ranking transfer; not an absolute auction probability model. |
| Pointwise only | Measures the benefit of soft relevance supervision without permutations. |
| Hybrid | Tests incremental value of listwise preferences. |
| Teacher itself | Establishes a quality and cost reference, not a guaranteed upper bound. |

## 7. Step 6 — Calibration and serving

For the irrelevance head, fit a held-out local calibration model:

$$
\widehat p_I=\sigma(\gamma z_I+\delta)
$$

Evaluate reliability diagrams, binary Brier score and ECE for the event $Y=I$. A four-class alternative is temperature scaling with held-out categorical labels. For semantic quality, calibrate against observed ESCI gain (e.g., mean gain by predicted-score bin); it is not a Bernoulli event unless defined that way. A sigmoid alone does not calibrate it. Never claim calibrated CTR from this dataset.

For online inference: retrieve 20–50 eligible products, serialize them, batch through the student, apply the calibration layer, enforce quality eligibility and pass outputs to the auction. Benchmark ONNX/TensorRT FP16 and INT8 where supported, checking accuracy parity, batch/token length, P50/P95/P99 latency, throughput and peak memory. The original document's <=20 ms P99 for a 20-ad slate is an engineering target, not a demonstrated result.

## 8. Step 7 — Design the cold-start auction

### 8.1 Minimal one-score auction

$$
s_i=b_i\hat q_i
$$

This is a relevance-weighted bid, not expected revenue. A common positive multiplier $\theta_1$ has no effect on ordering by itself.

| Ad | Bid | Quality | Bid × quality |
|---|---:|---:|---:|
| A — relevant | 1 | 0.80 | 0.80 |
| B — moderately relevant | 2 | 0.60 | 1.20 |
| C — irrelevant | 15 | 0.10 | 1.50 |

C wins even though its semantic quality is low. A hard quality threshold, e.g. $\hat q\ge 0.2$, prevents this example. A separate irrelevance threshold can be more directly aligned with the defect policy.

### 8.2 Decoupled auction

$$
s_i=\theta_1b_i\hat q_i+\theta_2\hat q_i-\theta_3\hat p_{I,i},\qquad \hat p_{I,i}\le\tau_I
$$

The extra quality reward and irrelevance penalty can be tuned separately. A finite soft penalty alone can still be overwhelmed by a high bid. A hard eligibility gate solves that problem for ads actually detected as irrelevant. It does not guarantee perfect filtering if the classifier makes errors.

The student outputs are bid-independent. Assuming $\theta_1\hat q_i>0$ and fixed competitors, a critical bid for the next eligible score is:

$$
b_i^*=\frac{s_{next}-\theta_2\hat q_i+\theta_3\hat p_{I,i}}{\theta_1\hat q_i}
$$

Apply the actual mechanism's minimum bid/reserve, tie handling and last-slot rule. Only award a slot when the bid meets eligibility and pricing requirements; do not rely on clipping a price to the bid to fix an invalid allocation. This is a simplified GSP-style mechanism, not a general proof of truthful bidding or incentive compatibility.

## 9. Step 8 — Synthetic auction replay (not real behavioral evaluation)

ESCI does not include bids or actual clicks. Use a deterministic, independently specified simulator with common random seeds across competing models.

- Sample bids independently, e.g. lognormal with $\mu=0$, $\sigma=0.6$.
- Stress-test by multiplying irrelevant/complementary bids by 1.5–2, using held-out relevance labels only inside the simulator.
- Define an assumed reference CTR by ESCI class: E=0.12, S=0.05, C=0.02, I=0.002.
- Let $e(k)=1/\log_2(k+1)$ for slots numbered from one.

$$
P_{sim}(click\mid y,k)=e(k)r_{sim}(y)
$$

For example, if we want a synthetic CTR proxy from the teacher distribution, use:

$$
\widehat{CTR}_{proxy}=0.12P(E)+0.05P(S)+0.02P(C)+0.002P(I)
$$

This is coherent with the chosen simulator assumptions but does not establish real-world CTR. Keep simulated ground truth based on independently held-out labels, not the competing model's own predictions. Sensitivity-test alternative class CTR mappings, examination curves and bid distributions; otherwise the simulation mechanically favors models that recover the relevance labels.

For query set $Q$ and displayed slots, compute expected clicks and revenue:

$$
Clicks_{sim}=\sum_{q,k}P_{sim}(click\mid y_{qk},k)
$$

$$
RevenuePer1000Queries=\frac{1000}{|Q|}\sum_{q,k}CPC_{qk}P_{sim}(click\mid y_{qk},k)
$$

Use an explicit denominator for irrelevance (per shown ad or per query) and report fill rate, so filtering every ad cannot look like a business success. Expected clicks are an engagement proxy, not a full welfare measure.

## 10. Evaluation and execution plan

| Layer | Metrics and controls |
|---|---|
| Relevance | nDCG@5/10 with specified gains, macro F1, irrelevance PR-AUC, recall at high precision |
| Transfer | Source-to-target gap, local-label efficiency curves, seen/unseen products and brands, language/negation/attribute slices |
| Distillation | Direct small-model comparison, teacher retention, pseudo-label failure and agreement, loss ablations |
| Calibration | Irrelevance Brier/ECE, quality reliability against expected gain |
| Auction | Simulated revenue per 1,000 queries, expected clicks, fill, top-K irrelevance, CPC, Pareto frontier |
| Serving | P50/P95/P99 slate latency, throughput, VRAM, quantization quality delta |

Sweep auction weights and thresholds on development data and report held-out test performance; use query-level paired bootstrap intervals and multiple seeds. Do not presuppose that the decoupled auction strictly dominates the simple one.

### 10.1 Suggested five-phase implementation

| Phase | Deliverable |
|---|---|
| 1 | ESCI loader, strict query splits, direct encoder baseline, evaluation harness |
| 2 | Zero/few-shot teacher, pointwise logit extraction, listwise parser and failure tracking |
| 3 | QLoRA teacher adaptation and local sample-efficiency experiments |
| 4 | Pseudo-label generation, small student, rank/pointwise/hybrid ablations |
| 5 | Calibration, auction simulation and inference benchmarking |

### 10.2 Repository sketch

```text
semantic-ads-transfer/
  configs/        # model, split, seed, loss and auction configs
  data/           # ESCI joins, serialization, query splits
  teacher/        # prompts, SFT, scoring, permutation parser
  student/        # architecture, distillation objectives, training
  evaluation/     # relevance, transfer, reliability, bootstrap
  auction/        # eligibility, pricing, independent synthetic replay
  serving/        # export, parity checks, latency benchmarking
  reports/        # experiment manifests, plots and model cards
```

## 11. What we can and cannot conclude

**Can demonstrate:** semantic cross-market transfer, sample efficiency, pseudo-label distillation, relevance ranking and calibration, simulated auction trade-offs and measured serving performance.

**Cannot demonstrate from ESCI alone:** real CTR prediction, local behavioral calibration, actual revenue or engagement uplift, or real marketplace launch outcomes.

The teacher outputs expected semantic relevance and irrelevance probability; it does not learn eCTR. The project is valuable on its own as a relevance-focused cold-start system. If mature-market clicks are available, we can build a substantially stronger behavioral version (see the companion document).

## References and provenance

- Original supplied design: *ML Design Document: Cross-Market LLM Ad Re-Ranking & Distillation for Cold-Start Marketplaces*, and our follow-up walkthrough.
- Amazon Shopping Queries Dataset: https://github.com/amazon-science/esci-data
- Sun et al., *Is ChatGPT Good at Search? Investigating Large Language Models as Re-Ranking Agents* (RankGPT), EMNLP 2023: https://aclanthology.org/2023.emnlp-main.923/
- RankNet: Burges et al., *Learning to Rank using Gradient Descent* (2005).

This is a proposed experiment specification and study guide, not a report of completed runs. Source counts and model options are retained as planning inputs; no dataset download, training or benchmarking was performed in producing this file.
