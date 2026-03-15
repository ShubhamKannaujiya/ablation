# GPT-OSS SG-LoRI Ablation Setups

This folder contains GPT-OSS-20B variants of SG-LoRI setups 2–5. Each setup is an ablation of the base SG-LoRI model, isolating the contribution of a specific design choice.

**Base model:** `unsloth/gpt-oss-20b-unsloth-bnb-4bit`
---

## Baseline SG-LoRI (Setup 1 — reference)

**Training loss:**
```
loss = CE(validity_logits, labels) + 0.5 × CE(gate_logits, schema_ids)
```

---

## Setup 2 — No Counterfactual (Schema Gate) Supervision

**Folder:** `setup2/`
**Training:** `sglori_gptoss20b_no_cf_supervision.py`
**Evaluation:** `eval_gptoss_setup2.py`

**What changed from baseline:**
The model architecture is **identical** to the base SG-LoRI (same 24 per-schema A/B matrices, same gate, same target layers). The only change is the training loss:

```python
# Baseline:
loss = CE(validity_logits, labels) + 0.5 × CE(gate_logits, schema_ids)

# Setup 2:
loss = CE(validity_logits, labels)   # gate supervision removed
```
---

## Setup 3 — Full Linear Transformation

**Folder:** `setup3/`
**Training:** `sglori_gptoss20b_full_linear.py`
**Evaluation:** `eval_gptoss_setup3.py`

**What changed from baseline:**
The low-rank A/B decomposition (rank = 8, so `hidden × 8` + `8 × hidden`) is replaced with a **full `hidden × hidden` weight matrix** per schema:

```python
# Baseline (low-rank):
delta += gate_prob_s × ((h @ B[s].T) @ A[s].T)   # rank-8 bottleneck

# Setup 3 (full linear):
delta += gate_prob_s × (h @ W[s].T)               # full hidden_dim × hidden_dim
```

The gate, classifier, target layers, and training loss (CE + 0.5 × gate CE) are **unchanged**.


---

## Setup 4 — Classifier Only (No SG-LoRI Intervention)

**Folder:** `setup4/`
**Training:** `classifier_gptoss20b.py`
**Evaluation:** `eval_gptoss_setup4.py`

**What changed from baseline:**
The entire SG-LoRI intervention mechanism is removed. There are no A/B matrices, no schema gate, and no target-layer hidden-state modifications. The model is just a **plain linear classifier** on top of the frozen LLM's last token representation, with three classification heads trained jointly:


---

## Setup 5 — Shared Adapter (No Schema-Specific Parameters)

**Folder:** `setup5/`
**Training:** `sglori_gptoss20b_shared_adapter.py`
**Evaluation:** `eval_gptoss_setup5.py`

**What changed from baseline:**
All schema-specific parameters are removed. Instead of 24 separate A[s]/B[s] adapter pairs gated by a schema router, a **single shared A, B pair** is applied uniformly at each target layer regardless of the input schema:

```python
# Baseline (schema-specific):
delta = Σ_s gate_prob_s × ((h @ B[s].T) @ A[s].T)   # 24 adapters, gated

# Setup 5 (shared):
delta = LAMBDA × ((h @ B.T) @ A.T)                   # 1 adapter, no gate
```



###finetuning
```bash
# Setup 2 (no CF supervision)
python gptoss/setup2/sglori_gptoss20b_no_cf_supervision.py

# Setup 3 (full linear)
python gptoss/setup3/sglori_gptoss20b_full_linear.py

# Setup 4 (classifier only)
python gptoss/setup4/classifier_gptoss20b.py

# Setup 5 (shared adapter)
python gptoss/setup5/sglori_gptoss20b_shared_adapter.py
```

### Evaluation (after training)

```bash
# Setup 2
python gptoss/setup2/eval_gptoss_setup2.py

# Setup 3
python gptoss/setup3/eval_gptoss_setup3.py

# Setup 4
python gptoss/setup4/eval_gptoss_setup4.py

# Setup 5
python gptoss/setup5/eval_gptoss_setup5.py
```


