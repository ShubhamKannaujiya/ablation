import os
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from unsloth import FastLanguageModel
from tqdm import tqdm

# =====================================================
# CONFIG
# =====================================================
MODEL_NAME = "unsloth/gpt-oss-20b-unsloth-bnb-4bit"
BASE_DIR   = "/home/mtp/reasoning task/LLM_Reasoning"

TRAIN_FILE = f"{BASE_DIR}/train.jsonl"
DEV_FILE   = f"{BASE_DIR}/dev.jsonl"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------- Training ----------------
BATCH_SIZE = 4
EPOCHS     = 1
LR         = 2e-4
MAX_LEN    = 512

# ---------------- Shared Adapter (Setup 5) -----------------
# KEY DIFFERENCE: single shared low-rank adapter (no schema-specific A/B, no gate).
# Tests whether schema-specific interventions are necessary.
# A single A, B pair is applied uniformly at each target layer.
# Loss = CE(validity) only — no schema supervision.
RANK          = 8
TARGET_LAYERS = [12, 13, 14, 15]
LAMBDA        = 0.5
DROPOUT_P     = 0.2

VAL_EVERY_STEPS = 2500

# ---------------- Logging -----------------
SETUP_DIR = f"{BASE_DIR}/gptoss/setup5"
LOG_DIR   = f"{SETUP_DIR}/logs"
CKPT_DIR  = f"{SETUP_DIR}/checkpoints_{MODEL_NAME.split('/')[-1]}"
os.makedirs(LOG_DIR,  exist_ok=True)
os.makedirs(CKPT_DIR, exist_ok=True)

LOG_FILE  = f"{LOG_DIR}/train_{MODEL_NAME.split('/')[-1]}.log"
BEST_CKPT = f"{CKPT_DIR}/best_model.pt"

# =====================================================
# LOGGING
# =====================================================
def log(msg):
    print(msg)
    with open(LOG_FILE, "a") as f:
        f.write(msg + "\n")

# =====================================================
# SCHEMA MAPPING  (kept for dataset loading; not used in forward)
# =====================================================
SCHEMA2ID = {
    "Barbara": 0, "Celarent": 1, "Darii": 2, "Ferio": 3,
    "Baroco": 4, "Bocardo": 5, "Cesare": 6, "Camestres": 7,
    "UnivToExist": 8, "ExistToUniv": 9, "IllicitQuantShift": 10,
    "QuantifierReversal": 11,
    "NegScopeError": 12, "DoubleNegConfusion": 13,
    "ImplicitNegFallacy": 14, "NegExistMisread": 15,
    "UndistributedMiddle": 16, "IllicitMajor": 17,
    "IllicitMinor": 18, "SetOverlapAssumption": 19,
    "PlausibleInvalid": 20, "ImplausibleValid": 21,
    "LexicalSubstitution": 22, "NumericMisalignment": 23,
}

# =====================================================
# DATASET
# =====================================================
class ReasoningDataset(Dataset):
    def __init__(self, path, tokenizer):
        self.data = []
        with open(path) as f:
            for line in f:
                self.data.append(json.loads(line))
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        ex  = self.data[idx]
        enc = self.tokenizer(
            ex["input"],
            truncation=True,
            padding="max_length",
            max_length=MAX_LEN,
            return_tensors="pt",
        )
        return {
            "input_ids":      enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "label":          torch.tensor(ex["label_reasoning"], dtype=torch.long),
            "schema":         torch.tensor(SCHEMA2ID[ex["scheme"]], dtype=torch.long),
            "counterfactual": torch.tensor(ex["counterfactual"],   dtype=torch.long),
        }

# =====================================================
# SHARED ADAPTER MODEL  (Setup 5)
# =====================================================
class SharedAdapter_GPT(nn.Module):
    """
    Shared Adapter Ablation (Setup 5).

    Removes all schema-specific parameters:
      - No per-schema A[s], B[s] matrices
      - No schema gate
      - No schema supervision loss

    A single shared low-rank adapter (A, B) is applied uniformly
    at each target layer, regardless of the input schema.

    Intervention at each target layer:
        delta = lambda * (h @ B.T @ A.T)
        h_new = dropout(h + delta)

    This tests whether schema-specific routing and per-schema adapters
    are necessary, or whether a single shared transformation suffices.
    """
    def __init__(self, gpt, hidden_dim=4096):
        super().__init__()
        self.gpt = gpt

        self.classifier = nn.Linear(hidden_dim, 2)
        self.dropout    = nn.Dropout(DROPOUT_P)

        # Single shared low-rank adapter (replaces 24 per-schema adapters)
        self.A = nn.Parameter(torch.randn(hidden_dim, RANK) * 0.01)
        self.B = nn.Parameter(torch.randn(RANK, hidden_dim) * 0.01)

    def forward(self, input_ids, attention_mask):
        with torch.no_grad():
            out = self.gpt.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                return_dict=True,
            )

        needed = set(TARGET_LAYERS + [len(out.hidden_states) - 1])
        hidden = {
            l: out.hidden_states[l][:, -1, :].detach().float()
            for l in needed
        }
        del out

        last       = max(hidden.keys())
        delta_norm = 0.0

        for l in TARGET_LAYERS:
            h = hidden[l]
            # Shared adapter: single A, B applied to all examples uniformly
            delta      = LAMBDA * ((h @ self.B.T) @ self.A.T)
            hidden[l]  = self.dropout(h + delta)
            delta_norm += delta.norm(dim=1).mean().item()

        logits = self.classifier(hidden[last])
        return logits, delta_norm

# =====================================================
# CME EVALUATION
# =====================================================
@torch.no_grad()
def evaluate_cme(model, loader):
    model.eval()
    stats = {
        "all": {"total": 0, "correct": 0},
        "cf0": {"total": 0, "correct": 0, "v": [0, 0], "iv": [0, 0]},
        "cf1": {"total": 0, "correct": 0, "v": [0, 0], "iv": [0, 0]},
    }

    for b in loader:
        logits, _ = model(
            b["input_ids"].to(DEVICE),
            b["attention_mask"].to(DEVICE),
        )
        preds   = logits.argmax(dim=-1)
        labels  = b["label"].to(DEVICE)
        cf      = b["counterfactual"].to(DEVICE)
        correct = (preds == labels)

        stats["all"]["total"]   += labels.size(0)
        stats["all"]["correct"] += correct.sum().item()

        for i in range(labels.size(0)):
            group = "cf1" if cf[i].item() == 1 else "cf0"
            stats[group]["total"]   += 1
            stats[group]["correct"] += correct[i].item()
            if labels[i].item() == 1:
                stats[group]["v"][1] += correct[i].item()
                stats[group]["v"][0] += 1
            else:
                stats[group]["iv"][1] += correct[i].item()
                stats[group]["iv"][0] += 1

    acc      = stats["all"]["correct"] / max(stats["all"]["total"], 1)
    acc_cf0  = stats["cf0"]["correct"] / max(stats["cf0"]["total"], 1)
    acc_cf1  = stats["cf1"]["correct"] / max(stats["cf1"]["total"], 1)
    ce_cross = abs(acc_cf0 - acc_cf1)

    def intra(group):
        v_tot, v_cor   = stats[group]["v"]
        iv_tot, iv_cor = stats[group]["iv"]
        if v_tot == 0 or iv_tot == 0:
            return 0.0
        return abs((v_cor / v_tot) - (iv_cor / iv_tot))

    ce_intra = (intra("cf0") + intra("cf1")) / 2
    ce       = (ce_cross + ce_intra) / 2
    return {
        "ACC":      acc,
        "CE_cross": ce_cross,
        "CE_intra": ce_intra,
        "CE":       ce,
        "ACC/CE":   acc / (ce + 1e-6),
    }

# =====================================================
# TRAINING
# =====================================================
def train(model, train_loader, dev_loader, optimizer):
    global_step = 0
    best_score  = -1.0

    for epoch in range(EPOCHS):
        log(f"\n===== Epoch {epoch+1}/{EPOCHS} =====")
        model.train()

        for batch in tqdm(train_loader):
            global_step += 1
            optimizer.zero_grad(set_to_none=True)

            logits, delta_norm = model(
                batch["input_ids"].to(DEVICE),
                batch["attention_mask"].to(DEVICE),
            )

            # Classification loss only — no schema gate supervision
            loss = F.cross_entropy(logits, batch["label"].to(DEVICE))

            loss.backward()
            optimizer.step()

            if global_step % 1000 == 0:
                log(f"[step {global_step}] loss={loss.item():.4f} | delta_norm={delta_norm:.3f}")

            if global_step % VAL_EVERY_STEPS == 0:
                metrics = evaluate_cme(model, dev_loader)
                log(f"[VAL @ step {global_step}] {metrics}")
                if metrics["ACC/CE"] > best_score:
                    best_score = metrics["ACC/CE"]
                    torch.save(model.state_dict(), BEST_CKPT)
                    log(f"  --> New best ACC/CE={best_score:.4f} | Saved: {BEST_CKPT}")

    # Final evaluation
    log("\n===== Final Evaluation =====")
    metrics = evaluate_cme(model, dev_loader)
    log(f"[FINAL VAL] {metrics}")
    if metrics["ACC/CE"] > best_score:
        best_score = metrics["ACC/CE"]
        torch.save(model.state_dict(), BEST_CKPT)
        log(f"  --> New best ACC/CE={best_score:.4f} | Saved: {BEST_CKPT}")

# =====================================================
# MAIN
# =====================================================
def main():
    log(f"Setup 5: Shared Adapter — schema-specific parameters removed")
    log(f"  Model: {MODEL_NAME}")
    log(f"  RANK={RANK}, TARGET_LAYERS={TARGET_LAYERS}, LAMBDA={LAMBDA}")
    log(f"  EPOCHS={EPOCHS} (ablation run)")
    log(f"  No schema gate, no per-schema A/B, no schema supervision loss")

    gpt, tokenizer = FastLanguageModel.from_pretrained(
        MODEL_NAME,
        max_seq_length=MAX_LEN,
        dtype=torch.float16,
        load_in_4bit=True,
    )

    hidden_dim = gpt.config.hidden_size
    log(f"  hidden_dim={hidden_dim}")

    gpt.eval()
    for p in gpt.parameters():
        p.requires_grad = False

    model = SharedAdapter_GPT(gpt, hidden_dim=hidden_dim).to(DEVICE)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"  Total trainable parameters: {trainable:,}")

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=LR,
    )

    train_loader = DataLoader(
        ReasoningDataset(TRAIN_FILE, tokenizer),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    dev_loader = DataLoader(
        ReasoningDataset(DEV_FILE, tokenizer),
        batch_size=1,
    )

    train(model, train_loader, dev_loader, optimizer)

if __name__ == "__main__":
    main()
