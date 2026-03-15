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
DROPOUT_P  = 0.2

VAL_EVERY_STEPS = 2500

# ---------------- Schema mapping -----------------
SCHEMA2ID = {
    "Barbara": 0, "Baroco": 1, "Bocardo": 2, "Camestres": 3,
    "Celarent": 4, "Cesare": 5, "Darii": 6, "DoubleNegConfusion": 7,
    "ExistToUniv": 8, "Ferio": 9, "IllicitMajor": 10, "IllicitMinor": 11,
    "IllicitQuantShift": 12, "ImplausibleValid": 13, "ImplicitNegFallacy": 14,
    "LexicalSubstitution": 15, "NegExistMisread": 16, "NegScopeError": 17,
    "NumericMisalignment": 18, "PlausibleInvalid": 19, "QuantifierReversal": 20,
    "SetOverlapAssumption": 21, "UndistributedMiddle": 22, "UnivToExist": 23,
}
NUM_SCHEMAS = 24

# ---------------- Logging -----------------
SETUP_DIR = f"{BASE_DIR}/gptoss/setup4"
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
            "counterfactual": torch.tensor(ex["counterfactual"],  dtype=torch.long),
            "scheme_id":      torch.tensor(SCHEMA2ID[ex["scheme"]], dtype=torch.long),
        }

# =====================================================
# CLASSIFIER MODEL  (Setup 4 — no SG-LoRI intervention)
# =====================================================
class FrozenClassifier(nn.Module):
    """
    Setup 4: Plain linear classifier on frozen GPT-OSS-20B.

    KEY DIFFERENCES from base SG-LoRI:
      - No schema gate
      - No per-schema A/B low-rank matrices
      - No hidden-state intervention at target layers
      - Three classification heads: validity, scheme, counterfactual
      - Does NOT use output_hidden_states=True (only last_hidden_state needed)

    This ablation tests whether improvements come from the SG-LoRI
    intervention mechanism itself, or simply from multi-task training
    with a classifier.

    Loss = CE(validity) + 0.3 * CE(scheme) + 0.3 * CE(counterfactual)
    """
    def __init__(self, gpt, hidden_dim):
        super().__init__()
        self.gpt         = gpt
        self.dropout     = nn.Dropout(DROPOUT_P)
        self.classifier  = nn.Linear(hidden_dim, 2)
        self.scheme_head = nn.Linear(hidden_dim, NUM_SCHEMAS)
        self.cf_head     = nn.Linear(hidden_dim, 2)

    def forward(self, input_ids, attention_mask):
        with torch.no_grad():
            out = self.gpt.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=False,
                return_dict=True,
            )
        h = out.last_hidden_state[:, -1, :].detach().float()
        del out
        d = self.dropout(h)
        return self.classifier(d), self.scheme_head(d), self.cf_head(d)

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
        logits, _, _ = model(b["input_ids"].to(DEVICE), b["attention_mask"].to(DEVICE))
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

            logits, scheme_logits, cf_logits = model(
                batch["input_ids"].to(DEVICE),
                batch["attention_mask"].to(DEVICE),
            )

            loss = (
                F.cross_entropy(logits,        batch["label"].to(DEVICE))
                + 0.3 * F.cross_entropy(scheme_logits, batch["scheme_id"].to(DEVICE))
                + 0.3 * F.cross_entropy(cf_logits,     batch["counterfactual"].to(DEVICE))
            )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            if global_step % 1000 == 0:
                log(f"[step {global_step}] loss={loss.item():.4f}")

            if global_step % VAL_EVERY_STEPS == 0:
                metrics = evaluate_cme(model, dev_loader)
                log(f"[VAL @ step {global_step}] {metrics}")
                if metrics["ACC/CE"] > best_score:
                    best_score = metrics["ACC/CE"]
                    torch.save(model.state_dict(), BEST_CKPT)
                    log("Saved best model (by ACC/CE)")

        # Evaluate at end of each epoch
        metrics = evaluate_cme(model, dev_loader)
        log(f"[END epoch {epoch+1}] {metrics}")
        if metrics["ACC/CE"] > best_score:
            best_score = metrics["ACC/CE"]
            torch.save(model.state_dict(), BEST_CKPT)
            log("Saved best model (by ACC/CE)")

# =====================================================
# MAIN
# =====================================================
def main():
    log(f"Setup 4: Plain classifier — no SG-LoRI intervention")
    log(f"  Model: {MODEL_NAME}")

    gpt, tokenizer = FastLanguageModel.from_pretrained(
        MODEL_NAME,
        max_seq_length=MAX_LEN,
        dtype=torch.float16,
        load_in_4bit=True,
    )
    gpt.eval()
    for p in gpt.parameters():
        p.requires_grad = False

    hidden_dim = gpt.config.hidden_size
    log(f"  hidden_dim={hidden_dim}")

    model = FrozenClassifier(gpt, hidden_dim=hidden_dim).to(DEVICE)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"  Total trainable parameters: {trainable:,}")

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=LR,
        weight_decay=0.01,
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
