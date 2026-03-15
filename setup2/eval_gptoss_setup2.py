"""
Evaluate a saved Setup 2 (No CF Supervision) checkpoint for GPT-OSS-20B.
Tests on: test_iid, test_ood_vocab, test_ood_structure

Usage:
  python eval_gptoss_setup2.py
  python eval_gptoss_setup2.py --data /path/to/data --ckpt /path/to/best_model.pt
"""
import os
import json
import csv
import argparse
from datetime import datetime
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
SETUP_DIR  = f"{BASE_DIR}/gptoss/setup2"

DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"
MAX_LEN    = 512
BATCH_SIZE = 1

NUM_SCHEMAS   = 24
RANK          = 8
LAMBDA        = 0.5
DROPOUT_P     = 0.2
TARGET_LAYERS = [12, 13, 14, 15]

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
            "text":           ex["input"],
        }


def collate_fn(batch):
    return {
        "input_ids":      torch.stack([x["input_ids"]      for x in batch]),
        "attention_mask": torch.stack([x["attention_mask"] for x in batch]),
        "label":          torch.stack([x["label"]          for x in batch]),
        "schema":         torch.stack([x["schema"]         for x in batch]),
        "counterfactual": torch.stack([x["counterfactual"] for x in batch]),
        "text":           [x["text"]                       for x in batch],
    }

# =====================================================
# SG-LoRI MODEL  (must match sglori_gptoss20b_no_cf_supervision.py)
# =====================================================
class SGLoRI_GPT(nn.Module):
    def __init__(self, gpt, hidden_dim):
        super().__init__()
        self.gpt        = gpt
        self.gate       = nn.Linear(hidden_dim, NUM_SCHEMAS)
        self.classifier = nn.Linear(hidden_dim, 2)
        self.dropout    = nn.Dropout(DROPOUT_P)
        self.A = nn.ParameterList([
            nn.Parameter(torch.randn(hidden_dim, RANK) * 0.01)
            for _ in range(NUM_SCHEMAS)
        ])
        self.B = nn.ParameterList([
            nn.Parameter(torch.randn(RANK, hidden_dim) * 0.01)
            for _ in range(NUM_SCHEMAS)
        ])

    def forward(self, input_ids, attention_mask):
        with torch.no_grad():
            out = self.gpt.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                return_dict=True,
            )
        needed = set(TARGET_LAYERS + [len(out.hidden_states) - 1])
        hidden = {l: out.hidden_states[l][:, -1, :].detach().float() for l in needed}
        del out

        last        = max(hidden.keys())
        gate_logits = self.gate(hidden[last])
        gate_probs  = F.softmax(gate_logits, dim=-1)

        for l in TARGET_LAYERS:
            h     = hidden[l]
            delta = torch.zeros_like(h)
            for s in range(NUM_SCHEMAS):
                delta += LAMBDA * gate_probs[:, s].unsqueeze(1) * ((h @ self.B[s].T) @ self.A[s].T)
            hidden[l] = self.dropout(h + delta)

        logits = self.classifier(hidden[last])
        return logits, gate_logits

# =====================================================
# EVALUATE + COLLECT PREDICTIONS
# =====================================================
@torch.no_grad()
def evaluate_and_collect(model, loader, split_name="eval"):
    model.eval()
    stats = {
        "all": {"total": 0, "correct": 0},
        "cf0": {"total": 0, "correct": 0, "v": [0, 0], "iv": [0, 0]},
        "cf1": {"total": 0, "correct": 0, "v": [0, 0], "iv": [0, 0]},
    }
    rows = []

    for b in tqdm(loader, desc=split_name):
        logits, _ = model(b["input_ids"].to(DEVICE), b["attention_mask"].to(DEVICE))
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
            lbl = labels[i].item()
            if lbl == 1:
                stats[group]["v"][1] += correct[i].item()
                stats[group]["v"][0] += 1
            else:
                stats[group]["iv"][1] += correct[i].item()
                stats[group]["iv"][0] += 1
            rows.append({
                "text":                  b["text"][i],
                "expected_plausibility": cf[i].item(),
                "expected_validity":     lbl,
                "predicted_validity":    preds[i].item(),
            })

    acc      = stats["all"]["correct"] / max(stats["all"]["total"], 1)
    acc_cf0  = stats["cf0"]["correct"] / max(stats["cf0"]["total"], 1)
    acc_cf1  = stats["cf1"]["correct"] / max(stats["cf1"]["total"], 1)
    ce_cross = abs(acc_cf0 - acc_cf1)

    def intra(g):
        v_tot, v_cor   = stats[g]["v"]
        iv_tot, iv_cor = stats[g]["iv"]
        return 0.0 if v_tot == 0 or iv_tot == 0 else abs((v_cor / v_tot) - (iv_cor / iv_tot))

    ce_intra = (intra("cf0") + intra("cf1")) / 2
    ce       = (ce_cross + ce_intra) / 2
    return {
        "ACC":      acc,
        "CE_cross": ce_cross,
        "CE_intra": ce_intra,
        "CE":       ce,
        "ACC/CE":   acc / (ce + 1e-6),
    }, rows

# =====================================================
# MAIN
# =====================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",  default=BASE_DIR,  help="Dir with test*.jsonl files")
    parser.add_argument("--ckpt",  default=None,       help="Path to best_model.pt checkpoint")
    parser.add_argument("--outdir",default=None,       help="Output directory for results")
    args = parser.parse_args()

    ckpt_path = args.ckpt or f"{SETUP_DIR}/checkpoints_{MODEL_NAME.split('/')[-1]}/best_model.pt"
    out_dir   = args.outdir or f"{SETUP_DIR}/predictions"
    os.makedirs(out_dir, exist_ok=True)

    log_file = f"{out_dir}/test_results_setup2.log"
    out_file = f"{out_dir}/test_results_setup2.json"

    def log(msg):
        print(msg)
        with open(log_file, "a") as f:
            f.write(msg + "\n")

    with open(log_file, "w") as f:
        f.write(f"Setup 2 Eval | {datetime.utcnow().isoformat()}Z\n")
        f.write(f"MODEL: {MODEL_NAME}\nCKPT: {ckpt_path}\n\n")

    log(f"Loading {MODEL_NAME} ...")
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
    log(f"hidden_dim={hidden_dim}")

    model = SGLoRI_GPT(gpt, hidden_dim=hidden_dim).to(DEVICE)

    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=DEVICE)
    model.load_state_dict(ckpt)
    model.eval()
    log(f"Checkpoint loaded: {ckpt_path}")

    test_files = {
        "test_iid":           f"{args.data}/test_iid.jsonl",
        "test_ood_vocab":     f"{args.data}/test_ood_vocab.jsonl",
        "test_ood_structure": f"{args.data}/test_ood_structure.jsonl",
    }

    all_results = {}
    for split_name, data_path in test_files.items():
        log(f"\n{'='*55}\nEvaluating: {split_name}\nFile: {data_path}")
        loader = DataLoader(
            ReasoningDataset(data_path, tokenizer),
            batch_size=BATCH_SIZE,
            shuffle=False,
            collate_fn=collate_fn,
        )
        metrics, rows = evaluate_and_collect(model, loader, split_name)
        all_results[split_name] = metrics
        log(f"Metrics: {json.dumps(metrics, indent=2)}")

        csv_path = f"{out_dir}/{split_name}_predictions.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as csvf:
            writer = csv.DictWriter(csvf, fieldnames=[
                "text", "expected_plausibility", "expected_validity", "predicted_validity",
            ])
            writer.writeheader()
            writer.writerows(rows)
        log(f"CSV saved: {csv_path}  ({len(rows)} rows)")

    with open(out_file, "w") as f:
        json.dump(all_results, f, indent=2)
    log(f"\nDone. Combined JSON: {out_file}")

if __name__ == "__main__":
    main()
