"""
আধুনিক NLP: Transformer Fine-tuning (Hugging Face)

১) ডেমো (IMDB ইংরেজি sentiment, ছোট অংশ নিয়ে CPU-তেও চলে):
     python finetune_text.py
২) নিজের CSV (কলাম: text,label), যেমন বাংলা sentiment:
     python finetune_text.py --csv my_data.csv --model csebuetnlp/banglabert --epochs 3
   বহুভাষিক বিকল্প: --model xlm-roberta-base
"""
import argparse, json
from pathlib import Path
import numpy as np
import torch
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score, classification_report
from transformers import (AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments,
                          Trainer, DataCollatorWithPadding, EarlyStoppingCallback, set_seed)

p = argparse.ArgumentParser()
p.add_argument("--model", default="distilbert-base-uncased")
p.add_argument("--csv", default=None)
p.add_argument("--epochs", type=int, default=2)
p.add_argument("--max-len", type=int, default=128)
p.add_argument("--batch-size", type=int, default=16)
p.add_argument("--lr", type=float, default=3e-5)
p.add_argument("--demo-size", type=int, default=2000)
p.add_argument("--out", default="outputs/text")
a = p.parse_args()
set_seed(42)

# ---------- ডেটা ----------
if a.csv:
    ds = load_dataset("csv", data_files=a.csv)["train"]
    labels = sorted(set(ds["label"]), key=str)
    l2i = {l: i for i, l in enumerate(labels)}
    ds = ds.map(lambda r: {"label": l2i[r["label"]]})
    tmp = ds.train_test_split(test_size=0.2, seed=42)
    tmp2 = tmp["test"].train_test_split(test_size=0.5, seed=42)
    train, val, test = tmp["train"], tmp2["train"], tmp2["test"]
    id2label = {i: str(l) for l, i in l2i.items()}
else:
    raw = load_dataset("imdb")
    tr = raw["train"].shuffle(seed=42).select(range(a.demo_size))
    te = raw["test"].shuffle(seed=42).select(range(a.demo_size // 4))
    sp = tr.train_test_split(test_size=0.1, seed=42)
    train, val, test = sp["train"], sp["test"], te
    id2label = {0: "negative", 1: "positive"}
label2id = {v: k for k, v in id2label.items()}

tok = AutoTokenizer.from_pretrained(a.model)
enc = lambda b: tok(b["text"], truncation=True, max_length=a.max_len)
train, val, test = [d.map(enc, batched=True) for d in (train, val, test)]

# ---------- মডেল (pretrained Transformer + নতুন classification head) ----------
model = AutoModelForSequenceClassification.from_pretrained(
    a.model, num_labels=len(id2label), id2label=id2label, label2id=label2id)


def metrics(ev):
    logits, y = ev
    pr = np.argmax(logits, axis=-1)
    return {"accuracy": accuracy_score(y, pr), "f1": f1_score(y, pr, average="macro")}


args = TrainingArguments(
    output_dir=f"{a.out}/ckpt", num_train_epochs=a.epochs, learning_rate=a.lr,
    per_device_train_batch_size=a.batch_size, per_device_eval_batch_size=a.batch_size * 2,
    weight_decay=0.01, warmup_ratio=0.1, eval_strategy="epoch", save_strategy="epoch",
    load_best_model_at_end=True, metric_for_best_model="f1", save_total_limit=1,
    fp16=torch.cuda.is_available(), report_to="none", logging_steps=20)

trainer = Trainer(model=model, args=args, train_dataset=train, eval_dataset=val,
                  tokenizer=tok, data_collator=DataCollatorWithPadding(tok), compute_metrics=metrics,
                  callbacks=[EarlyStoppingCallback(early_stopping_patience=2)])
trainer.train()

# ---------- চূড়ান্ত পরীক্ষা ----------
out = trainer.predict(test)
pred = out.predictions.argmax(-1)
print("\nTEST রিপোর্ট:\n", classification_report(out.label_ids, pred, target_names=[id2label[i] for i in range(len(id2label))]))
trainer.save_model(a.out); tok.save_pretrained(a.out)
print("মডেল সেভ হয়েছে:", a.out)
