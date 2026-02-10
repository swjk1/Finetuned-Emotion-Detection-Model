# train_emotion_wav2vec2.py
# Fine-tune wav2vec2 for emotion recognition
# Filename format: ####_XXX_{EMOTION}_XX.wav where EMOTION in {ANG,DIS,FEA,HAP,NEU,SAD}

import os
import numpy as np
import torch
from datasets import Dataset
from transformers import (
    AutoFeatureExtractor,
    AutoModelForAudioClassification,
    TrainingArguments,
    Trainer,
)
import soundfile as sf
import librosa

# -----------------------------
# 1) Label mapping
# -----------------------------
EMO2ID = {"ANG": 0, "DIS": 1, "FEA": 2, "HAP": 3, "NEU": 4, "SAD": 5}
ID2EMO = {v: k for k, v in EMO2ID.items()}

# -----------------------------
# 2) Config
# -----------------------------
audio_dir = "AudioWAV"
checkpoint = "facebook/wav2vec2-base"
sample_rate = 16000
max_seconds = 6.0
max_length = int(sample_rate * max_seconds)

subset_n = 100        # <-- train only on first N after shuffling
val_ratio = 0.10      # 10% validation
seed = 42

# -----------------------------
# 3) Build dataset from file paths
# -----------------------------
paths, labels = [], []
for f in os.listdir(audio_dir):
    if not f.lower().endswith(".wav"):
        continue

    stem = os.path.splitext(f)[0]  # "1001_DFA_ANG_XX"
    parts = stem.split("_")
    if len(parts) < 3:
        continue

    emo = parts[2].upper()
    if emo not in EMO2ID:
        continue

    paths.append(os.path.join(audio_dir, f))
    labels.append(EMO2ID[emo])

if len(paths) == 0:
    raise RuntimeError(f"No .wav files found with expected emotion codes in folder: {audio_dir}")

ds = Dataset.from_dict({"path": paths, "label": labels})

# Shuffle, then take subset
ds = ds.shuffle(seed=seed)
if subset_n is not None and subset_n > 0:
    ds = ds.select(range(min(subset_n, len(ds))))

# Train/val split
split = ds.train_test_split(test_size=val_ratio, seed=seed)
train_ds = split["train"]
eval_ds = split["test"]

print(f"Total used: {len(ds)} | Train: {len(train_ds)} | Val: {len(eval_ds)}")

# -----------------------------
# 4) Load feature extractor + model
# -----------------------------
feature_extractor = AutoFeatureExtractor.from_pretrained(checkpoint)

model = AutoModelForAudioClassification.from_pretrained(
    checkpoint,
    num_labels=len(EMO2ID),
    label2id=EMO2ID,
    id2label=ID2EMO,
)

# -----------------------------
# 5) Preprocess (extract input_values + labels)
# -----------------------------
def preprocess(example):
    wav, sr = sf.read(example["path"])

    # make mono
    if wav.ndim == 2:
        wav = wav.mean(axis=1)

    wav = np.asarray(wav).reshape(-1).astype(np.float32)

    # resample if needed
    if sr != sample_rate:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=sample_rate).astype(np.float32)

    feats = feature_extractor(
        wav,
        sampling_rate=sample_rate,
        truncation=True,
        max_length=max_length,
    )
    feats["labels"] = int(example["label"])
    return feats

train_encoded = train_ds.map(
    preprocess,
    remove_columns=train_ds.column_names,
    batched=False,
    load_from_cache_file=False,
    desc="Extracting train features",
)

eval_encoded = eval_ds.map(
    preprocess,
    remove_columns=eval_ds.column_names,
    batched=False,
    load_from_cache_file=False,
    desc="Extracting eval features",
)

# -----------------------------
# 6) Data collator (pad variable-length audio + attach labels)
# -----------------------------
def data_collator(features):
    waves, ys = [], []

    for f in features:
        x = np.asarray(f["input_values"]).squeeze()

        # force 1-D
        if x.ndim == 2:
            if x.shape[0] == 1:
                x = x[0]
            elif x.shape[1] == 1:
                x = x[:, 0]
            else:
                x = x.mean(axis=1)

        x = np.asarray(x).reshape(-1).astype(np.float32)
        waves.append(torch.from_numpy(x))
        ys.append(int(f["labels"]))

    lengths = torch.tensor([w.shape[0] for w in waves], dtype=torch.long)
    max_len = int(lengths.max().item())

    input_values = torch.zeros((len(waves), max_len), dtype=torch.float32)
    attention_mask = torch.zeros((len(waves), max_len), dtype=torch.long)

    for i, w in enumerate(waves):
        L = w.shape[0]
        input_values[i, :L] = w
        attention_mask[i, :L] = 1

    return {
        "input_values": input_values,
        "attention_mask": attention_mask,
        "labels": torch.tensor(ys, dtype=torch.long),
    }

# -----------------------------
# 7) Metrics (accuracy)
# -----------------------------
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = (preds == labels).mean().item()
    return {"accuracy": acc}

# -----------------------------
# 8) Training arguments
# -----------------------------
training_args = TrainingArguments(
    output_dir="./results",
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    num_train_epochs=3,
    learning_rate=2e-5,
    logging_dir="./logs",
    logging_steps=10,

    eval_strategy="steps",
    eval_steps=50,

    save_strategy="steps",
    save_steps=50,

    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="accuracy",
    greater_is_better=True,

    fp16=False,
    remove_unused_columns=False,
    report_to="none",
)


# -----------------------------
# 9) Train
# -----------------------------
print("Train sample keys:", train_encoded[0].keys())  # input_values, attention_mask?, labels
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_encoded,
    eval_dataset=eval_encoded,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

trainer.train()

# -----------------------------
# 10) Save
# -----------------------------
trainer.save_model("./emotion_wav2vec2_finetuned")
feature_extractor.save_pretrained("./emotion_wav2vec2_finetuned")
print("Done. Saved to ./emotion_wav2vec2_finetuned")
