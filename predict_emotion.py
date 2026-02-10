import os
import numpy as np
import torch
import soundfile as sf
import librosa
from collections import defaultdict
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

# -----------------------
# CONFIG
# -----------------------
AUDIO_DIR = "AudioWAV"  # folder with your .wav files
FINETUNED_DIR = "./emotion_wav2vec2_finetuned"  # your saved model folder
SAMPLE_RATE = 16000
MAX_SECONDS = 6.0
MAX_LEN = int(SAMPLE_RATE * MAX_SECONDS)

EMOS = ["ANG", "DIS", "FEA", "HAP", "NEU", "SAD"]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# -----------------------
# LOAD MODEL
# -----------------------
feature_extractor = AutoFeatureExtractor.from_pretrained(FINETUNED_DIR)
model = AutoModelForAudioClassification.from_pretrained(FINETUNED_DIR).to(DEVICE)
model.eval()


# -----------------------
# HELPERS
# -----------------------
def true_label_from_filename(wav_path: str):
    """Extract emotion from ####_XXX_{EMOTION}_XX.wav"""
    stem = os.path.splitext(os.path.basename(wav_path))[0]
    parts = stem.split("_")
    if len(parts) >= 3:
        emo = parts[2].upper()
        if emo in EMOS:
            return emo
    return None


def load_wav(path: str):
    wav, sr = sf.read(path, dtype="float32")
    if wav.ndim == 2:  # stereo -> mono
        wav = wav.mean(axis=1)
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)

    if sr != SAMPLE_RATE:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=SAMPLE_RATE).astype(np.float32)
        sr = SAMPLE_RATE

    # truncate to training length
    if len(wav) > MAX_LEN:
        wav = wav[:MAX_LEN]

    return wav, sr


def infer_probs(wav_path: str):
    wav, sr = load_wav(wav_path)

    inputs = feature_extractor(
        wav,
        sampling_rate=sr,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=MAX_LEN,
    )
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

    with torch.no_grad():
        logits = model(**inputs).logits  # [1, num_labels]
        probs = torch.softmax(logits, dim=-1)[0].detach().cpu().numpy()

    # labels from config (handle int keys vs str keys)
    id2label = model.config.id2label
    labels = []
    for i in range(model.config.num_labels):
        if isinstance(next(iter(id2label.keys())), str):
            labels.append(id2label[str(i)])
        else:
            labels.append(id2label[i])

    prob_dict = {lab: float(p) for lab, p in zip(labels, probs)}
    sorted_items = sorted(prob_dict.items(), key=lambda x: x[1], reverse=True)
    pred_label, pred_prob = sorted_items[0]
    return pred_label, pred_prob, prob_dict, sorted_items


# -----------------------
# EVALUATION
# -----------------------
def evaluate_all():
    # gather all wav files that have a valid emotion label in filename
    files = []
    for f in os.listdir(AUDIO_DIR):
        if not f.lower().endswith(".wav"):
            continue
        full = os.path.join(AUDIO_DIR, f)
        y = true_label_from_filename(full)
        if y is None:
            continue
        files.append(full)

    if not files:
        print("No valid wav files found (check folder + filename format).")
        return

    total = 0
    correct = 0

    per_total = defaultdict(int)
    per_correct = defaultdict(int)

    # confusion matrix: true -> pred -> count
    cm = {t: {p: 0 for p in EMOS} for t in EMOS}

    for wav_path in files:
        true_emo = true_label_from_filename(wav_path)
        pred_label, pred_prob, prob_dict, sorted_items = infer_probs(wav_path)

        total += 1
        per_total[true_emo] += 1
        cm[true_emo][pred_label] += 1

        if pred_label == true_emo:
            correct += 1
            per_correct[true_emo] += 1

        if total % 200 == 0:
            print(f"Processed {total}/{len(files)}...")

    overall_acc = correct / total
    print("\n====================")
    print(f"Overall accuracy: {overall_acc:.4f}  ({correct}/{total})")
    print("====================\n")

    print("Per-emotion accuracy (recall):")
    for emo in EMOS:
        if per_total[emo] == 0:
            print(f"  {emo}: n=0")
        else:
            acc_emo = per_correct[emo] / per_total[emo]
            print(f"  {emo}: {acc_emo:.4f}  ({per_correct[emo]}/{per_total[emo]})")

    print("\nConfusion Matrix (rows=true, cols=pred):")
    header = "true\\pred  " + "  ".join([f"{e:>4}" for e in EMOS])
    print(header)
    for t in EMOS:
        row = [cm[t][p] for p in EMOS]
        print(f"{t:>8} " + "  ".join([f"{v:>4}" for v in row]))


if __name__ == "__main__":
    evaluate_all()
