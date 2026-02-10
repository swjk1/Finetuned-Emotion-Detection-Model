# app.py
import os
import io
import numpy as np
import streamlit as st
import soundfile as sf
import librosa
import torch

from st_audiorec import st_audiorec

from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

# -----------------------------
# CONFIG
# -----------------------------
MODEL_DIR = "./emotion_wav2vec2_finetuned"  # folder with config.json + model.safetensors
SAMPLE_RATE = 16000
MAX_SECONDS = 6.0
MAX_LEN = int(SAMPLE_RATE * MAX_SECONDS)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# -----------------------------
# LOAD MODEL
# -----------------------------
@st.cache_resource
def load_model():
    feat = AutoFeatureExtractor.from_pretrained(MODEL_DIR)
    model = AutoModelForAudioClassification.from_pretrained(MODEL_DIR).to(DEVICE)
    model.eval()
    return feat, model

def bytes_to_wav_array(audio_bytes: bytes):
    """Decode WAV bytes -> mono float32 waveform at 16kHz, truncated."""
    wav, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")

    # mono
    if wav.ndim == 2:
        wav = wav.mean(axis=1)

    wav = np.asarray(wav, dtype=np.float32).reshape(-1)

    # resample
    if sr != SAMPLE_RATE:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=SAMPLE_RATE).astype(np.float32)

    # truncate
    if len(wav) > MAX_LEN:
        wav = wav[:MAX_LEN]

    return wav

def predict(wav: np.ndarray, feature_extractor, model):
    inputs = feature_extractor(
        wav,
        sampling_rate=SAMPLE_RATE,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=MAX_LEN,
    )
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

    with torch.no_grad():
        out = model(**inputs)
        logits = out.logits[0]  # (num_labels,)

    probs = torch.softmax(logits, dim=-1).cpu().numpy()

    id2label = model.config.id2label
    labels = [id2label.get(i, id2label.get(str(i), str(i))) for i in range(model.config.num_labels)]
    return labels, probs

# -----------------------------
# UI
# -----------------------------
st.set_page_config(page_title="Emotion Recognition (wav2vec2)", layout="centered")
st.title("🎙️ Emotion Recognition (Record in Browser)")
st.write("Record up to ~6 seconds, then classify into all 6 emotions.")

feature_extractor, model = load_model()

st.subheader("Record")
wav_bytes = st_audiorec()

if wav_bytes is not None:

    st.audio(wav_bytes, format="audio/wav")

    if st.button("Classify emotion"):
        try:
            wav = bytes_to_wav_array(wav_bytes)
            labels, probs = predict(wav, feature_extractor, model)

            st.subheader("Predictions (all classes)")
            pairs = sorted(zip(labels, probs), key=lambda x: x[1], reverse=True)

            st.bar_chart({label: float(p) for label, p in pairs})
            st.table([{"emotion": label, "probability": float(p)} for label, p in pairs])

            best_label, best_p = pairs[0]
            st.success(f"Top prediction: **{best_label}** ({best_p:.3f})")

        except Exception as e:
            st.error(f"Error: {e}")
            st.exception(e)

st.caption(f"Running on **{DEVICE}**. Model: {os.path.abspath(MODEL_DIR)}")
