import os
import io
import numpy as np
import streamlit as st
import soundfile as sf
import librosa
import torch

from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
from streamlit_mic_recorder import mic_recorder

# -----------------------------
# CONFIG
# -----------------------------
MODEL_DIR = "./emotion_wav2vec2_finetuned"   # folder with config.json + model.safetensors/.bin
SAMPLE_RATE = 16000
MAX_SECONDS = 6.0
MAX_LEN = int(SAMPLE_RATE * MAX_SECONDS)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# -----------------------------
# LOAD MODEL
# -----------------------------
@st.cache_resource
def load_model():
    fe = AutoFeatureExtractor.from_pretrained(MODEL_DIR)
    m = AutoModelForAudioClassification.from_pretrained(MODEL_DIR).to(DEVICE)
    m.eval()
    return fe, m


def bytes_to_wav_array(audio_bytes: bytes):
    """Decode WAV bytes -> mono float32 waveform @ 16k, truncated."""
    wav, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")

    # stereo -> mono
    if wav.ndim == 2:
        wav = wav.mean(axis=1)

    wav = np.asarray(wav, dtype=np.float32).reshape(-1)

    # resample to 16k if needed
    if sr != SAMPLE_RATE:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=SAMPLE_RATE).astype(np.float32)

    # truncate
    if len(wav) > MAX_LEN:
        wav = wav[:MAX_LEN]

    return wav


def predict_probs(wav: np.ndarray, feature_extractor, model):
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
        logits = model(**inputs).logits[0]  # (num_labels,)

    probs = torch.softmax(logits, dim=-1).detach().cpu().numpy()

    # label order from config (handle int keys vs string keys)
    id2label = model.config.id2label
    labels = []
    for i in range(model.config.num_labels):
        if isinstance(next(iter(id2label.keys())), str):
            labels.append(id2label[str(i)])
        else:
            labels.append(id2label[i])

    return labels, probs


# -----------------------------
# UI
# -----------------------------
st.set_page_config(page_title="Emotion Recognition (Wav2Vec2)", layout="centered")
st.title("🎙️ Emotion Recognition (Your Fine-Tuned Wav2Vec2)")
st.write("Record a short clip (up to ~6 seconds). Then see probabilities for all 6 emotions.")

if not os.path.isdir(MODEL_DIR):
    st.error(f"MODEL_DIR not found: {os.path.abspath(MODEL_DIR)}")
    st.stop()

feature_extractor, model = load_model()

st.caption(f"Device: **{DEVICE}** | Model folder: `{os.path.abspath(MODEL_DIR)}`")

st.subheader("Record")
audio = mic_recorder(
    start_prompt="Start recording",
    stop_prompt="Stop",
    just_once=False,
    use_container_width=True,
    key="recorder",
)

if audio is not None and "bytes" in audio and audio["bytes"] is not None:
    wav_bytes = audio["bytes"]
    st.audio(wav_bytes, format="audio/wav")

    if st.button("Classify emotion", type="primary"):
        try:
            wav = bytes_to_wav_array(wav_bytes)
            labels, probs = predict_probs(wav, feature_extractor, model)

            pairs = sorted(zip(labels, probs), key=lambda x: x[1], reverse=True)

            st.subheader("Probabilities (all classes)")
            # bar chart in sorted order
            st.bar_chart({lab: float(p) for lab, p in pairs})

            st.table([{"emotion": lab, "probability": float(p)} for lab, p in pairs])

            st.success(f"Top prediction: **{pairs[0][0]}** ({pairs[0][1]:.3f})")

        except Exception as e:
            st.error(f"Error: {e}")
            st.exception(e)
else:
    st.info("Click **Start recording**, speak, then click **Stop**.")
