# Finetuned Wav2Vec2 Emotion Detection

A compact PyTorch + Hugging Face Transformers project that fine‑tunes Facebook's Wav2Vec2 to classify short speech clips into six emotions: ANG, DIS, FEA, HAP, NEU, SAD.

- Training utilities: `model.py`
- Batch evaluation / inference: `predict_emotion.py`
- Streamlit demo (browser recording + inference): `app.py` / `test.py`

Models, checkpoints, and large audio datasets are excluded from the repository (see `.gitignore`).

Quick start
```
pip install -r requirements.txt
streamlit run app.py
```

Notes
- If you have large model files, use Git LFS or upload them as GitHub Releases.
- The `requirements.txt` lists the primary Python dependencies used by the project.
# Finetuned-Emotion-Detection-Model
Finetuned a wav2vec2 model and used the Cream-D datasest. 
