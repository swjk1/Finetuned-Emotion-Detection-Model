# Dataset: CREMA-D (Kaggle)

Source: https://www.kaggle.com/datasets/ejlok1/cremad

Recommended download instructions

1) Install and authenticate the Kaggle CLI (preferred):

```bash
pip install kaggle
# place your kaggle.json (API token) in ~/.kaggle/kaggle.json or set KAGGLE_CONFIG_DIR
# then run:
kaggle datasets download -d ejlok1/cremad -p AudioWAV --unzip
```

This will download and unzip the CREMA-D audio files into the `AudioWAV/` folder.

2) Alternative: download from the Kaggle web UI and extract the archive into the `AudioWAV/` folder.

Placement

- Place the dataset audio files under the repository `AudioWAV/` directory so the scripts (`model.py`, `predict_emotion.py`, etc.) can find them.
- Note: `AudioWAV/` is listed in `.gitignore` to avoid committing large audio files. Do not add large archives to the repository.

Verification

- Optionally verify the download size and a few example files play correctly.

License / citation

- See the Kaggle dataset page for license and citation information before redistributing.
