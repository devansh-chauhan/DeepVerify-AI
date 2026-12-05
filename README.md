# DeepVerify AI

DeepVerify AI is a Streamlit application for detecting potentially AI-generated or manipulated images and videos. It uses trained EfficientNet-B0 classifiers to provide predicted labels, confidence scores, and evaluation views.

**Live app:** [deepverifyai.streamlit.app](https://deepverifyai.streamlit.app/)

## Features

- Image analysis for authentic versus AI-generated/manipulated content.
- Video analysis using eight representative frames per uploaded video.
- Prediction confidence and class-probability reporting.
- Detection-history and model-evaluation pages.
- Evaluation charts, confusion matrices, ROC curves, and robustness results.

## Models

Both detection flows use an EfficientNet-B0 model with a two-class head:

| Flow | Checkpoint | Labels |
| --- | --- | --- |
| Image detection | `models/efficientnet_best.pth` | `REAL`, `FAKE` |
| Video detection | `models/uadfv_video_best.pth` | `REAL`, `FAKE` |

The video classifier samples eight frames from each video. Model outputs are probabilistic signals, not proof that content is authentic or manipulated; use them alongside human review.

## Project structure

```text
app.py                 # Streamlit entry point
pages/                 # Image, video, history, labs, evaluation, and about pages
src/data/              # Dataset loading and preprocessing
src/inference/         # Image and video predictors
src/training/          # Training, evaluation, and robustness scripts
models/                # Trained checkpoints
data/ and dataset/     # Data, metadata, and processed frames
evaluation/            # Reports, metrics, graphs, and confusion matrices
requirements.txt       # Python dependencies
packages.txt           # Linux packages required on Streamlit Cloud
```

## Run locally

1. Clone the repository.
2. Create and activate a Python virtual environment.
3. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Start the app from the repository root:

   ```bash
   streamlit run app.py
   ```

5. Open the local URL printed by Streamlit in your browser.

The trained checkpoint files in `models/` must be present for image and video inference.

## Deploy on Streamlit Community Cloud

1. Create an app at [share.streamlit.io](https://share.streamlit.io/).
2. Select this repository and the `main` branch.
3. Set the entry-point file to `app.py`.
4. Deploy.

Streamlit Cloud installs the Python packages in `requirements.txt` and the Linux runtime packages in `packages.txt` automatically.

## Tech stack

- Python and Streamlit
- PyTorch and Torchvision
- EfficientNet-B0
- OpenCV and Pillow
- NumPy, Pandas, Scikit-learn, and Matplotlib

## Team

- Devansh Chauhan
- Mohd. Abid
- Anmol Pal

Project guide: Mr. Abhishek Sengar

## Disclaimer

DeepVerify AI is an educational deepfake-detection project. Its classifications can be incorrect and should not be the sole basis for decisions involving people, safety, legality, or trust.
