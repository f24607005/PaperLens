# PaperLens
## AI That Understands Scientific Figures

PaperLens is a research prototype for scientific figure question answering. It uses a scientific figure image, a natural-language question, and an optional figure caption to generate an answer.

### Features
- Scientific figure image upload
- Natural-language question input
- Optional figure caption
- Multimodal answer generation
- Streamlit-based graphical interface

### Model Architecture
- ResNet50 spatial image encoder
- T5-small text generation model
- Trainable visual projection layer
- Frozen ResNet50 and T5 backbone during the reported training setup

### Dataset
The reported experiments used a pilot subset of SPIQA:
- Training: 5,002 samples
- Validation: 505 samples
- Testing: 503 samples
- No paper overlap between splits

These are pilot subsets, not the complete SPIQA dataset.

### Installation

1. Clone this repository:

```bash
git clone https://github.com/f24607005/PaperLens.git
cd PaperLens
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Download `PaperLens_Model_Assets.zip` from the [GitHub Release](https://github.com/f24607005/PaperLens/releases/tag/v1.0.0).
4. Extract the assets into the repository root, preserving the folder structure.
5. Launch the application:

```bash
streamlit run app/app.py
```

### Model Assets
The GitHub Release contains the best and latest T5 multimodal checkpoints and tokenizer files.

[Download PaperLens v1.0.0 model assets](https://github.com/f24607005/PaperLens/releases/tag/v1.0.0)

### Important Limitations
PaperLens is an experimental research prototype. Generated answers may be incomplete, inaccurate, or repeat information from the figure caption.

The current model does not demonstrate reliable scientific visual reasoning or table reading. The evaluation is preliminary and based on a limited pilot subset. Exact-match performance remains low.

### Repository Structure
```text
PaperLens/
├── app/
├── src/
├── .gitignore
├── CHANGELOG.md
├── README.md
└── requirements.txt
```

### Reproducibility
This repository contains the application, model source code, data-processing code, and training and evaluation scripts.

The research notebook and original project materials are retained in the project submission package. Model checkpoints and tokenizer files are distributed through the GitHub Release.
