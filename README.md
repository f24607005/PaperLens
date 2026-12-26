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
Repository: https://github.com/f24607005/PaperLens

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Download the model assets from the GitHub Releases section.
4. Place the best and latest checkpoints in `checkpoints/`.
5. Place tokenizer files in `recovery_backup/t5_tokenizer/`.
6. Run the application:

```bash
streamlit run app/app.py
```

### Model Assets
The checkpoints and tokenizer are distributed separately through GitHub Releases because the checkpoint files exceed GitHub's regular repository file-size limit.

Download link: https://github.com/f24607005/PaperLens/releases/tag/v1.0.0

### Important Limitations
PaperLens is an experimental research prototype. Generated answers may be incomplete, inaccurate, or repeat information from the figure caption.

The current model does not demonstrate reliable scientific visual reasoning or table reading. The evaluation is preliminary and based on a limited pilot subset. Exact-match performance remains low.

### Repository Structure
```text
PaperLens/
├── app/
├── src/
├── results/
├── README.md
├── requirements.txt
└── CHANGELOG.md
```

### Reproducibility
This repository contains the application, model source code, data-processing code, training and evaluation scripts, and selected results.

The research notebook, model checkpoints, and tokenizer files are distributed separately or retained in the project submission package.
