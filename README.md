# Cyberbullying Detection in Texts, Images, and Audios — v2 (PyTorch)

Multimodal cyberbullying detection across **text, images, and audio** using deep learning.
This is the **updated v2** of the original project ([v1 repo](https://github.com/saiteja007-mv/Cyberbully-Detection-in-Texts-Images-and-Audios)) — re-implemented in **PyTorch** so it trains on a modern **GPU**, with the over-fitting issues fixed and the whole pipeline consolidated into a single, presentable notebook.

## Models

| Modality | Model | Task |
|---|---|---|
| **Text**  | Bidirectional LSTM (Bi-LSTM) | 6-class cyberbullying type |
| **Image** | VGG16 (CNN, transfer learning) | binary *bully* / *non_bully* |
| **Audio** | Speech-to-text → text model | transcribe, then classify the text |

## Results

| Model | Train | Validation | **Test** |
|---|---|---|---|
| Text (Bi-LSTM) | ~0.87 | ~0.83 | **0.834** |
| Image (VGG16)  | ~0.96 | ~0.95 | **0.961** |

Train, validation, and test scores are aligned for both models — no over-fitting.

## What's new in v2

- **PyTorch + GPU** — the original Keras code cannot use the GPU on native Windows (TensorFlow ≥ 2.11 has no Windows GPU support). The PyTorch port runs on the GPU (verified on an RTX 5070 Ti, CUDA 12.8 / bf16).
- **One canonical notebook** — [`notebooks/Core_Pipeline.ipynb`](notebooks/Core_Pipeline.ipynb) trains, evaluates, and runs inference for all three modalities, written in a clear, beginner-friendly tutorial style.
- **Over-fitting fixed** — early stopping (restore best weights), weight decay, dropout, and image data augmentation. The original text model ran away to ~0.96 train / ~0.80 val; it now generalises.
- **Honest image evaluation** — the original `train/` and `test/` image folders came from different distributions (the model scored 0.98 on validation but only ~0.69 on that test folder). v2 merges all images and makes a fresh **stratified 70/15/15 split**, lifting test accuracy to **~0.96**.
- **Metrics & visualisations** — per-epoch loss/accuracy logs, training curves, confusion matrices, and a class-distribution chart, all saved to `outputs/`.

## Repository structure

```
notebooks/
  Core_Pipeline.ipynb     ← the main notebook (use this)
  Final_text_model.ipynb  ┐
  Final_image_model.ipynb │  original Keras notebooks,
  Ensemble_model.ipynb    │  kept for reference
  Perfect_model_texts.ipynb
  Audio_text_image.ipynb  │
  Testing_custom_input.ipynb ┘
src/                      PyTorch training scripts (run from any folder)
data/                     twitter.csv, cyberbullying_tweets.csv, images_dataset/, images/, audios/
models/                   trained weights (Git LFS): text_bilstm.pt, image_vgg16.pt, text_vocab.json
outputs/                  generated figures (confusion matrices, training curves)
docs/                     research paper and algorithm notes
```

## Setup

```bash
git clone https://github.com/saiteja007-mv/Cyberbully-Detection-Multimodal-PyTorch.git
cd Cyberbully-Detection-Multimodal-PyTorch
git lfs pull                       # fetch the model weights
pip install -r requirements.txt
```

**GPU note:** install a CUDA build of PyTorch that matches your GPU (e.g. `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128` for Blackwell). CPU works too, just slower. The audio branch needs **ffmpeg** on your PATH and internet access for transcription.

## Usage

Open `notebooks/Core_Pipeline.ipynb` in Jupyter and run it top to bottom. It asks how many epochs to train (early stopping ends training automatically once it stops improving), then trains the text and image models, shows metrics and charts, and lets you test on your own text / image / audio.

The standalone scripts train a single model on the GPU:

```bash
python src/train_text_torch.py      # text Bi-LSTM
python src/train_image_torch.py     # image VGG16
```

## Datasets

- **Text** — `data/twitter.csv` (~47k labelled tweets, 6 classes)
- **Images** — `data/images_dataset/` (bully / non_bully)
- **Audio** — `data/audios/` (sample clips)

## License

MIT — see [LICENSE](LICENSE).
