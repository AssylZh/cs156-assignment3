# Who Is It? Telling Group Members Apart from Photos

CS156 Assignment 3. Can a model tell which member of Enhypen is in a photo, and does the score still hold on photo shoots and comebacks it has never seen?

## Summary

I collected 489 public photos of the 7 members (472 usable faces after detection) across 5 comebacks. Random train/test splits let a model recognise the *shoot* instead of the *person*, so I also tested on held-out shoots and on a held-out comeback ("era"), and I measure how much a random split overstates the score (the **leakage gap** and the **era gap**).

Main results (balanced accuracy, chance = 0.14, 95% intervals):

| Model | Random split | Held-out shoots | Held-out era |
|---|---|---|---|
| Eigenfaces / ResNet-18 / DINOv2 (not made for faces) | 0.31 to 0.54 | 0.23 to 0.37 | 0.22 to 0.34 |
| CLIP image features + logistic regression | 0.88 | 0.82 | 0.74 |
| Face network (FaceNet, VGGFace2) + prototypes | 0.96 | 0.92 | 0.92 |
| Face network fine-tuned with ArcFace loss | 0.99 | 0.97 | 0.95 |

Full tables, equations and discussion are in the paper (PDF in this repo).

## What is in this repository

| File | What it is |
|---|---|
| `who_is_it.ipynb` | The main notebook: data audit and shoot groups, face detection and alignment, baselines, face embeddings, ArcFace and triplet fine-tuning, other models (SVM, XGBoost, small neural network, Fisherfaces, ResNet-18 transfer learning, CLIP), learning curve, calibration, outsider rejection, style transfer |
| `guess_shoots.py` | Preparation step. Groups each member's photos within each album into guessed shoots (colour clustering) and renames them `era__sN__001.jpg` |
| `results/` | Result tables (CSV) written by the notebook |
| `requirements.txt` | Python packages |
| `paper.pdf` | The write-up |

## Data (not included)

The photos are publicly released images of public figures. I do not redistribute them, so they are not in this repository. They are shared with the instructor only. The model chooses among 7 known members. It is not meant, and not released, as a way to identify strangers.

Expected layout of the photo zip (`cs156-a3-faces.zip` in the top of Google Drive):

```
cs156-a3-faces/
  <member>/
    <era>__<shoot>__001.jpg
```

For example `dimension__s1__001.jpg`. The part before the first `__` is the era, and the second part is the shoot.

## How to run (Google Colab)

1. Put the photos in the layout above. If you do not have real shoot names, run `guess_shoots.py` first (it needs no GPU). It writes the renamed photos to `cs156-a3-faces-named/` and picture sheets to `cs156-a3-check-sheets/` so you can check the guesses by eye.
2. Zip the folder as `cs156-a3-faces.zip` and upload it to the top of Google Drive.
3. Open `who_is_it.ipynb` in Colab, choose Runtime, Change runtime type, GPU (T4), and run the cells from top to bottom.
4. Results and figures are saved to `MyDrive/cs156_a3/`.

The notebook installs `facenet-pytorch` with `pip install --no-deps` so it does not replace Colab's PyTorch. Other packages are in `requirements.txt`.

## Methods in one paragraph

Faces are found and aligned with MTCNN. I compare eigenfaces and Fisherfaces on pixels, general image networks (ResNet-18, DINOv2), CLIP, and a face-recognition network (FaceNet-style, pretrained on VGGFace2), with logistic regression, cosine prototypes, an RBF SVM, XGBoost and a small neural network on top. I fine-tune the face network's last block with the ArcFace loss and with a triplet loss. Every score is a pooled out-of-fold balanced accuracy with a 95% interval from resampling whole shoots. I also report calibration (temperature scaling, expected calibration error), outsider rejection (leave one member out), a learning curve, and a style-transfer test (neural style and colour transfer).

## Limits

The shoots are guessed from colour clustering, so the grouped split may be harder for colour-based models than with real shoots. The data is small (472 faces of 7 people) and made of retouched promotional photos. The outsider test uses other members, not strangers. See the paper for the full list.

## Author

Assyl Zhanuzak, Minerva, CS156, Fall 2026.
