# Deepfake Frame Detector (pipeline)

A complete training pipeline for face-swap detection: face crops from video, MobileNetV2 features joined with noise and frequency cues, cross-validation that never shares a video between train and test, a video-level vote, and occlusion maps that show where the evidence is.

![demo](demo.gif)

## Result

**No detection result yet.** The pipeline runs end to end on the 22 public sample crops from 5 source videos, far too few to measure anything (it scores 40.9% there, no better than chance)

## How to run

Needs Python 3.12 or newer.

```bash
git clone https://github.com/WorthySkill/deepfake-frame-detector
cd deepfake-frame-detector
pip install -r requirements.txt
python fetch_data.py
python main.py train
python prepare.py videos/real real
python main.py video clip.mp4
```

## Files

| File | Purpose |
|---|---|
| `prepare.py` | face crops from your videos (YuNet) |
| `net.py` | frozen backbone, head, occlusion map |
| `main.py` | training, evaluation, video verdict |
| `utils.py` | image, GIF and results helpers |
| `results.json` | every number quoted above, written by the code |

## Data

22 sample crops from [DeepFake-Detect](https://github.com/aaronchong888/DeepFake-Detect). Faces are pixelated in the demo. Each dataset belongs to its authors; check their terms before reusing it.

## Limits

- To get a real result, request [FaceForensics++](https://github.com/ondyari/FaceForensics), run `prepare.py` on the videos and train again.
- Detectors often fail on manipulation methods they were not trained on. Never use one output as proof about a person.

<!-- reflection -->

## What I learned

With only a few videos the result was no better than chance, and I would rather say that than show a lucky number. I also learned to split by video, because frames from one clip are almost copies of each other.
<!-- /reflection -->

## Built with

Python · PyTorch · timm · OpenCV. CSE381 Computer Vision, MSA University.
