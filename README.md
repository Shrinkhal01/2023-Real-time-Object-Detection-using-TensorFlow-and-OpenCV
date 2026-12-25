# Real-time Object Detection with OpenCV

Finds everyday objects in a live webcam picture and draws a box, a name and a confidence score around each one.

It uses SSD MobileNet v3, a small detector that was already trained on the COCO dataset with TensorFlow. OpenCV loads and runs it, so TensorFlow itself is not needed. The model files are in this repository. I did not train the model.

![A cat and a table scene with boxes, names and confidence scores from this model](https://shrinkhal.in/assets/evidence/od/still.webp)

## Run it

You need Python 3 and a webcam.

```bash
git clone https://github.com/Shrinkhal01/2023-Real-time-Object-Detection-using-TensorFlow-and-OpenCV.git
cd 2023-Real-time-Object-Detection-using-TensorFlow-and-OpenCV
pip install -r requirements.txt
python OD.py
```

A window opens with the webcam picture. Press **q** to close it. On a Mac, allow your terminal to use the camera when macOS asks.

The sample photos in the picture come from scikit-image.

OpenCV must be below version 5, because version 5 cannot load this model.

## How it works

1. OpenCV reads one frame from the webcam.
2. The frame is resized to 320 x 320 and its values are scaled to the range -1 to 1.
3. The model returns a class, a confidence score and a box for each object.
4. Boxes with a score below 0.50 are dropped. Change `thres` in `OD.py` to keep more or fewer.
5. The rest are drawn on the frame.

## Files

| File | What it is |
|:--|:--|
| `OD.py` | the program |
| `frozen_inference_graph.pb` | the trained model |
| `ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt` | the model's layers, in the form OpenCV needs |
| `coco.names` | the list of names; the model uses 80 of the 91 |

## Limits

- It knows only the 80 kinds of object in COCO, such as person, bicycle, car and dog.
- Speed and accuracy were not measured here.
