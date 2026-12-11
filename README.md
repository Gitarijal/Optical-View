# Optical-View

A free, browser-based eyewear tool for small opticians. Optical View uses an ordinary webcam and free, open-source AI to:

- **measure the face** in millimetres (pupillary distance, face width and nose bridge), using the iris (11.7 mm) as a ruler;
- **find the face shape** (heart, oblong, oval, round or square) with a small logistic-regression model using 19 face measurements;
- **recommend frames** from a catalogue of 28 frames that suit the face size and shape, with a reason for each;
- **show a live 3D try-on** of the chosen frame with three.js.

Everything runs inside the browser. No images are saved or sent to a server. The results can be saved as a PDF with or without the photo.

This project was built for the MSc Computer Science dissertation *Optical View* at Ravensbourne University London (supervisor: Dr Tahira Mahboob).

## How to run

1. Download or clone this repository.
2. Open the folder in Visual Studio Code and start **Live Server** (or any local web server).
3. Open `index.html` in Chrome, Edge or Brave and allow the camera.

The camera only works on `localhost` / `127.0.0.1` or over HTTPS. Nothing needs to be installed: MediaPipe and three.js are loaded from a CDN, so an internet connection is needed.

## Files

| File | What it does |
|---|---|
| `index.html`, `style.css` | Landing page |
| `scan.html`, `scan.css`, `scan.js` | Live scan, results, PDF buttons and latency recorder |
| `measure.js` | Iris-based measurement in millimetres |
| `tryon.js` | 3D glasses built in code and placed on the face with three.js |
| `frames.json` | Frame catalogue (28 frames) |
| `shape-model.json` | Trained face-shape model (weights) |
| `how-it-works.html`, `how-it-works.js` | Explains the system and runs live checks on the code |
| `test-landmarks.html`, `test-landmarks.js` | Test 1: landmark accuracy (NME) on CelebA |
| `test-shape.html`, `test-shape.js` | Test 2: face-shape accuracy on the Kaggle Face Shape Dataset |

## Tests

| Test | Result |
|---|---|
| 1. Landmark accuracy (CelebA) | Mean NME 5.24% without glasses, 6.29% with glasses |
| 2. Face-shape accuracy (997 faces) | 63.2% for the model, 50.1% for simple rules |
| 3. Speed | 38.1 FPS on a laptop CPU (target 25 FPS) |
| 4. Latency | 26.0 ms per frame; about 98% is face detection |

The datasets are **not included** in this repository. Download them from their original sources:

- CelebA: https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html
- Face Shape Dataset (Niten Lama): https://www.kaggle.com/datasets/niten19/face-shape-dataset

## Built with

- [MediaPipe Tasks Vision](https://developers.google.com/mediapipe) Face Landmarker (478 landmarks)
- [three.js](https://threejs.org/)

## Note

Measurements are estimates based on the average iris size. Customers should confirm their PD with an optician before ordering lenses.

Author: Gita Kumari Upadhaya
