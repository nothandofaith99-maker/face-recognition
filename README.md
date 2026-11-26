# Local face recognition demo

A small, local-only webcam demo for enrolling people and matching them later. It
uses OpenCV's Haar cascade to detect faces and its LBPH recognizer to compare
them. Face images and the trained model stay in `face_data/` beside the script.

This is a learning demo, not an access-control or identity-verification system.
Recognition can be inaccurate and is sensitive to lighting, pose, and camera
quality. Enroll only people who have agreed to participate. The demo does not
perform liveness checks, so it can be fooled by a photo.

## Setup

Use Python 3.9 or newer, then install the dependencies:

```powershell
python -m pip install -r requirements.txt
```

`opencv-contrib-python` is needed because the LBPH recognizer is in OpenCV's
contrib modules, and `PySide6` provides the graphical interface. Do not install
both `opencv-python` and `opencv-contrib-python` into the same environment.

## Use

Open the graphical interface:

```powershell
python face_recognition.py
```

In the window, enter a name and choose how many samples to capture, then click
**Start enrollment**. Keep one face in view and click **Capture face sample**
for each sample. Enrollment is saved when the requested number of samples is
captured or when you click **Stop camera**.

Click **Start recognition** to identify enrolled people. Faces whose LBPH
distance is above the displayed threshold are shown as **Unknown**. Click
**Stop camera** to finish. The enrolled people list can be updated with
**Refresh list**.

Remove the `face_data/` folder to erase the saved face images, labels, and
model.
