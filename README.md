# Finger Paint Studio

A webcam finger-painting game built with Python, OpenCV, MediaPipe, Flask, and HTML/CSS/JavaScript.

## Requirements
- Python 3.10 or 3.11 recommended
- A webcam
- Internet connection for installing packages

## Setup (Windows PowerShell)

Open PowerShell in this project folder:

```powershell
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```

If PowerShell blocks activation, run this once for the current user:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

Then activate the environment again.

## Run
Open this address in Chrome or Edge:

http://127.0.0.1:5000

Allow webcam access if prompted.

## Controls
- Raise your index finger and keep your middle finger folded to paint.
- Raise the middle finger or lower the index finger to stop painting.
- Select a color with the color buttons.
- Change brush size with the slider.
- Press **Clear canvas** to erase the drawing.

## Notes
- Keep your hand visible and well lit.
- Close other apps that may be using the webcam.
- If the camera does not open, change `cv2.VideoCapture(0)` in `app.py` to `cv2.VideoCapture(1)`.
