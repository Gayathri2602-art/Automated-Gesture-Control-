# 🖐️ Gesture Sense — Touchless Laptop Control
 
A real-time computer vision project that explores **two approaches** to hand gesture recognition:
- ✋ **Approach 1:** OpenCV + MediaPipe (landmark-based, no training needed)
- 🧠 **Approach 2:** Deep Learning — 3D CNN + ConvLSTM (trained on Jester dataset)
 
---
 
## 🎬 Demo Videos
 
### 🎵 Spotify Control (OpenCV + MediaPipe)
<!-- Option A (recommended): drag & drop the .mp4 into the GitHub README editor and paste the generated link here -->
https://github.com/Gayathri2602-art/Automated-Gesture-Control-/raw/main/assets/videos/spotify_demo.mp4
 
<!-- Option B: clickable thumbnail that opens the video -->
<!-- [![Spotify Demo](assets/images/spotify_demo_thumb.png)](assets/videos/spotify_demo.mp4) -->
 
### 🏔️ Hill Climbing Game (OpenCV + MediaPipe)
https://github.com/Gayathri2602-art/Automated-Gesture-Control-/raw/main/assets/videos/hillclimb_demo.mp4
 
<!-- [![Hill Climb Demo](assets/images/hillclimb_demo_thumb.png)](assets/videos/hillclimb_demo.mp4) -->
 
---
 
## 🧭 Behaviour Diagrams
 
### Approach 1 — OpenCV + MediaPipe
<p align="center">
  <img src="assets/images/behaviour_diagram_opencv.png" alt="Behaviour Diagram of our project - OpenCV" width="800"/>
</p>
 
### Approach 2 — Deep Learning (3D CNN + ConvLSTM)
<p align="center">
  <img src="assets/images/behaviour_diagram_deeplearning.png" alt="Behaviour Diagram of our project - Approach 2 Deep Learning" width="800"/>
</p>
 
---
 
## 📸 Results
 
### ✋ OpenCV + MediaPipe — Spotify Control
<p align="center">
  <img src="assets/images/result_opencv_spotify.png" alt="Results - OpenCV and MediaPipe - Spotify" width="800"/>
</p>
 
### ✋ OpenCV + MediaPipe — Hill Climbing Game
<p align="center">
  <img src="assets/images/result_opencv_hillclimb.png" alt="Results - OpenCV and MediaPipe - Hill Climb" width="800"/>
</p>
 
### 🧠 Deep Learning Approach
<p align="center">
  <img src="assets/images/result_deeplearning.png" alt="Results - Deep Learning based approach" width="800"/>
</p>
 
---
 
## 📁 Project Structure
 
```
gesture-sense/
├── main.py                          ← Entry point for deep learning inference
├── class_jester_6_300.csv           ← Gesture class labels
├── requirements.txt
├── README.md
│
├── assets/                          ← Screenshots, diagrams & demo videos
│   ├── images/
│   │   ├── behaviour_diagram_opencv.png
│   │   ├── behaviour_diagram_deeplearning.png
│   │   ├── result_opencv_spotify.png
│   │   ├── result_opencv_hillclimb.png
│   │   └── result_deeplearning.png
│   └── videos/
│       ├── spotify_demo.mp4
│       └── hillclimb_demo.mp4
│
├── model/
│   └── ModelTraining.ipynb          ← DL model training, evaluation & export
│
├── inference/                       ← Deep learning real-time pipeline
│   ├── __init__.py
│   ├── realtime.py                  ← Webcam inference + ensemble prediction
│   └── switch_1.py                  ← Confidence filtering & system action mapping
│
└── controls/                        ← OpenCV + MediaPipe gesture scripts
    ├── brightness_control.py        ← Pinch gesture → screen brightness
    ├── bright_scrolling_chrome.py   ← Combined brightness + scroll + Chrome open
    ├── chrome_control.py            ← Thumb+middle finger → open Chrome
    ├── hand_gesture.py              ← Finger count → custom actions
    ├── hill_climbing_game.py        ← Hand gestures → game controls
    ├── lock_laptop.py               ← Gesture → lock screen
    ├── mouse_control.py             ← Index finger → move cursor & click
    ├── music_control.py             ← Finger gestures → play/pause/volume
    ├── screenshot.py                ← Gesture → take screenshot
    └── scrolling.py                 ← Index finger → scroll page
```
 
---
 
## ✋ Approach 1 — OpenCV + MediaPipe (controls/ folder)
 
Each script in `controls/` runs **independently** using your webcam. No model training needed.
 
### How it works
```
Webcam → MediaPipe detects 21 hand landmarks
      → Calculate finger distances / positions
          → Map to system action
```
 
MediaPipe gives the (x, y) position of all 21 hand points in real time. The scripts then calculate distances between fingertips to detect gestures.
 
### What each script controls
 
| Script | Gesture | Action |
|---|---|---|
| `brightness_control.py` | Thumb + Index pinch distance | Adjusts screen brightness |
| `mouse_control.py` | Index finger movement | Moves mouse cursor & clicks |
| `scrolling.py` | Thumb + Index pinch then move | Scrolls up/down |
| `music_control.py` | Thumb touches Index/Middle/Ring/Pinky | Volume up/down, next/prev track |
| `chrome_control.py` | Thumb + Middle finger close | Opens Google Chrome |
| `lock_laptop.py` | Thumb + Index finger open wide | Locks the laptop |
| `screenshot.py` | Thumb + Ring finger close | Takes a screenshot |
| `hill_climbing_game.py` | All fingers up / fist / two fingers | Right/Left/Jump in game |
| `hand_gesture.py` | Finger count (0-5) | Custom mapped actions |
| `bright_scrolling_chrome.py` | Combined gestures | Brightness + Scroll + Chrome |
 
### Run any script directly
```bash
python controls/brightness_control.py
python controls/mouse_control.py
python controls/music_control.py
# ... and so on
```
 
---
 
## 🧠 Approach 2 — Deep Learning: 3D CNN + ConvLSTM (model/ + inference/)
 
A trained deep learning model that recognizes gestures from **video sequences** (16 frames at a time), not just single images.
 
### Model Architecture
```
Input: 16 frames × 64×64 RGB
         ↓
   Conv3D Block 1 (16 filters)     ← Learns spatial + short-term motion
         ↓
   Conv3D Block 2 (32 filters)
         ↓
   Conv3D Block 3 (64 filters)
         ↓
   Conv3D Block 4 (128 filters)    ← Deep spatial features
         ↓
   ConvLSTM Layer × 3              ← Learns long-term temporal patterns
         ↓
   Global Average Pooling
         ↓
   Dense + Softmax                 ← 6 gesture classes
```
 
### Gesture Classes (Deep Learning)
| Label | Gesture |
|---|---|
| 0 | Rolling Hand Backward |
| 1 | Rolling Hand Forward |
| 2 | Stop |
| 3 | Swiping Left |
| 4 | Swiping Right |
| 5 | No Gesture |
 
### Gesture → System Action
| Gesture | Action |
|---|---|
| Rolling Hand Forward | Volume Up |
| Rolling Hand Backward | Volume Down |
| Stop | Mouse Click |
| Swiping Left | Previous Track |
| Swiping Right | Next Track |
 
### Training Details
| Parameter | Value |
|---|---|
| Dataset | Jester (300 samples/class) |
| Input Shape | (16, 64, 64, 3) |
| Optimizer | SGD (lr=0.005, momentum=0.9) |
| Loss | Categorical Crossentropy |
| Batch Size | 32 |
| Epochs | 300 |
| Regularization | Dropout (0.5) + L2 |
| Best Val Accuracy | ~74.4% |
 
### Ensemble Learning
Two models trained separately, combined at inference:
```python
final_prediction = model1.predict() + model2.predict()
```
Ensemble accuracy reached **~77%**, better than either model alone.
 
### Run the Deep Learning System
```bash
python main.py
```
Press `Esc` to quit | Press `q` to toggle quiet mode
 
---
 
## ⚙️ Setup
 
### 1. Clone the repo
```bash
git clone https://github.com/Gayathri2602-art/Automated-Gesture-Control-.git
cd Automated-Gesture-Control-
```
 
### 2. Create virtual environment
```bash
python -m venv venv
source venv/bin/activate      # macOS/Linux
venv\Scripts\activate         # Windows
```
 
### 3. Install dependencies
```bash
pip install -r requirements.txt
```
 
### 4. For Deep Learning — add trained models
Place your trained model folders inside `saved_model/`:
```
saved_model/
├── 3DCNN_LRN_300_6_jester/
└── 3DCNN_HRN_300_6_jester/
```
 
---
 
## 🔍 Key Difference Between the Two Approaches
 
| | OpenCV + MediaPipe | Deep Learning |
|---|---|---|
| Training needed | ❌ No | ✅ Yes |
| Works on | Single frame | 16-frame video clip |
| Detection method | Landmark distances | Learned spatio-temporal features |
| Accuracy | Rule-based, fast | ~74–77%, robust |
| Scripts | `controls/` folder | `inference/` folder |
| Best for | Simple gestures | Complex motion gestures |
 
---
 
## 🛠️ Tech Stack
 
| Technology | Purpose |
|---|---|
| Python | Core language |
| OpenCV | Video capture & display |
| MediaPipe | Hand landmark detection |
| TensorFlow / Keras | Deep learning model |
| NumPy | Array & math operations |
| PyAutoGUI | Mouse & keyboard automation |
| Pynput | Low-level keyboard/mouse control |
| screen-brightness-control | Brightness adjustment |
 
---
 
## ⚠️ Limitations
 
- OpenCV scripts are Windows path dependent for some actions (Chrome path)
- DL model has fixed 16-frame window — introduces slight latency
- DL model sensitive to lighting and background
- MediaPipe approach is rule-based — less robust to hand orientation changes
 
---
 
## 💡 Future Improvements
 
- 🤖 Replace rules in MediaPipe scripts with a lightweight classifier
- 📱 Mobile app version
- 🌍 More gesture classes
- ⚡ TensorRT / ONNX optimization for faster inference
- 🎯 Combine both approaches for better accuracy
 
---
 
