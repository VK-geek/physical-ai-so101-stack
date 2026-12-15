# SO-101 Unified Robotics Studio

All-in-one PyQt6 desktop suite for **SO-101 Follower** calibration, 4-DoF Pinocchio IK, ChArUco camera calibration, live MuJoCo Digital Twin, 6D/3D pose estimation, and the Dual-Boundary Reliability Gate.

## 1. Setup (Ubuntu / Linux)
```bash
unzip so101_studio_bundle.zip -d so101_studio
cd so101_studio
python3 -m venv venv
source venv/bin/activate
pip install -r requirements_studio.txt
```
*(Make sure your user is in the `dialout` and `video` groups for `/dev/ttyACM0` and `/dev/video*`: `sudo usermod -aG dialout,video $USER`, then log out & back in.)*

## 2. Launch the Studio
```bash
python so101_studio.py
```

## 3. First-Time Calibration on New Hardware
1. **Tab 2 (Arm Calibration)**: Connect your SO-101 (`/dev/ttyACM0`), run **Hard-Stop Sweep**, then optionally fine-tune with **Ruler Pitch Offset Solver** (`< 2 mm` FK).
2. **Tab 3 (Camera Intrinsics)**: Select your camera index (`/dev/video2`, etc.) and run **Hands-Free Auto-Capture** with a `7×5` ChArUco board (`24 mm` squares, `17.28 mm` markers, `DICT_6X6_250`).
3. **Tab 4 (Camera Extrinsics)**: Lay the ChArUco flat on the table, click **Lock Board Pose**, and touch the 4 yellow corners with the closed gripper (`SPACE`).
4. **Tab 7 (Dual-Boundary Gate)**: Click **Calibrate B1 Sharpness**, run a **Contact-Free Sweep**, and train `ServoResidualGRU`.
