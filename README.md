# Shadow-Depth Action Recognition  
**Physics-Based Hand-to-Face Detection**

## Overview
A real-time computer vision system that detects **hand-to-mouth actions** (eating / face touching) by estimating **3D distance using shadows**, not just pose keypoints.

Instead of relying on landmark proximity, this project uses **light physics**—analyzing how a hand blocks light and casts a shadow on the face to infer depth from a **single RGB camera**.

---

## What Makes This Different
- Uses **shadow behavior** to estimate depth (no depth sensor)
- **Physics-based reasoning** instead of pure geometry
- Works in **real time** with a webcam
- Filters false positives using **light–shadow alignment**

---

## How It Works (High Level)
- Detect **hand** and **face** using MediaPipe  
- Extract **shadow regions** on the face  
- Build a **shadow intensity heatmap** (light loss matrix)  
- Estimate **Z-distance** using shadow area & intensity  
- Classify action when distance < threshold  

---

## Key Technologies Used
- **Python**
- **OpenCV** – image processing & visualization
- **MediaPipe** – hand & face detection
- **NumPy** – shadow intensity matrix & math
- **Physics concepts** – light attenuation, shadow projection

---

## Output
- Live video overlay showing:
  - Estimated **distance (cm)**
  - **Action label** (Touching Face / No Action)
- **Shadow intensity heatmap** visualization

---

## Use Cases
- Eating / smoking detection
- Face-touch monitoring
- Human behavior analysis
- Physics-based vision research

---

## Why This Matters
Demonstrates the ability to:
- Think **beyond standard ML pipelines**
- Apply **physics concepts to computer vision**
- Build **real-time systems**
- Combine **math, vision, and practical engineering**
