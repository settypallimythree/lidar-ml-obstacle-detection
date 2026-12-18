# 📡 LiDAR-Based Obstacle Detection Using Machine Learning

## 📌 Project Overview

This project focuses on LiDAR-based obstacle detection and collision risk estimation using Machine Learning and rule-based algorithms.

The system processes distance measurements and estimates closing velocity, acceleration, and Time-to-Collision (TTC) to assess potential collision risks.

An experimental YOLOv8-based camera module is also included for visual object detection.

## 🎯 Objectives

- Process LiDAR distance measurements.
- Extract useful features from sensor readings.
- Estimate closing velocity and acceleration.
- Calculate Time-to-Collision (TTC).
- Classify collision risk levels.
- Predict future distance using Machine Learning.
- Visualize results through an interactive Streamlit dashboard.
- Experiment with camera-based object detection using YOLOv8.

## 🛠️ Technologies Used

- Python
- TF-Luna LiDAR
- ESP32
- NumPy
- Pandas
- Scikit-learn
- Random Forest Regressor
- HistGradientBoosting Classifier
- Streamlit
- Plotly
- YOLOv8

## ⚙️ System Features

### 1. LiDAR Data Processing
Processes distance measurements and prepares sensor data for analysis.

### 2. Feature Extraction
Extracts distance history, closing velocity, and acceleration.

### 3. Time-to-Collision (TTC)
Estimates the time remaining before a possible collision based on distance and closing velocity.

### 4. Rule-Based Risk Assessment
Classifies potential collision risks into:
- LOW RISK
- WARNING
- HIGH RISK
- CRITICAL

### 5. Machine Learning
- Random Forest Regressor for future distance prediction.
- HistGradientBoosting Classifier for hazard classification.

### 6. YOLOv8 Object Detection
An experimental camera-based module detects objects such as people and mobile phones using bounding boxes and confidence scores.

### 7. Streamlit Dashboard
Displays:
- Detected objects
- Distance measurements
- Closing velocity
- Time-to-Collision
- Rule-based risk
- Predicted distance
- Hazard classification
- Distance and velocity history

## 📂 Project Structure

```text
lidar-ml-obstacle-detection/
│
├── README.md
├── lidar.ipynb
├── app.py
└── requirements.txt
```

## 🚀 Installation

Clone the repository:

```bash
git clone https://github.com/settypallimythree/lidar-ml-obstacle-detection.git
cd lidar-ml-obstacle-detection
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## ▶️ Run the Dashboard

```bash
streamlit run app.py
```

## 📊 Project Status

**Prototype implementation.**

- LiDAR distance processing and dashboard functionality are currently demonstrated using simulated readings and recorded CSV data.
- Machine Learning models are trained using synthetic data for demonstration.
- YOLOv8 camera-based object detection has been tested separately.
- Live TF-Luna and ESP32 integration and real-world validation are ongoing.

**Note:** The current prototype is for demonstration and educational purposes. It is not a certified safety system.

## 🔮 Future Enhancements

- Live ESP32 and TF-Luna integration.
- Real-time LiDAR monitoring.
- Integration of camera detection and LiDAR measurements.
- Improved obstacle classification.
- Model training using real-world sensor data.
- Enhanced collision prediction.

## 👨‍💻 Author

**settypallimythree**

GitHub: https://github.com/settypallimythree
