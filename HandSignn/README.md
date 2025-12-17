# Hand Sign Detection System - Simplified Version

This is a simplified version of the hand sign detection system with only three main files:

1. **collect_data.py** - Collect training data for hand gestures
2. **train_model.py** - Train the gesture recognition model
3. **detect_gestures.py** - Detect hand gestures in real-time

## Prerequisites

- Python 3.7 or higher
- Webcam
- Required Python packages (install with `pip install -r requirements.txt`)

## Usage

### Step 1: Collect Training Data

Run the data collection script:
```
python collect_data.py
```

For each gesture:
- Press 'c' to start capturing
- The system will capture up to 100 frames per gesture
- Press 'q' to stop capturing early
- Press 'n' to skip to the next gesture

The training data will be saved to `training_data.csv`.

### Step 2: Train the Model

Run the training script:
```
python train_model.py
```

This will:
- Load the training data from `training_data.csv`
- Train a Random Forest classifier
- Save the trained model as `gesture_model.pkl`
- Save the feature scaler as `gesture_scaler.pkl`

### Step 3: Detect Gestures

Run the detection script:
```
python detect_gestures.py
```

This will:
- Load the trained model and scaler
- Start real-time hand gesture detection using your webcam
- Display the detected gesture and confidence level
- Press 'q' to quit

## Supported Gestures

The system supports:
- Alphabet letters: A-Z
- Numbers: 1-10
- Special gestures: thumbs up, peace, okay, stop, fist, wave, point, rock on

## Requirements

Install the required packages:
```
pip install opencv-python mediapipe numpy pandas scikit-learn
```

Or use the provided requirements.txt file:
```
pip install -r requirements.txt
```