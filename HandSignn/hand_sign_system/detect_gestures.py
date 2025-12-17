import cv2
import mediapipe as mp
import numpy as np
import pickle
import os
import time

def extract_landmarks(hand_landmarks):
    landmarks = []
    for landmark in hand_landmarks.landmark:
        landmarks.extend([landmark.x, landmark.y, landmark.z])
    return landmarks

def normalize_landmarks(landmarks):
    landmarks_array = np.array(landmarks).reshape(-1, 3)
    palm_position = landmarks_array[0]
    normalized_landmarks = landmarks_array - palm_position
    hand_size = np.linalg.norm(normalized_landmarks[12])
    if hand_size > 0:
        normalized_landmarks = normalized_landmarks / hand_size
    return normalized_landmarks.flatten().tolist()

def load_model():
    try:
        with open('gesture_model.pkl', 'rb') as f:
            classifier = pickle.load(f)
        with open('gesture_scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        print("Loaded pre-trained model and scaler")
        return classifier, scaler
    except FileNotFoundError:
        print("No pre-trained model found")
        return None, None

def predict_gesture(classifier, scaler, landmarks):
    if classifier is None or scaler is None:
        return "No trained classifier", 0.0
        
    normalized_landmarks = normalize_landmarks(landmarks)
    landmarks_array = np.array(normalized_landmarks).reshape(1, -1)
    scaled_landmarks = scaler.transform(landmarks_array)
    
    prediction = classifier.predict(scaled_landmarks)
    probability = classifier.predict_proba(scaled_landmarks)
    confidence = np.max(probability)
    
    return prediction[0], confidence

def run_detection():
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.5
    )
    mp_drawing = mp.solutions.drawing_utils
    mp_drawing_styles = mp.solutions.drawing_styles
    
    cap = cv2.VideoCapture(0)
    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    if not cap.isOpened():
        print("Error: Could not open camera")
        return
        
    print("Starting hand sign detection...")
    print("Press 'q' to quit")
    
    classifier, scaler = load_model()
    if classifier is None or scaler is None:
        print("Running detection without gesture recognition (no trained model)")
        print("Please run train_model.py first to train a model")
    
    prev_time = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        frame = cv2.flip(frame, 1)
        
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        results = hands.process(rgb_frame)
        
        detected_gesture = "None"
        confidence = 0.0
        
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                    mp_drawing_styles.get_default_hand_landmarks_style(),
                    mp_drawing_styles.get_default_hand_connections_style())
                
                landmarks = extract_landmarks(hand_landmarks)
                
                if classifier is not None and scaler is not None:
                    detected_gesture, confidence = predict_gesture(classifier, scaler, landmarks)
        
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0
        prev_time = curr_time
        
        cv2.putText(frame, f"Gesture: {detected_gesture}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(frame, f"Confidence: {confidence:.2f}", (10, 70),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(frame, f"FPS: {int(fps)}", (10, 110),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(frame, "Press 'q' to quit", (10, 150),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        cv2.imshow('Hand Sign Detection', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

def main():
    print("Hand Sign Detection Tool")
    print("=======================")
    print("This tool will detect hand gestures in real-time using your webcam.")
    print()
    
    # Check if model files exist
    model_exists = os.path.exists('gesture_model.pkl') and os.path.exists('gesture_scaler.pkl')
    if not model_exists:
        print("Warning: No trained model found!")
        print("Please run train_model.py first to train a model.")
        print()
    
    run_detection()

if __name__ == "__main__":
    main()