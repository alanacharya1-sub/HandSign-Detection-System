import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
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

def collect_training_data():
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
    
    if not cap.isOpened():
        print("Error: Could not open camera")
        return
    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    training_data = []
    labels = []
    
    print("Starting data collection...")
    print("First, enter the names of all hand signs you want to capture.")
    
    gesture_list = []
    print("Enter gesture names one by one (press Enter after each name).")
    print("Press 'q' and then Enter to finish entering names.")
    
    while True:
        gesture_name = input("Enter gesture name (or 'q' to finish): ").strip()
        if gesture_name.lower() == 'q':
            break
        if gesture_name:
            gesture_list.append(gesture_name)
            print(f"Added '{gesture_name}' to the list.")
        else:
            print("Please enter a valid gesture name.")
    
    if not gesture_list:
        print("No gestures entered. Exiting.")
        cap.release()
        return training_data, labels
    
    print(f"\nReady to collect data for {len(gesture_list)} gestures:")
    for i, gesture in enumerate(gesture_list, 1):
        print(f"{i}. {gesture}")
    
    for gesture_idx, gesture in enumerate(gesture_list):
        print(f"\n--- Collecting data for '{gesture}' ({gesture_idx+1}/{len(gesture_list)}) ---")
        print("Press 'c' to start capturing, 'n' for next gesture, 'q' to quit")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            frame = cv2.flip(frame, 1)
            
            cv2.putText(frame, f"Gesture: {gesture} ({gesture_idx+1}/{len(gesture_list)})", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, "Press 'c' to capture, 'n' for next, 'q' to quit", (10, 70),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            
            cv2.imshow('Training Data Collection', frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('c'):
                break
            elif key == ord('n'):
                print(f"Skipped {gesture}")
                break
            elif key == ord('q'):
                cap.release()
                cv2.destroyAllWindows()
                return training_data, labels
        
        if key == ord('n'):
            continue
        
        print(f"Capturing {gesture}... Limit: 100 frames")
        
        frame_count = 0
        max_frames = 100
        
        while frame_count < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
                
            frame = cv2.flip(frame, 1)
            
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            results = hands.process(rgb_frame)
            
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(
                        frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                        mp_drawing_styles.get_default_hand_landmarks_style(),
                        mp_drawing_styles.get_default_hand_connections_style())
                    
                    landmarks = extract_landmarks(hand_landmarks)
                    normalized_landmarks = normalize_landmarks(landmarks)
                    training_data.append(normalized_landmarks)
                    labels.append(gesture)
            
            cv2.putText(frame, f"Capturing: {gesture}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, f"Frames: {frame_count}/{max_frames}", (10, 70),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, "Press 'q' to stop, 'n' for next", (10, 110),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            
            cv2.imshow('Training Data Collection', frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == ord('n'):
                break
                
            frame_count += 1
        
        print(f"Collected {frame_count} frames for {gesture}")
        
        if gesture_idx < len(gesture_list) - 1:
            print("Moving to next gesture...")
            time.sleep(1)
    
    cap.release()
    cv2.destroyAllWindows()
    
    return training_data, labels

def main():
    print("Hand Sign Data Collection Tool")
    print("=============================")
    print("This tool will help you collect training data for hand gesture recognition.")
    print("You can enter a list of hand sign names first, then capture up to 100 frames for each.")
    print()
    print("Workflow:")
    print("1. Enter all gesture names you want to capture")
    print("2. For each gesture:")
    print("   - Press 'c' to start capturing")
    print("   - Press 'n' to skip to the next gesture")
    print("   - Press 'q' to quit")
    print()
    
    # Collect training data
    data, labels = collect_training_data()
    
    # Save training data
    if data:
        df = pd.DataFrame(data)
        df['label'] = labels
        df.to_csv('data/training_data.csv', index=False)
        print("\nTraining data saved to data/training_data.csv")
        print(f"Total samples collected: {len(data)}")
        print(f"Number of different gestures: {len(set(labels))}")
        print(f"Gestures collected: {', '.join(sorted(set(labels)))}")
    else:
        print("\nNo data collected")

if __name__ == "__main__":
    main()