import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import pickle
import os

def load_and_preprocess_data(csv_file):
    df = pd.read_csv(csv_file)
    features = df.drop('label', axis=1)
    labels = df['label']
    return features.values, labels.values

def train_classifier(training_data, labels):
    if len(training_data) == 0:
        print("No training data available")
        return None, None
        
    X = np.array(training_data)
    y = np.array(labels)
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    classifier = RandomForestClassifier(n_estimators=100, random_state=42)
    classifier.fit(X_scaled, y)
    
    return classifier, scaler

def main():
    print("Hand Sign Training Tool")
    print("======================")
    print("This tool will train a model using the collected training data.")
    print()
    
    # Check if training data exists
    if not os.path.exists('data/training_data.csv'):
        print("Error: training_data.csv not found!")
        print("Please run collect_data.py first to collect training data.")
        return
    
    # Load training data
    print("Loading training data...")
    try:
        X, y = load_and_preprocess_data('data/training_data.csv')
        print(f"Loaded {len(X)} samples with {X.shape[1]} features each")
    except Exception as e:
        print(f"Error loading training data: {e}")
        return
    
    # Train classifier
    print("Training classifier...")
    classifier, scaler = train_classifier(X, y)
    
    if classifier is None:
        print("Failed to train classifier")
        return
    
    # Save the trained model and scaler
    try:
        with open('gesture_model.pkl', 'wb') as f:
            pickle.dump(classifier, f)
        
        with open('gesture_scaler.pkl', 'wb') as f:
            pickle.dump(scaler, f)
        
        print("Model trained and saved successfully!")
        print("- Model saved as: gesture_model.pkl")
        print("- Scaler saved as: gesture_scaler.pkl")
        
        # Print some statistics
        unique_labels = np.unique(y)
        print(f"\nModel details:")
        print(f"- Number of gestures recognized: {len(unique_labels)}")
        print(f"- Gestures: {list(unique_labels)}")
        
    except Exception as e:
        print(f"Error saving model: {e}")

if __name__ == "__main__":
    main()