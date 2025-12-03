import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
import joblib
import os
import sys

# Import the preprocessing function
from preprocess import preprocess_logs

def train_log_detector(file_path):
    """
    Trains a Random Forest Classifier with class balancing to predict log anomalies.
    """
    print("--- Starting Log Detector Training ---")
    
    # 1. Load data and preprocess (gets features X and labels y)
    X, y = preprocess_logs(file_path)
    
    if X is None:
        print("Training failed due to preprocessing errors.")
        sys.exit(1)
        
    print(f"Dataset Size: {X.shape[0]} logs")

    # 2. Split the data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"Training on {X_train.shape[0]} samples, testing on {X_test.shape[0]} samples.")

    # 3. Initialize the Classifier with class weighting
    # class_weight='balanced' is used to correct the model's bias towards the 'Suspicious' class.
    model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
    
    # 4. Train the Model (Fit the model to the training data)
    model.fit(X_train, y_train)

    # 5. Evaluate the Model
    y_pred = model.predict(X_test)
    print("\n--- Model Classification Report (Test Set) ---")
    
    # labels=[0, 1] is used to ensure the classification report works 
    # even when the small test set is missing one of the classes.
    print(classification_report(y_test, y_pred, target_names=['Normal (0)', 'Suspicious (1)'], labels=[0, 1]))

    # 6. Save the Trained Model
    if not os.path.exists('models'):
        os.makedirs('models')
    joblib.dump(model, 'models/log_model.pkl')
    print("\nModel saved successfully at models/log_model.pkl")

if __name__ == "__main__":
    train_log_detector('data/system_logs.csv')