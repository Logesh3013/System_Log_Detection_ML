import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib
import os

def preprocess_logs(file_path):
    """
    Loads logs, performs feature engineering by combining columns, 
    fits a TfidfVectorizer, saves it, and returns features and labels.
    The combined feature provides better context for the model to distinguish
    between similar events (like successful vs. failed logins).
    """
    # Load the data
    try:
        # Assuming the CSV has columns like 'service', 'event_type', 'message', and 'label'
        # We must include error handling for missing columns, assuming 'label' and others are present.
        df = pd.read_csv(file_path)
    except FileNotFoundError:
        print(f"Error: Dataset not found at {file_path}. Please create the file.")
        return None, None
    except pd.errors.EmptyDataError:
        print(f"Error: Dataset is empty at {file_path}.")
        return None, None
        
    # --- CRITICAL FEATURE ENGINEERING STEP ---
    # We combine the most descriptive columns into a single string feature.
    # This teaches the model that "ssh login successful" is a different pattern 
    # than just "login" or "failed."
    
    # Check for required columns before combining
    required_cols = ['service', 'event_type', 'message', 'label']
    if not all(col in df.columns for col in required_cols):
        print(f"Error: CSV is missing one of the required columns: {required_cols}")
        return None, None

    df['full_context'] = df['service'].astype(str) + " " + df['event_type'].astype(str) + " " + df['message'].astype(str)
    
    # Initialize and fit the vectorizer
    # We fit the vectorizer on the new 'full_context' feature
    vectorizer = TfidfVectorizer(max_features=500)
    X_text = vectorizer.fit_transform(df['full_context'])
    
    # Save the fitted vectorizer
    if not os.path.exists('models'):
        os.makedirs('models')
    joblib.dump(vectorizer, 'models/vectorizer.pkl')
    print("Vectorizer saved successfully at models/vectorizer.pkl")
    
    # Return the vectorized features and the labels
    return X_text, df['label']

if __name__ == "__main__":
    # Test the preprocessing if run directly
    X, y = preprocess_logs('data/system_logs.csv')
    if X is not None:
        print(f"Preprocessing Done. Features Shape: {X.shape}")