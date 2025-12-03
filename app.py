from flask import Flask, request, render_template, redirect, url_for
import pandas as pd
import joblib
import os
import sys

app = Flask(__name__)

# --- Load trained model and vectorizer once on startup ---
try:
    # Ensure models directory exists for loading
    if not os.path.exists('models'):
        print("Models directory missing. Please run train_model.py first.")
        sys.exit(1)
        
    model = joblib.load('models/log_model.pkl')
    vectorizer = joblib.load('models/vectorizer.pkl')
    print("--- ML Artifacts Loaded Successfully for App ---")
    
except FileNotFoundError as e:
    print(f"FATAL ERROR: Could not find model file: {e}. Did you run train_model.py?")
    sys.exit(1)
except Exception as e:
    print(f"FATAL ERROR loading ML artifacts: {e}")
    sys.exit(1)


@app.route('/', methods=['GET', 'POST'])
def index():
    """Handles the main page and log file submission."""
    
    result = None
    if request.method == 'POST':
        # Check if a file was uploaded
        if 'logfile' not in request.files:
            return redirect(request.url)
            
        file = request.files['logfile']
        
        # Check if the file is empty
        if file.filename == '':
            return redirect(request.url)

        try:
            # Read the uploaded CSV file into a DataFrame
            # The 'file' object behaves like a file handle
            df = pd.read_csv(file)
            
            # --- PREDICTION LOGIC ---
            
            # 1. Transform messages using the *LOADED* vectorizer
            X = vectorizer.transform(df['message'])
            
            # 2. Predict the label (0 or 1)
            df['prediction_label'] = model.predict(X)
            
            # 3. Map numerical predictions to readable strings
            df['Prediction'] = df['prediction_label'].map({0: 'Normal', 1: 'Suspicious'})
            
            # Drop the intermediate numerical label column
            df = df.drop(columns=['prediction_label'])
            
            # --- RESULT RENDERING ---
            
            # Convert the resulting DataFrame to an HTML table
            # index=False prevents displaying the pandas row index
            df_html = df.to_html(index=False, classes='log-table')
            
            # Highlight suspicious logs by replacing the default <td> with the special class
            # This links directly to your .suspicious CSS rule
            df_html = df_html.replace('<td>Suspicious</td>', '<td class="suspicious">Suspicious</td>')
            
            result = df_html

        except Exception as e:
            # Display an error message if processing fails (e.g., wrong file format)
            result = f"<div class='error-message'>An error occurred during processing: {e}</div>"


    return render_template('index.html', result=result)

if __name__ == '__main__':
    # Running in debug mode for development
    app.run(debug=True)