from flask import Flask, render_template, request, jsonify
import pickle
import pandas as pd
import os

app = Flask(__name__)

# --- AUTOMATIC PATH RESOLUTION ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# LOOKING FOR THE "SMART" FILES YOU ACTUALLY HAVE
MODEL_PATH = os.path.join(BASE_DIR, 'ann_loan_model_smart.pkl')
SCALER_PATH = os.path.join(BASE_DIR, 'loan_scaler_smart.pkl')

try:
    model = pickle.load(open(MODEL_PATH, 'rb'))
    scaler = pickle.load(open(SCALER_PATH, 'rb'))
    print("✅ Files loaded successfully!")
except Exception as e:
    print(f"❌ FATAL ERROR: Cannot find the .pkl files. Details: {e}")

# Exact order required by your SMART trained model
FEATURE_NAMES = ['loan amount', 'income', 'credit score', 'age', 'ltv', 'dtir1', 'rate of interest']

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        
        # Calculate LTV for the smart model
        ltv = (float(data['loan_amount']) / float(data['property_value'])) * 100
        
        # Map input data to the exact SMART model feature order
        input_data = pd.DataFrame([[
            float(data['loan_amount']),
            float(data['income']),
            float(data['credit_score']),
            float(data['age']),
            ltv,
            float(data['dtir1']),
            float(data['rate_of_interest'])
        ]], columns=FEATURE_NAMES)
        
        # Scale and predict
        scaled_data = scaler.transform(input_data)
        probs = model.predict_proba(scaled_data)[0]
        prob_score = float(probs[1]) 
        
        is_approved = prob_score > 0.5 
        result = 'Approved' if is_approved else 'Denied'
        
        print(f"DEBUG: Score={prob_score:.2f}, Result={result}")
        return jsonify({'result': result, 'score': f"{prob_score:.2f}"})
    
    except Exception as e:
        print(f"SERVER ERROR: {e}")
        return jsonify({'result': 'Error', 'score': '0.00'})

if __name__ == '__main__':
    app.run(debug=True)