from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load model and scaler once when the app starts
model = pickle.load(open('model/heart_model.pkl', 'rb'))
scaler = pickle.load(open('model/scaler.pkl', 'rb'))

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get inputs from form
        age = float(request.form['Age'])
        sex = request.form['Sex']   # Expect 'M' or 'F'
        resting_bp = float(request.form['RestingBP'])
        cholesterol = float(request.form['Cholesterol'])

        # Map 'Sex' input to numeric
        sex_num = 1 if sex.upper() == 'M' else 0

        # Prepare features array in correct order
        input_features = np.array([[age, sex_num, resting_bp, cholesterol]])

        # Scale features using loaded scaler
        input_scaled = scaler.transform(input_features)

        # Predict with model
        prediction = model.predict(input_scaled)[0]

        # Predict probability of positive class (heart disease)
        probability = model.predict_proba(input_scaled)[0][1]  # probability of class 1

        # Format probability as percentage with 2 decimals
        probability_percent = f"{probability * 100:.2f}%"

        # Interpret prediction
        if prediction == 1:
            result = "High risk of heart disease"
        else:
            result = "Low risk of heart disease"

        # Render result page with prediction and probability
        return render_template('result.html', prediction=result, probability=probability_percent)

    except Exception as e:
        return f"Error processing input: {e}"

if __name__ == '__main__':
    app.run(debug=True)
