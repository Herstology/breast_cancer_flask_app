from flask import Flask, request, render_template
import pickle
import numpy as np

app = Flask(__name__)

# Load the trained model
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Get form values and convert to float
    features = [float(x) for x in request.form.values()]
    input_data = np.array([features])
    
    # Predict using the model
    prediction = model.predict(input_data)
    result = 'Malignant' if prediction[0] == 1 else 'Benign'

    return render_template('index.html', prediction_text=f'Prediction: {result}')

if __name__ == '__main__':
    app.run(debug=True)
