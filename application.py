import pickle
from flask import Flask, request, render_template
import numpy as np

application = Flask(__name__)
app=application

# Load models
ridge_model = pickle.load(open('Models/ridge.pkl', 'rb'))
standard_scaler = pickle.load(open('Models/scaler.pkl', 'rb'))

@app.route('/')
def index():
    # Optionally, redirect to home.html or a landing page
    return render_template('home.html', result=None)

@app.route('/predict', methods=['POST'])
def predict_datapoint():
    # Read form data
    Temperature = float(request.form['Temperature'])
    RH = float(request.form['RH'])
    Ws = float(request.form['Ws'])
    Rain = float(request.form['Rain'])
    FFMC = float(request.form['FFMC'])
    DMC = float(request.form['DMC'])
    ISI = float(request.form['ISI'])
    Classes = int(request.form['Classes'])
    Region = int(request.form['Region'])

    # Scale and predict
    new_data_scaled = standard_scaler.transform([[Temperature, RH, Ws, Rain, FFMC, DMC, ISI, Classes, Region]])
    result = round(ridge_model.predict(new_data_scaled)[0], 2)

    # Render home.html with the result
    return render_template('home.html', result=result)

if __name__ == "__main__":
    app.run(debug=True)
