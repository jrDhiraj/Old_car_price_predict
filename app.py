import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress TensorFlow logs
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'  # Disable oneDNN custom operations

import tensorflow as tf
tf.get_logger().setLevel('ERROR')  # Only show errors

from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
from tensorflow import keras
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import make_column_transformer
import joblib
import datetime
import traceback

app = Flask(__name__)

# Context processor to make current_year available in all templates
@app.context_processor
def inject_current_year():
    return {'current_year': datetime.datetime.now().year}

# Load and clean data for dropdowns
try:
    df = pd.read_csv('quikr_car.csv')
    
    # Data cleaning for dropdown values
    df['fuel_type'] = df['fuel_type'].astype(str)
    df = df[df['fuel_type'] != 'nan']
    df = df[df['fuel_type'] != 'None']
    df = df[df['fuel_type'] != '']
    
    companies = sorted(df['company'].dropna().unique())
    fuel_types = sorted(df['fuel_type'].dropna().unique())
    car_names = sorted(df['name'].dropna().unique())
    
    print(f"Loaded data with {len(df)} records")
    print(f"Companies: {len(companies)}, Fuel types: {len(fuel_types)}, Car names: {len(car_names)}")
    
except Exception as e:
    print(f"Error loading data: {e}")
    companies = []
    fuel_types = []
    car_names = []

# Load models with enhanced error handling
try:
    preprocessor = joblib.load('models/preprocessor.pkl')
    print("✅ Preprocessor loaded successfully!")
except Exception as e:
    print(f"❌ Error loading preprocessor: {e}")
    preprocessor = None

try:
    linear_model = joblib.load('models/linear_regression.pkl')
    print("✅ Linear Regression model loaded successfully!")
except Exception as e:
    print(f"❌ Error loading Linear Regression model: {e}")
    linear_model = None

try:
    xgb_model = joblib.load('models/xgboost.pkl')
    print("✅ XGBoost model loaded successfully!")
except Exception as e:
    print(f"❌ Error loading XGBoost model: {e}")
    xgb_model = None

try:
    dl_model = keras.models.load_model('models/car_price_dl.h5')
    print("✅ Deep Learning model loaded successfully!")
except Exception as e:
    print(f"❌ Error loading DL model: {e}")
    dl_model = None

try:
    dl_columns = joblib.load('models/dl_columns.pkl')
    print("✅ DL columns loaded successfully!")
except Exception as e:
    print(f"❌ Error loading DL columns: {e}")
    dl_columns = None

def prepare_dl_input(input_data):
    """Prepare input data for DL model prediction"""
    try:
        # Create a copy to avoid modifying the original
        input_data_dl = input_data.copy()
        
        # Apply the same transformations as during training
        current_year = datetime.datetime.now().year
        input_data_dl['car_age'] = current_year - input_data_dl['year']
        input_data_dl['kms_driven_log'] = np.log1p(input_data_dl['kms_driven'])
        
        # Drop original columns
        input_data_dl = input_data_dl.drop(['year', 'kms_driven'], axis=1)
        
        # One-hot encode categorical variables
        input_data_dl = pd.get_dummies(input_data_dl, columns=['name'], drop_first=True, dtype=int)
        input_data_dl = pd.get_dummies(input_data_dl, columns=['fuel_type'], drop_first=True, dtype=int)
        input_data_dl = pd.get_dummies(input_data_dl, columns=['company'], drop_first=True, dtype=int)
        
        # Ensure all expected columns are present
        if dl_columns:
            missing_cols = set(dl_columns) - set(input_data_dl.columns)
            for col in missing_cols:
                input_data_dl[col] = 0
            input_data_dl = input_data_dl[dl_columns]
        
        return input_data_dl
    except Exception as e:
        print(f"Error preparing DL input: {e}")
        return None

def prepare_xgb_input(input_data):
    """Prepare input data for XGBoost model prediction"""
    try:
        # Create a copy to avoid modifying the original
        input_data_xgb = input_data.copy()
        
        # Apply the same transformations as during training
        current_year = datetime.datetime.now().year
        input_data_xgb['car_age'] = current_year - input_data_xgb['year']
        input_data_xgb['kms_driven_log'] = np.log1p(input_data_xgb['kms_driven'])
        
        # Drop original columns
        input_data_xgb = input_data_xgb.drop(['year', 'kms_driven'], axis=1)
        
        # One-hot encode categorical variables
        input_data_xgb = pd.get_dummies(input_data_xgb, columns=['name'], drop_first=True, dtype=int)
        input_data_xgb = pd.get_dummies(input_data_xgb, columns=['fuel_type'], drop_first=True, dtype=int)
        input_data_xgb = pd.get_dummies(input_data_xgb, columns=['company'], drop_first=True, dtype=int)
        
        return input_data_xgb
    except Exception as e:
        print(f"Error preparing XGB input: {e}")
        return None

@app.route('/')
def home():
    return render_template('index.html', 
                         companies=companies,
                         fuel_types=fuel_types,
                         car_names=car_names)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get form data
        data = request.form
        print(f"Received form data: {dict(data)}")
        
        # Create DataFrame from form data
        input_data = pd.DataFrame({
            'name': [str(data['name'])],
            'company': [str(data['company'])],
            'fuel_type': [str(data['fuel_type'])],
            'year': [int(data['year'])],
            'kms_driven': [int(data['kms_driven'])]
        })
        
        print(f"Input data: {input_data}")
        
        # Make predictions with different models
        predictions = {}
        
        # Linear Regression prediction
        if preprocessor and linear_model:
            try:
                X_processed = preprocessor.transform(input_data)
                predictions['linear_regression'] = linear_model.predict(X_processed)[0]
                print(f"Linear Regression prediction: {predictions['linear_regression']}")
            except Exception as e:
                print(f"Error in Linear Regression prediction: {e}")
        
        # XGBoost prediction
        if xgb_model:
            try:
                input_data_xgb = prepare_xgb_input(input_data)
                if input_data_xgb is not None:
                    # Ensure feature names match
                    try:
                        predictions['xgboost'] = xgb_model.predict(input_data_xgb)[0]
                        print(f"XGBoost prediction: {predictions['xgboost']}")
                    except Exception as e:
                        print(f"XGBoost prediction error: {e}")
            except Exception as e:
                print(f"Error preparing XGBoost input: {e}")
        
        # Deep Learning prediction
        if dl_model:
            try:
                input_data_dl = prepare_dl_input(input_data)
                if input_data_dl is not None:
                    predictions['deep_learning'] = float(dl_model.predict(input_data_dl.values)[0][0])
                    print(f"DL prediction: {predictions['deep_learning']}")
            except Exception as e:
                print(f"Error in DL prediction: {e}")
                traceback.print_exc()
        
        # Calculate average prediction or use default
        if predictions:
            avg_prediction = np.mean(list(predictions.values()))
            print(f"Average prediction: {avg_prediction}")
        else:
            # Default prediction if no models work
            avg_prediction = 500000
            print("Using default prediction")
        
        return render_template('index.html', 
                             prediction=avg_prediction,
                             companies=companies,
                             fuel_types=fuel_types,
                             car_names=car_names)
    
    except Exception as e:
        print(f"General error in prediction: {e}")
        traceback.print_exc()
        return render_template('index.html', 
                             error=str(e),
                             companies=companies,
                             fuel_types=fuel_types,
                             car_names=car_names)

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)