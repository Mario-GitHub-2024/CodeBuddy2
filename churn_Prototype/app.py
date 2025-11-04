from flask import Flask, render_template, request, redirect, url_for, flash, jsonify
import pandas as pd
import numpy as np
import os
import tempfile
import shutil
from werkzeug.utils import secure_filename
import sys
import importlib

# Add model directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'model'))

app = Flask(__name__)
app.secret_key = 'churn_prediction_secret_key'
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Allowed file extensions
ALLOWED_EXTENSIONS = {'csv'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def load_trained_models():
    """Load the pre-trained models from the model directory"""
    try:
        # Import the trained models
        from model.train_model import xgb_best, rf_best, log_reg, catboost_model, LABEL_ENCODER as label_enc
        
        models = {
            "XGBoost": xgb_best,
            "Random Forest": rf_best,
            "Logistic Regression": log_reg,
            "CatBoost": catboost_model
        }
        
        # Filter out None models
        models = {name: model for name, model in models.items() if model is not None}
        
        return models, label_enc
    except Exception as e:
        print(f"Error loading models: {e}")
        return {}, None

def preprocess_new_data(df, categorical_cols, numeric_cols):
    """Preprocess new data using the same preprocessing as training"""
    try:
        # Import preprocessing utilities
        from model.preprocessing import sc
        
        # Set categorical columns
        if categorical_cols:
            df[categorical_cols] = df[categorical_cols].astype("category")
        
        # Scale numeric columns
        if numeric_cols:
            df_num = pd.DataFrame(
                sc.transform(df[numeric_cols]),
                columns=numeric_cols, index=df.index
            )
        else:
            df_num = pd.DataFrame(index=df.index)
        
        # Rebuild with scaled numerics + categoricals
        processed_df = df_num.copy()
        for col in categorical_cols:
            processed_df[col] = df[col]
        
        return processed_df
    except Exception as e:
        print(f"Error in preprocessing: {e}")
        return df

def predict_churn(data, models, label_enc, categorical_cols):
    """Make predictions using all available models"""
    results = {}
    
    # Identify categorical features
    cat_features = [c for c in data.columns if str(data[c].dtype) == "category"]
    
    for model_name, model in models.items():
        try:
            if model_name in ["Random Forest", "Logistic Regression"]:
                # Convert to numeric for sklearn models
                def to_numeric_for_sklearn(df):
                    df_num = df.copy()
                    for col in df_num.columns:
                        s = df_num[col]
                        if hasattr(s, "dtype") and str(s.dtype) == "category":
                            codes = s.cat.codes
                            df_num[col] = codes.replace({-1: codes.max() + 1}).astype("int64")
                    return df_num
                
                test_X = to_numeric_for_sklearn(data)
                probs = model.predict_proba(test_X)[:, 1]
            
            elif model_name == "CatBoost":
                if cat_features:
                    from catboost import Pool
                    test_pool = Pool(data, cat_features=cat_features)
                    probs = model.predict_proba(test_pool)[:, 1]
                else:
                    probs = model.predict_proba(data)[:, 1]
            
            else:  # XGBoost
                probs = model.predict_proba(data)[:, 1]
            
            # Get predictions (0/1)
            preds01 = (probs > 0.5).astype(int)
            pred_labels = label_enc.inverse_transform(preds01)
            
            results[model_name] = {
                'probabilities': probs.tolist(),
                'predictions': pred_labels.tolist(),
                'high_risk_count': sum(preds01)
            }
            
        except Exception as e:
            print(f"Error predicting with {model_name}: {e}")
            results[model_name] = {'error': str(e)}
    
    return results

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        flash('No file selected', 'error')
        return redirect(url_for('index'))
    
    file = request.files['file']
    if file.filename == '':
        flash('No file selected', 'error')
        return redirect(url_for('index'))
    
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        
        # Create uploads directory if it doesn't exist
        if not os.path.exists(app.config['UPLOAD_FOLDER']):
            os.makedirs(app.config['UPLOAD_FOLDER'])
        
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        try:
            # Load the uploaded data
            df = pd.read_csv(filepath)
            
            # Load trained models
            models, label_enc = load_trained_models()
            
            if not models:
                flash('No trained models found. Please ensure the models are properly trained.', 'error')
                return redirect(url_for('index'))
            
            # Get column information from training data
            train_df = pd.read_csv('data/train.csv')
            target_col = 'churn'
            
            # Check if target column exists (for validation)
            if target_col in df.columns:
                has_target = True
                X_new = df.drop(columns=[target_col])
            else:
                has_target = False
                X_new = df
            
            # Get column types from training data
            numeric_cols = train_df.drop(columns=[target_col]).select_dtypes(include=["number", "bool"]).columns.tolist()
            categorical_cols = [c for c in train_df.drop(columns=[target_col]).columns if c not in numeric_cols]
            
            # Preprocess the new data
            processed_data = preprocess_new_data(X_new, categorical_cols, numeric_cols)
            
            # Make predictions
            predictions = predict_churn(processed_data, models, label_enc, categorical_cols)
            
            # Create results dataframe
            results_df = df.copy()
            for model_name, result in predictions.items():
                if 'error' not in result:
                    results_df[f'{model_name}_Probability'] = result['probabilities']
                    results_df[f'{model_name}_Prediction'] = result['predictions']
            
            # Save results
            results_filename = f'results_{filename}'
            results_path = os.path.join(app.config['UPLOAD_FOLDER'], results_filename)
            results_df.to_csv(results_path, index=False)
            
            # Prepare data for display
            display_data = results_df.head(20).to_dict('records')
            
            # Calculate summary statistics
            summary = {}
            for model_name, result in predictions.items():
                if 'error' not in result:
                    summary[model_name] = {
                        'high_risk_count': result['high_risk_count'],
                        'total_customers': len(df),
                        'high_risk_percentage': round((result['high_risk_count'] / len(df)) * 100, 2)
                    }
            
            return render_template('results.html', 
                                 filename=filename,
                                 data=display_data,
                                 summary=summary,
                                 predictions=predictions,
                                 results_path=results_filename,
                                 total_records=len(df))
            
        except Exception as e:
            flash(f'Error processing file: {str(e)}', 'error')
            return redirect(url_for('index'))
    
    else:
        flash('Invalid file type. Please upload a CSV file.', 'error')
        return redirect(url_for('index'))

@app.route('/download/<filename>')
def download_file(filename):
    return redirect(url_for('static', filename=f'uploads/{filename}'))

if __name__ == '__main__':
    # Create uploads directory
    if not os.path.exists('uploads'):
        os.makedirs('uploads')
    
    # Create static directory for uploads
    if not os.path.exists('static/uploads'):
        os.makedirs('static/uploads')
    
    app.run(debug=True, host='127.0.0.1', port=8001)