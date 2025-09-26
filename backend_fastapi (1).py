from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import numpy as np
import pickle
import os
from typing import Dict, Any

# Initialize FastAPI app
app = FastAPI(
    title="Social Media Addiction Prediction API",
    description="API untuk memprediksi tingkat adiksi media sosial berdasarkan berbagai faktor",
    version="1.0.0"
)

# Add CORS middleware to allow cross-origin requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods
    allow_headers=["*"],  # Allows all headers
)

# Load the trained model and other necessary files using pickle
def load_models():
    """Load all model-related files using pickle"""
    try:
        models_dir = "models"
        
        # Load model pipeline
        with open(os.path.join(models_dir, "model_pipeline.pkl"), "rb") as f:
            model_pipeline = pickle.load(f)
        
        # Load label encoder
        with open(os.path.join(models_dir, "label_encoder.pkl"), "rb") as f:
            label_encoder = pickle.load(f)
        
        # Load feature info
        with open(os.path.join(models_dir, "feature_info.pkl"), "rb") as f:
            feature_info = pickle.load(f)
        
        # Load sample data
        with open(os.path.join(models_dir, "sample_data.pkl"), "rb") as f:
            sample_data = pickle.load(f)
        
        print("All models loaded successfully using pickle!")
        return model_pipeline, label_encoder, feature_info, sample_data
    
    except Exception as e:
        print(f"Error loading models: {e}")
        return None, None, None, None

# Load models at startup
model_pipeline, label_encoder, feature_info, sample_data = load_models()

class PredictionInput(BaseModel):
    Age: int
    Gender: str
    Academic_Level: str
    Country: str
    Avg_Daily_Usage_Hours: float
    Most_Used_Platform: str
    Affects_Academic_Performance: str
    Sleep_Hours_Per_Night: float
    Mental_Health_Score: int
    Relationship_Status: str
    Conflicts_Over_Social_Media: float

class PredictionOutput(BaseModel):
    prediction: str
    prediction_probability: Dict[str, float]
    addiction_level: str
    confidence: float

@app.get("/")
def read_root():
    return {
        "message": "Welcome to Social Media Addiction Prediction API",
        "status": "running",
        "model_loaded": model_pipeline is not None,
        "model_format": "pickle"
    }

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": model_pipeline is not None,
        "features_available": feature_info is not None,
        "model_format": "pickle"
    }

@app.post("/predict", response_model=PredictionOutput)
def predict_addiction(input_data: PredictionInput):
    if model_pipeline is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    try:
        # Convert input data to DataFrame
        input_df = pd.DataFrame([input_data.dict()])
        
        # Make prediction
        prediction_encoded = model_pipeline.predict(input_df)[0]
        prediction_proba = model_pipeline.predict_proba(input_df)[0]
        
        # Decode prediction
        prediction = label_encoder.inverse_transform([prediction_encoded])[0]
        
        # Create probability dictionary
        prediction_probability = {
            label: float(prob) 
            for label, prob in zip(label_encoder.classes_, prediction_proba)
        }
        
        # Calculate confidence (highest probability)
        confidence = float(max(prediction_proba))
        
        # Determine addiction level based on prediction
        addiction_level = prediction
        
        return {
            "prediction": prediction,
            "prediction_probability": prediction_probability,
            "addiction_level": addiction_level,
            "confidence": confidence
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

@app.get("/model-info")
def get_model_info():
    if feature_info is None or label_encoder is None:
        raise HTTPException(status_code=500, detail="Model information not available")
    
    return {
        "model_type": "RandomForestClassifier with Pipeline",
        "model_format": "pickle",
        "features": {
            "numerical": feature_info["numerical_features"],
            "categorical": feature_info["categorical_features"],
            "all": feature_info["all_features"]
        },
        "target_classes": list(label_encoder.classes_),
        "total_features": len(feature_info["all_features"])
    }

@app.get("/sample-data")
def get_sample_data():
    if sample_data is None:
        raise HTTPException(status_code=500, detail="Sample data not available")
    
    return {
        "sample_data": sample_data,
        "description": "Sample data for testing the API"
    }

@app.post("/predict-batch")
def predict_batch(input_data_list: list[PredictionInput]):
    """Predict multiple inputs at once"""
    if model_pipeline is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    try:
        results = []
        for input_data in input_data_list:
            # Convert input data to DataFrame
            input_df = pd.DataFrame([input_data.dict()])
            
            # Make prediction
            prediction_encoded = model_pipeline.predict(input_df)[0]
            prediction_proba = model_pipeline.predict_proba(input_df)[0]
            
            # Decode prediction
            prediction = label_encoder.inverse_transform([prediction_encoded])[0]
            
            # Create probability dictionary
            prediction_probability = {
                label: float(prob) 
                for label, prob in zip(label_encoder.classes_, prediction_proba)
            }
            
            # Calculate confidence
            confidence = float(max(prediction_proba))
            
            results.append({
                "prediction": prediction,
                "prediction_probability": prediction_probability,
                "addiction_level": prediction,
                "confidence": confidence
            })
        
        return {"results": results, "count": len(results)}
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch prediction error: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

