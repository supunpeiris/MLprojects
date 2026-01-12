import os
import pickle

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


def train_gap_model():
    """Train a model to predict performance gaps based on actual vs predicted"""
    
    print("🔍 Training Gap Detection Model...")
    
    # Load your gap dataset
    try:
        gap_df = pd.read_csv('energy_predictions_with_gaps.csv')
        
        print(f"📊 Gap data shape: {gap_df.shape}")
        print(f"Columns: {list(gap_df.columns)}")
        
        # Calculate actual gap if not already present
        if 'gap_percent' not in gap_df.columns and 'predicted_energy' in gap_df.columns:
            # Calculate gap percentage: (actual - predicted) / predicted * 100
            gap_df['gap_percent'] = (
                (gap_df['energy_consumption_kwh'] - gap_df['predicted_energy']) / 
                gap_df['predicted_energy'] * 100
            )
        
        # Prepare features for predicting WHY gaps occur
        # These features explain WHY actual differs from predicted
        gap_features = [
            'total_floor_area', 'building_age',
            'peak_occupant_count', 'off_peak_occupant_count',
            'hvac_efficiency_base', 'avg_hvac_efficiency',
            'avg_lighting_power', 'avg_equipment_power',
            'climate_zone', 'outdoor_temperature', 'humidity',
            'peak_load_intensity', 'occupant_density_peak'
        ]
        
        # Only use available features
        available_features = [col for col in gap_features if col in gap_df.columns]
        
        print(f"🎯 Using {len(available_features)} features to explain gaps")
        print(f"Features: {available_features}")
        
        # Train model to predict gap percentage from building characteristics
        X = gap_df[available_features].fillna(gap_df[available_features].mean())
        y = gap_df['gap_percent']
        
        # Split and train
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        model.fit(X_train, y_train)
        
        # Evaluate
        y_pred = model.predict(X_test)
        r2 = r2_score(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        
        print(f"\n✅ Gap model trained successfully!")
        print(f"📊 R² Score: {r2:.4f}")
        print(f"📊 RMSE: {np.sqrt(mse):.2f}%")
        
        # Save model
        os.makedirs('model', exist_ok=True)
        model_path = 'model/gap_prediction_model.pkl'
        
        with open(model_path, 'wb') as f:
            pickle.dump({
                'model': model,
                'features': available_features,
                'target': 'gap_percent',
                'performance': {'r2': r2, 'rmse': np.sqrt(mse)}
            }, f)
        
        print(f"💾 Gap model saved to: {model_path}")
        
        return model
        
    except Exception as e:
        print(f"❌ Error training gap model: {e}")
        import traceback
        traceback.print_exc()
        return None


if __name__ == "__main__":
    train_gap_model()