import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
import os
import warnings
warnings.filterwarnings('ignore')

def load_and_process_datasets():
    """Load all datasets and create a unified feature set"""
    
    print("📂 Loading and processing multiple datasets...")
    
    # 1. Load Climate Data
    climate_df = pd.read_csv('SriLanka_Weather_Dataset 2.csv')
    print(f"   Climate data: {climate_df.shape}")
    print(f"   Climate columns: {list(climate_df.columns[:10])}...")  # Show first 10
    
    # 2. Load Equipment Data  
    equipment_df = pd.read_csv('equipment.csv')
    print(f"   Equipment data: {equipment_df.shape}")
    print(f"   Equipment columns: {list(equipment_df.columns[:10])}...")
    
    # 3. Load Energy Consumption Data
    consumption_df = pd.read_csv('Energy_consumption_Prediction.csv')
    print(f"   Consumption data: {consumption_df.shape}")
    print(f"   Consumption columns: {list(consumption_df.columns)}")
    
    # 4. Load Predictions Data (for training insights)
    predictions_df = pd.read_csv('energy_predictions_with_gaps.csv')
    print(f"   Predictions data: {predictions_df.shape}")
    print(f"   Predictions columns: {list(predictions_df.columns[:10])}...")
    
    # ===== CREATE UNIFIED DATASET =====
    
    # Start with consumption data as base (this likely has the target)
    data = consumption_df.copy()
    
    # Show sample of consumption data to understand structure
    print(f"\n📋 Consumption data sample:")
    print(consumption_df.head(3))
    
    # A. Merge Climate Data
    climate_merge_possible = False
    if not climate_df.empty and not data.empty:
        print(f"\n🌤️ Attempting to merge climate data...")
        # Look for common date/time columns
        date_cols_climate = [col for col in climate_df.columns if 'date' in col.lower() or 'time' in col.lower()]
        date_cols_data = [col for col in data.columns if 'date' in col.lower() or 'time' in col.lower()]
        
        if date_cols_climate and date_cols_data:
            climate_date_col = date_cols_climate[0]
            data_date_col = date_cols_data[0]
            
            print(f"   Climate date column: {climate_date_col}")
            print(f"   Data date column: {data_date_col}")
            
            try:
                # Convert to datetime
                climate_df['merge_date'] = pd.to_datetime(climate_df[climate_date_col])
                data['merge_date'] = pd.to_datetime(data[data_date_col])
                
                # Extract date for merging
                climate_df['merge_date_only'] = climate_df['merge_date'].dt.date
                data['merge_date_only'] = data['merge_date'].dt.date
                
                # Merge climate data
                climate_cols_to_use = [col for col in climate_df.columns 
                                     if col not in ['merge_date', 'merge_date_only', climate_date_col]]
                
                data = pd.merge(data, climate_df[climate_cols_to_use], 
                              left_on='merge_date_only', 
                              right_on='merge_date_only', 
                              how='left')
                
                data.drop(columns=['merge_date', 'merge_date_only'], inplace=True)
                print(f"✅ Successfully merged {len(climate_cols_to_use)} climate features")
                climate_merge_possible = True
                
            except Exception as e:
                print(f"   Climate merge failed: {e}")
    
    # B. Merge Equipment Data
    equipment_merge_possible = False
    if not equipment_df.empty and not data.empty:
        print(f"\n🔧 Attempting to merge equipment data...")
        # Look for common ID columns
        id_cols_equipment = [col for col in equipment_df.columns 
                           if 'id' in col.lower() or 'building' in col.lower()]
        id_cols_data = [col for col in data.columns 
                       if 'id' in col.lower() or 'building' in col.lower()]
        
        if id_cols_equipment and id_cols_data:
            equipment_id_col = id_cols_equipment[0]
            data_id_col = id_cols_data[0]
            
            print(f"   Equipment ID column: {equipment_id_col}")
            print(f"   Data ID column: {data_id_col}")
            
            try:
                # Merge equipment data
                equipment_cols_to_use = [col for col in equipment_df.columns 
                                       if col != equipment_id_col]
                
                data = pd.merge(data, equipment_df, 
                              left_on=data_id_col, 
                              right_on=equipment_id_col, 
                              how='left')
                
                # Drop duplicate ID column if it exists
                if equipment_id_col in data.columns and equipment_id_col != data_id_col:
                    data.drop(columns=[equipment_id_col], inplace=True)
                
                print(f"✅ Successfully merged {len(equipment_cols_to_use)} equipment features")
                equipment_merge_possible = True
                
            except Exception as e:
                print(f"   Equipment merge failed: {e}")
    
    print(f"\n✅ Final merged dataset shape: {data.shape}")
    print(f"📊 Data info:")
    print(data.info())
    
    return data

def train_energy_model():
    """Train model using all available data sources"""
    
    # Load and merge all datasets
    data = load_and_process_datasets()
    
    if data.empty:
        print("❌ No data available for training")
        return
    
    print("\n" + "="*50)
    print("🧠 MODEL TRAINING SETUP")
    print("="*50)
    
    print(f"\n📊 Dataset Overview:")
    print(f"   Shape: {data.shape}")
    print(f"   Columns ({len(data.columns)} total):")
    for i, col in enumerate(data.columns):
        dtype = data[col].dtype
        sample_val = data[col].iloc[0] if len(data) > 0 else "N/A"
        print(f"   {i+1:2d}. {col:30s} ({str(dtype):10s}): {str(sample_val)[:50]}...")
    
    # ===== IDENTIFY TARGET COLUMN =====
    
    print(f"\n🎯 Identifying target column...")
    
    # First, check for obvious energy consumption columns
    energy_cols = []
    for col in data.columns:
        col_lower = col.lower()
        if any(keyword in col_lower for keyword in 
               ['consumption', 'energy', 'kwh', 'power', 'usage', 'demand', 'hours']):
            energy_cols.append(col)
    
    if energy_cols:
        print(f"   Found potential energy columns: {energy_cols}")
        
        # Check which ones are numeric
        numeric_energy_cols = []
        for col in energy_cols:
            if pd.api.types.is_numeric_dtype(data[col]):
                numeric_energy_cols.append(col)
                print(f"   ✓ {col} is numeric")
            else:
                print(f"   ✗ {col} is not numeric (dtype: {data[col].dtype})")
        
        if numeric_energy_cols:
            # Use the first numeric energy column as target
            target_col = numeric_energy_cols[0]
            print(f"   Selected target: {target_col}")
        else:
            print(f"   ⚠️ No numeric energy columns found. Looking for any numeric column...")
            # Find any numeric column
            numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
            if numeric_cols:
                target_col = numeric_cols[0]
                print(f"   Selected target (first numeric column): {target_col}")
            else:
                print("❌ No numeric columns found for target!")
                return
    else:
        print(f"   ⚠️ No energy-related columns found. Looking for any numeric column...")
        numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
        if numeric_cols:
            target_col = numeric_cols[0]
            print(f"   Selected target (first numeric column): {target_col}")
        else:
            print("❌ No numeric columns found for target!")
            return
    
    print(f"\n🎯 Target column '{target_col}' statistics:")
    print(f"   Data type: {data[target_col].dtype}")
    print(f"   Non-null values: {data[target_col].count()}/{len(data)}")
    print(f"   Unique values: {data[target_col].nunique()}")
    print(f"   Sample values: {data[target_col].unique()[:5]}")
    
    # Check if target is actually numeric
    if not pd.api.types.is_numeric_dtype(data[target_col]):
        print(f"❌ Target column '{target_col}' is not numeric! Converting if possible...")
        try:
            data[target_col] = pd.to_numeric(data[target_col], errors='coerce')
            print(f"✅ Converted target to numeric")
            print(f"   Non-null after conversion: {data[target_col].count()}/{len(data)}")
        except:
            print(f"❌ Could not convert target to numeric. Please check your data.")
            return
    
    # ===== PREPARE FEATURES =====
    
    print(f"\n🔍 Preparing features...")
    
    # Remove target column from features
    all_features = [col for col in data.columns if col != target_col]
    
    # Check if we have the features you mentioned
    mentioned_features = ['Building_Type', 'Floor_Area', 'Number Of Occupants', 
                         'Insulation_Type', 'Appliance_Count', 'Average_Temperature', 
                         'HVAC_Efficiency']
    
    # Note: Your screenshot shows 'Number Of Occupants' (with spaces) not 'Number_Of_Occupants'
    # and 'Average_Importance' not 'Average_Temperature'
    
    available_features = []
    missing_features = []
    
    for feature in mentioned_features:
        if feature in data.columns:
            available_features.append(feature)
        else:
            missing_features.append(feature)
    
    print(f"   Features from your dataset:")
    print(f"   ✓ Available: {available_features}")
    if missing_features:
        print(f"   ✗ Missing: {missing_features}")
    
    # Use available features if we have them, otherwise use all features
    if available_features:
        all_features = available_features
        print(f"   Using the {len(all_features)} available features you mentioned")
    else:
        print(f"   Using all {len(all_features)} available features (excluding target)")
    
    # Ensure we have features
    if len(all_features) == 0:
        print("❌ No features available!")
        return
    
    print(f"\n📋 Feature details:")
    for i, feature in enumerate(all_features):
        dtype = data[feature].dtype
        unique_count = data[feature].nunique()
        sample_val = data[feature].iloc[0] if len(data) > 0 else "N/A"
        # Convert dtype to string for formatting
        dtype_str = str(dtype)
        print(f"   {i+1:2d}. {feature:25s} ({dtype_str:10s}): {unique_count:3d} unique, sample: {str(sample_val)[:30]}...")
    
    # Prepare data
    X = data[all_features]
    y = data[target_col]
    
    print(f"\n📐 Data shapes:")
    print(f"   X (features): {X.shape}")
    print(f"   y (target): {y.shape}")
    
    # Handle categorical and numerical features
    categorical_features = [col for col in X.columns 
                          if X[col].dtype == 'object' or X[col].dtype.name == 'category' or X[col].dtype == 'bool']
    numerical_features = [col for col in X.columns if col not in categorical_features]
    
    print(f"\n🔧 Preprocessing setup:")
    print(f"   Numerical features ({len(numerical_features)}): {numerical_features}")
    print(f"   Categorical features ({len(categorical_features)}): {categorical_features}")
    
    if len(numerical_features) == 0:
        print("⚠️ No numerical features found. Adding constant feature...")
        X['constant_feature'] = 1.0
        numerical_features = ['constant_feature']
        all_features.append('constant_feature')
        categorical_features = [col for col in categorical_features if col != 'constant_feature']
    
    # Create preprocessing pipeline
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numerical_features),
            ('cat', categorical_transformer, categorical_features)
        ])
    
    # Create full pipeline
    model_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', RandomForestRegressor(
            n_estimators=200,
            max_depth=10,
            min_samples_split=5,
            random_state=42,
            n_jobs=-1,
            verbose=1
        ))
    ])
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, shuffle=True
    )
    
    print(f"\n📊 Data split:")
    print(f"   Training samples: {len(X_train):,}")
    print(f"   Test samples: {len(X_test):,}")
    
    # Ensure y_train is numeric
    print(f"\n🔢 Checking target variable types...")
    print(f"   y_train dtype: {y_train.dtype}")
    print(f"   y_train sample: {y_train.iloc[:5].tolist() if hasattr(y_train, 'iloc') else y_train[:5]}")
    
    # Convert y to numeric if needed
    if not pd.api.types.is_numeric_dtype(y_train):
        print("⚠️ y_train is not numeric. Converting...")
        y_train = pd.to_numeric(y_train, errors='coerce')
        y_test = pd.to_numeric(y_test, errors='coerce')
        
        # Drop NaN values
        train_mask = y_train.notna()
        X_train = X_train[train_mask]
        y_train = y_train[train_mask]
        
        test_mask = y_test.notna()
        X_test = X_test[test_mask]
        y_test = y_test[test_mask]
        
        print(f"   After conversion: {len(X_train)} train samples, {len(X_test)} test samples")
    
    # Train model
    print("\n🤖 Training model with all features...")
    print("="*50)
    
    try:
        model_pipeline.fit(X_train, y_train)
        print("\n✅ Model training completed successfully!")
        
        # Evaluate
        y_pred = model_pipeline.predict(X_test)
        
        from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, mean_absolute_percentage_error
        mse = mean_squared_error(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        # Calculate MAPE only if all values are positive
        if (y_test > 0).all():
            mape = mean_absolute_percentage_error(y_test, y_pred)
            mape_str = f"{mape:.2%}"
        else:
            mape_str = "N/A (negative or zero values)"
        
        print(f"\n📊 Performance Metrics:")
        print(f"   • R² Score: {r2:.4f}")
        print(f"   • Mean Absolute Error: {mae:.2f}")
        print(f"   • Root Mean Squared Error: {np.sqrt(mse):.2f}")
        print(f"   • Mean Absolute Percentage Error: {mape_str}")
        print(f"   • Training samples: {len(X_train):,}")
        print(f"   • Test samples: {len(X_test):,}")
        
        # Feature importance
        try:
            feature_importances = model_pipeline.named_steps['regressor'].feature_importances_
            
            # Get feature names after preprocessing
            preprocessor = model_pipeline.named_steps['preprocessor']
            
            # For numerical features
            num_feature_names = numerical_features
            
            # For categorical features (after one-hot encoding)
            cat_transformer = preprocessor.named_transformers_['cat']
            if hasattr(cat_transformer.named_steps['onehot'], 'get_feature_names_out'):
                cat_feature_names = cat_transformer.named_steps['onehot'].get_feature_names_out(categorical_features)
            else:
                cat_feature_names = []
            
            all_feature_names = list(num_feature_names) + list(cat_feature_names)
            
            if len(feature_importances) == len(all_feature_names):
                print(f"\n📈 Top 10 Feature Importances:")
                importance_df = pd.DataFrame({
                    'feature': all_feature_names,
                    'importance': feature_importances
                }).sort_values('importance', ascending=False)
                
                for i, row in importance_df.head(10).iterrows():
                    print(f"   {row['feature'][:40]:40s}: {row['importance']:.4f}")
        
        except Exception as e:
            print(f"   Could not extract feature importances: {e}")
        
        # Save model
        os.makedirs('model', exist_ok=True)
        
        model_path = 'model/energy_model_pipeline.pkl'
        with open(model_path, 'wb') as f:
            pickle.dump(model_pipeline, f)
        
        # Save feature information
        feature_info = {
            'all_features': all_features,
            'numerical_features': numerical_features,
            'categorical_features': categorical_features,
            'target': target_col,
            'data_shape': data.shape,
            'performance': {
                'r2': r2,
                'mae': mae,
                'rmse': np.sqrt(mse),
                'train_samples': len(X_train),
                'test_samples': len(X_test)
            }
        }
        
        with open('model/feature_info.pkl', 'wb') as f:
            pickle.dump(feature_info, f)
        
        # Save summary
        with open('model/training_summary.txt', 'w') as f:
            f.write("ENERGY CONSUMPTION PREDICTION MODEL\n")
            f.write("="*50 + "\n")
            f.write(f"Training Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            f.write(f"Dataset Information:\n")
            f.write(f"  Total Samples: {len(data):,}\n")
            f.write(f"  Features Used: {len(all_features)}\n")
            f.write(f"  Target Column: {target_col}\n\n")
            f.write(f"Feature Categories:\n")
            f.write(f"  Numerical: {len(numerical_features)}\n")
            f.write(f"  Categorical: {len(categorical_features)}\n\n")
            f.write(f"Model Performance:\n")
            f.write(f"  R² Score: {r2:.4f}\n")
            f.write(f"  MAE: {mae:.2f}\n")
            f.write(f"  RMSE: {np.sqrt(mse):.2f}\n")
            f.write(f"  Training Samples: {len(X_train):,}\n")
            f.write(f"  Test Samples: {len(X_test):,}\n\n")
            f.write(f"Features:\n")
            for feature in all_features:
                f.write(f"  - {feature}\n")
        
        print(f"\n💾 Model saved to: {model_path}")
        print(f"💾 Feature info saved to: model/feature_info.pkl")
        
        # Show sample predictions
        print(f"\n🎯 Sample Predictions (first 5 test samples):")
        sample_data = X_test.iloc[:5].copy()
        predictions = model_pipeline.predict(sample_data)
        actuals = y_test.iloc[:5] if hasattr(y_test, 'iloc') else y_test[:5]
        
        for i in range(len(sample_data)):
            error = predictions[i] - actuals.iloc[i] if hasattr(actuals, 'iloc') else predictions[i] - actuals[i]
            error_pct = (error / actuals.iloc[i] * 100) if hasattr(actuals, 'iloc') else (error / actuals[i] * 100)
            print(f"   Sample {i+1}: Predicted = {predictions[i]:.2f}, Actual = {actuals.iloc[i]:.2f}, Error = {error:.2f} ({error_pct:.1f}%)")
        
    except Exception as e:
        print(f"\n❌ Error during model training: {e}")
        import traceback
        traceback.print_exc()
        
        # Provide more specific error handling
        print(f"\n🔧 Debugging information:")
        print(f"   X_train shape: {X_train.shape}")
        print(f"   X_train dtypes:\n{X_train.dtypes}")
        print(f"   y_train dtype: {y_train.dtype}")
        print(f"   y_train sample values: {y_train[:10] if hasattr(y_train, '__getitem__') else 'N/A'}")
        
        # Check for non-numeric values in y
        if hasattr(y_train, 'apply'):
            non_numeric = y_train.apply(lambda x: not isinstance(x, (int, float, np.number)))
            if non_numeric.any():
                print(f"   Non-numeric values in y_train: {y_train[non_numeric].unique()}")

if __name__ == "__main__":
    train_energy_model()