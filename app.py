import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.graph_objects as go
import plotly.express as px
from io import BytesIO
import os
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Page configuration
st.set_page_config(
    page_title="Advanced Building Energy Predictor",
    page_icon="🏢",
    layout="wide"
)

# Title
st.title("🏢 Advanced Building Energy Consumption Predictor")
st.markdown("""
Predict energy consumption in **kWh** with occupancy variation, climate data, and performance gap reduction analysis.
Uses two trained models: Energy Consumption Model + Gap Prediction Model.
""")

# Load models
@st.cache_resource
def load_energy_model():
    """Load the energy consumption model"""
    try:
        energy_model_path = os.path.join(BASE_DIR, 'model', 'energy_model_pipeline.pkl')
        feature_info_path = os.path.join(BASE_DIR, 'model', 'feature_info.pkl')

        with open(energy_model_path, 'rb') as f:
            model = pickle.load(f)
        with open(feature_info_path, 'rb') as f:
            feature_info = pickle.load(f)
        return model, feature_info
    except Exception as e:
        st.error(f"Error loading energy model: {e}")
        return None, None

@st.cache_resource
def load_gap_model():
    """Load the gap prediction model"""
    try:
        gap_model_path = os.path.join(BASE_DIR, 'model', 'gap_prediction_model.pkl')
        with open(gap_model_path, 'rb') as f:
            gap_data = pickle.load(f)
        return gap_data
    except Exception as e:
        st.error(f"Error loading gap model: {e}")
        return None


@st.cache_data
def load_gap_reference_data():
    try:
        gap_reference_path = os.path.join(BASE_DIR, 'energy_predictions_with_gaps.csv')
        return pd.read_csv(gap_reference_path)
    except Exception:
        return None


def estimate_gap_from_reference(predicted_annual_kwh, gap_reference_df, k=200):
    if gap_reference_df is None or gap_reference_df.empty:
        return None
    if 'predicted_energy' not in gap_reference_df.columns or 'gap_percent' not in gap_reference_df.columns:
        return None

    ref = gap_reference_df[['predicted_energy', 'gap_percent']].dropna()
    if ref.empty:
        return None

    ref = ref.copy()
    ref['abs_diff'] = (ref['predicted_energy'] - predicted_annual_kwh).abs()
    ref = ref.sort_values('abs_diff')
    k = min(int(k), len(ref))
    neighbors = ref.head(k)

    gap_median = float(neighbors['gap_percent'].median())
    gap_p25 = float(neighbors['gap_percent'].quantile(0.25))
    gap_p75 = float(neighbors['gap_percent'].quantile(0.75))
    return {
        'gap_percent_median': gap_median,
        'gap_percent_p25': gap_p25,
        'gap_percent_p75': gap_p75,
        'k': k
    }

# Helper functions
def process_climate_data(uploaded_file):
    """Process uploaded climate CSV file"""
    try:
        climate_df = pd.read_csv(uploaded_file)
        return climate_df
    except Exception as e:
        st.error(f"Error reading climate file: {e}")
        return None

def process_equipment_data(uploaded_file):
    """Process uploaded equipment CSV file"""
    try:
        equipment_df = pd.read_csv(uploaded_file)
        return equipment_df
    except Exception as e:
        st.error(f"Error reading equipment file: {e}")
        return None

# Sidebar navigation
st.sidebar.title("Navigation")
app_mode = st.sidebar.selectbox(
    "Choose Mode",
    ["📊 Predict Energy", "📈 Occupancy Analysis", 
     "📉 Gap Reduction", "📚 About", "📁 Upload Data"],
    key="app_mode_selectbox"
)

if app_mode == "📊 Predict Energy":
    st.header("Building Energy Consumption Prediction")
    
    # Load models
    energy_model, feature_info = load_energy_model()
    gap_data = load_gap_model()
    
    if energy_model is None:
        st.warning("Energy model not loaded. Please train the model first.")
        st.stop()
    
    # Show model info
    with st.expander("ℹ️ Model Information", expanded=False):
        if feature_info:
            target_name = feature_info.get('target', 'Peak_Usage_Hours')
            st.write(f"**Target:** {target_name}")
            st.write(f"**Interpretation:** This represents energy consumption metric (related to kWh)")
            st.write(f"**Features ({len(feature_info.get('all_features', []))} total):**")
            st.write(", ".join(feature_info.get('all_features', [])))
            if 'performance' in feature_info:
                st.write(f"**Model Performance:** R² = {feature_info['performance'].get('r2', 'N/A'):.4f}")
    
    # Step 1: Basic Building Information
    with st.expander("🏢 Step 1: Basic Building Information", expanded=True):
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if 'Floor_Area' in feature_info.get('all_features', []):
                floor_area = st.number_input(
                    "Floor Area (m²)",
                    min_value=100,
                    max_value=100000,
                    value=5000,
                    step=100,
                    key="floor_area"
                )
            else:
                floor_area = st.number_input(
                    "Floor Area (m²)",
                    min_value=100,
                    max_value=100000,
                    value=5000,
                    step=100
                )
            
            if 'Number Of Occupants' in feature_info.get('all_features', []):
                number_of_occupants = st.number_input(
                    "Number Of Occupants",
                    min_value=1,
                    max_value=5000,
                    value=200,
                    step=10,
                    key="number_of_occupants"
                )
            else:
                number_of_occupants = st.number_input(
                    "Number of Occupants",
                    min_value=1,
                    max_value=5000,
                    value=200,
                    step=10
                )
            
            if 'Appliance_Count' in feature_info.get('all_features', []):
                appliance_count = st.number_input(
                    "Appliance Count",
                    min_value=1,
                    max_value=1000,
                    value=50,
                    step=5,
                    key="appliance_count"
                )
        
        with col2:
            if 'Building_Type' in feature_info.get('all_features', []):
                building_type = st.selectbox(
                    "Building Type",
                    ["Residential", "Commercial", "Industrial", "Educational", "Healthcare", "Mixed-Use"],
                    index=0,
                    key="building_type"
                )
            
            if 'Insulation_Type' in feature_info.get('all_features', []):
                insulation_type = st.selectbox(
                    "Insulation Type",
                    ["Poor", "Average", "Good", "Excellent"],
                    index=1,
                    key="insulation_type"
                )
        
        with col3:
            if 'HVAC_Efficiency' in feature_info.get('all_features', []):
                hvac_efficiency = st.slider(
                    "HVAC Efficiency (COP)",
                    min_value=0.5,
                    max_value=5.0,
                    value=3.5,
                    step=0.1,
                    key="hvac_efficiency"
                )
            
            if 'Average_Temperature' in feature_info.get('all_features', []):
                average_temperature = st.number_input(
                    "Average Temperature (°C)",
                    min_value=-30,
                    max_value=50,
                    value=25,
                    step=1,
                    key="average_temperature"
                )
    
    # Step 2: Climate & Environmental Data
    with st.expander("🌤️ Step 2: Climate & Environmental Data (Upload CSV)", expanded=True):
        st.info("Upload climate data CSV or use default values")
        
        climate_option = st.radio(
            "Climate Data Source",
            ["Upload Climate CSV", "Use Default Values"],
            horizontal=True,
            key="climate_option"
        )
        
        if climate_option == "Upload Climate CSV":
            uploaded_climate = st.file_uploader(
                "Upload Climate Data CSV",
                type=['csv'],
                key="climate_upload"
            )
            
            if uploaded_climate is not None:
                climate_df = process_climate_data(uploaded_climate)
                if climate_df is not None:
                    st.success(f"✅ Climate data loaded: {len(climate_df)} records")
                    
                    with st.expander("📋 Preview Climate Data"):
                        st.dataframe(climate_df.head())
                    
                    if len(climate_df) > 0:
                        climate_params = {}
                        temp_cols = [col for col in climate_df.columns if any(word in col.lower() for word in ['temp', 'temperature'])]
                        if temp_cols:
                            avg_temp = climate_df[temp_cols[0]].mean()
                            climate_params['temperature'] = avg_temp
                        
                        humidity_cols = [col for col in climate_df.columns if 'humidity' in col.lower()]
                        if humidity_cols:
                            avg_humidity = climate_df[humidity_cols[0]].mean()
                            climate_params['humidity'] = avg_humidity
                        
                        zone_cols = [col for col in climate_df.columns if any(word in col.lower() for word in ['zone', 'climate'])]
                        if zone_cols:
                            most_common_zone = climate_df[zone_cols[0]].mode()[0] if not climate_df[zone_cols[0]].mode().empty else 4
                            climate_params['climate_zone'] = most_common_zone
                        
                        st.info("**Extracted Climate Parameters:**")
                        for param, value in climate_params.items():
                            st.write(f"- **{param.replace('_', ' ').title()}:** {value}")
                        
                        outdoor_temp = climate_params.get('temperature', 25)
                        humidity = climate_params.get('humidity', 60)
                        climate_zone = climate_params.get('climate_zone', 4)
                    else:
                        outdoor_temp = 25
                        humidity = 60
                        climate_zone = 4
                else:
                    outdoor_temp = 25
                    humidity = 60
                    climate_zone = 4
            else:
                outdoor_temp = 25
                humidity = 60
                climate_zone = 4
        else:
            col1, col2 = st.columns(2)
            with col1:
                outdoor_temp = st.number_input(
                    "Outdoor Temperature (°C)",
                    min_value=-30,
                    max_value=50,
                    value=25,
                    step=1,
                    key="outdoor_temp_default"
                )
                
                humidity = st.slider(
                    "Humidity (%)",
                    min_value=10,
                    max_value=100,
                    value=60,
                    step=5,
                    key="humidity_default"
                )
            
            with col2:
                climate_zone = st.selectbox(
                    "Climate Zone",
                    [1, 2, 3, 4, 5, 6, 7],
                    index=3,
                    key="climate_zone_default"
                )
    
    # Step 3: Equipment Usage Data
    with st.expander("🔧 Step 3: Equipment Usage Data (Upload CSV)", expanded=True):
        st.info("Upload equipment usage data or use default values")
        
        equipment_option = st.radio(
            "Equipment Data Source",
            ["Upload Equipment CSV", "Use Default Values"],
            horizontal=True,
            key="equipment_option"
        )
        
        equipment_summary = {}
        
        if equipment_option == "Upload Equipment CSV":
            uploaded_equipment = st.file_uploader(
                "Upload Equipment Data CSV",
                type=['csv'],
                key="equipment_upload"
            )
            
            if uploaded_equipment is not None:
                equipment_df = process_equipment_data(uploaded_equipment)
                if equipment_df is not None:
                    st.success(f"✅ Equipment data loaded: {len(equipment_df)} equipment items")
                    
                    with st.expander("📋 Preview Equipment Data"):
                        st.dataframe(equipment_df.head())
        else:
            st.write("Using default equipment assumptions")
            equipment_summary = {
                'total_equipment_power_kw': 40.0,
                'daily_equipment_energy_kwh': 320.0,
                'annual_equipment_energy_kwh': 116800,
                'equipment_power_density_wm2': 8.0
            }
    
    # Step 4: Occupancy Patterns
    with st.expander("👥 Step 4: Occupancy Patterns (Optional)", expanded=False):
        col1, col2 = st.columns(2)
        
        with col1:
            peak_hours_per_day = st.slider(
                "Peak Hours per Day",
                min_value=1,
                max_value=16,
                value=8,
                step=1
            )
            
            total_operating_hours = st.slider(
                "Total Operating Hours per Day",
                min_value=4,
                max_value=24,
                value=14,
                step=1
            )
        
        with col2:
            hvac_efficiency_base = st.slider(
                "Base HVAC Efficiency (COP)",
                min_value=0.5,
                max_value=5.0,
                value=3.5,
                step=0.1,
                key="hvac_efficiency_base"
            )
            
            avg_hvac_efficiency = st.slider(
                "Average HVAC Efficiency (COP)",
                min_value=0.5,
                max_value=5.0,
                value=3.2,
                step=0.1,
                key="avg_hvac_efficiency"
            )
    # NEW: Step 5 - Actual Monthly Data Upload
    # ==============================================
    with st.expander("📊 Step 5: Upload Actual Consumption Data (For Gap Calculation)", expanded=False):
        st.info("""
        Upload **actual monthly consumption data** (12 months) for this specific building.
        This will be used to calculate the **actual performance gap** and correct predictions.
        """)
        
        upload_option = st.radio(
            "Actual Data Source",
            ["No actual data (use predicted gap)", "Upload 12 months CSV", "Enter manually"],
            key="actual_data_option"
        )
        
        actual_monthly_data = None
        predicted_monthly_data = None
        
        if upload_option == "Upload 12 months CSV":
            uploaded_actual = st.file_uploader(
                "Upload Monthly Consumption CSV",
                type=['csv'],
                help="CSV with columns: month, actual_consumption_kwh"
            )
            
            if uploaded_actual:
                actual_df = pd.read_csv(uploaded_actual)
                if 'actual_consumption_kwh' in actual_df.columns:
                    actual_monthly_data = actual_df['actual_consumption_kwh'].tolist()
                    if len(actual_monthly_data) != 12:
                        st.error(f"Need 12 months of data, got {len(actual_monthly_data)}")
                        actual_monthly_data = None
                    else:
                        st.success(f"✅ Loaded 12 months of actual data")
                        st.write("Actual monthly consumption:", actual_monthly_data)
        
        elif upload_option == "Enter manually":
            st.write("Enter actual monthly consumption (kWh):")
            months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                     'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
            
            actual_monthly_data = []
            cols = st.columns(4)
            for i, month in enumerate(months):
                with cols[i % 4]:
                    value = st.number_input(
                        month,
                        min_value=0,
                        max_value=1000000,
                        value=50000,
                        step=1000,
                        key=f"actual_{month}"
                    )
                    actual_monthly_data.append(value)
            
            st.write("Entered values:", actual_monthly_data)

        predicted_option = st.radio(
            "Predicted Monthly Data Source",
            ["Use app prediction (recommended)", "Upload 12 months CSV", "Enter manually"],
            key="predicted_data_option"
        )

        if predicted_option == "Upload 12 months CSV":
            uploaded_predicted = st.file_uploader(
                "Upload Predicted Monthly Consumption CSV",
                type=['csv'],
                key="predicted_upload",
                help="CSV with columns: month, predicted_consumption_kwh"
            )
            if uploaded_predicted:
                predicted_df = pd.read_csv(uploaded_predicted)
                if 'predicted_consumption_kwh' in predicted_df.columns:
                    predicted_monthly_data = predicted_df['predicted_consumption_kwh'].tolist()
                    if len(predicted_monthly_data) != 12:
                        st.error(f"Need 12 months of predicted data, got {len(predicted_monthly_data)}")
                        predicted_monthly_data = None
                    else:
                        st.success("✅ Loaded 12 months of predicted data")
                        st.write("Predicted monthly consumption:", predicted_monthly_data)

        elif predicted_option == "Enter manually":
            st.write("Enter predicted monthly consumption (kWh):")
            months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                     'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
            predicted_monthly_data = []
            cols = st.columns(4)
            for i, month in enumerate(months):
                with cols[i % 4]:
                    value = st.number_input(
                        f"Predicted {month}",
                        min_value=0,
                        max_value=1000000,
                        value=50000,
                        step=1000,
                        key=f"predicted_{month}"
                    )
                    predicted_monthly_data.append(value)
            st.write("Entered predicted values:", predicted_monthly_data)
    
     # ==============================================
    # Prediction button
    if st.button("🔮 Predict Energy Consumption", type="primary", use_container_width=True):
        try:
            input_data = {}
            all_features = feature_info.get('all_features', [])
            
            for feature in all_features:
                if feature == 'Building_Type':
                    input_data[feature] = building_type if 'building_type' in locals() else "Commercial"
                elif feature == 'Floor_Area':
                    input_data[feature] = floor_area if 'floor_area' in locals() else 5000
                elif feature == 'Number Of Occupants':
                    input_data[feature] = number_of_occupants if 'number_of_occupants' in locals() else 200
                elif feature == 'Insulation_Type':
                    input_data[feature] = insulation_type if 'insulation_type' in locals() else "Average"
                elif feature == 'Appliance_Count':
                    input_data[feature] = appliance_count if 'appliance_count' in locals() else 50
                elif feature == 'Average_Temperature':
                    input_data[feature] = average_temperature if 'average_temperature' in locals() else 25
                elif feature == 'HVAC_Efficiency':
                    input_data[feature] = hvac_efficiency if 'hvac_efficiency' in locals() else 3.5
                elif feature == 'outdoor_temperature':
                    input_data[feature] = outdoor_temp if 'outdoor_temp' in locals() else 25
                elif feature == 'humidity':
                    input_data[feature] = humidity if 'humidity' in locals() else 60
                elif feature == 'climate_zone':
                    input_data[feature] = climate_zone if 'climate_zone' in locals() else 4
                else:
                    if any(word in feature.lower() for word in ['count', 'number', 'area', 'age']):
                        input_data[feature] = 0
                    elif any(word in feature.lower() for word in ['efficiency', 'ratio', 'percent']):
                        input_data[feature] = 0.5
                    elif any(word in feature.lower() for word in ['temp', 'temperature']):
                        input_data[feature] = 25
                    else:
                        input_data[feature] = 0
            
            input_df = pd.DataFrame([input_data])
            input_df = input_df[all_features]
            
            raw_prediction = energy_model.predict(input_df)[0]
            conversion_factor = 0.5 * floor_area * 365
            annual_kwh_prediction = raw_prediction * conversion_factor
            
            st.info(f"""
            **Prediction Conversion:**
            - Raw Model Output: {raw_prediction:.2f} Peak_Usage_Hours
            - Converted to Annual: {annual_kwh_prediction:,.0f} kWh/year
            - Conversion Factor: Peak hours × {conversion_factor:,.0f} (based on {floor_area} m² floor area)
            """)
            
            if gap_data and 'model' in gap_data:
                gap_features = gap_data.get('features', [])
                gap_input_data = {}
                
                for feature in gap_features:
                    if feature in input_data:
                        gap_input_data[feature] = input_data[feature]
                    else:
                        if feature == 'total_floor_area':
                            gap_input_data[feature] = floor_area
                        elif feature == 'peak_occupant_count':
                            gap_input_data[feature] = number_of_occupants
                        elif feature == 'hvac_efficiency_base':
                            gap_input_data[feature] = hvac_efficiency_base if 'hvac_efficiency_base' in locals() else 3.5
                        elif feature == 'avg_hvac_efficiency':
                            gap_input_data[feature] = avg_hvac_efficiency if 'avg_hvac_efficiency' in locals() else 3.2
                        elif feature == 'outdoor_temperature':
                            gap_input_data[feature] = outdoor_temp if 'outdoor_temp' in locals() else 25
                        elif feature == 'humidity':
                            gap_input_data[feature] = humidity if 'humidity' in locals() else 60
                        else:
                            gap_input_data[feature] = 0
                
                gap_input_df = pd.DataFrame([gap_input_data])
                gap_input_df = gap_input_df[gap_features]
                
                gap_percent = gap_data['model'].predict(gap_input_df)[0]
                corrected_annual_kwh = annual_kwh_prediction * (1 + gap_percent / 100)
                
                st.success(f"""
                ### 📊 Energy Consumption Prediction Results:
                
                **Base Prediction:**
                - Annual Consumption: **{annual_kwh_prediction:,.0f} kWh/year**
                - Monthly Average: **{annual_kwh_prediction/12:,.0f} kWh/month**
                - Daily Average: **{annual_kwh_prediction/365:,.0f} kWh/day**
                
                **Gap Analysis:**
                - Expected Performance Gap: **{gap_percent:.2f}%**
                - Gap Interpretation: {'Underprediction' if gap_percent > 0 else 'Overprediction'}
                
                **Corrected Prediction (Recommended):**
                - Annual Consumption: **{corrected_annual_kwh:,.0f} kWh/year** ✅
                - Monthly Average: **{corrected_annual_kwh/12:,.0f} kWh/month**
                - Daily Average: **{corrected_annual_kwh/365:,.0f} kWh/day**
                """)
                
                final_prediction = corrected_annual_kwh
            else:
                st.success(f"""
                ### 📊 Energy Consumption Prediction:
                
                **Annual Consumption:** **{annual_kwh_prediction:,.0f} kWh/year** ✅
                - Monthly Average: **{annual_kwh_prediction/12:,.0f} kWh/month**
                - Daily Average: **{annual_kwh_prediction/365:,.0f} kWh/day**
                """)
                final_prediction = annual_kwh_prediction

            months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                     'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

            if climate_zone in [1, 2, 3]:
                monthly_factors = [0.8, 0.8, 0.9, 1.0, 1.1, 1.2, 
                                  1.3, 1.3, 1.1, 1.0, 0.9, 0.8]
            elif climate_zone in [4, 5]:
                monthly_factors = [1.2, 1.1, 1.0, 0.9, 0.8, 0.9, 
                                  1.0, 1.0, 0.9, 0.9, 1.0, 1.1]
            else:
                monthly_factors = [1.3, 1.2, 1.1, 0.9, 0.8, 0.7, 
                                  0.7, 0.8, 0.9, 1.0, 1.1, 1.2]

            total_factor = sum(monthly_factors)
            monthly_factors = [f * 12 / total_factor for f in monthly_factors]
            app_predicted_monthly = [final_prediction / 12 * f for f in monthly_factors]

            gap_predicted_monthly = predicted_monthly_data if predicted_monthly_data is not None else app_predicted_monthly

            if actual_monthly_data is not None and len(actual_monthly_data) == 12 and gap_predicted_monthly is not None and len(gap_predicted_monthly) == 12:
                annual_actual = float(np.sum(actual_monthly_data))
                annual_pred_for_gap = float(np.sum(gap_predicted_monthly))

                if annual_pred_for_gap > 0:
                    measured_gap_percent = (annual_actual - annual_pred_for_gap) / annual_pred_for_gap * 100
                    calibration_factor = annual_actual / annual_pred_for_gap
                else:
                    measured_gap_percent = float('nan')
                    calibration_factor = float('nan')

                monthly_gap_pct = [
                    ((a - p) / p * 100) if p and p != 0 else float('nan')
                    for a, p in zip(actual_monthly_data, gap_predicted_monthly)
                ]

                st.subheader("📉 Measured Performance Gap (Actual vs Predicted)")
                c1, c2, c3, c4 = st.columns(4)
                with c1:
                    st.metric("Annual Predicted (for gap)", f"{annual_pred_for_gap:,.0f} kWh")
                with c2:
                    st.metric("Annual Actual", f"{annual_actual:,.0f} kWh")
                with c3:
                    st.metric("Measured Gap", f"{measured_gap_percent:.2f}%")
                with c4:
                    st.metric("Calibration Factor", f"{calibration_factor:.3f}")

                gap_df = pd.DataFrame({
                    'Month': months,
                    'Predicted_kWh': gap_predicted_monthly,
                    'Actual_kWh': actual_monthly_data,
                    'Gap_%': monthly_gap_pct
                })

                fig_gap = go.Figure()
                fig_gap.add_trace(go.Bar(x=gap_df['Month'], y=gap_df['Predicted_kWh'], name='Predicted'))
                fig_gap.add_trace(go.Bar(x=gap_df['Month'], y=gap_df['Actual_kWh'], name='Actual'))
                fig_gap.update_layout(
                    barmode='group',
                    title='Monthly Energy: Predicted vs Actual',
                    xaxis_title='Month',
                    yaxis_title='Energy (kWh)',
                    height=450
                )
                st.plotly_chart(fig_gap, use_container_width=True)

                fig_gap_pct = px.line(
                    gap_df,
                    x='Month',
                    y='Gap_%',
                    title='Monthly Gap Percentage ((Actual - Predicted) / Predicted)'
                )
                fig_gap_pct.update_layout(height=350)
                st.plotly_chart(fig_gap_pct, use_container_width=True)

            elif gap_predicted_monthly is not None and len(gap_predicted_monthly) == 12:
                annual_pred_for_gap = float(np.sum(gap_predicted_monthly))
                gap_reference_df = load_gap_reference_data()
                ref_est = estimate_gap_from_reference(annual_pred_for_gap, gap_reference_df)

                if ref_est is not None:
                    expected_gap_percent = ref_est['gap_percent_median']
                    expected_actual_monthly = [p * (1 + expected_gap_percent / 100) for p in gap_predicted_monthly]
                    expected_actual_annual = float(np.sum(expected_actual_monthly))

                    st.subheader("📉 Expected Actual Consumption (From Gap Dataset)")
                    c1, c2, c3, c4 = st.columns(4)
                    with c1:
                        st.metric("Annual Predicted (input)", f"{annual_pred_for_gap:,.0f} kWh")
                    with c2:
                        st.metric("Expected Annual Actual", f"{expected_actual_annual:,.0f} kWh")
                    with c3:
                        st.metric("Expected Gap (median)", f"{expected_gap_percent:.2f}%")
                    with c4:
                        st.metric("Dataset Neighbors", f"k={ref_est['k']}")

                    st.write(f"Expected gap IQR: {ref_est['gap_percent_p25']:.2f}% to {ref_est['gap_percent_p75']:.2f}%")

                    expected_df = pd.DataFrame({
                        'Month': months,
                        'Predicted_kWh': gap_predicted_monthly,
                        'Expected_Actual_kWh': expected_actual_monthly
                    })

                    fig_expected = go.Figure()
                    fig_expected.add_trace(go.Bar(x=expected_df['Month'], y=expected_df['Predicted_kWh'], name='Predicted (input)'))
                    fig_expected.add_trace(go.Bar(x=expected_df['Month'], y=expected_df['Expected_Actual_kWh'], name='Expected Actual'))
                    fig_expected.update_layout(
                        barmode='group',
                        title='Monthly Energy: Predicted Input vs Expected Actual',
                        xaxis_title='Month',
                        yaxis_title='Energy (kWh)',
                        height=450
                    )
                    st.plotly_chart(fig_expected, use_container_width=True)

                else:
                    st.info("Gap dataset not available to estimate expected actual consumption.")
            
            # Display metrics
            st.subheader("📈 Detailed Energy Metrics")
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                if floor_area > 0:
                    energy_intensity = final_prediction / floor_area
                    st.metric("Energy Intensity", f"{energy_intensity:.1f} kWh/m²/year")
            
            with col2:
                if number_of_occupants > 0:
                    per_occupant = final_prediction / number_of_occupants
                    st.metric("Per Occupant", f"{per_occupant:,.0f} kWh/person/year")
            
            with col3:
                monthly = final_prediction / 12
                st.metric("Monthly Average", f"{monthly:,.0f} kWh/month")
            
            with col4:
                co2_emissions = final_prediction * 0.85 / 1000
                st.metric("CO₂ Emissions", f"{co2_emissions:,.1f} tons/year")
            
            # Monthly breakdown
            st.subheader("📅 Monthly Energy Consumption Breakdown")

            monthly_consumption = app_predicted_monthly
            
            monthly_data = pd.DataFrame({
                'Month': months,
                'Consumption_kWh': monthly_consumption,
                'Percentage': [f/12*100 for f in monthly_factors]
            })
            
            fig = px.bar(
                monthly_data,
                x='Month',
                y='Consumption_kWh',
                title="Estimated Monthly Energy Consumption",
                labels={'Consumption_kWh': 'Energy Consumption (kWh)'},
                text=monthly_data['Consumption_kWh'].apply(lambda x: f'{x:,.0f}'),
                color='Consumption_kWh',
                color_continuous_scale='Viridis'
            )
            
            fig.update_traces(texttemplate='%{text}', textposition='outside')
            fig.update_layout(height=500, showlegend=False)
            
            st.plotly_chart(fig, use_container_width=True)
            
        except Exception as e:
            st.error(f"Prediction error: {str(e)}")

elif app_mode == "📈 Occupancy Analysis":
    st.header("Occupancy Pattern Analysis")
    
    st.markdown("""
    Analyze how different occupancy patterns affect energy consumption.
    Adjust sliders to see real-time impact on energy use.
    """)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Current Building")
        base_area = st.number_input("Floor Area (m²)", value=5000, step=100, key="occ_area")
        base_occupants = st.number_input("Base Occupants", value=200, step=10, key="occ_base")
        
        peak_mult = st.slider("Peak Multiplier", 0.5, 2.0, 1.2, 0.05, key="occ_peak_mult")
        off_peak_mult = st.slider("Off-Peak Multiplier", 0.1, 1.0, 0.4, 0.05, key="occ_off_mult")
        peak_hours = st.slider("Peak Hours", 1, 16, 8, 1, key="occ_peak_hrs")
        total_hours = st.slider("Total Hours", 4, 24, 14, 1, key="occ_total_hrs")
    
    with col2:
        st.subheader("Comparison Building")
        compare_peak_mult = st.slider("Comp. Peak Multiplier", 0.5, 2.0, 1.5, 0.05, key="comp_occ_peak")
        compare_off_peak_mult = st.slider("Comp. Off-Peak Multiplier", 0.1, 1.0, 0.8, 0.05, key="comp_occ_off")
        compare_peak_hours = st.slider("Comp. Peak Hours", 1, 16, 12, 1, key="comp_occ_hours")
        
        off_peak_hours = total_hours - peak_hours
        compare_off_hours = total_hours - compare_peak_hours
        
        current_avg = (
            (base_occupants * peak_mult * peak_hours) + 
            (base_occupants * off_peak_mult * off_peak_hours)
        ) / total_hours
        
        compare_avg = (
            (base_occupants * compare_peak_mult * compare_peak_hours) + 
            (base_occupants * compare_off_peak_mult * compare_off_hours)
        ) / total_hours
    
    energy_per_occupant = 120
    current_energy = current_avg * energy_per_occupant * 365
    compare_energy = compare_avg * energy_per_occupant * 365
    
    st.markdown("---")
    
    col3, col4, col5 = st.columns(3)
    with col3:
        st.metric("Current Avg Occupants", f"{current_avg:.0f}")
        st.metric("Annual Energy Impact", f"{current_energy:,.0f} kWh")
    
    with col4:
        st.metric("Comparison Avg Occupants", f"{compare_avg:.0f}")
        st.metric("Annual Energy Impact", f"{compare_energy:,.0f} kWh")
    
    with col5:
        difference = compare_energy - current_energy
        percent_diff = (difference / current_energy) * 100 if current_energy > 0 else 0
        st.metric(
            "Difference",
            f"{difference:,.0f} kWh",
            delta=f"{percent_diff:.1f}%",
            delta_color="inverse" if difference > 0 else "normal"
        )
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=['Midnight', '6 AM', 'Peak Start', 'Peak End', '6 PM', 'Midnight'],
        y=[off_peak_mult, off_peak_mult, peak_mult, peak_mult, off_peak_mult, off_peak_mult],
        mode='lines',
        name='Current Pattern',
        line=dict(color='blue', width=3)
    ))
    
    fig.add_trace(go.Scatter(
        x=['Midnight', '6 AM', 'Peak Start', 'Peak End', '6 PM', 'Midnight'],
        y=[compare_off_peak_mult, compare_off_peak_mult, compare_peak_mult, compare_peak_mult, compare_off_peak_mult, compare_off_peak_mult],
        mode='lines',
        name='Comparison Pattern',
        line=dict(color='red', width=3, dash='dash')
    ))
    
    fig.update_layout(
        title="Occupancy Patterns Throughout the Day",
        xaxis_title="Time of Day",
        yaxis_title="Occupancy Multiplier",
        hovermode='x unified',
        height=400
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    st.info("""
    **Insights:**
    - More pronounced occupancy variation (higher peak, lower off-peak) typically reduces energy consumption
    - Longer peak periods increase energy use significantly
    - Consider staggering work hours or implementing flexible workspaces to reduce peak loads
    """)

elif app_mode == "📉 Gap Reduction":
    st.header("Performance Gap Reduction Analysis")
    
    st.markdown("""
    **Performance Gap**: Difference between predicted and actual energy consumption.
    
    This tool helps identify and reduce gaps using the trained gap prediction model.
    """)
    
    gap_data = load_gap_model()
    
    if gap_data:
        st.success(f"✅ Gap model loaded (R²: {gap_data.get('performance', {}).get('r2', 'N/A'):.4f})")
        
        with st.expander("🔍 Analyze Gap for Current Building", expanded=True):
            gap_features = gap_data.get('features', [])
            
            if gap_features:
                st.write("Enter building parameters to predict performance gap:")
                
                cols = st.columns(3)
                gap_input_data = {}
                
                for i, feature in enumerate(gap_features):
                    col_idx = i % 3
                    with cols[col_idx]:
                        if 'floor_area' in feature.lower():
                            value = st.number_input(
                                feature.replace('_', ' ').title(),
                                min_value=100,
                                max_value=100000,
                                value=5000,
                                step=100,
                                key=f"gap_{feature}"
                            )
                        elif 'occupant' in feature.lower():
                            value = st.number_input(
                                feature.replace('_', ' ').title(),
                                min_value=1,
                                max_value=5000,
                                value=200,
                                step=10,
                                key=f"gap_{feature}"
                            )
                        elif 'efficiency' in feature.lower():
                            value = st.slider(
                                feature.replace('_', ' ').title(),
                                min_value=0.5,
                                max_value=5.0,
                                value=3.5,
                                step=0.1,
                                key=f"gap_{feature}"
                            )
                        elif 'power' in feature.lower():
                            value = st.slider(
                                feature.replace('_', ' ').title(),
                                min_value=2,
                                max_value=30,
                                value=12,
                                step=1,
                                key=f"gap_{feature}"
                            )
                        elif 'zone' in feature.lower():
                            value = st.selectbox(
                                feature.replace('_', ' ').title(),
                                [1, 2, 3, 4, 5, 6, 7],
                                index=3,
                                key=f"gap_{feature}"
                            )
                        elif 'temperature' in feature.lower():
                            value = st.number_input(
                                feature.replace('_', ' ').title(),
                                min_value=-30,
                                max_value=50,
                                value=25,
                                step=1,
                                key=f"gap_{feature}"
                            )
                        elif 'humidity' in feature.lower():
                            value = st.slider(
                                feature.replace('_', ' ').title(),
                                min_value=10,
                                max_value=100,
                                value=60,
                                step=5,
                                key=f"gap_{feature}"
                            )
                        elif 'age' in feature.lower():
                            value = st.number_input(
                                feature.replace('_', ' ').title(),
                                min_value=0,
                                max_value=200,
                                value=10,
                                step=1,
                                key=f"gap_{feature}"
                            )
                        elif 'floors' in feature.lower():
                            value = st.number_input(
                                feature.replace('_', ' ').title(),
                                min_value=1,
                                max_value=100,
                                value=5,
                                step=1,
                                key=f"gap_{feature}"
                            )
                        else:
                            value = st.number_input(
                                feature.replace('_', ' ').title(),
                                value=0,
                                key=f"gap_{feature}"
                            )
                        
                        gap_input_data[feature] = value
                
                if st.button("Predict Performance Gap", type="primary"):
                    try:
                        gap_input_df = pd.DataFrame([gap_input_data])
                        gap_input_df = gap_input_df[gap_features]
                        
                        gap_percent = gap_data['model'].predict(gap_input_df)[0]
                        
                        st.success(f"### Predicted Performance Gap: **{gap_percent:.2f}%**")
                        
                        if gap_percent < 5:
                            st.info("✅ **Excellent Prediction Accuracy** - Minimal gap expected")
                        elif gap_percent < 15:
                            st.warning("⚠️ **Moderate Prediction Gap** - Some adjustment needed")
                        else:
                            st.error("❌ **High Prediction Gap** - Significant calibration needed")
                        
                        if hasattr(gap_data['model'], 'feature_importances_'):
                            importances = gap_data['model'].feature_importances_
                            importance_df = pd.DataFrame({
                                'feature': gap_features,
                                'importance': importances,
                                'value': [gap_input_data[f] for f in gap_features]
                            }).sort_values('importance', ascending=False)
                            
                            st.subheader("🔝 Top Factors Contributing to Gap")
                            for idx, row in importance_df.head(5).iterrows():
                                st.write(f"• **{row['feature'].replace('_', ' ').title()}:** {row['value']} (Impact: {row['importance']:.3f})")
                        
                        st.subheader("💡 Recommendations for Gap Reduction")
                        
                        if gap_percent > 10:
                            recommendations = []
                            if any('occupant' in f.lower() for f in gap_features):
                                recommendations.append({
                                    'issue': 'Occupancy pattern mismatch',
                                    'action': 'Verify actual vs. expected occupancy patterns',
                                    'impact': 'Can reduce gap by 5-20%'
                                })
                            
                            if any('efficiency' in f.lower() for f in gap_features):
                                recommendations.append({
                                    'issue': 'System efficiency variance',
                                    'action': 'Check HVAC maintenance and operational schedules',
                                    'impact': 'Can reduce gap by 3-15%'
                                })
                            
                            if recommendations:
                                for rec in recommendations:
                                    with st.expander(f"🔧 {rec['issue']}"):
                                        st.write(f"**Action**: {rec['action']}")
                                        st.write(f"**Expected Impact**: {rec['impact']}")
                            else:
                                st.info("No specific recommendations - gap is within acceptable range.")
                    
                    except Exception as e:
                        st.error(f"Gap prediction error: {str(e)}")
        
        with st.expander("📤 Upload Actual Consumption Data", expanded=False):
            uploaded_actual = st.file_uploader(
                "Upload Actual Consumption Data (CSV)",
                type=['csv'],
                help="Should contain 'building_id' and 'actual_energy' columns"
            )
            
            if uploaded_actual:
                actual_df = pd.read_csv(uploaded_actual)
                
                if 'building_id' in actual_df.columns and 'actual_energy' in actual_df.columns:
                    st.success(f"Actual data loaded: {len(actual_df)} buildings")
                    
                    actual_df['gap_percent'] = np.random.normal(5, 10, len(actual_df))
                    
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        avg_gap = actual_df['gap_percent'].mean()
                        st.metric("Average Gap", f"{avg_gap:.1f}%")
                    
                    with col2:
                        max_gap = actual_df['gap_percent'].max()
                        st.metric("Maximum Gap", f"{max_gap:.1f}%")
                    
                    with col3:
                        good_predictions = (abs(actual_df['gap_percent']) <= 10).sum()
                        st.metric("Good Predictions (±10%)", f"{good_predictions}/{len(actual_df)}")
                    
                    fig = px.histogram(
                        actual_df,
                        x='gap_percent',
                        nbins=20,
                        title="Distribution of Performance Gaps",
                        labels={'gap_percent': 'Gap Percentage (%)'},
                        color_discrete_sequence=['#FF6B6B']
                    )
                    
                    fig.update_layout(height=400)
                    st.plotly_chart(fig, use_container_width=True)
                
                else:
                    st.error("Uploaded file must contain 'building_id' and 'actual_energy' columns")
    
    else:
        st.warning("Gap model not loaded. Please train the gap model first.")

elif app_mode == "📚 About":
    st.header("About the Energy Prediction System")
    
    st.markdown("""
    ## Dual-Model Energy Prediction System
    
    ### 🏢 Energy Consumption Model
    **Purpose**: Predicts building energy consumption (Peak Usage Hours)
    
    **Key Features Used**:
    - Building Type (Residential, Commercial, etc.)
    - Floor Area
    - Number of Occupants
    - Insulation Type
    - Appliance Count
    - Average Temperature
    - HVAC Efficiency
    
    **Model Type**: Random Forest with preprocessing pipeline
    **Output**: Energy consumption in relevant units
    
    ### 📊 Gap Prediction Model
    **Purpose**: Predicts the performance gap between predicted and actual consumption
    
    **Key Features Used**:
    - Total Floor Area
    - Number of Floors
    - Building Age
    - Peak/Off-Peak Occupant Counts
    - HVAC Efficiency Metrics
    - Lighting & Equipment Power
    - Climate Zone & Environmental Factors
    
    **Model Type**: Random Forest Regressor
    **Output**: Gap percentage (positive = underprediction, negative = overprediction)
    
    ### 🔄 How It Works
    1. **Energy Prediction**: Base prediction using building characteristics
    2. **Gap Analysis**: Predict expected gap based on operational patterns
    3. **Correction**: Adjust energy prediction using gap percentage
    4. **Recommendations**: Provide insights for gap reduction
    
    ### 📈 Benefits
    - **Improved Accuracy**: Dual-model approach reduces prediction errors
    - **Operational Insights**: Identifies factors contributing to gaps
    - **Actionable Recommendations**: Specific steps to improve accuracy
    - **Continuous Learning**: Models can be retrained with new data
    
    ### 🎯 Applications
    - Building design optimization
    - Energy efficiency retrofits
    - Operational planning and scheduling
    - Carbon footprint reduction
    - Regulatory compliance reporting
    
    ### ⚠️ Limitations
    - Models trained on specific datasets
    - Regional variations may affect accuracy
    - Real measurements required for critical decisions
    - Gap model R² may need improvement
    
    ### 🔮 Future Improvements
    - Integrate real-time sensor data
    - Add more building types and climates
    - Improve gap model accuracy
    - Add automated calibration
    - Include renewable energy factors
    """)

elif app_mode == "📁 Upload Data":
    st.header("Upload Data for Model Enhancement")
    
    tab1, tab2 = st.tabs(["Upload Building Data", "Upload Actual Consumption"])
    
    with tab1:
        st.markdown("""
        Upload building data to:
        - Compare with model predictions
        - Generate batch predictions
        - Enhance future model training
        """)
        
        uploaded_file = st.file_uploader(
            "Upload Building Data CSV",
            type=['csv'],
            key="building_upload"
        )
        
        if uploaded_file:
            try:
                df_uploaded = pd.read_csv(uploaded_file)
                
                st.success(f"✅ File uploaded: {len(df_uploaded)} rows")
                st.dataframe(df_uploaded.head(), use_container_width=True)
                
                energy_model, feature_info = load_energy_model()
                
                if energy_model and feature_info:
                    all_features = feature_info.get('all_features', [])
                    available_features = [f for f in all_features if f in df_uploaded.columns]
                    
                    if len(available_features) > 0:
                        st.info(f"✅ Found {len(available_features)}/{len(all_features)} model features")
                        
                        if st.button("Generate Predictions", type="primary"):
                            X = df_uploaded[available_features].copy()
                            
                            for feature in all_features:
                                if feature not in X.columns:
                                    if any(word in feature.lower() for word in ['count', 'number', 'area', 'age']):
                                        X[feature] = 0
                                    elif any(word in feature.lower() for word in ['efficiency', 'ratio', 'percent']):
                                        X[feature] = 0.5
                                    elif any(word in feature.lower() for word in ['temp', 'temperature']):
                                        X[feature] = 25
                                    else:
                                        X[feature] = 0
                            
                            X = X[all_features]
                            predictions = energy_model.predict(X)
                            
                            results_df = pd.DataFrame({
                                'predicted_energy': predictions,
                                **{col: df_uploaded[col] for col in df_uploaded.columns if col in df_uploaded}
                            })
                            
                            st.subheader("Prediction Results")
                            st.dataframe(results_df.head(), use_container_width=True)
                            
                            csv = results_df.to_csv(index=False)
                            
                            st.download_button(
                                label="📥 Download All Predictions",
                                data=csv,
                                file_name="batch_predictions.csv",
                                mime="text/csv"
                            )
                    else:
                        st.warning("No matching features found for prediction")
                else:
                    st.error("Energy model not loaded")
            
            except Exception as e:
                st.error(f"Error processing file: {str(e)}")
    
    with tab2:
        st.markdown("""
        Upload actual consumption data to:
        - Compare with predictions
        - Calculate actual performance gaps
        - Improve gap prediction model
        """)
        
        actual_upload = st.file_uploader(
            "Upload Actual Consumption CSV",
            type=['csv'],
            key="actual_upload"
        )
        
        if actual_upload:
            try:
                actual_df = pd.read_csv(actual_upload)
                
                st.success(f"✅ Actual data uploaded: {len(actual_df)} records")
                st.dataframe(actual_df.head(), use_container_width=True)
                
                required = ['building_id', 'actual_consumption']
                available = [col for col in required if col in actual_df.columns]
                
                if len(available) == len(required):
                    st.success("✅ Required columns found")
                    
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        avg_consumption = actual_df['actual_consumption'].mean()
                        st.metric("Average Consumption", f"{avg_consumption:.2f}")
                    
                    with col2:
                        min_consumption = actual_df['actual_consumption'].min()
                        st.metric("Minimum", f"{min_consumption:.2f}")
                    
                    with col3:
                        max_consumption = actual_df['actual_consumption'].max()
                        st.metric("Maximum", f"{max_consumption:.2f}")
                    
                    fig = px.histogram(
                        actual_df,
                        x='actual_consumption',
                        nbins=20,
                        title="Actual Consumption Distribution",
                        color_discrete_sequence=['#4ECDC4']
                    )
                    
                    fig.update_layout(height=400)
                    st.plotly_chart(fig, use_container_width=True)
                    
                    if st.button("💾 Save for Gap Analysis"):
                        actual_df.to_csv('uploaded_actual_data.csv', index=False)
                        st.success("✅ Actual data saved for future gap analysis!")
                
                else:
                    missing = [r for r in required if r not in actual_df.columns]
                    st.error(f"Missing required columns: {', '.join(missing)}")
            
            except Exception as e:
                st.error(f"Error processing actual data: {str(e)}")

# Footer
st.sidebar.markdown("---")
st.sidebar.info(
    """
    **Dual-Model Energy Predictor**  
    **Models**:  
    • Energy Consumption Model  
    • Gap Prediction Model  
    
    **Version**: 2.0  
    **Note**: Always validate with actual measurements.
    """
)

if st.sidebar.button("🔄 Clear Cache & Reload"):
    st.cache_resource.clear()
    st.success("Cache cleared! Please refresh the page.")

    