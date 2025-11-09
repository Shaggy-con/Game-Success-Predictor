import streamlit as st
import pandas as pd
import numpy as np
import ast
from datetime import datetime
import joblib
import os
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Game Success Predictor", page_icon="🎮", layout="wide")

st.title("🎮 Game Success Predictor")
st.markdown("Predict the success score of your game idea using machine learning! Provide game features in the sidebar and click **Predict** to get insights.")

# Feature list mirrored from the notebook
FEATURES = [
    'price', 'required_age', 'dlc_count',
    'windows_numeric', 'mac_numeric', 'linux_numeric', 'platform_count',
    'years_since_release',
    'metacritic_score', 'achievements', 'recommendations',
    'average_playtime_forever', 'median_playtime_forever', 'peak_ccu',
    'pct_pos_total', 'num_reviews_total',
    'revenue_estimate', 'price_metacritic_ratio', 'price_per_hour', 'engagement_score',
    'tag_Indie', 'tag_Singleplayer', 'tag_Action', 'tag_Casual', 'tag_Adventure', 'tag_2D',
    'tag_Simulation', 'tag_Strategy', 'tag_3D', 'tag_Puzzle'
]

# Helper: try loading model/scaler from a few candidate paths
def try_load(name):
    candidates = [
        os.path.join(os.getcwd(), name),
        os.path.join(os.path.dirname(os.getcwd()), name),
        os.path.join(os.path.dirname(os.path.dirname(os.getcwd())), name),
    ]
    for c in candidates:
        if os.path.exists(c):
            return joblib.load(c)
    return None

model = try_load('success_model.pkl')
scaler = try_load('success_scaler.pkl')

# Using Random Forest model





# Load Random Forest model and scaler
model = try_load('success_model_rf.pkl') or try_load('success_model.pkl')
scaler = try_load('success_scaler_rf.pkl') or try_load('success_scaler.pkl')



if model is None or scaler is None:
    st.sidebar.warning('Model or scaler not found. Place success_model_rf.pkl and success_scaler_rf.pkl in the project root.')
else:
    st.sidebar.success(f'Loaded Random Forest model')

# Sidebar inputs
st.sidebar.header('🎯 Game Features')
st.sidebar.markdown("Adjust the sliders and inputs below to describe your game concept.")
inputs = {}
# Numeric features with reasonable defaults/ranges
inputs['price'] = st.sidebar.number_input('💰 Price (USD)', min_value=0.0, value=9.99, step=0.01, format="%.2f")
inputs['required_age'] = st.sidebar.number_input('👶 Required age', min_value=0, value=0, step=1)
inputs['dlc_count'] = st.sidebar.number_input('📦 DLC count', min_value=0, value=0, step=1)
inputs['windows_numeric'] = st.sidebar.selectbox('🪟 Available on Windows?', (1,0), index=0)
inputs['mac_numeric'] = st.sidebar.selectbox('🍎 Available on Mac?', (1,0), index=0)
inputs['linux_numeric'] = st.sidebar.selectbox('🐧 Available on Linux?', (1,0), index=0)
inputs['platform_count'] = st.sidebar.number_input('🖥️ Platform count', min_value=0, max_value=3, value=3, step=1)
inputs['years_since_release'] = st.sidebar.number_input('📅 Years since release', min_value=0.0, value=0.5, step=0.1, format="%.2f")
inputs['metacritic_score'] = st.sidebar.number_input('⭐ Metacritic score', min_value=0, max_value=100, value=75, step=1)
inputs['achievements'] = st.sidebar.number_input('🏆 Achievements', min_value=0, value=10, step=1)
inputs['recommendations'] = st.sidebar.number_input('👍 Recommendations', min_value=0, value=50, step=1)
inputs['average_playtime_forever'] = st.sidebar.number_input('⏱️ Average playtime (minutes)', min_value=0, value=200, step=10)
inputs['median_playtime_forever'] = st.sidebar.number_input('⏱️ Median playtime (minutes)', min_value=0, value=120, step=10)
inputs['peak_ccu'] = st.sidebar.number_input('👥 Peak CCU', min_value=0, value=1000, step=10)
inputs['pct_pos_total'] = st.sidebar.slider('📊 Positive review % (0-1)', min_value=0.0, max_value=1.0, value=0.75, step=0.01)
inputs['num_reviews_total'] = st.sidebar.number_input('📝 Total reviews', min_value=0, value=500, step=10)
inputs['revenue_estimate'] = st.sidebar.number_input('💵 Revenue estimate (USD)', min_value=0.0, value=10000.0, step=100.0, format="%.2f")
inputs['price_metacritic_ratio'] = st.sidebar.number_input('💰/⭐ Price/Metacritic ratio', min_value=0.0, value=0.1, step=0.01, format="%.3f")
inputs['price_per_hour'] = st.sidebar.number_input('💰/⏱️ Price per hour (USD)', min_value=0.0, value=0.05, step=0.01, format="%.3f")
inputs['engagement_score'] = st.sidebar.number_input('🎯 Engagement score', min_value=0.0, value=5000.0, step=100.0, format="%.1f")
# Tag checkboxes
st.sidebar.header('🏷️ Game Tags')
tag_names = ['Indie','Singleplayer','Action','Casual','Adventure','2D','Simulation','Strategy','3D','Puzzle']
for t in tag_names:
    inputs[f'tag_{t}'] = int(st.sidebar.checkbox(f'🏷️ {t}', value=(t in ['Action','Singleplayer'])))

# Prediction helpers
def categorize_success(success_score):
    if success_score > 0.8:
        return "Blockbuster Success"
    elif success_score > 0.6:
        return "Major Success"
    elif success_score > 0.4:
        return "Moderate Success"
    elif success_score > 0.2:
        return "Minor Success"
    else:
        return "Underperforming"

# Train quick model if user requests
# Note: training-from-CSV functionality has been removed. This app expects
# pre-trained `success_model.pkl` and `success_scaler.pkl` to be placed in the
# project root (or the app working directory). Use the sidebar and Predict button
# to run predictions with a ready model.

# Training-from-CSV functionality removed. The app expects pre-trained
# `success_model.pkl` and `success_scaler.pkl` to be present in the project
# root or app working directory. Use the Predict button to run predictions.

# Buttons and actions
col1, col2 = st.columns([1,2])
with col1:
    if st.button('🔮 Predict Success', type='primary', use_container_width=True):
        # Build DataFrame with same order
        try:
            x_df = pd.DataFrame([inputs])[FEATURES]
        except Exception as e:
            st.error(f"❌ Error building input dataframe: {e}")
            st.stop()

        if scaler is None or model is None:
            st.error('❌ Model or scaler not loaded. Place success_model_rf.pkl and success_scaler_rf.pkl in the project root.')
        else:
            x_scaled = scaler.transform(x_df)
            score = model.predict(x_scaled)[0]
            st.success(f'🎯 Predicted success score: **{score:.4f}**')
            st.info(f'📊 Category: **{categorize_success(score)}**')
            # If model has feature_importances_
            if hasattr(model, 'feature_importances_'):
                fi = model.feature_importances_
                fi_df = pd.DataFrame({'feature': FEATURES, 'importance': fi}).sort_values('importance', ascending=False)
                st.subheader('🔍 Top Influential Features')
                st.table(fi_df.head(10).reset_index(drop=True))

with col2:
    st.subheader('📋 Current Input Summary')
    st.json(inputs)

st.markdown('---')
st.markdown('### 📝 Notes')
st.markdown('- 🎮 This app uses a pre-trained Random Forest model to predict game success.')
st.markdown('- 📁 Place `success_model_rf.pkl` and `success_scaler_rf.pkl` in the project root.')
st.markdown('- 🔄 To re-train models, run the training script and update the pickle files.')
