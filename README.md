# Streamlit Game Success Predictor

This Streamlit app provides a small UI to input game features and predict a composite "success score" using a trained model.

Files
- `app.py` - Streamlit application.
- `requirements.txt` - Python packages required.

How it works
1. The app will attempt to load `success_model.pkl` and `success_scaler.pkl` from the app's working directory or parent directories.
2. If not found, you can train a quick RandomForest model from `games_march2025_cleaned.csv` by clicking the "Train model from CSV" button inside the app.
3. Provide feature inputs in the sidebar and click "Predict" to see the predicted success score and category.

Run locally (zsh)

Ensure you use the workspace venv or a Python environment that has the packages installed. From the project root run:

```bash
# from project root
python -m pip install -r streamlit_app/requirements.txt
streamlit run streamlit_app/app.py
```

Notes
- The training helper is simplified and expects the CSV to contain the same engineered features used in the notebook (see `feature_cols` in your notebook). If your CSV does not contain all required features, train/save the model from your notebook and then place the generated `success_model.pkl` and `success_scaler.pkl` in the project root.
- If you'd like, I can wire the training step to replicate the exact feature engineering from the notebook; that requires copying some preprocessing cells into the app (I can do that next if you want).
