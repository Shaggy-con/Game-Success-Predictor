#!/usr/bin/env python3
"""Train multiple models and save per-model pickles for the Streamlit app.

This script mirrors the notebook's preprocessing/feature engineering and will
train Linear Regression, Ridge, Lasso and Random Forest then save each model
and a corresponding StandardScaler to per-model filenames used by the app.

Usage:
    python scripts/train_and_save_models.py --dry-run   # only loads & preprocesses, shows shapes
    python scripts/train_and_save_models.py            # train and save pickles
"""
import argparse
import os
from datetime import datetime
import ast
from collections import Counter

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib


FEATURES_BASE = [
    'price', 'required_age', 'dlc_count',
    'windows_numeric', 'mac_numeric', 'linux_numeric', 'platform_count',
    'years_since_release',
    'metacritic_score', 'achievements', 'recommendations',
    'average_playtime_forever', 'median_playtime_forever', 'peak_ccu',
    'pct_pos_total', 'num_reviews_total',
    'revenue_estimate', 'price_metacritic_ratio', 'price_per_hour', 'engagement_score'
]

MODEL_FILENAMES = {
    'Linear Regression': ('success_model_linear.pkl', 'success_scaler_linear.pkl'),
    'Ridge': ('success_model_ridge.pkl', 'success_scaler_ridge.pkl'),
    'Lasso': ('success_model_lasso.pkl', 'success_scaler_lasso.pkl'),
    'Random Forest': ('success_model_rf.pkl', 'success_scaler_rf.pkl'),
}

GENERIC_MODEL = ('success_model.pkl', 'success_scaler.pkl')

CSV_PATH = os.path.join(os.getcwd(), 'games_march2025_cleaned.csv')


def parse_estimated_owners(x):
    try:
        if pd.isna(x):
            return np.nan
        s = str(x).replace(',', '')
        parts = s.split('-')
        if len(parts) == 2:
            return (float(parts[0]) + float(parts[1])) / 2.0
        return float(parts[0])
    except Exception:
        return np.nan


def preprocess_df(df):
    df = df.copy()
    # estimated owners numeric
    if 'estimated_owners' in df.columns:
        df['estimated_owners_numeric'] = df['estimated_owners'].apply(parse_estimated_owners)
    else:
        df['estimated_owners_numeric'] = np.nan

    # revenue estimate
    if 'price' in df.columns:
        df['revenue_estimate'] = df['price'] * df['estimated_owners_numeric']
    else:
        df['revenue_estimate'] = np.nan

    # platform flags
    for p in ['windows', 'mac', 'linux']:
        num = f"{p}_numeric"
        if num not in df.columns:
            if p in df.columns:
                try:
                    df[num] = df[p].astype(int)
                except Exception:
                    df[num] = df[p].apply(lambda v: 1 if str(v).lower() in ('true', '1', 'yes') else 0)
            elif 'platforms' in df.columns:
                df[num] = df['platforms'].fillna('').apply(lambda s: 1 if p in str(s).lower() else 0)
            else:
                df[num] = 0

    if 'platform_count' not in df.columns:
        df['platform_count'] = df[['windows_numeric', 'mac_numeric', 'linux_numeric']].sum(axis=1)

    # years since release
    if 'release_date' in df.columns:
        try:
            df['release_date'] = pd.to_datetime(df['release_date'], errors='coerce')
            current_year = datetime.now().year
            df['years_since_release'] = current_year - df['release_date'].dt.year
        except Exception:
            df['years_since_release'] = np.nan
    else:
        df['years_since_release'] = np.nan

    # price/metacritic ratio
    if 'metacritic_score' in df.columns and 'price' in df.columns:
        df['price_metacritic_ratio'] = df['price'] / (df['metacritic_score'] + 1)
    else:
        df['price_metacritic_ratio'] = np.nan

    # price per hour
    if 'median_playtime_forever' in df.columns and 'price' in df.columns:
        df['price_per_hour'] = df['price'] / (df['median_playtime_forever'] / 60 + 0.1)
    else:
        df['price_per_hour'] = np.nan

    # engagement
    if 'median_playtime_forever' in df.columns and 'peak_ccu' in df.columns:
        df['engagement_score'] = df['median_playtime_forever'] * df['peak_ccu'] / 1000.0
    else:
        df['engagement_score'] = np.nan

    # tags -> top 10 tags (same approach as notebook)
    df['tags'] = df.get('tags', pd.Series(["{}"] * len(df)))
    def safe_eval(v):
        try:
            if pd.isna(v):
                return {}
            if isinstance(v, dict):
                return v
            if isinstance(v, str):
                s = v.strip()
                if s == '' or s == '{}':
                    return {}
                try:
                    parsed = ast.literal_eval(s)
                    if isinstance(parsed, dict):
                        return parsed
                except Exception:
                    # fallback: try comma-separated
                    parts = [t.strip() for t in s.split(',') if t.strip()]
                    return {p: 1 for p in parts}
            return {}
        except Exception:
            return {}

    tag_counter = Counter()
    parsed_tags = df['tags'].apply(safe_eval)
    parsed_tags.apply(lambda d: tag_counter.update(d.keys()))
    top_tags = [tag for tag, _ in tag_counter.most_common(10)]

    # Create tag columns
    for tag in top_tags:
        col = f'tag_{tag}'
        df[col] = parsed_tags.apply(lambda d: 1 if tag in d else 0)

    # ensure numeric columns exist
    numeric_cols = ['price', 'required_age', 'dlc_count', 'metacritic_score', 'achievements', 'recommendations',
                    'average_playtime_forever', 'median_playtime_forever', 'peak_ccu', 'pct_pos_total', 'num_reviews_total']
    for c in numeric_cols:
        if c not in df.columns:
            df[c] = np.nan

    return df, top_tags


def compute_success_score(df):
    # If 'success_score' exists, keep it, otherwise compute composite as in notebook
    if 'success_score' in df.columns:
        return df['success_score']
    # compute financial_success, engagement_success, critical_success then weighted
    df = df.copy()
    df['financial_success'] = df['revenue_estimate'].rank(pct=True)
    df['engagement_success'] = (df['median_playtime_forever'].rank(pct=True) + df['peak_ccu'].rank(pct=True)) / 2
    df['critical_success'] = (df['metacritic_score'].rank(pct=True) + df['pct_pos_total'].rank(pct=True)) / 2
    return (0.4 * df['financial_success'] + 0.3 * df['engagement_success'] + 0.3 * df['critical_success'])


def main(dry_run=False):
    if not os.path.exists(CSV_PATH):
        print(f"CSV not found at {CSV_PATH}. Please place games_march2025_cleaned.csv in project root.")
        return

    print('Loading CSV...')
    df = pd.read_csv(CSV_PATH)
    print('Raw shape:', df.shape)

    df, top_tags = preprocess_df(df)
    print('After preprocessing shape:', df.shape)
    print('Top tags used for features:', top_tags)

    # assemble features list (include tag columns)
    feature_cols = FEATURES_BASE + [f'tag_{t}' for t in top_tags]

    # Ensure all feature columns exist
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        print('Missing feature columns after preprocessing:', missing)
        # create missing as NaN to avoid KeyError
        for c in missing:
            df[c] = np.nan

    y = compute_success_score(df)
    X = df[feature_cols]

    # drop rows with NaNs in X or y
    data = pd.concat([X, y], axis=1).dropna()
    X = data[feature_cols]
    y = data[y.name if hasattr(y, 'name') else 'success_score'] if 'success_score' in data.columns else data.iloc[:, -1]

    print('Rows available for training after dropna:', len(X))

    if dry_run:
        print('Dry run complete — no training executed.')
        return

    # Split and scale
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_test_s = scaler.transform(X_test)

    # Models to train
    models = {
        'Linear Regression': LinearRegression(),
        'Ridge': Ridge(alpha=1.0),
        'Lasso': Lasso(alpha=0.1),
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
    }

    results = {}
    for name, model in models.items():
        print(f'Training {name}...')
        model.fit(X_train_s, y_train)
        y_pred = model.predict(X_test_s)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        results[name] = {'RMSE': rmse, 'R2': r2}
        print(f"{name} - RMSE: {rmse:.4f}, R²: {r2:.4f}")

        # save model and scaler to per-model filenames
        model_file, scaler_file = MODEL_FILENAMES[name]
        joblib.dump(model, os.path.join(os.getcwd(), model_file))
        joblib.dump(scaler, os.path.join(os.getcwd(), scaler_file))
        print(f'Saved {model_file} and {scaler_file}')

    # Optionally save a generic model/scaler (choose Random Forest as default)
    rf_model = models['Random Forest']
    joblib.dump(rf_model, os.path.join(os.getcwd(), GENERIC_MODEL[0]))
    joblib.dump(scaler, os.path.join(os.getcwd(), GENERIC_MODEL[1]))
    print(f'Saved generic model/scaler as {GENERIC_MODEL[0]} / {GENERIC_MODEL[1]}')

    print('All done. Models saved to project root.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dry-run', action='store_true', help='Only run preprocessing and show shapes; do not train/save models')
    args = parser.parse_args()
    main(dry_run=args.dry_run)
