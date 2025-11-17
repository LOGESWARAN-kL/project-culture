
import os
import joblib
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import (
    classification_report, roc_auc_score, average_precision_score,
    confusion_matrix, accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score
)
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# Imbalanced handling
from imblearn.over_sampling import SMOTE

# Model
import xgboost as xgb

# SHAP and plotting
import shap
import matplotlib.pyplot as plt

ARTIFACT_DIR = 'artifacts'
os.makedirs(ARTIFACT_DIR, exist_ok=True)

# ---------------- User parameters (edit if needed) ----------------
DATA_PATH = '/content/creditcard.csv'   # path to dataset in Colab
TARGET = 'Class'                         # Kaggle creditcard target
ID_COL = None
TEST_SIZE = 0.2
RANDOM_STATE = 42
MODEL_CHOICE = 'xgb'  # only xgb implemented here
USE_SMOTE = True
N_JOBS = -1
# -----------------------------------------------------------------

def load_data(path):
    df = pd.read_csv(path)
    return df

def basic_data_checks(df):
    print('Rows, cols:', df.shape)
    print('\nColumns sample:', df.columns.tolist()[:10], '...')
    if TARGET in df.columns:
        print('\nTarget distribution:')
        print(df[TARGET].value_counts())
        print('\nTarget proportions:')
        print(df[TARGET].value_counts(normalize=True))
    else:
        raise KeyError(f"Target column '{TARGET}' not found in dataset. Available columns: {df.columns.tolist()}")

def build_preprocessor_for_creditcard(df, target_col=TARGET):
    # For creditcard.csv: features are Time, V1..V28, Amount
    feature_cols = [c for c in df.columns if c != target_col and c != ID_COL]
    numeric_cols = feature_cols

    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    preprocessor = ColumnTransformer(transformers=[
        ('num', numeric_transformer, numeric_cols)
    ], remainder='drop')

    return preprocessor, numeric_cols

def train_model(X_train, y_train, X_val, y_val):
    model = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=RANDOM_STATE)
    params = {
        'n_estimators': [100, 200],
        'max_depth': [4, 6],
        'learning_rate': [0.1, 0.01]
    }

    grid = GridSearchCV(model, params, cv=3, scoring='roc_auc', n_jobs=N_JOBS, verbose=1)
    grid.fit(X_train, y_train)
    best = grid.best_estimator_
    print('\nBest params:', grid.best_params_)

    # Evaluate
    y_pred_proba = best.predict_proba(X_val)[:, 1]
    y_pred = best.predict(X_val)

    # --- Accuracy and other metrics ---
    accuracy = accuracy_score(y_val, y_pred)
    bal_acc = balanced_accuracy_score(y_val, y_pred)
    f1_fraud = f1_score(y_val, y_pred, pos_label=1)
    precision_fraud = precision_score(y_val, y_pred, pos_label=1)
    recall_fraud = recall_score(y_val, y_pred, pos_label=1)

    roc_auc = roc_auc_score(y_val, y_pred_proba)
    pr_auc = average_precision_score(y_val, y_pred_proba)

    print(f'Validation Accuracy: {accuracy:.6f}')
    print(f'Validation Balanced Accuracy: {bal_acc:.6f}')
    print(f'Validation ROC-AUC: {roc_auc:.6f}')
    print(f'Validation PR-AUC (avg precision): {pr_auc:.6f}')
    print(f'Fraud-class precision: {precision_fraud:.6f}')
    print(f'Fraud-class recall:    {recall_fraud:.6f}')
    print(f'Fraud-class F1:        {f1_fraud:.6f}')

    print('\nClassification report:\n', classification_report(y_val, y_pred, digits=6))
    cm = confusion_matrix(y_val, y_pred)
    print('\nConfusion matrix:\n', cm)

    # Save model
    joblib.dump(best, os.path.join(ARTIFACT_DIR, 'best_model.pkl'))
    print('\nModel saved to', os.path.join(ARTIFACT_DIR, 'best_model.pkl'))
    return best

def shap_analysis(model, preprocessor, X_train_raw, X_val_raw, feature_names):
    # Transform to model input
    X_train_trans = preprocessor.transform(X_train_raw)
    X_val_trans = preprocessor.transform(X_val_raw)

    print('\nBuilding SHAP TreeExplainer (may take a moment)...')
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_val_trans)

    # Compute mean absolute shap for global importance
    mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
    imp_df = pd.DataFrame({'feature': feature_names, 'mean_abs_shap': mean_abs_shap})
    imp_df = imp_df.sort_values('mean_abs_shap', ascending=False).reset_index(drop=True)
    imp_df.to_csv(os.path.join(ARTIFACT_DIR, 'shap_feature_importance.csv'), index=False)
    print('Saved SHAP feature importance to', os.path.join(ARTIFACT_DIR, 'shap_feature_importance.csv'))

    # Plot top features
    topn = min(20, imp_df.shape[0])
    plt.figure(figsize=(8, topn * 0.35 + 1))
    plt.barh(imp_df['feature'].iloc[:topn][::-1], imp_df['mean_abs_shap'].iloc[:topn][::-1])
    plt.title('Top features by mean |SHAP value|')
    plt.xlabel('Mean |SHAP value|')
    plt.tight_layout()
    plt.savefig(os.path.join(ARTIFACT_DIR, 'shap_global_importance.png'))
    plt.close()

    # Dependence plots for top 5 features
    for feat in imp_df['feature'].iloc[:5]:
        try:
            shap.dependence_plot(feat, shap_values, X_val_trans, feature_names=feature_names, show=False)
            plt.tight_layout()
            safe_name = feat.replace(' ', '_').replace('[','').replace(']','')
            plt.savefig(os.path.join(ARTIFACT_DIR, f'shap_dependence_{safe_name}.png'))
            plt.close()
        except Exception as e:
            print('Could not produce dependence plot for', feat, 'error:', e)

    # Save SHAP values for validation set (small sample to inspect locally)
    try:
        shap_vals_df = pd.DataFrame(shap_values, columns=feature_names)
        shap_vals_df.to_csv(os.path.join(ARTIFACT_DIR, 'shap_values_validation.csv'), index=False)
        print('Saved SHAP values to', os.path.join(ARTIFACT_DIR, 'shap_values_validation.csv'))
    except Exception as e:
        print('Could not save shap values:', e)

    return explainer, shap_values, X_val_trans

def main():
    print('Loading data from', DATA_PATH)
    df = load_data(DATA_PATH)
    basic_data_checks(df)

    preprocessor, feature_names = build_preprocessor_for_creditcard(df, target_col=TARGET)

    X = df.drop(columns=[TARGET] + ([ID_COL] if ID_COL else [])) if ID_COL else df.drop(columns=[TARGET])
    y = df[TARGET].values

    # Stratified split
    X_train_raw, X_val_raw, y_train, y_val = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)

    # Fit preprocessor on train
    preprocessor.fit(X_train_raw)
    X_train = preprocessor.transform(X_train_raw)
    X_val = preprocessor.transform(X_val_raw)

    # Handle imbalance
    if USE_SMOTE:
        print('\nApplying SMOTE to training data')
        sm = SMOTE(random_state=RANDOM_STATE)
        X_train_res, y_train_res = sm.fit_resample(X_train, y_train)
    else:
        X_train_res, y_train_res = X_train, y_train

    # Train
    best_model = train_model(X_train_res, y_train_res, X_val, y_val)

    # Prepare readable feature names (same order as preprocessor.transform output)
    ordered_feature_names = list(X.columns)

    # SHAP analysis
    explainer, shap_values, X_val_trans = shap_analysis(best_model, preprocessor, X_train_raw, X_val_raw, ordered_feature_names)

    # Create local explanations for selected high-stakes instances
    y_pred = best_model.predict(X_val)
    val_df = X_val_raw.copy().reset_index(drop=True)
    val_df['y_true'] = y_val
    val_df['y_pred'] = y_pred

    false_pos = val_df[(val_df['y_true']==0) & (val_df['y_pred']==1)].head(3)
    true_pos = val_df[(val_df['y_true']==1) & (val_df['y_pred']==1)].head(3)
    selected = pd.concat([false_pos, true_pos])

    # Save waterfall/waterfall_legacy plots for each selected index
    for i, row in selected.iterrows():
        try:
            instance_trans = preprocessor.transform(row.drop(['y_true','y_pred']).to_frame().T)
            shap_vals_inst = explainer.shap_values(instance_trans)
            # Waterfall (static)
            try:
                shap.plots._waterfall.waterfall_legacy(explainer.expected_value, shap_vals_inst[0], feature_names=ordered_feature_names, show=False)
                plt.tight_layout()
                plt.savefig(os.path.join(ARTIFACT_DIR, f'shap_local_instance_{i}.png'))
                plt.close()
            except Exception:
                # fallback: bar of top contributions
                cont = pd.Series(shap_vals_inst[0], index=ordered_feature_names).abs().sort_values(ascending=False).head(10)
                plt.figure(figsize=(6,4))
                plt.barh(cont.index[::-1], cont.values[::-1])
                plt.title(f'Local top SHAP contributions for index {i}')
                plt.tight_layout()
                plt.savefig(os.path.join(ARTIFACT_DIR, f'shap_local_instance_{i}_bar.png'))
                plt.close()
        except Exception as e:
            print('Could not create local plot for index', i, 'error:', e)

    print('\nDone. Artifacts are in the', ARTIFACT_DIR, 'folder.')

if __name__ == '__main__':
    main()
