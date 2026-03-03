"""
Module d'entraînement et d'évaluation des modèles XGBoost.
"""

import numpy as np
from xgboost import XGBRegressor
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def split_data(X, y, test_size=0.2, random_state=42):
    """
    Sépare les données en train et validation.
    
    Parameters:
    -----------
    X : pd.DataFrame
        Features
    y : np.array
        Target
    test_size : float
        Proportion du set de validation
    random_state : int
        Seed pour la reproductibilité
    
    Returns:
    --------
    tuple : (X_tr, X_val, y_tr, y_val)
    """
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def train_xgboost_gridsearch(X_tr, y_tr, param_grid=None, cv=5, verbose=1):
    """
    Entraîne un XGBoost avec GridSearchCV.
    
    Parameters:
    -----------
    X_tr : pd.DataFrame
        Features d'entraînement
    y_tr : np.array
        Target d'entraînement
    param_grid : dict
        Grille d'hyperparamètres (défaut: grille standard)
    cv : int
        Nombre de folds pour la cross-validation
    verbose : int
        Niveau de verbosité
    
    Returns:
    --------
    tuple : (best_model, grid_search)
    """
    if param_grid is None:
        param_grid = {
            'n_estimators': [100, 200, 300],
            'max_depth': [3, 5, 7],
            'learning_rate': [0.01, 0.1, 0.2],
            'subsample': [0.8, 1.0],
        }
    
    xgb = XGBRegressor(random_state=42)
    grid_search = GridSearchCV(
        xgb, 
        param_grid, 
        cv=cv, 
        scoring='neg_mean_squared_error', 
        verbose=verbose, 
        n_jobs=-1
    )
    grid_search.fit(X_tr, y_tr)
    
    print("Meilleurs paramètres:", grid_search.best_params_)
    print(f"Meilleur MSE (CV): {-grid_search.best_score_:.4f}")
    
    return grid_search.best_estimator_, grid_search


def evaluate_model(model, X_val, y_val):
    """
    Évalue un modèle sur le set de validation.
    
    Parameters:
    -----------
    model : XGBRegressor
        Modèle entraîné
    X_val : pd.DataFrame
        Features de validation
    y_val : np.array
        Target de validation
    
    Returns:
    --------
    dict : Dictionnaire des métriques
    """
    y_pred = model.predict(X_val)
    
    mse = mean_squared_error(y_val, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_val, y_pred)
    r2 = r2_score(y_val, y_pred)
    
    metrics = {
        'mse': mse,
        'rmse': rmse,
        'mae': mae,
        'r2': r2
    }
    
    print("=== Résultats ===")
    print(f"MSE:  {mse:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"MAE:  {mae:.4f}")
    print(f"R²:   {r2:.4f}")
    
    return metrics


def predict_and_save(model, X_test, X_test_raw, output_path="data/y_pred.csv"):
    """
    Fait les prédictions sur X_test et sauvegarde le fichier de soumission.
    
    Parameters:
    -----------
    model : XGBRegressor
        Modèle entraîné
    X_test : pd.DataFrame
        Features de test (preprocessées)
    X_test_raw : pd.DataFrame
        DataFrame de test brut (pour récupérer les IDs)
    output_path : str
        Chemin du fichier de sortie
    
    Returns:
    --------
    pd.DataFrame : DataFrame de soumission
    """
    import pandas as pd
    
    y_pred = model.predict(X_test)
    
    submission = pd.DataFrame({
        'ID': X_test_raw['id'],
        'popularity': y_pred
    })
    
    submission.to_csv(output_path, index=False)
    
    print(f"Fichier sauvegardé: {output_path}")
    print(f"Shape: {submission.shape}")
    print(submission.head())
    
    return submission


def full_pipeline(X, y, X_test, X_test_raw, feature_cols, param_grid=None):
    """
    Pipeline complet : split, train, évaluation, prédiction.
    
    Parameters:
    -----------
    X : pd.DataFrame
        Features d'entraînement
    y : np.array
        Target
    X_test : pd.DataFrame
        Features de test (preprocessées)
    X_test_raw : pd.DataFrame
        DataFrame de test brut
    feature_cols : list
        Liste des colonnes à utiliser
    param_grid : dict
        Grille d'hyperparamètres
    
    Returns:
    --------
    tuple : (best_model, metrics, submission)
    """
    # Split
    X_tr, X_val, y_tr, y_val = split_data(X, y)
    print(f"Train: {X_tr.shape}, Validation: {X_val.shape}")
    
    # Train
    best_model, grid_search = train_xgboost_gridsearch(X_tr, y_tr, param_grid)
    
    # Évaluation
    metrics = evaluate_model(best_model, X_val, y_val)
    
    # Prédiction
    X_test_features = X_test[feature_cols]
    submission = predict_and_save(best_model, X_test_features, X_test_raw)
    
    return best_model, metrics, submission