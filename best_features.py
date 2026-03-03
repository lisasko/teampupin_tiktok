"""
Module pour visualiser l'importance des features d'un modèle XGBoost.
"""

import numpy as np
import matplotlib.pyplot as plt


def plot_feature_importance(model, feature_cols, top_n=15, figsize=(10, 6)):
    """
    Affiche un graphique des features les plus importantes.
    
    Parameters:
    -----------
    model : XGBRegressor
        Modèle entraîné avec feature_importances_
    feature_cols : list
        Liste des noms de colonnes utilisées pour l'entraînement
    top_n : int
        Nombre de features à afficher (défaut: 15)
    figsize : tuple
        Taille de la figure (défaut: (10, 6))
    
    Returns:
    --------
    dict : Dictionnaire {feature_name: importance} trié par importance décroissante
    """
    feature_importance = model.feature_importances_
    sorted_idx = np.argsort(feature_importance)[::-1][:top_n]
    
    plt.figure(figsize=figsize)
    plt.barh(range(len(sorted_idx)), feature_importance[sorted_idx])
    plt.yticks(range(len(sorted_idx)), [feature_cols[i] for i in sorted_idx])
    plt.xlabel('Importance')
    plt.title(f'Top {top_n} Features')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.show()
    
    # Retourner un dict des importances
    importance_dict = {
        feature_cols[i]: feature_importance[i] 
        for i in sorted_idx
    }
    return importance_dict


def get_top_features(model, feature_cols, top_n=15):
    """
    Retourne les noms des top N features sans afficher le graphique.
    
    Parameters:
    -----------
    model : XGBRegressor
        Modèle entraîné
    feature_cols : list
        Liste des noms de colonnes
    top_n : int
        Nombre de features à retourner
    
    Returns:
    --------
    list : Liste des noms des top features
    """
    feature_importance = model.feature_importances_
    sorted_idx = np.argsort(feature_importance)[::-1][:top_n]
    return [feature_cols[i] for i in sorted_idx]