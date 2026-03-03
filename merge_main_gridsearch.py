import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_squared_error, r2_score
import warnings
import lightgbm as lgb
warnings.filterwarnings("ignore")

# ==========================================
# 1. OPTIMISATION GRIDSEARCH (XGBoost)
# ==========================================
def optimize_xgboost_gridsearch(X_train, y_train, cv=3):
    print(f"\n🎯 --- DÉMARRAGE GRIDSEARCH XGBOOST --- 🎯")
    
    # param_grid = {
    #     "n_estimators": [100, 200, 300],
    #     "learning_rate": [0.05, 0.1, 0.2],
    #     "max_depth": [3, 5, 7],
    #     "subsample": [0.8, 1.0],
    # }

    param_grid = {
    "n_estimators": [200],
    "learning_rate": [0.1],
    "max_depth": [5],
    "subsample": [0.8],
}
    
    model = xgb.XGBRegressor(random_state=42)
    grid_search = GridSearchCV(
        model, param_grid, cv=cv, 
        scoring='neg_root_mean_squared_error', 
        verbose=1, n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    print(f"\n✅ --- OPTIMISATION XGBOOST TERMINÉE ---")
    print(f"🥇 Meilleure RMSE trouvée : {-grid_search.best_score_:.4f}")
    print(f"📋 Meilleurs paramètres : {grid_search.best_params_}")
    
    return grid_search.best_estimator_

# ==========================================
# 1.B OPTIMISATION GRIDSEARCH (LIGHTGBM)
# ==========================================
def optimize_lgbm_gridsearch(X_train, y_train, cv=3):
    print(f"\n🎯 --- DÉMARRAGE GRIDSEARCH LIGHTGBM --- 🎯")
    
    param_grid = {
        "n_estimators": [100, 200, 300],
        "learning_rate": [0.05, 0.1, 0.2],
        "max_depth": [3, 5, 7],
        "num_leaves": [31, 50, 100],
    }
    
    model = lgb.LGBMRegressor(random_state=42, verbose=-1)
    grid_search = GridSearchCV(
        model, param_grid, cv=cv,
        scoring='neg_root_mean_squared_error',
        verbose=1, n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    print(f"\n✅ --- OPTIMISATION LIGHTGBM TERMINÉE ---")
    print(f"🥇 Meilleure RMSE trouvée : {-grid_search.best_score_:.4f}")
    print(f"📋 Meilleurs paramètres : {grid_search.best_params_}")
    
    return grid_search.best_estimator_

def main():
    print("🤝 --- DÉMARRAGE DU MERGE MULTIMODAL (ÉQUIPE) --- 🤝\n")

    # ==========================================
    # 2. CHARGEMENT ET FUSION DES DONNÉES DE TRAIN
    # ==========================================
    print("⏳ ÉTAPE 1 : Fusion des données d'entraînement...")
    
    df_img_train = pd.read_csv("data/X_train_clip.csv", sep=";")
    df_audio_train = pd.read_csv("data/X_train_audio_DEEP_final.csv", sep=",")
    df_meta_train = pd.read_csv("data/X_train_preprocessed.csv", sep=";")
    df_y_train = pd.read_csv("data/y_train.csv", sep=";")

    df_team_train = pd.merge(df_meta_train, df_audio_train, on="id", how="inner")
    
    colonne_id_gauche = df_img_train.columns[0]
    colonne_id_team = df_team_train.columns[0] 
    colonne_id_y = df_y_train.columns[0]

    noms_colonnes_img_originales = df_img_train.columns.tolist()

    df_img_train.columns = [f"img_{col}" if col != colonne_id_gauche else col for col in df_img_train.columns]
    df_team_train.columns = [f"team_{col}" if col != colonne_id_team else col for col in df_team_train.columns]

    df_img_train[colonne_id_gauche] = df_img_train[colonne_id_gauche].astype(str).str.strip()
    df_team_train[colonne_id_team] = df_team_train[colonne_id_team].astype(str).str.strip()
    df_y_train[colonne_id_y] = df_y_train[colonne_id_y].astype(str).str.strip()

    df_train_full = pd.merge(df_img_train, df_team_train, left_on=colonne_id_gauche, right_on=colonne_id_team, how="inner")
    df_train_full = pd.merge(df_train_full, df_y_train, left_on=colonne_id_gauche, right_on=colonne_id_y, how="inner")
    
    print(f"✅ Merge réussi : {len(df_train_full)} vidéos prêtes !")

    # ==========================================
    # 3. PRÉPARATION & NETTOYAGE
    # ==========================================
    print("\n⏳ ÉTAPE 2 : Nettoyage des features textuelles...")
    
    colonnes_a_jeter = ["id", colonne_id_team, colonne_id_y, "popularity"]
    colonnes_a_jeter.extend(["team_filepath", "team_download_timing", "team_vid", "team_uid"])
    
    X = df_train_full.drop(columns=[c for c in colonnes_a_jeter if c in df_train_full.columns])
    y = df_train_full["popularity"].values

    from sklearn.preprocessing import LabelEncoder
    label_encoders = {}

    colonnes_textuelles = X.select_dtypes(exclude=['number', 'bool']).columns
    
    for col in colonnes_textuelles:
        X[col] = X[col].fillna("inconnu").astype(str)
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col]).astype(int)
        label_encoders[col] = le
            
    print(f"✅ {len(label_encoders)} colonnes textuelles converties.")

    # Train/Val Split
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.20, random_state=42)

    # ==========================================
    # 4. FEATURE SELECTION
    # ==========================================
    print("\n⏳ ÉTAPE 3 : Sélection des meilleures features...")
    
    modele_brouillon = xgb.XGBRegressor(
        n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42, n_jobs=-1
    )
    modele_brouillon.fit(X_train, y_train)
    
    importances = pd.Series(modele_brouillon.feature_importances_, index=X_train.columns)
    
    top_k = 600
    meilleures_colonnes = importances.nlargest(top_k).index.tolist()
    
    print(f"📊 Top feature : {meilleures_colonnes[0]} (Score: {importances[meilleures_colonnes[0]]:.4f})")
    print(f"✅ {len(X_train.columns)} → {top_k} colonnes")
    
    X_train_reduit = X_train[meilleures_colonnes]
    X_val_reduit = X_val[meilleures_colonnes]

    # ==========================================
    # 5. ENTRAÎNEMENT DES MODÈLES
    # ==========================================
    print("\n⏳ ÉTAPE 4 : Entraînement XGBoost + LightGBM...")
    
    modele_xgb = optimize_xgboost_gridsearch(X_train_reduit, y_train)
    modele_lgb = optimize_lgbm_gridsearch(X_train_reduit, y_train)

    # ==========================================
    # 6. STACKING (META-MODÈLE)
    # ==========================================
    y_pred_xgb = modele_xgb.predict(X_val_reduit)
    y_pred_lgb = modele_lgb.predict(X_val_reduit)
    
    print("\n🧠 Entraînement du Méta-Modèle (Stacking)...")
    
    X_val_meta = np.column_stack((y_pred_xgb, y_pred_lgb))
    
    meta_model = Ridge(alpha=1.0, random_state=42)
    meta_model.fit(X_val_meta, y_val)
    
    poids = meta_model.coef_
    print(f"⚖️ Poids : XGBoost ({poids[0]:.3f}) | LightGBM ({poids[1]:.3f})")
    
    y_pred_stacking = meta_model.predict(X_val_meta)
    
    rmse_final = np.sqrt(mean_squared_error(y_val, y_pred_stacking))
    r2_final = r2_score(y_val, y_pred_stacking)
    
    print("\n📊 --- RÉSULTATS STACKING ---")
    print(f"🔹 RMSE : {rmse_final:.4f}")
    print(f"🔹 R²   : {r2_final:.4f}")

    # ==========================================
    # 7. PRÉDICTION SUR LE TEST
    # ==========================================
    print("\n⏳ ÉTAPE 5 : Préparation du Test...")
    
    df_img_test = pd.read_csv("data/X_test_clip.csv", sep=";")
    df_audio_test = pd.read_csv("data/X_test_audio_DEEP_final.csv", sep=",")
    df_meta_test = pd.read_csv("data/X_test_preprocessed.csv", sep=";")
    
    df_team_test = pd.merge(df_meta_test, df_audio_test, on="id", how="inner")

    if len(df_img_test.columns) == len(noms_colonnes_img_originales):
        df_img_test.columns = noms_colonnes_img_originales

    df_img_test.columns = [f"img_{col}" if col != colonne_id_gauche else col for col in df_img_test.columns]
    df_team_test.columns = [f"team_{col}" if col != colonne_id_team else col for col in df_team_test.columns]

    df_img_test[colonne_id_gauche] = df_img_test[colonne_id_gauche].astype(str).str.strip()
    df_team_test[colonne_id_team] = df_team_test[colonne_id_team].astype(str).str.strip()

    df_test_full = pd.merge(df_img_test, df_team_test, left_on=colonne_id_gauche, right_on=colonne_id_team, how="inner")
    
    for col, le in label_encoders.items():
        if col in df_test_full.columns:
            df_test_full[col] = df_test_full[col].fillna("inconnu").astype(str)
            classes_connues = set(le.classes_)
            df_test_full[col] = df_test_full[col].apply(
                lambda x: le.transform([x])[0] if x in classes_connues else -1
            ).astype(int)
    
    X_test_final = df_test_full[meilleures_colonnes]
    
    print("\n🏆 ÉTAPE 6 : Prédictions finales...")
    
    predictions_xgb = modele_xgb.predict(X_test_final)
    predictions_lgb = modele_lgb.predict(X_test_final)
    
    X_test_meta = np.column_stack((predictions_xgb, predictions_lgb))
    predictions_test_stacking = meta_model.predict(X_test_meta)
    
    df_submission = pd.DataFrame({
        "id": df_test_full[colonne_id_gauche],
        "popularity": predictions_test_stacking 
    })
    
    nom_fichier_rendu = "submission_equipe_STACKING_gridsearch.csv"
    df_submission.to_csv(nom_fichier_rendu, index=False, sep=',')
    
    print(f"✅ Fichier '{nom_fichier_rendu}' généré ! 🚀")

if __name__ == "__main__":
    main()