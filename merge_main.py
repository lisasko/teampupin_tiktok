import pandas as pd
import numpy as np
import optuna
import xgboost as xgb
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import warnings
import lightgbm as lgb
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings("ignore") # Pour un terminal tout propre

# ==========================================
# 1. OPTIMISATION OPTUNA (Ciblée sur RMSE)
# ==========================================
def optimize_xgboost_optuna_rmse(X_train, X_val, y_train, y_val, n_trials=30):
    print(f"\n🎯 --- DÉMARRAGE D'OPTUNA ({n_trials} essais) --- 🎯")
    
    def objective(trial):
        param = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 1000, step=100),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "random_state": 42,
        }

        model = xgb.XGBRegressor(**param)
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False
        )

        y_pred = model.predict(X_val)
        # ⚠️ On calcule la RMSE ici pour qu'Optuna cherche à la minimiser !
        rmse = np.sqrt(mean_squared_error(y_val, y_pred))
        return rmse 

    study = optuna.create_study(direction="minimize")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    print("\n✅ --- OPTIMISATION TERMINÉE ---")
    print(f"🥇 Meilleure RMSE trouvée : {study.best_value:.4f}")
    
    best_params = study.best_trial.params
    best_params["random_state"] = 42
    final_model = xgb.XGBRegressor(**best_params)
    
    # On ré-entraîne le modèle final sur toutes les données
    final_model.fit(X_train, y_train)
    return final_model

# ==========================================
# 1.B OPTIMISATION OPTUNA (LIGHTGBM)
# ==========================================
def optimize_lgbm_optuna_rmse(X_train, X_val, y_train, y_val, n_trials=30):
    print(f"\n🎯 --- DÉMARRAGE D'OPTUNA LIGHTGBM ({n_trials} essais) --- 🎯")
    
    def objective(trial):
        param = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 1000, step=100),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 12),
            "num_leaves": trial.suggest_int("num_leaves", 20, 150),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "random_state": 42,
            "verbose": -1 # Pour éviter que LightGBM ne spamme le terminal
        }

        model = lgb.LGBMRegressor(**param)
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)])

        y_pred = model.predict(X_val)
        rmse = np.sqrt(mean_squared_error(y_val, y_pred))
        return rmse 

    study = optuna.create_study(direction="minimize")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    print("\n✅ --- OPTIMISATION LIGHTGBM TERMINÉE ---")
    print(f"🥇 Meilleure RMSE trouvée (LGBM) : {study.best_value:.4f}")
    
    best_params = study.best_trial.params
    best_params["random_state"] = 42
    best_params["verbose"] = -1
    final_model = lgb.LGBMRegressor(**best_params)
    
    final_model.fit(X_train, y_train)
    return final_model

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

    # ⚠️ CORRECTION : L'équipe c'est META + AUDIO (pas d'images ici !)
    df_team_train = pd.merge(df_meta_train, df_audio_train, on="id", how="inner")
    
    colonne_id_gauche = df_img_train.columns[0]
    colonne_id_team = df_team_train.columns[0] 
    colonne_id_y = df_y_train.columns[0]

    # On sauvegarde les noms originaux des colonnes d'images pour forcer le Test à avoir les mêmes
    noms_colonnes_img_originales = df_img_train.columns.tolist()

    # 🏷️ LE RENOMMAGE MASSIF 🏷️
    df_img_train.columns = [f"img_{col}" if col != colonne_id_gauche else col for col in df_img_train.columns]
    df_team_train.columns = [f"team_{col}" if col != colonne_id_team else col for col in df_team_train.columns]

    df_img_train[colonne_id_gauche] = df_img_train[colonne_id_gauche].astype(str).str.strip()
    df_team_train[colonne_id_team] = df_team_train[colonne_id_team].astype(str).str.strip()
    df_y_train[colonne_id_y] = df_y_train[colonne_id_y].astype(str).str.strip()

    # Le grand Merge
    df_train_full = pd.merge(df_img_train, df_team_train, left_on=colonne_id_gauche, right_on=colonne_id_team, how="inner")
    df_train_full = pd.merge(df_train_full, df_y_train, left_on=colonne_id_gauche, right_on=colonne_id_y, how="inner")
    
    print(f"✅ Merge réussi : {len(df_train_full)} vidéos prêtes !")

    # ==========================================
    # 3. PRÉPARATION TRAIN / VAL & NETTOYAGE DES TYPES
    # ==========================================
    print("\n⏳ ÉTAPE 2 : Nettoyage des features textuelles...")
    
    colonnes_a_jeter = ["id", colonne_id_team, colonne_id_y, "popularity"]
    colonnes_a_jeter.extend(["team_filepath", "team_download_timing", "team_vid", "team_uid"])
    
    X = df_train_full.drop(columns=[c for c in colonnes_a_jeter if c in df_train_full.columns])
    y = df_train_full["popularity"].values

    # 2. LE BULLDOZER (Version Infaillible)
    from sklearn.preprocessing import LabelEncoder
    label_encoders = {}

    # On sélectionne toutes les colonnes qui NE SONT PAS des nombres (int, float) ou des booléens
    colonnes_textuelles = X.select_dtypes(exclude=['number', 'bool']).columns
    
    for col in colonnes_textuelles:
        # On force en string pour boucher les trous, puis on encode en chiffre entier
        X[col] = X[col].fillna("inconnu").astype(str)
        le = LabelEncoder()
        # On force le type en entier (int) pour que XGBoost soit heureux
        X[col] = le.fit_transform(X[col]).astype(int)
        label_encoders[col] = le
            
    print(f"✅ {len(label_encoders)} colonnes textuelles ont été converties en nombres.")

    # ==========================================
    # 3. PRÉPARATION TRAIN / VAL & NETTOYAGE DES TYPES
    # ==========================================
    # ... (Ton code actuel qui fait le LabelEncoder) ...
    
    # 3. Train/Test Split
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.20, random_state=42)

# ==========================================
    # 🧬 ÉTAPE 3.5 : DATA AUGMENTATION CIBLÉE (Spécial Viralité) 🧬
    # ==========================================
    print("\n🧬 ÉTAPE 3.5 : Suréchantillonnage des vidéos virales...")
    
    # 1. Définir ce qu'est une vidéo "Populaire" (ex: le Top 20% de ton dataset)
    seuil_viralite = np.percentile(y_train, 80)
    print(f"📈 Seuil du Top 20% fixé à un score de : {seuil_viralite:.2f}")
    
    # 2. On récupère les index des vidéos qui dépassent ce seuil
    index_viraux = np.where(y_train >= seuil_viralite)[0]
    
    # 3. On ne clone QUE ces vidéos-là (les futures stars)
    X_train_populaires = X_train.iloc[index_viraux].copy()
    y_train_populaires = y_train[index_viraux].copy()
    
    colonnes_categoriques = list(label_encoders.keys())
    colonnes_continues = [c for c in X_train.columns if c not in colonnes_categoriques]
    
    # 4. On ajoute le bruit gaussien à ces clones pour éviter l'apprentissage par cœur
    bruit = np.random.normal(loc=0.0, scale=0.01, size=X_train_populaires[colonnes_continues].shape)
    X_train_populaires[colonnes_continues] = X_train_populaires[colonnes_continues] + bruit
    
    # 5. On fusionne les stars mutantes avec le dataset original
    X_train = pd.concat([X_train, X_train_populaires], axis=0).reset_index(drop=True)
    y_train = np.concatenate([y_train, y_train_populaires])
    
    print(f"✅ On a ajouté {len(X_train_populaires)} clones de vidéos virales.")
    print(f"📊 Nouvelle taille du Train Set : {len(X_train)} vidéos.")
    
    # ==========================================
    # 4. FEATURE SELECTION & ENTRAÎNEMENT DU SUPER-MODÈLE (ENSEMBLE)
    # ==========================================
    print("\n⏳ ÉTAPE 4A : Sélection des meilleures features fusionnées...")
    
    # 1. Modèle rapide pour juger l'importance de toutes les colonnes combinées
    modele_brouillon = xgb.XGBRegressor(
        n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42, n_jobs=-1
    )
    modele_brouillon.fit(X_train, y_train)
    
    # 2. On récupère les scores d'importance et on les associe au nom des colonnes
    importances = pd.Series(modele_brouillon.feature_importances_, index=X_train.columns)
    
    # 3. On choisit de garder les 600 meilleures
    top_k = 600
    meilleures_colonnes = importances.nlargest(top_k).index.tolist()
    
    print(f"📊 Feature la plus forte : {meilleures_colonnes[0]} (Score: {importances[meilleures_colonnes[0]]:.4f})")
    print(f"✅ Dimensions réduites ! On passe de {len(X_train.columns)} à {top_k} colonnes.")
    
    # 4. On filtre nos données d'entraînement et de validation
    X_train_reduit = X_train[meilleures_colonnes]
    X_val_reduit = X_val[meilleures_colonnes]

    print("\n⏳ ÉTAPE 4B : Lancement des IA (XGBoost + LightGBM) sur les données filtrées...")
    
    # 🥊 IA 1 : XGBoost
    modele_xgb = optimize_xgboost_optuna_rmse(X_train_reduit, X_val_reduit, y_train, y_val, n_trials=30)
    
    # 🥊 IA 2 : LightGBM
    modele_lgb = optimize_lgbm_optuna_rmse(X_train_reduit, X_val_reduit, y_train, y_val, n_trials=30)

    # 1. Les "employés" font leurs prédictions sur le set de validation
    y_pred_xgb = modele_xgb.predict(X_val_reduit)
    y_pred_lgb = modele_lgb.predict(X_val_reduit)
    
    # 2. On prépare le bureau du Boss (Le Méta-Modèle)
    print("\n🧠 Entraînement de l'Arme Lourde (Méta-Modèle Stacking)...")
    
    # On crée une nouvelle matrice qui ne contient QUE 2 colonnes : 
    # Colonne 1 = Prédictions XGB | Colonne 2 = Prédictions LGBM
    X_val_meta = np.column_stack((y_pred_xgb, y_pred_lgb))
    
    # 3. On entraîne le Boss (Ridge Regression) à trouver la vérité absolue
    meta_model = Ridge(alpha=1.0, random_state=42)
    meta_model.fit(X_val_meta, y_val)
    
    # On regarde les coefficients que le boss a donnés à ses employés
    poids = meta_model.coef_
    print(f"⚖️ Confiance du Boss : XGBoost ({poids[0]:.3f}) | LightGBM ({poids[1]:.3f})")
    
    # 4. Prédiction finale du Boss sur la validation
    y_pred_stacking = meta_model.predict(X_val_meta)
    
    rmse_final = np.sqrt(mean_squared_error(y_val, y_pred_stacking))
    r2_final = r2_score(y_val, y_pred_stacking)
    
    print("\n📊 --- RÉSULTATS MÉTAROBUS (STACKING META-MODÈLE) ---")
    print(f"🔹 RMSE : {rmse_final:.4f}  <-- L'ARME LOURDE A PARLÉ !")
    print(f"🔹 R²   : {r2_final:.4f}")

    # ==========================================
    # 5. FUSION DES DONNÉES DE TEST & PRÉDICTION
    # ==========================================
    print("\n⏳ ÉTAPE 5 : Préparation du fichier de Test...")
    
    df_img_test = pd.read_csv("data/X_test_clip.csv", sep=";")
    df_audio_test = pd.read_csv("data/X_test_audio_DEEP_final.csv", sep=",")
    df_meta_test = pd.read_csv("data/X_test_preprocessed.csv", sep=";")
    
    df_team_test = pd.merge(df_meta_test, df_audio_test, on="id", how="inner")

    if len(df_img_test.columns) == len(noms_colonnes_img_originales):
        df_img_test.columns = noms_colonnes_img_originales

    # 🏷️ LE RENOMMAGE MASSIF
    df_img_test.columns = [f"img_{col}" if col != colonne_id_gauche else col for col in df_img_test.columns]
    df_team_test.columns = [f"team_{col}" if col != colonne_id_team else col for col in df_team_test.columns]

    df_img_test[colonne_id_gauche] = df_img_test[colonne_id_gauche].astype(str).str.strip()
    df_team_test[colonne_id_team] = df_team_test[colonne_id_team].astype(str).str.strip()

    # Fusion des features de test
    df_test_full = pd.merge(df_img_test, df_team_test, left_on=colonne_id_gauche, right_on=colonne_id_team, how="inner")
    
    # ⚠️ ON APPLIQUE LE MÊME NETTOYAGE TEXTE AU TEST !
    for col, le in label_encoders.items():
        if col in df_test_full.columns:
            df_test_full[col] = df_test_full[col].fillna("inconnu").astype(str)
            # On utilise un set pour que la recherche soit instantanée
            classes_connues = set(le.classes_)
            # Si le mot existe, on l'encode. Sinon, on lui donne la valeur -1. On force en entier (int).
            df_test_full[col] = df_test_full[col].apply(
                lambda x: le.transform([x])[0] if x in classes_connues else -1
            ).astype(int)
    
    # ⚠️ TRÈS IMPORTANT : S'assurer que le Test a exactement les mêmes colonnes que le Train avant la PCA
    # On aligne l'ordre des colonnes du Test sur celles du Train pour éviter les décalages
    X_test_aligne = df_test_full[X_train.columns]

    # ... (Ton code précédent : df_test_full = pd.merge(...) et la boucle label_encoders) ...
    
    # ✂️ LE FILTRE MAGIQUE (On remet la sélection pure !)
    # Le Test Set ne garde que les 600 colonnes gagnantes
    X_test_final = df_test_full[meilleures_colonnes]
    
    print("\n🏆 ÉTAPE 6 : Génération des prédictions finales (STACKING)...")
    
    # 1. Les employés prédisent sur le vrai Test Set (les 600 meilleures features)
    predictions_xgb = modele_xgb.predict(X_test_final)
    predictions_lgb = modele_lgb.predict(X_test_final)
    
    # 2. On rassemble leurs prédictions dans une matrice à 2 colonnes
    X_test_meta = np.column_stack((predictions_xgb, predictions_lgb))
    
    # 3. Le Boss donne la note finale de popularité !
    predictions_test_stacking = meta_model.predict(X_test_meta)
    
    df_submission = pd.DataFrame({
        "id": df_test_full[colonne_id_gauche],
        "popularity": predictions_test_stacking 
    })
    
    nom_fichier_rendu = "submission_equipe_STACKING_final.csv"
    df_submission.to_csv(nom_fichier_rendu, index=False, sep=',')
    
    print(f"✅ VICTOIRE ! Fichier '{nom_fichier_rendu}' généré ! C'est le boss de fin. 🚀")

if __name__ == "__main__":
    main()