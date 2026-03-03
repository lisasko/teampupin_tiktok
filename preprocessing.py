"""
Module de preprocessing pour les métadonnées TikTok.
Contient les fonctions de nettoyage, transformation et sélection de features.
"""

import pandas as pd
import numpy as np
import re


def clean_metadata(df):
    """
    Nettoie les données brutes.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame brut
    
    Returns:
    --------
    pd.DataFrame : DataFrame nettoyé
    """
    df = df.copy()
    
    # Remplir les valeurs manquantes pour les colonnes texte
    df['album'] = df['album'].fillna('')
    df['artist'] = df['artist'].fillna('')
    df['artists'] = df['artists'].fillna('')
    df['channel'] = df['channel'].fillna('')
    df['description'] = df['description'].fillna('')
    df['track'] = df['track'].fillna('')
    df['uploader'] = df['uploader'].fillna('')
    df['uploader_short'] = df['uploader_short'].fillna('')
    
    # Convertir download_timing en datetime
    df['download_timing'] = pd.to_datetime(df['download_timing'], errors='coerce')
    
    return df


def transform_metadata(df):
    """
    Transforme les données et crée les features.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame nettoyé
    
    Returns:
    --------
    pd.DataFrame : DataFrame avec les nouvelles features
    """
    df = df.copy()
    
    # Longueur des textes
    df['description_length'] = df['description'].apply(len)
    df['track_length'] = df['track'].apply(len)
    df['album_length'] = df['album'].apply(len)
    
    # Nombre de mots dans la description
    df['description_word_count'] = df['description'].apply(lambda x: len(x.split()))
    
    # Nombre d'artistes (si séparés par virgule)
    df['artists_count'] = df['artists'].apply(lambda x: len(x.split(',')) if x else 0)
    
    # Features temporelles
    if df['download_timing'].notna().any():
        df['download_hour'] = df['download_timing'].dt.hour
        df['download_dayofweek'] = df['download_timing'].dt.dayofweek
        df['month'] = df['download_timing'].dt.month
        # Saison : 1=hiver, 2=printemps, 3=été, 4=automne
        df['season'] = df['month'].apply(
            lambda m: 1 if m in [12, 1, 2] else (2 if m in [3, 4, 5] else (3 if m in [6, 7, 8] else 4))
        )
    
    # Encodage catégoriel
    df['channel_encoded'] = df['channel'].astype('category').cat.codes
    df['format_encoded'] = df['format'].astype('category').cat.codes
    df['uploader_encoded'] = df['uploader'].astype('category').cat.codes
    
    # Fréquence du channel/uploader (combien de vidéos)
    df['channel_frequency'] = df.groupby('channel')['channel'].transform('count')
    df['uploader_frequency'] = df.groupby('uploader')['uploader'].transform('count')
    
    # Booléens de description, son, album
    df['has_description'] = (df['description'].str.len() > 0).astype(int)
    df['has_track'] = (df['track'].str.len() > 0).astype(int)
    df['has_album'] = (df['album'].str.len() > 0).astype(int)
    
    ## Ajout de Features :
    # Hashtags et mentions
    df['hashtag_count'] = df['description'].str.count('#')
    df['mention_count'] = df['description'].str.count('@')
    
    # Emojis
    emoji_pattern = re.compile(
        "[\U0001F600-\U0001F64F\U0001F300-\U0001F5FF\U0001F680-\U0001F6FF\U0001F1E0-\U0001F1FF]"
    )
    df['emoji_count'] = df['description'].apply(lambda x: len(emoji_pattern.findall(x)))
    
    # Ratio durée vidéo / longueur description
    df['duration_per_word'] = df['video_duration'] / (df['description_word_count'] + 1)
    
    # Majuscules (indicateur de hype)
    df['caps_ratio'] = df['description'].apply(
        lambda x: sum(1 for c in x if c.isupper()) / (len(x) + 1)
    )
    
    # Longueur moyenne des mots
    df['avg_word_length'] = df['description'].apply(
        lambda x: np.mean([len(w) for w in x.split()]) if x.split() else 0
    )
    
    # Nombre de lignes
    df['line_count'] = df['description'].str.count('\n') + 1
    
    # Liens
    df['has_link'] = df['description'].str.contains(r'https?://', regex=True).astype(int)
    df['link_count'] = df['description'].str.count(r'https?://')

    # Langue : Basée sur les caractères dominants dans la description
    def detect_language(text):
        if not text:
            return 'unknown'
        # Chinois/Japonais/Coréen
        if any('\u4e00' <= c <= '\u9fff' for c in text):
            return 'asian'
        # Cyrillique (russe, etc.)
        if any('\u0400' <= c <= '\u04ff' for c in text):
            return 'cyrillic'
        # Arabe
        if any('\u0600' <= c <= '\u06ff' for c in text):
            return 'arabic'
        # Par défaut latin/anglais
        return 'latin'
    
    df['language'] = df['description'].apply(detect_language)
    df['language_encoded'] = df['language'].astype('category').cat.codes

    # Jour de la semaine et période de la journée
    if df['download_timing'].notna().any():
        df['is_weekend'] = df['download_dayofweek'].isin([5, 6]).astype(int)
        
        df['is_morning'] = df['download_hour'].between(6, 11).astype(int)
        df['is_afternoon'] = df['download_hour'].between(12, 17).astype(int)
        df['is_evening'] = df['download_hour'].between(18, 23).astype(int)
        df['is_night'] = df['download_hour'].between(0, 5).astype(int)
    
    # Description courte et efficace
    df['short_description'] = (df['description_length'] < 100).astype(int)

    # Pas trop de hashtags (sweet spot)
    df['optimal_hashtags'] = df['hashtag_count'].between(2, 5).astype(int)

    # Combo : après-midi + fin de semaine
    df['optimal_timing'] = ((df['is_afternoon'] == 1) & (df['download_dayofweek'] >= 4)).astype(int)

    # Hashtags populaires
    popular_hashtags = ['fyp', 'foryou', 'foryoupage', 'viral', 'trending', 
                        'tiktok', 'xyzbca', 'pourtoi', 'fypシ', 'trend']
    
    desc_lower = df['description'].str.lower()
    for tag in popular_hashtags:
        df[f'has_{tag}'] = desc_lower.str.contains(f'#{tag}', regex=False).astype(int)
    
    df['popular_hashtag_count'] = sum(df[f'has_{tag}'] for tag in popular_hashtags)
    
    # =Détection de trend
    df['has_music_mention'] = desc_lower.str.contains('song|music|audio|sound', regex=True).astype(int)
    df['has_challenge'] = desc_lower.str.contains('challenge|défi', regex=True).astype(int)
    df['has_duet'] = desc_lower.str.contains('duet|duo', regex=True).astype(int)
    
    # Ratio decription / durée
    df['chars_per_second'] = df['description_length'] / (df['video_duration'] + 1)
    
    # Ponctuation 
    df['exclamation_count'] = df['description'].str.count('!')
    df['question_count'] = df['description'].str.count('\?')
    df['has_call_to_action'] = df['description'].str.lower().str.contains(
    'follow|like|share|comment|subscribe|abonne|partage', regex=True).astype(int)

    # Mots accrocheurs
    hype_words = ['new', 'exclusive', 'crazy', 'insane', 'best', 'top', 'amazing', 
              'incredible', 'must', 'watch', 'omg', 'wow', 'free', 'secret']
    desc_lower = df['description'].str.lower()
    df['hype_word_count'] = sum(desc_lower.str.count(word) for word in hype_words)

    # Combinaisons de features (interactions)
    df['afternoon_weekend'] = (df['is_afternoon'] * df['is_weekend']).astype(int)
    df['short_desc_afternoon'] = ((df['description_length'] < 100) & (df['is_afternoon'] == 1)).astype(int)
    df['popular_uploader_afternoon'] = df['uploader_frequency'] * df['is_afternoon']

    # Liens avec le ski
    df['has_powder'] = desc_lower.str.contains('powder|poudreuse|fresh snow|neige fraiche', regex=True).astype(int)
    df['has_freestyle'] = desc_lower.str.contains('freestyle|jump|saut|trick|park|pipe', regex=True).astype(int)
    df['has_freeride'] = desc_lower.str.contains('freeride|hors piste|backcountry|off piste', regex=True).astype(int)
    df['has_crash'] = desc_lower.str.contains('crash|fail|chute|fall|wipeout', regex=True).astype(int)
    df['has_gopro'] = desc_lower.str.contains('gopro|pov|first person', regex=True).astype(int)


    # Saisonnalité 
    # Haute saison = décembre-mars
    df['is_high_season'] = df['month'].isin([12, 1, 2, 3]).astype(int)
    # Vacances scolaires françaises 
    df['is_holiday_period'] = df['month'].isin([2, 12]).astype(int)

    # # Ratio hashtags / mots
    # df['hashtag_ratio'] = df['hashtag_count'] / (df['description_word_count'] + 1)

    # # Uploader prolifique + bon timing (combo gagnant)
    # df['prolific_uploader'] = (df['uploader_frequency'] > df['uploader_frequency'].median()).astype(int)
    # df['prolific_afternoon'] = df['prolific_uploader'] * df['is_afternoon']

    # # Channel actif + après-midi
    # df['active_channel_afternoon'] = df['channel_frequency'] * df['is_afternoon']

    # # Contenu viral ski (crash + gopro)
    # df['viral_ski_content'] = (df['has_crash'] + df['has_gopro']).clip(upper=1)

    # # Action ski (freestyle ou freeride)
    # df['action_content'] = (df['has_freestyle'] + df['has_freeride']).clip(upper=1)

    # # Timing parfait ski (après-midi + haute saison)
    # df['perfect_ski_timing'] = (df['is_afternoon'] * df['is_high_season']).astype(int)

    # # Rang de l'uploader par fréquence
    # df['uploader_rank'] = df['uploader_frequency'].rank(pct=True)
    # df['channel_rank'] = df['channel_frequency'].rank(pct=True)

    # # Top uploaders (top 10%)
    # df['top_uploader'] = (df['uploader_rank'] > 0.9).astype(int)
    # df['top_channel'] = (df['channel_rank'] > 0.9).astype(int)

    return df


def preprocess_data(df):
    """
    Pipeline complet de preprocessing.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame brut
    
    Returns:
    --------
    pd.DataFrame : DataFrame preprocessé
    """
    df = clean_metadata(df)
    df = transform_metadata(df)
    return df


def get_feature_columns(df):
    """
    Retourne les colonnes numériques utilisables pour XGBoost.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame preprocessé
    
    Returns:
    --------
    list : Liste des noms de colonnes à utiliser
    """
    # Colonnes à exclure (identifiants, texte brut, chemins)
    exclude_cols = [
        'vid', 'uid', 'filepath', 'album', 'artist', 'artists',
        'channel', 'description', 'track', 'uploader', 'uploader_short',
        'format', 'download_timing', 'language'
    ]
    
    # Colonnes numériques à utiliser
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    
    return feature_cols


def load_data(train_path="data/X_train.csv", target_path="data/y_train.csv", sep=";"):
    """
    Charge les données d'entraînement.
    
    Parameters:
    -----------
    train_path : str
        Chemin vers X_train.csv
    target_path : str
        Chemin vers y_train.csv
    sep : str
        Séparateur CSV
    
    Returns:
    --------
    tuple : (X_train, y_train)
    """
    X_train = pd.read_csv(train_path, sep=sep)
    y_train = pd.read_csv(target_path, sep=sep)
    return X_train, y_train