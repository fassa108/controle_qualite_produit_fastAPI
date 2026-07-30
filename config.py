"""
Configuration centralisée — toutes les variables d'environnement du projet.
Séparé du reste du code pour respecter la séparation des responsabilités :
si demain on change de modèle ou de seuil, on ne touche qu'à ce fichier.
"""

import os

# Nom du modèle SmolVLM sur le Hub Hugging Face
MODEL_NAME = os.getenv("VLM_MODEL_NAME", "HuggingFaceTB/SmolVLM-500M-Instruct")

# Taille maximale acceptée pour un fichier uploadé (en Mo)
MAX_IMAGE_SIZE_MB = int(os.getenv("MAX_IMAGE_SIZE_MB", "5"))

# "cpu" ou "cuda" selon la machine de déploiement
INFERENCE_DEVICE = os.getenv("INFERENCE_DEVICE", "cpu")

# Types de fichiers image acceptés par l'API
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp"}