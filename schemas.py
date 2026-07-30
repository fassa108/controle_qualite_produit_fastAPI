"""
Schémas Pydantic — définissent la structure exacte des réponses de l'API.
FastAPI s'en sert aussi pour générer automatiquement la documentation Swagger.
"""

from pydantic import BaseModel


class InspectionResult(BaseModel):
    status: str        # "conforme", "defaut", ou "inconnu" si le parsing échoue
    confidence: float   # 0.0 à 1.0, extrait de la réponse du modèle
    raw_model_output: str  # texte brut renvoyé par le VLM, utile pour debug