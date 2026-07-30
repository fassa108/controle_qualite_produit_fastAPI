"""
Service d'inspection visuelle
"""

from PIL import Image

from schemas import InspectionResult


class VisionInspectionService:
    def __init__(self, model_name: str, device: str):
        from transformers import pipeline
        import torch

        # pipeline() charge et combine processor + modèle en un seul objet
        self.pipe = pipeline(
            task="image-text-to-text",
            model=model_name,
            torch_dtype=torch.float32 if device == "cpu" else torch.bfloat16,
            device=device,
        )

        # Prompt en anglais, un seul mot de réponse attendu
        self.instruction = (
            "Does this industrial product have a visible defect "
            "(crack, breakage, scratch, poor finish)? "
            "Answer with a single word only: compliant or defective."
        )

    def inspect(self, image: Image.Image) -> InspectionResult:
        # Structure de conversation : rôle utilisateur, contenu image + texte
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": self.instruction},
                ],
            }
        ]

        # Un seul appel : construction du prompt, tokenisation, génération
        # et décodage sont gérés en interne par le pipeline
        output = self.pipe(text=messages, max_new_tokens=10, do_sample=False)

        # output[0] : premier (et unique) résultat
        # ["generated_text"] : conversation complète (message user + assistant)
        # [-1] : dernier message = la réponse du modèle
        # ["content"] : texte de ce message
        raw_text = output[0]["generated_text"][-1]["content"]

        return self._parse_output(raw_text)

    @staticmethod
    def _parse_output(raw_text: str) -> InspectionResult:
        # Recherche simple de mots-clés, insensible à la casse
        text_lower = raw_text.lower()

        if "defective" in text_lower or "défaut" in text_lower:
            status = "defaut"
        elif "compliant" in text_lower:
            status = "conforme"
        else:
            status = "inconnu"

        # Confiance binaire (1.0 ou 0.0), pas calculée depuis le modèle
        confidence = 1.0 if status != "inconnu" else 0.0

        return InspectionResult(
            status=status,
            confidence=confidence,
            raw_model_output=raw_text,
        )