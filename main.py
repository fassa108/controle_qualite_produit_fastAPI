"""
Point d'entrée de l'API — routes FastAPI uniquement.
Toute la logique métier vit dans vision_service.py, ici on ne fait que
valider les entrées et appeler le service.
"""

import io
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

import config
from schemas import InspectionResult
from vision_service import VisionInspectionService

vision_service: VisionInspectionService | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global vision_service
    vision_service = VisionInspectionService(config.MODEL_NAME, config.INFERENCE_DEVICE)
    yield


app = FastAPI(title="Inspection Qualité — SmolVLM", lifespan=lifespan)


def validate_content_type(file: UploadFile) -> None:
    """Vérifie que le type du fichier est autorisé."""
    if file.content_type not in config.ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Format non supporté : {file.content_type}",
        )


async def read_file_within_limit(file: UploadFile) -> bytes:
    """Lit le fichier en mémoire, en bloquant s'il dépasse la taille max."""
    max_bytes = config.MAX_IMAGE_SIZE_MB * 1024 * 1024
    contents = await file.read(max_bytes + 1)
    if len(contents) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"Fichier trop lourd (max {config.MAX_IMAGE_SIZE_MB} Mo)",
        )
    return contents


def decode_image(contents: bytes) -> Image.Image:
    """Décode les bytes en image PIL, ou lève une erreur si invalide."""
    try:
        image = Image.open(io.BytesIO(contents))
        image.verify()
        return Image.open(io.BytesIO(contents)).convert("RGB")
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="Fichier image invalide ou corrompu")


@app.post("/inspect-image", response_model=InspectionResult)
async def inspect_image(file: UploadFile = File(...)):
    validate_content_type(file)
    contents = await read_file_within_limit(file)
    image = decode_image(contents)

    try:
        return vision_service.inspect(image)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Erreur d'inférence : {exc}")