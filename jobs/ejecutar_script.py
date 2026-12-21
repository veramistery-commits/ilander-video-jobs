import os
import re
import sys
import json
import time
import uuid
import shutil
import textwrap
import subprocess
import urllib.request
import urllib.parse
from pathlib import Path
import cv2
import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFont, ImageOps

# ==============================================================================
# CONFIGURACIÓN V5 — PRUEBA CONTROLADA ANTES DE PRODUCCIÓN
# ==============================================================================
# Primero generar una página piloto. Cambiar a None para generar las 12 páginas.
PAGINAS_A_GENERAR = None  # None = generar las 12 paginas
FORZAR_REGENERAR = True
# Opcional: colocar una LoRA de estilo manhwa SDXL en ComfyUI/models/loras
# y escribir aquí su nombre exacto. No se descarga automáticamente.
STYLE_LORA_FILENAME = os.environ.get("MANHWA_STYLE_LORA_FILENAME", "").strip()
STYLE_LORA_STRENGTH = 0.65
COMFY_TIMEOUT_SECONDS = 1800

GITHUB_USER = "veramistery-commits"
REPO_NAME = "ilander-video-jobs"
BRANCH = "main"
PROYECTO_REPO_PATH = "proyectos/manhwa_felix_sonia"

def obtener_token_github() -> str:
    token = os.environ.get("GITHUB_TOKEN")
    if not token:
        try:
            from google.colab import userdata
            token = userdata.get("GITHUB_TOKEN")
        except Exception:
            pass
    if not token:
        raise RuntimeError("No se encontró GITHUB_TOKEN en userdata ni en variables de entorno.")
    return token

GITHUB_TOKEN = obtener_token_github()
HEADERS = {"Authorization": f"Bearer {GITHUB_TOKEN}", "Accept": "application/vnd.github+json"}
API_BASE = f"https://api.github.com/repos/{GITHUB_USER}/{REPO_NAME}/contents"

WORK_DIR = Path("/content/work_manhwa_v5")
REFS_DIR = WORK_DIR / "refs_norm"
OUT_BASE = Path("/content/out/manhwa_felix_sonia_v5")
RAW_PANELS_DIR = OUT_BASE / "01_vinetas_limpias"
PAGES_DIR = OUT_BASE / "02_paginas_finales"
LOG_PATH = Path("/content/run.log")
COMFY_LOG_PATH = Path("/content/comfy.log")

for d in (REFS_DIR, RAW_PANELS_DIR, PAGES_DIR):
    d.mkdir(parents=True, exist_ok=True)

COMFY_DIR = Path("/content/ComfyUI")
COMFY_URL = "http://127.0.0.1:8188"
DRIVE_CACHE = Path("/content/drive/MyDrive/comfy_models_cache")
USE_DRIVE_CACHE = DRIVE_CACHE.parent.exists()

# DreamShaper XL Lightning / Juggernaut XL conservan muchísimo mejor los rasgos reales
# de FaceID que Illustrious-XL (que aplasta las caras a anime genérico).
CKPT_FILENAME = "Juggernaut-XL_v9_RunDiffusionPhoto_v2.safetensors"
IPADAPTER_FILENAME = "ip-adapter-faceid-plusv2_sdxl.bin"
LORA_FACEID_FILENAME = "ip-adapter-faceid-plusv2_sdxl_lora.safetensors"
CLIP_VISION_FILENAME = "CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors"

MODELOS = [
    {
        "subdir": "checkpoints",
        "filename": CKPT_FILENAME,
        "min_bytes": 5_000_000_000,
        "urls": [
            "https://huggingface.co/RunDiffusion/Juggernaut-XL-v9/resolve/main/Juggernaut-XL_v9_RunDiffusionPhoto_v2.safetensors",
            "https://huggingface.co/lllyasviel/fav_models/resolve/main/fav/Juggernaut-XL_v9_RunDiffusionPhoto_v2.safetensors"
        ]
    },
    {
        "subdir": "ipadapter",
        "filename": IPADAPTER_FILENAME,
        "min_bytes": 500_000_000,
        "urls": [
            "https://huggingface.co/h94/IP-Adapter-FaceID/resolve/main/ip-adapter-faceid-plusv2_sdxl.bin"
        ]
    },
    {
        "subdir": "loras",
        "filename": LORA_FACEID_FILENAME,
        "min_bytes": 100_000_000,
        "urls": [
