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
from PIL import Image, ImageDraw, ImageFont

# ==============================================================================
# CONFIGURACIÓN DE CORRIDA V5 (FACEID REGIONAL + MANHWA/NOVELA GRÁFICA LIMPIA)
# ==============================================================================
PAGINAS_A_GENERAR = None  # None = las 12 páginas completas (ej. [6, 8] para probar puntuales)
FORZAR_REGENERAR = True   # True = regenera todas; False = saltea páginas ya compiladas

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

# Juggernaut XL v9 conserva fielmente los rasgos reales de FaceID Plus v2
# sin aplastar las caras a anime genérico ni dibujar texto coreano falso.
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
            "https://huggingface.co/h94/IP-Adapter-FaceID/resolve/main/ip-adapter-faceid-plusv2_sdxl_lora.safetensors"
        ]
    },
    {
        "subdir": "clip_vision",
        "filename": CLIP_VISION_FILENAME,
        "min_bytes": 2_000_000_000,
        "urls": [
            "https://huggingface.co/h94/IP-Adapter/resolve/main/models/image_encoder/model.safetensors"
        ]
    }
]

RESOLUCIONES_SDXL = {
    "3:4": (896, 1152),
    "4:3": (1152, 896),
}

# ==============================================================================
# 1. LOGGER, VALIDACIÓN DE GUION Y SINCRONIZACIÓN DE INSUMOS
# ==============================================================================
def log(msg: str):
    linea = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(linea, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(linea + "\n")

def descargar_archivo_repo(repo_rel_path: str, local_dest: Path):
    url = f"{API_BASE}/{repo_rel_path}?ref={BRANCH}"
    r = requests.get(url, headers=HEADERS, timeout=30)
    r.raise_for_status()
    download_url = r.json()["download_url"]
    raw = requests.get(download_url, headers=HEADERS, timeout=60)
    raw.raise_for_status()
    local_dest.parent.mkdir(parents=True, exist_ok=True)
    local_dest.write_bytes(raw.content)
    log(f"Descargado desde repo: {repo_rel_path} ({len(raw.content) // 1024} KB)")

def validar_guion(guion: dict):
    for clave in ("estilo_positivo", "estilo_negativo", "personajes", "paginas"):
        if clave not in guion:
            raise ValueError(f"El guion JSON no contiene la clave obligatoria '{clave}'.")
    personajes = guion["personajes"]
    for pag in guion["paginas"]:
        num = pag.get("pagina", "?")
        for v in pag.get("vinetas", []):
            aspect = v.get("aspect", "3:4")
            if aspect not in RESOLUCIONES_SDXL:
                raise ValueError(f"Aspecto inválido '{aspect}' en página {num}, viñeta {v.get('id')}.")
            for aid in v.get("actores", []):
                if aid not in personajes:
                    raise ValueError(f"Actor '{aid}' en viñeta {v.get('id')} no existe en 'personajes'.")
    log(f"Guion validado OK: {len(personajes)} personajes, {len(guion['paginas'])} páginas.")

def preparar_retratos_con_insightface(guion: dict, raw_dir: Path) -> set:
    """
    Recorta la zona del personaje, verifica con InsightFace (antelopev2) que el rostro
    sea detectable y aplica padding automático o búsqueda dirigida en la foto completa.
    """
    from insightface.app import FaceAnalysis

    app = FaceAnalysis(
        name="antelopev2",
        root=str(COMFY_DIR / "models" / "insightface"),
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
    )
    app.prepare(ctx_id=0, det_size=(640, 640), det_thresh=0.35)

    zonas = {
        "izq": (0.00, 0.00, 0.60, 0.90),
        "centro": (0.22, 0.00, 0.78, 0.90),
        "der": (0.40, 0.00, 1.00, 0.90),
    }

    validos = set()
    for pid, pspec in guion["personajes"].items():
        src = raw_dir / pspec["foto"]
        if not src.exists():
            log(f"AVISO: No existe foto base {pspec['foto']} para {pid}")
            continue

        img_bgr = cv2.imread(str(src))
        H, W = img_bgr.shape[:2]
        lado = pspec.get("lado", "centro")
        x1, y1, x2, y2 = zonas.get(lado, (0.0, 0.0, 1.0, 1.0))
        crop = img_bgr[int(y1 * H):int(y2 * H), int(x1 * W):int(x2 * W)]

        faces = app.get(crop)
        if not faces:
            ch, cw = crop.shape[:2]
            padded = cv2.copyMakeBorder(
                crop, int(ch * 0.30), int(ch * 0.30), int(cw * 0.30), int(cw * 0.30),
                cv2.BORDER_REPLICATE
            )
            faces = app.get(padded)
            if faces:
                crop = padded
                log(f"Auto-padding rescató rostro en {pid}.jpg")

        if not faces:
            padded_full = cv2.copyMakeBorder(
                img_bgr, int(H * 0.20), int(H * 0.20), int(W * 0.20), int(W * 0.20),
                cv2.BORDER_REPLICATE
            )
            faces = app.get(padded_full)
            if faces:
                target_x = {"izq": 0.25, "centro": 0.50, "der": 0.75}.get(lado, 0.50) * padded_full.shape[1]
                best_face = min(faces, key=lambda f: abs(((f.bbox[0] + f.bbox[2]) / 2.0) - target_x))
                bx1, by1, bx2, by2 = best_face.bbox.astype(int)
                bw, bh = bx2 - bx1, by2 - by1
                nx1 = max(0, bx1 - int(bw * 0.8))
                ny1 = max(0, by1 - int(bh * 0.8))
                nx2 = min(padded_full.shape[1], bx2 + int(bw * 0.8))
                ny2 = min(padded_full.shape[0], by2 + int(bh * 0.8))
                crop = padded_full[ny1:ny2, nx1:nx2]
                faces = app.get(crop)
                log(f"Detección dirigida en foto completa rescató rostro en {pid}.jpg")

        out_file = REFS_DIR / f"{pid}.jpg"
        ch, cw = crop.shape[:2]
        if max(ch, cw) > 768:
            scale = 768.0 / max(ch, cw)
            crop = cv2.resize(crop, (int(cw * scale), int(ch * scale)), interpolation=cv2.INTER_LANCZOS4)
        cv2.imwrite(str(out_file), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

        if faces:
            validos.add(pid)
            log(f"Retrato VERIFICADO para FaceID: {pid}.jpg ({crop.shape[1]}x{crop.shape[0]}, rostro OK)")
        else:
            log(f"ALERTA: InsightFace no detectó rostro en {pid}.jpg incluso con padding; se usará descripción textual.")

    return validos

def sincronizar_insumos_github() -> tuple:
    json_local = WORK_DIR / "guion_felix_sonia.json"
    descargar_archivo_repo(f"{PROYECTO_REPO_PATH}/guion_felix_sonia.json", json_local)
    with open(json_local, "r", encoding="utf-8") as f:
        guion = json.load(f)

    raw_tmp = WORK_DIR / "raw_tmp"
    raw_tmp.mkdir(parents=True, exist_ok=True)
    fotos = {p["foto"] for p in guion["personajes"].values()}
    for fname in sorted(fotos):
        dest = raw_tmp / fname
        descargar_archivo_repo(f"{PROYECTO_REPO_PATH}/refs/{fname}", dest)
        with Image.open(dest) as im:
            im = im.convert("RGB")
            if max(im.size) > 1280:
                im.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
            im.save(dest, format="JPEG", quality=94)

    return guion, raw_tmp

# ==============================================================================
# 2. SETUP COMFYUI + IPADAPTER PLUS + INSIGHTFACE + MODELOS
# ==============================================================================
def detectar_vram_gb() -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            text=True
        ).strip().splitlines()[0]
        return float(out) / 1024.0
    except Exception:
        return 22.5

def descargar_peso_con_fallback(urls: list, destino: Path, min_bytes: int):
    destino.parent.mkdir(parents=True, exist_ok=True)
    if destino.exists() and destino.stat().st_size >= min_bytes:
        log(f"Modelo ya presente: {destino.name} ({destino.stat().st_size // (1024**2)} MB)")
        return

    ultimo_error = None
    for idx, url in enumerate(urls, 1):
        if destino.exists():
            destino.unlink()
        log(f"Descargando {destino.name} (fuente {idx}/{len(urls)}) ...")
        try:
            if shutil.which("aria2c"):
                subprocess.run([
                    "aria2c", "-x", "16", "-s", "16", "-k", "1M", "--console-log-level=error",
                    "-d", str(destino.parent), "-o", destino.name, url
                ], check=True)
            else:
                subprocess.run(["curl", "-f", "-L", "-s", "-S", "-o", str(destino), url], check=True)

            if destino.exists() and destino.stat().st_size >= min_bytes:
                log(f"Descarga verificada: {destino.name} ({destino.stat().st_size / (1024**2):.0f} MB)")
                return
            ultimo_error = "Tamaño insuficiente"
        except Exception as e:
            ultimo_error = str(e)
            log(f"Aviso: falló fuente {idx} para {destino.name}: {ultimo_error}")

    raise RuntimeError(f"No se pudo descargar {destino.name}: {ultimo_error}")

def preparar_comfyui():
    if not COMFY_DIR.exists():
        log("Clonando ComfyUI en /content/ComfyUI ...")
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/comfyanonymous/ComfyUI.git", str(COMFY_DIR)], check=True)

    ipadapter_dir = COMFY_DIR / "custom_nodes" / "ComfyUI_IPAdapter_plus"
    if not ipadapter_dir.exists():
        log("Clonando ComfyUI_IPAdapter_plus ...")
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/cubiq/ComfyUI_IPAdapter_plus.git", str(ipadapter_dir)], check=True)

    log("Instalando dependencias de ComfyUI, InsightFace y ONNXRuntime ...")
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q",
         "-r", str(COMFY_DIR / "requirements.txt"),
         "comfyui-frontend-package", "comfyui-workflow-templates",
         "insightface", "onnxruntime-gpu", "kornia", "spandrel", "einops", "opencv-python-headless"],
        check=True
    )

    antelope_dir = COMFY_DIR / "models" / "insightface" / "models" / "antelopev2"
    antelope_dir.mkdir(parents=True, exist_ok=True)
    antelope_files = ["1k3d68.onnx", "2d106det.onnx", "genderage.onnx", "glintr100.onnx", "scrfd_10g_bnkps.onnx"]
    for af in antelope_files:
        af_path = antelope_dir / af
        if not af_path.exists() or af_path.stat().st_size < 1_000_000:
            url = f"https://huggingface.co/MonsterMMORPG/tools/resolve/main/{af}"
            subprocess.run(["curl", "-f", "-L", "-s", "-S", "-o", str(af_path), url], check=True)
    log("Modelos InsightFace (antelopev2) verificados.")

    for m in MODELOS:
        target = COMFY_DIR / "models" / m["subdir"] / m["filename"]
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and target.stat().st_size >= m["min_bytes"]:
            continue
        if USE_DRIVE_CACHE:
            cached = DRIVE_CACHE / m["subdir"] / m["filename"]
            descargar_peso_con_fallback(m["urls"], cached, m["min_bytes"])
            if target.exists() or target.is_symlink():
                target.unlink()
            os.symlink(cached, target)
        else:
            descargar_peso_con_fallback(m["urls"], target, m["min_bytes"])

def iniciar_comfyui(vram_gb: float):
    try:
        urllib.request.urlopen(f"{COMFY_URL}/system_stats", timeout=2)
        log("ComfyUI ya estaba activo en 127.0.0.1:8188.")
        return None
    except Exception:
        pass

    cmd = [sys.executable, "-u", "main.py", "--listen", "127.0.0.1", "--port", "8188", "--disable-auto-launch"]
    if vram_gb >= 60:
        cmd.append("--highvram")

    log(f"Iniciando servidor ComfyUI ({vram_gb:.1f} GB VRAM) ...")
    comfy_log_f = open(COMFY_LOG_PATH, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, cwd=str(COMFY_DIR), stdout=comfy_log_f, stderr=subprocess.STDOUT)

    for _ in range(120):
        time.sleep(2)
        if proc.poll() is not None:
            comfy_log_f.flush()
            detalle = COMFY_LOG_PATH.read_text(encoding="utf-8", errors="replace")[-2500:]
            raise RuntimeError(f"ComfyUI se cerró inesperadamente:\n{detalle}")
        try:
            urllib.request.urlopen(f"{COMFY_URL}/system_stats", timeout=2)
            log("Servidor ComfyUI operativo y respondiendo en 127.0.0.1:8188.")
            return proc
        except Exception:
            continue

    raise RuntimeError("Timeout esperando a ComfyUI en puerto 8188.")

# ==============================================================================
# 3. GRAFO COMFYUI: FACEID PLUS V2 CON MÁSCARAS REGIONALES REALES (attn_mask)
# ==============================================================================
def subir_imagen_comfy(filepath: Path) -> str:
    boundary = uuid.uuid4().hex
    filename = filepath.name
    file_bytes = filepath.read_bytes()

    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="image"; filename="{filename}"\r\n'
        f"Content-Type: image/jpeg\r\n\r\n"
    ).encode("utf-8") + file_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")

    req = urllib.request.Request(
        f"{COMFY_URL}/upload/image",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"}
    )
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read().decode("utf-8"))["name"]

def generar_y_subir_mascara_rect(rect: list, tag: str, width: int, height: int) -> str:
    """
    Crea una máscara suavizada (GaussianBlur) a partir de [x1, y1, x2, y2] normalizado
    para aplicar FaceID exclusivamente sobre la región de cada personaje.
    """
    mask = np.zeros((height, width), dtype=np.float32)
    x0 = max(0, int(rect[0] * width))
    y0 = max(0, int(rect[1] * height))
    x1 = min(width, int(rect[2] * width))
    y1 = min(height, int(rect[3] * height))
    if x1 <= x0 or y1 <= y0:
        mask[:, :] = 1.0
    else:
        mask[y0:y1, x0:x1] = 1.0

    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=max(16, width // 24), sigmaY=max(16, height // 24))
    mask_u8 = np.clip(mask * 255.0, 0, 255).astype(np.uint8)

    mask_path = WORK_DIR / f"mask_{tag}_{width}x{height}.png"
    cv2.imwrite(str(mask_path), mask_u8)

    boundary = uuid.uuid4().hex
    file_bytes = mask_path.read_bytes()
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="image"; filename="{mask_path.name}"\r\n'
        f"Content-Type: image/png\r\n\r\n"
    ).encode("utf-8") + file_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")

    req = urllib.request.Request(
        f"{COMFY_URL}/upload/image",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"}
    )
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read().decode("utf-8"))["name"]

def sanear_prompts(estilo_pos: str, estilo_neg: str, escena: str, actores_desc: str) -> tuple:
    """
    Elimina palabras que disparan páginas de webtoon con globos y texto coreano falso,
    y fuerza un estilo de ilustración 2D limpia con espacio superior para globos.
    """
    triggers_toxicos = r"\b(manhwa|webtoon|manga|comic|korean comic|panel|panels)\b"
    estilo_limpio = re.sub(triggers_toxicos, "", estilo_pos, flags=re.IGNORECASE)
    estilo_limpio = re.sub(r"\s*,\s*,+", ", ", estilo_limpio).strip(" ,")

    pos_final = (
        f"2D semi-realistic digital illustration, graphic novel artwork, clean ink lineart, "
        f"soft cel shading, warm cinematic lighting, single full-bleed scene, headroom, "
        f"{estilo_limpio}, {escena}, {actores_desc}"
    )
    neg_final = (
        f"speech bubble, thought bubble, dialogue box, text, words, letters, korean text, hangul, "
        f"japanese text, kanji, caption, watermark, signature, comic panel, split screen, border, "
        f"frame, multiple views, deformed face, ugly, blurry, extra limbs, {estilo_neg}"
    )
    return pos_final, neg_final

def construir_grafo_faceid_regional(
    pos_prompt: str,
    neg_prompt: str,
    actores_info: list,
    width: int,
    height: int,
    seed: int
) -> dict:
    workflow = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": CKPT_FILENAME}},
        "2": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["1", 0], "lora_name": LORA_FACEID_FILENAME, "strength_model": 0.78}},
        "3": {"class_type": "IPAdapterModelLoader", "inputs": {"ipadapter_file": IPADAPTER_FILENAME}},
        "4": {"class_type": "CLIPVisionLoader", "inputs": {"clip_name": CLIP_VISION_FILENAME}},
        "5": {"class_type": "IPAdapterInsightFaceLoader", "inputs": {"provider": "CUDA", "model_name": "antelopev2"}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text": pos_prompt}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text": neg_prompt}},
        "8": {"class_type": "EmptyLatentImage", "inputs": {"width": width, "height": height, "batch_size": 1}},
        "10": {"class_type": "VAEDecode", "inputs": {"samples": ["9", 0], "vae": ["1", 2]}},
        "11": {"class_type": "SaveImage", "inputs": {"images": ["10", 0], "filename_prefix": "manhwa_v5"}}
    }

    model_curr = "2"
    n = len(actores_info)
    for idx, actor in enumerate(actores_info):
        img_id = str(20 + idx * 4)
        ipa_id = str(21 + idx * 4)
        mask_img_id = str(22 + idx * 4)
        img2mask_id = str(23 + idx * 4)

        workflow[img_id] = {"class_type": "LoadImage", "inputs": {"image": actor["comfy_file"]}}

        ipa_inputs = {
            "model": [model_curr, 0],
            "ipadapter": ["3", 0],
            "image": [img_id, 0],
            "clip_vision": ["4", 0],
            "insightface": ["5", 0],
            "weight": 0.88 if n == 1 else 0.92,
            "weight_faceidv2": 1.05,
            "weight_type": "linear",
            "combine_embeds": "concat",
            "start_at": 0.0,
            "end_at": 0.90,
            "embeds_scaling": "V only"
        }

        if n > 1:
            rect = actor.get("mask_rect")
            if not rect or len(rect) != 4:
                step = 1.0 / float(n)
                rect = [idx * step, 0.0, (idx + 1) * step, 1.0]
            tag = f"{n}_{idx}_{int(rect[0]*100)}_{int(rect[2]*100)}"
            mask_comfy = generar_y_subir_mascara_rect(rect, tag, width, height)
            workflow[mask_img_id] = {"class_type": "LoadImage", "inputs": {"image": mask_comfy}}
            workflow[img2mask_id] = {
                "class_type": "ImageToMask",
                "inputs": {"image": [mask_img_id, 0], "channel": "red"}
            }
            ipa_inputs["attn_mask"] = [img2mask_id, 0]

        workflow[ipa_id] = {
            "class_type": "IPAdapterFaceID",
            "inputs": ipa_inputs
        }
        model_curr = ipa_id

    workflow["9"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": [model_curr, 0],
            "positive": ["6", 0],
            "negative": ["7", 0],
            "latent_image": ["8", 0],
            "seed": seed,
            "steps": 30,
            "cfg": 5.5,
            "sampler_name": "dpmpp_2m_sde",
            "scheduler": "karras",
            "denoise": 1.0
        }
    }
    return workflow

def ejecutar_prompt_comfy(workflow: dict, out_path: Path):
    client_id = str(uuid.uuid4())
    payload = json.dumps({"prompt": workflow, "client_id": client_id}).encode("utf-8")
    req = urllib.request.Request(f"{COMFY_URL}/prompt", data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as resp:
        prompt_id = json.loads(resp.read().decode("utf-8"))["prompt_id"]

    while True:
        time.sleep(1.5)
        with urllib.request.urlopen(f"{COMFY_URL}/history/{prompt_id}") as resp:
            hist = json.loads(resp.read().decode("utf-8"))
        if prompt_id in hist:
            status = hist[prompt_id].get("status", {})
            if status.get("status_str") == "error":
                raise RuntimeError(f"Error interno en ComfyUI: {status}")
            outputs = hist[prompt_id]["outputs"]["11"]["images"][0]
            params = urllib.parse.urlencode({
                "filename": outputs["filename"],
                "subfolder": outputs["subfolder"],
                "type": outputs["type"]
            })
            urllib.request.urlretrieve(f"{COMFY_URL}/view?{params}", out_path)
            break

    if not out_path.exists() or out_path.stat().st_size < 10_000:
        raise RuntimeError(f"La imagen generada {out_path.name} quedó vacía o corrupta.")

# ==============================================================================
# 4. ROTULADO LIMPIO EN ESPAÑOL CON ESQUIVE DE ROSTROS + COMPILACIÓN DE PDF
# ==============================================================================
def detectar_cajas_rostros(img_path: Path) -> list:
    try:
        cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(60, 60))
        cajas = []
        for (x, y, w, h) in faces:
            cajas.append((max(0, x - int(w * 0.25)), max(0, y - int(h * 0.55)), x + int(w * 1.25), y + int(h * 1.1)))
        return cajas
    except Exception:
        return []

def se_superpone(box_a: tuple, box_b: tuple) -> bool:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    return not (ax2 < bx1 or ax1 > bx2 or ay2 < by1 or ay1 > by2)

def cargar_fuente(size: int, italic: bool = False):
    candidatas = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf" if italic else "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Italic.ttf" if italic else "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    for path in candidatas:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()

def rotular_vineta(img_path: Path, globos: list) -> Image.Image:
    im = Image.open(img_path).convert("RGBA")
    W, H = im.size
    cajas_rostros = detectar_cajas_rostros(img_path)
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    font_size = max(20, int(W * 0.022))
    font_dialogo = cargar_fuente(font_size, italic=False)
    font_narr = cargar_fuente(int(font_size * 0.90), italic=True)

    for g in globos:
        tipo = g["tipo"]
        texto = g["texto"]
        px = int(g["pos"][0] * W)
        py = int(g["pos"][1] * H)

        max_chars = 36 if tipo == "narracion" else 26
        lineas = textwrap.wrap(texto, width=max_chars)
        font = font_narr if tipo == "narracion" else font_dialogo

        line_heights = [draw.textbbox((0, 0), l, font=font)[3] for l in lineas]
        line_widths = [draw.textbbox((0, 0), l, font=font)[2] for l in lineas]
        tw = max(line_widths) if line_widths else 100
        th = sum(line_heights) + (len(lineas) - 1) * 7

        pad_x, pad_y = 22, 16
        box_w = tw + pad_x * 2
        box_h = th + pad_y * 2

        if px + box_w > W - 20:
            px = max(20, W - box_w - 20)
        if py + box_h > H - 20:
            py = max(20, H - box_h - 20)

        globo_rect = (px, py, px + box_w, py + box_h)
        if any(se_superpone(globo_rect, rostro) for rostro in cajas_rostros):
            candidatos = [
                (W - box_w - 24, 24),
                (24, 24),
                (24, H - box_h - 24),
                (W - box_w - 24, H - box_h - 24),
            ]
            for cx_alt, cy_alt in candidatos:
                rect_alt = (cx_alt, cy_alt, cx_alt + box_w, cy_alt + box_h)
                if not any(se_superpone(rect_alt, rostro) for rostro in cajas_rostros):
                    px, py = cx_alt, cy_alt
                    break

        if tipo == "narracion":
            draw.rounded_rectangle(
                [px, py, px + box_w, py + box_h],
                radius=10,
                fill=(255, 248, 225, 244),
                outline=(70, 52, 30, 255),
                width=3
            )
        else:
            cx, cy = px + box_w // 2, py + box_h // 2
            if "cola" in g:
                tx = int(g["cola"][0] * W)
                ty = int(g["cola"][1] * H)
                dx, dy = tx - cx, ty - cy
                norm = max(1, (dx**2 + dy**2) ** 0.5)
                ox, oy = int(-dy / norm * 13), int(dx / norm * 13)
                draw.polygon([(cx - ox, cy - oy), (cx + ox, cy + oy), (tx, ty)], fill=(255, 255, 255, 250))
                draw.line([(cx - ox, cy - oy), (tx, ty), (cx + ox, cy + oy)], fill=(25, 25, 30, 255), width=3)

            draw.ellipse(
                [px - 8, py - 6, px + box_w + 8, py + box_h + 6],
                fill=(255, 255, 255, 252),
                outline=(25, 25, 30, 255),
                width=3
            )

        curr_y = py + pad_y
        for idx_l, linea in enumerate(lineas):
            lw = line_widths[idx_l]
            lx = px + (box_w - lw) // 2
            draw.text((lx, curr_y), linea, font=font, fill=(25, 22, 20, 255))
            curr_y += line_heights[idx_l] + 7

    return Image.alpha_composite(im, overlay).convert("RGB")

def ensamblar_pagina(paneles_img: list, out_page: Path):
    assert len(paneles_img) >= 1, f"No hay paneles para {out_page.name}"
    PAGE_W, PAGE_H = 1200, 1700
    MARGIN = 36
    GUTTER = 24
    canvas = Image.new("RGB", (PAGE_W, PAGE_H), (252, 249, 242))
    draw = ImageDraw.Draw(canvas)

    inner_w = PAGE_W - MARGIN * 2
    if len(paneles_img) == 1:
        p = paneles_img[0].resize((inner_w, PAGE_H - MARGIN * 2), Image.Resampling.LANCZOS)
        canvas.paste(p, (MARGIN, MARGIN))
        draw.rectangle([MARGIN, MARGIN, PAGE_W - MARGIN, PAGE_H - MARGIN], outline=(35, 30, 28), width=4)
    else:
        panel_h = (PAGE_H - MARGIN * 2 - GUTTER) // 2
        for i, pan in enumerate(paneles_img[:2]):
            y0 = MARGIN + i * (panel_h + GUTTER)
            p = pan.resize((inner_w, panel_h), Image.Resampling.LANCZOS)
            canvas.paste(p, (MARGIN, y0))
            draw.rectangle([MARGIN, y0, MARGIN + inner_w, y0 + panel_h], outline=(35, 30, 28), width=4)

    canvas.save(out_page, quality=95)
    assert out_page.exists() and out_page.stat().st_size > 50_000, f"Página corrupta: {out_page}"

# ==============================================================================
# 5. EJECUCIÓN PRINCIPAL
# ==============================================================================
def main():
    log("=== INICIANDO JOB V5: MANHWA 2D + IDENTIDAD FACIAL INDIVIDUAL ===")
    vram_gb = detectar_vram_gb()
    guion, raw_tmp = sincronizar_insumos_github()
    validar_guion(guion)
    preparar_comfyui()
    validos_faceid = preparar_retratos_con_insightface(guion, raw_tmp)
    comfy_proc = iniciar_comfyui(vram_gb)

    try:
        estilo_pos = guion["estilo_positivo"]
        estilo_neg = guion["estilo_negativo"]
        personajes = guion["personajes"]

        refs_subidas = {}
        for pid in validos_faceid:
            pfile = REFS_DIR / f"{pid}.jpg"
            if pfile.exists():
                refs_subidas[pid] = subir_imagen_comfy(pfile)

        paginas_filtradas = [
            p for p in guion["paginas"]
            if PAGINAS_A_GENERAR is None or p["pagina"] in PAGINAS_A_GENERAR
        ]
        total_pags = len(paginas_filtradas)

        for idx_p, pag in enumerate(paginas_filtradas, 1):
            num = pag["pagina"]
            page_out = PAGES_DIR / f"pagina_{num:02d}.png"

            if not FORZAR_REGENERAR and page_out.exists() and page_out.stat().st_size > 50_000:
                log(f"--- Saltando Página {num:02d}/{total_pags:02d} (ya existe) ---")
                continue

            log(f"--- Procesando Página {num:02d}/{total_pags:02d} ---")
            paneles_rotulados = []

            for idx_v, vineta in enumerate(pag["vinetas"]):
                vid = vineta["id"]
                raw_path = RAW_PANELS_DIR / f"{vid}.png"
                w, h = RESOLUCIONES_SDXL[vineta["aspect"]]

                actores_ids = vineta["actores"]
                zonas = vineta.get("zonas", {})
                descripciones = []
                for idx_a, aid in enumerate(actores_ids):
                    ps = personajes[aid]
                    rect = zonas.get(aid)
                    ubicacion = ""
                    if rect:
                        cx = (rect[0] + rect[2]) / 2.0
                        ubicacion = "on the left" if cx < 0.38 else ("on the right" if cx > 0.62 else "in the center")
                    elif len(actores_ids) > 1:
                        ubicacion = "on the left" if idx_a == 0 else "on the right"

                    rasgos = ps.get("rasgos_fijos", "").strip()
                    partes = [ps["desc"].strip(), ubicacion, rasgos]
                    descripciones.append(", ".join(p for p in partes if p))

                actores_desc = "; ".join(descripciones)
                full_pos, full_neg = sanear_prompts(estilo_pos, estilo_neg, vineta["prompt"], actores_desc)

                actores_info = []
                for idx_a, a in enumerate(actores_ids):
                    if a in refs_subidas:
                        rect = zonas.get(a)
                        if rect is None and len(actores_ids) > 1:
                            step = 1.0 / float(len(actores_ids))
                            rect = [idx_a * step, 0.0, (idx_a + 1) * step, 1.0]
                        actores_info.append({"id": a, "comfy_file": refs_subidas[a], "mask_rect": rect})

                faltantes_faceid = [a for a in actores_ids if a not in refs_subidas]
                if faltantes_faceid:
                    log(f"AVISO: {vid} sin referencia FaceID para: {faltantes_faceid}")

                seed_base = 9400 + num * 10 + idx_v
                for intento in range(2):
                    log(f"Generando viñeta {vid} (intento {intento + 1}, FaceID: {[a['id'] for a in actores_info]}) ...")
                    wf = construir_grafo_faceid_regional(
                        full_pos, full_neg, actores_info, w, h, seed=seed_base + intento * 777
                    )
                    ejecutar_prompt_comfy(wf, raw_path)
                    rostros_detectados = len(detectar_cajas_rostros(raw_path))
                    if len(actores_info) <= 1 or rostros_detectados >= 2 or intento == 1:
                        break
                    log(f"Reintentando {vid}: se esperaban {len(actores_info)} rostros y se detectó {rostros_detectados}.")

                img_rot = rotular_vineta(raw_path, vineta["globos"])
                paneles_rotulados.append(img_rot)

            ensamblar_pagina(paneles_rotulados, page_out)
            with Image.open(page_out) as verify_page:
                verify_page.verify()
            log(f"Página {num:02d} compilada y verificada: {page_out.name}")

        todas_las_paginas = sorted(PAGES_DIR.glob("pagina_*.png"))
        if todas_las_paginas:
            imgs_pdf = [Image.open(p).convert("RGB") for p in todas_las_paginas]
            pdf_out = PAGES_DIR / "Felix_y_Sonia_50_Anios_V5.pdf"
            imgs_pdf[0].save(pdf_out, save_all=True, append_images=imgs_pdf[1:])
            log(f"=== ÉXITO TOTAL V5: PDF de {len(imgs_pdf)} páginas generado en {pdf_out} ===")

    finally:
        if comfy_proc is not None:
            comfy_proc.terminate()
            try:
                comfy_proc.wait(timeout=10)
            except Exception:
                comfy_proc.kill()

if __name__ == "__main__":
    main()
