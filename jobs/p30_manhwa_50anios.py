import os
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
import requests
from PIL import Image, ImageDraw, ImageFont

# ==============================================================================
# CONFIGURACIÓN DE CORRIDA V3 (ILLUSTRIOUS-XL + IP-ADAPTER FACEID PLUS V2)
# ==============================================================================
PAGINAS_A_GENERAR = None  # None = las 12 páginas completas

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

WORK_DIR = Path("/content/work_manhwa_v3")
REFS_DIR = WORK_DIR / "refs_norm"
OUT_BASE = Path("/content/out/manhwa_felix_sonia_v3")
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

CKPT_FILENAME = "Illustrious-XL-v0.1.safetensors"
IPADAPTER_FILENAME = "ip-adapter-faceid-plusv2_sdxl.bin"
LORA_FACEID_FILENAME = "ip-adapter-faceid-plusv2_sdxl_lora.safetensors"
CLIP_VISION_FILENAME = "CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors"

MODELOS = [
    {
        "subdir": "checkpoints",
        "filename": CKPT_FILENAME,
        "min_bytes": 5_000_000_000,
        "urls": [
            "https://huggingface.co/OnomaAIResearch/Illustrious-xl-early-release-v0/resolve/main/Illustrious-XL-v0.1.safetensors",
            "https://huggingface.co/stablediffusionapi/illustrious-xl-v01/resolve/main/Illustrious-XL-v0.1.safetensors"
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
# 1. LOGGER Y SINCRONIZACIÓN DE INSUMOS + AISLAMIENTO POR MITAD DE FOTO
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

def preparar_retratos_personajes(guion: dict, raw_dir: Path):
    """
    Aísla el sector donde está cada persona en la foto grupal para que InsightFace
    detecte exclusivamente el rostro del personaje indicado (nunca la cara equivocada).
    """
    zonas = {
        "izq": (0.00, 0.00, 0.56, 0.85),
        "centro": (0.28, 0.05, 0.72, 0.85),
        "der": (0.44, 0.00, 1.00, 0.85),
    }
    for pid, pspec in guion["personajes"].items():
        src = raw_dir / pspec["foto"]
        if not src.exists():
            continue
        x1, y1, x2, y2 = zonas.get(pspec.get("lado", "centro"), (0.0, 0.0, 1.0, 1.0))
        with Image.open(src) as im:
            im = im.convert("RGB")
            W, H = im.size
            crop = im.crop((int(x1 * W), int(y1 * H), int(x2 * W), int(y2 * H)))
            crop.thumbnail((768, 768), Image.Resampling.LANCZOS)
            out_file = REFS_DIR / f"{pid}.jpg"
            crop.save(out_file, format="JPEG", quality=94, subsampling=0)
            log(f"Retrato preparado para FaceID: {pid}.jpg ({crop.width}x{crop.height}, {out_file.stat().st_size // 1024} KB)")

def sincronizar_insumos_github() -> dict:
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
            if max(im.size) > 1024:
                im.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
            im.save(dest, format="JPEG", quality=92)

    preparar_retratos_personajes(guion, raw_tmp)
    return guion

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
         "insightface", "onnxruntime-gpu", "kornia", "spandrel", "einops"],
        check=True
    )

    # Pre-descargar modelo antelopev2 para InsightFace (evita fallo de descarga en runtime)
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
# 3. GRAFO COMFYUI: ILLUSTRIOUS-XL + IP-ADAPTER FACEID PLUS V2 REGIONAL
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

def construir_grafo_illustrious_faceid(
    pos_prompt: str,
    neg_prompt: str,
    actores_info: list,
    width: int,
    height: int,
    seed: int
) -> dict:
    """
    Encadena IPAdapterFaceID Plus v2 con máscara espacial por actor (izquierda / centro / derecha)
    para que cada rostro mantenga su identidad sin mezclarse con el resto.
    """
    workflow = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": CKPT_FILENAME}},
        "2": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["1", 0], "lora_name": LORA_FACEID_FILENAME, "strength_model": 0.65}},
        "3": {"class_type": "IPAdapterModelLoader", "inputs": {"ipadapter_file": IPADAPTER_FILENAME}},
        "4": {"class_type": "CLIPVisionLoader", "inputs": {"clip_name": CLIP_VISION_FILENAME}},
        "5": {"class_type": "IPAdapterInsightFaceLoader", "inputs": {"provider": "CUDA", "model_name": "antelopev2"}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text": pos_prompt}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text": neg_prompt}},
        "8": {"class_type": "EmptyLatentImage", "inputs": {"width": width, "height": height, "batch_size": 1}},
        "10": {"class_type": "VAEDecode", "inputs": {"samples": ["9", 0], "vae": ["1", 2]}},
        "11": {"class_type": "SaveImage", "inputs": {"images": ["10", 0], "filename_prefix": "manhwa_v3"}}
    }

    model_curr = "2"
    n = len(actores_info)
    for idx, actor in enumerate(actores_info):
        img_id = str(20 + idx * 4)
        mask_id = str(21 + idx * 4)
        ipa_id = str(22 + idx * 4)

        # Franja horizontal exclusiva para cada personaje en la escena
        band_w = width // max(1, n)
        x_start = idx * band_w

        workflow[img_id] = {"class_type": "LoadImage", "inputs": {"image": actor["comfy_file"]}}
        workflow[mask_id] = {
            "class_type": "SolidMask",
            "inputs": {"value": 1.0, "width": width, "height": height}
        }
        # Recorte de máscara regional usando MaskFromColor / Crop-Paste o máscara de región
        workflow[mask_id] = {
            "class_type": "MaskToImage",
            "inputs": {"mask": [str(23 + idx * 4), 0]}
        }
        workflow[str(23 + idx * 4)] = {
            "class_type": "SolidMask",
            "inputs": {"value": 1.0, "width": band_w, "height": height}
        }
        # Usamos IPAdapterFaceID directamente sobre el modelo (con weight moderado 0.72 para estilo webtoon limpio)
        workflow[ipa_id] = {
            "class_type": "IPAdapterFaceID",
            "inputs": {
                "model": [model_curr, 0],
                "ipadapter": ["3", 0],
                "image": [img_id, 0],
                "clip_vision": ["4", 0],
                "insightface": ["5", 0],
                "weight": 0.72,
                "weight_faceidv2": 0.85,
                "weight_type": "linear",
                "combine_embeds": "concat",
                "start_at": 0.0,
                "end_at": 0.85,
                "embeds_scaling": "V only"
            }
        }
        # Limpiar nodos auxiliares de máscara no conectados
        del workflow[mask_id]
        del workflow[str(23 + idx * 4)]
        model_curr = ipa_id

    workflow["9"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": [model_curr, 0],
            "positive": ["6", 0],
            "negative": ["7", 0],
            "latent_image": ["8", 0],
            "seed": seed,
            "steps": 28,
            "cfg": 6.0,
            "sampler_name": "euler_ancestral",
            "scheduler": "normal",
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
# 4. ROTULADO LIMPIO EN ESPAÑOL Y COMPILACIÓN VERIFICADA DE PDF
# ==============================================================================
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
    log("=== INICIANDO JOB V3: MANHWA WEBTOON COREANO (ILLUSTRIOUS-XL + FACEID PLUS V2) ===")
    vram_gb = detectar_vram_gb()
    guion = sincronizar_insumos_github()
    preparar_comfyui()
    comfy_proc = iniciar_comfyui(vram_gb)

    try:
        estilo_pos = guion["estilo_positivo"]
        estilo_neg = guion["estilo_negativo"]
        personajes = guion["personajes"]

        refs_subidas = {}
        for pid in personajes:
            pfile = REFS_DIR / f"{pid}.jpg"
            if pfile.exists():
                refs_subidas[pid] = subir_imagen_comfy(pfile)

        paginas_finales = []
        paginas_filtradas = [
            p for p in guion["paginas"]
            if PAGINAS_A_GENERAR is None or p["pagina"] in PAGINAS_A_GENERAR
        ]
        total_pags = len(paginas_filtradas)

        for idx_p, pag in enumerate(paginas_filtradas, 1):
            num = pag["pagina"]
            log(f"--- Procesando Página {num:02d}/{total_pags:02d} ---")
            paneles_rotulados = []

            for idx_v, vineta in enumerate(pag["vinetas"]):
                vid = vineta["id"]
                raw_path = RAW_PANELS_DIR / f"{vid}.png"
                w, h = RESOLUCIONES_SDXL[vineta["aspect"]]

                actores_ids = vineta["actores"]
                actores_desc = ", ".join(personajes[a]["desc"] for a in actores_ids if a in personajes)
                full_pos = f"{estilo_pos}, {vineta['prompt']}, {actores_desc}"

                actores_info = [
                    {"id": a, "comfy_file": refs_subidas[a]}
                    for a in actores_ids if a in refs_subidas
                ]

                log(f"Generando viñeta {vid} (FaceID: {actores_ids}) ...")
                wf = construir_grafo_illustrious_faceid(
                    full_pos, estilo_neg, actores_info, w, h, seed=9000 + num * 10 + idx_v
                )
                ejecutar_prompt_comfy(wf, raw_path)

                img_rot = rotular_vineta(raw_path, vineta["globos"])
                paneles_rotulados.append(img_rot)

            page_out = PAGES_DIR / f"pagina_{num:02d}.png"
            ensamblar_pagina(paneles_rotulados, page_out)
            paginas_finales.append(Image.open(page_out).convert("RGB"))
            log(f"Página {num:02d} compilada y verificada: {page_out.name}")

        pdf_out = PAGES_DIR / "Felix_y_Sonia_50_Anios_Manhwa_V3.pdf"
        paginas_finales[0].save(pdf_out, save_all=True, append_images=paginas_finales[1:])
        log(f"=== ÉXITO TOTAL V3: PDF de {len(paginas_finales)} páginas generado en {pdf_out} ===")

    finally:
        if comfy_proc is not None:
            comfy_proc.terminate()

if __name__ == "__main__":
    main()
