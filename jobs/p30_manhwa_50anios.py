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
# 1. CONEXIÓN CON TU REPO DE GITHUB Y DIRECTORIOS DEL RUNNER (/content/out)
# ==============================================================================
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

WORK_DIR = Path("/content/work_manhwa")
REFS_DIR = WORK_DIR / "refs"
OUT_BASE = Path("/content/out/manhwa_felix_sonia")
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

UNET_FILENAME = "flux1-dev-kontext_fp8_scaled.safetensors"

MODELOS = [
    {
        "subdir": "diffusion_models",
        "filename": UNET_FILENAME,
        "min_bytes": 5_000_000_000,
        "urls": [
            "https://huggingface.co/Comfy-Org/flux1-kontext-dev_ComfyUI/resolve/main/split_files/diffusion_models/flux1-dev-kontext_fp8_scaled.safetensors",
            "https://huggingface.co/Kijai/flux-fp8/resolve/main/flux1-kontext-dev-fp8-e4m3fn.safetensors"
        ]
    },
    {
        "subdir": "text_encoders",
        "filename": "clip_l.safetensors",
        "min_bytes": 200_000_000,
        "urls": [
            "https://huggingface.co/comfyanonymous/flux_text_encoders/resolve/main/clip_l.safetensors"
        ]
    },
    {
        "subdir": "text_encoders",
        "filename": "t5xxl_fp8_e4m3fn_scaled.safetensors",
        "min_bytes": 4_000_000_000,
        "urls": [
            "https://huggingface.co/comfyanonymous/flux_text_encoders/resolve/main/t5xxl_fp8_e4m3fn_scaled.safetensors"
        ]
    },
    {
        "subdir": "vae",
        "filename": "ae.safetensors",
        "min_bytes": 300_000_000,
        "urls": [
            "https://huggingface.co/Comfy-Org/Lumina_Image_2.0_Repackaged/resolve/main/split_files/vae/ae.safetensors"
        ]
    }
]

RESOLUCIONES = {
    "3:4": (1024, 1360),
    "4:3": (1280, 960),
}

# ==============================================================================
# 2. LIVE LOGGER
# ==============================================================================
def log(msg: str):
    linea = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(linea, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(linea + "\n")

# ==============================================================================
# 3. DESCARGA DEL GUION JSON Y FOTOS REFS DESDE GITHUB API
# ==============================================================================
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

def sincronizar_insumos_github() -> dict:
    json_local = WORK_DIR / "guion_felix_sonia.json"
    descargar_archivo_repo(f"{PROYECTO_REPO_PATH}/guion_felix_sonia.json", json_local)
    with open(json_local, "r", encoding="utf-8") as f:
        guion = json.load(f)

    refs_necesarias = set()
    for p in guion.get("personajes", {}).values():
        if "ref" in p:
            refs_necesarias.add(p["ref"])
    for pag in guion.get("paginas", []):
        for v in pag.get("vinetas", []):
            for r in v.get("refs", []):
                refs_necesarias.add(r)

    for ref_name in sorted(refs_necesarias):
        descargar_archivo_repo(f"{PROYECTO_REPO_PATH}/refs/{ref_name}", REFS_DIR / ref_name)

    return guion

# ==============================================================================
# 4. SETUP DE HARDWARE, COMFYUI Y PESOS DE FLUX KONTEXT FP8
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
                size_mb = destino.stat().st_size / (1024 ** 2)
                log(f"Descarga verificada: {destino.name} ({size_mb:.0f} MB)")
                return
            ultimo_error = f"Tamaño insuficiente ({destino.stat().st_size if destino.exists() else 0} bytes)"
        except Exception as e:
            ultimo_error = str(e)
            log(f"Aviso: falló fuente {idx} para {destino.name}: {ultimo_error}")

    raise RuntimeError(f"No se pudo descargar {destino.name} desde ninguna fuente. Último error: {ultimo_error}")

def preparar_comfyui():
    if not COMFY_DIR.exists():
        log("Clonando ComfyUI en /content/ComfyUI ...")
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/comfyanonymous/ComfyUI.git", str(COMFY_DIR)], check=True)

    log("Instalando dependencias de ComfyUI (sin alterar numpy/torch de Colab) ...")
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q",
         "-r", str(COMFY_DIR / "requirements.txt"),
         "comfyui-frontend-package", "comfyui-workflow-templates", "kornia", "spandrel", "einops"],
        check=True
    )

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
            log(f"Enlazado desde Drive cache: {m['filename']}")
        else:
            descargar_peso_con_fallback(m["urls"], target, m["min_bytes"])

def iniciar_comfyui(vram_gb: float):
    try:
        urllib.request.urlopen(f"{COMFY_URL}/system_stats", timeout=2)
        log("ComfyUI ya estaba activo en 127.0.0.1:8188.")
        return None
    except Exception:
        pass

    vram_flag = "--highvram" if vram_gb >= 60 else "--normalvram"
    log(f"Iniciando servidor ComfyUI ({vram_gb:.1f} GB VRAM, flag {vram_flag}) ...")
    comfy_log_f = open(COMFY_LOG_PATH, "w", encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, "-u", "main.py", "--listen", "127.0.0.1", "--port", "8188", "--disable-auto-launch", vram_flag],
        cwd=str(COMFY_DIR),
        stdout=comfy_log_f,
        stderr=subprocess.STDOUT
    )

    for _ in range(120):
        time.sleep(2)
        if proc.poll() is not None:
            comfy_log_f.flush()
            detalle = COMFY_LOG_PATH.read_text(encoding="utf-8", errors="replace")[-2500:]
            raise RuntimeError(f"ComfyUI se cerró inesperadamente (código {proc.returncode}):\n{detalle}")
        try:
            urllib.request.urlopen(f"{COMFY_URL}/system_stats", timeout=2)
            log("Servidor ComfyUI operativo y respondiendo en 127.0.0.1:8188.")
            return proc
        except Exception:
            continue

    comfy_log_f.flush()
    detalle = COMFY_LOG_PATH.read_text(encoding="utf-8", errors="replace")[-2500:]
    raise RuntimeError(f"Timeout esperando a ComfyUI en puerto 8188. Último log:\n{detalle}")

# ==============================================================================
# 5. GENERACIÓN EN COMFYUI (FLUX.1 KONTEXT DEV FP8 + MULTI-REFERENCIA)
# ==============================================================================
def subir_imagen_comfy(filepath: Path) -> str:
    boundary = uuid.uuid4().hex
    filename = filepath.name
    file_bytes = filepath.read_bytes()

    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="image"; filename="{filename}"\r\n'
        f"Content-Type: image/png\r\n\r\n"
    ).encode("utf-8") + file_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")

    req = urllib.request.Request(
        f"{COMFY_URL}/upload/image",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"}
    )
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read().decode("utf-8"))["name"]

def construir_grafo_kontext(prompt_text: str, ref_names: list, width: int, height: int, seed: int) -> dict:
    prompt_estilizado = (
        f"Korean manhwa webtoon illustration style, crisp dark ink lineart, vibrant warm digital cel-shading, "
        f"soft rim lighting, expressive anime-influenced facial features preserving the exact facial identity, "
        f"hairstyle and likeness of the reference people. {prompt_text}"
    )

    workflow = {
        "1": {
            "class_type": "UNETLoader",
            "inputs": {
                "unet_name": UNET_FILENAME,
                "weight_dtype": "fp8_e4m3fn"
            }
        },
        "2": {
            "class_type": "DualCLIPLoader",
            "inputs": {
                "clip_name1": "clip_l.safetensors",
                "clip_name2": "t5xxl_fp8_e4m3fn_scaled.safetensors",
                "type": "flux"
            }
        },
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "ae.safetensors"}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": prompt_estilizado}},
        "6": {"class_type": "FluxGuidance", "inputs": {"conditioning": ["5", 0], "guidance": 3.5}},
        "7": {"class_type": "EmptySD3LatentImage", "inputs": {"width": width, "height": height, "batch_size": 1}},
        "8": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "9": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "10": {
            "class_type": "BasicScheduler",
            "inputs": {"model": ["1", 0], "scheduler": "simple", "steps": 24, "denoise": 1.0}
        },
        "11": {"class_type": "BasicGuider", "inputs": {"model": ["1", 0], "conditioning": ["6", 0]}},
        "12": {
            "class_type": "SamplerCustomAdvanced",
            "inputs": {
                "noise": ["8", 0],
                "guider": ["11", 0],
                "sampler": ["9", 0],
                "sigmas": ["10", 0],
                "latent_image": ["7", 0]
            }
        },
        "13": {"class_type": "VAEDecode", "inputs": {"samples": ["12", 0], "vae": ["3", 0]}},
        "14": {"class_type": "SaveImage", "inputs": {"images": ["13", 0], "filename_prefix": "manhwa_panel"}}
    }

    cond_node = "6"
    for idx, ref_file in enumerate(ref_names[:2]):
        img_node_id = str(20 + idx * 3)
        enc_node_id = str(21 + idx * 3)
        ref_node_id = str(22 + idx * 3)

        workflow[img_node_id] = {"class_type": "LoadImage", "inputs": {"image": ref_file}}
        workflow[enc_node_id] = {"class_type": "VAEEncode", "inputs": {"pixels": [img_node_id, 0], "vae": ["3", 0]}}
        workflow[ref_node_id] = {
            "class_type": "ReferenceLatent",
            "inputs": {"conditioning": [cond_node, 0], "latent": [enc_node_id, 0]}
        }
        cond_node = ref_node_id

    workflow["11"]["inputs"]["conditioning"] = [cond_node, 0]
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
            outputs = hist[prompt_id]["outputs"]["14"]["images"][0]
            params = urllib.parse.urlencode({
                "filename": outputs["filename"],
                "subfolder": outputs["subfolder"],
                "type": outputs["type"]
            })
            urllib.request.urlretrieve(f"{COMFY_URL}/view?{params}", out_path)
            break

# ==============================================================================
# 6. ROTULADO EN ESPAÑOL Y COMPILACIÓN DE PÁGINAS + PDF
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

    font_size = max(22, int(W * 0.024))
    font_dialogo = cargar_fuente(font_size, italic=False)
    font_narr = cargar_fuente(int(font_size * 0.92), italic=True)

    for g in globos:
        tipo = g["tipo"]
        texto = g["texto"]
        px = int(g["pos"][0] * W)
        py = int(g["pos"][1] * H)

        max_chars = 34 if tipo == "narracion" else 26
        lineas = textwrap.wrap(texto, width=max_chars)
        font = font_narr if tipo == "narracion" else font_dialogo

        line_heights = [draw.textbbox((0, 0), l, font=font)[3] for l in lineas]
        line_widths = [draw.textbbox((0, 0), l, font=font)[2] for l in lineas]
        tw = max(line_widths) if line_widths else 100
        th = sum(line_heights) + (len(lineas) - 1) * 8

        pad_x, pad_y = 26, 20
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
                fill=(255, 248, 225, 240),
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
                ox, oy = int(-dy / norm * 16), int(dx / norm * 16)
                draw.polygon([(cx - ox, cy - oy), (cx + ox, cy + oy), (tx, ty)], fill=(255, 255, 255, 245))
                draw.line([(cx - ox, cy - oy), (tx, ty), (cx + ox, cy + oy)], fill=(25, 25, 30, 255), width=3)

            draw.ellipse(
                [px - 8, py - 6, px + box_w + 8, py + box_h + 6],
                fill=(255, 255, 255, 248),
                outline=(25, 25, 30, 255),
                width=3
            )

        curr_y = py + pad_y
        for idx_l, linea in enumerate(lineas):
            lw = line_widths[idx_l]
            lx = px + (box_w - lw) // 2
            draw.text((lx, curr_y), linea, font=font, fill=(25, 22, 20, 255))
            curr_y += line_heights[idx_l] + 8

    return Image.alpha_composite(im, overlay).convert("RGB")

def ensamblar_pagina(paneles_img: list, out_page: Path):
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

# ==============================================================================
# 7. EJECUCIÓN PRINCIPAL
# ==============================================================================
def main():
    log("=== INICIANDO JOB: MANHWA ANIVERSARIO DE ORO (FÉLIX, SONIA Y JESSY) ===")
    vram_gb = detectar_vram_gb()
    guion = sincronizar_insumos_github()
    preparar_comfyui()
    comfy_proc = iniciar_comfyui(vram_gb)

    try:
        estilo = guion["estilo_base"]
        refs_subidas = {}
        for ref_file in REFS_DIR.iterdir():
            if ref_file.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                refs_subidas[ref_file.name] = subir_imagen_comfy(ref_file)

        paginas_finales = []
        total_pags = len(guion["paginas"])

        for pag in guion["paginas"]:
            num = pag["pagina"]
            log(f"--- Procesando Página {num:02d}/{total_pags:02d} ---")
            paneles_rotulados = []

            for idx_v, vineta in enumerate(pag["vinetas"]):
                vid = vineta["id"]
                raw_path = RAW_PANELS_DIR / f"{vid}.png"
                w, h = RESOLUCIONES[vineta["aspect"]]
                full_prompt = f"{estilo}. {vineta['prompt']}"
                ref_names = [refs_subidas[r] for r in vineta["refs"] if r in refs_subidas]

                log(f"Generando viñeta {vid} (refs: {vineta['refs']}) ...")
                wf = construir_grafo_kontext(full_prompt, ref_names, w, h, seed=5000 + num * 10 + idx_v)
                ejecutar_prompt_comfy(wf, raw_path)

                img_rot = rotular_vineta(raw_path, vineta["globos"])
                paneles_rotulados.append(img_rot)

            page_out = PAGES_DIR / f"pagina_{num:02d}.png"
            ensamblar_pagina(paneles_rotulados, page_out)
            paginas_finales.append(Image.open(page_out).convert("RGB"))
            log(f"Página {num:02d} compilada: {page_out.name}")

        pdf_out = PAGES_DIR / "Felix_y_Sonia_50_Anios_Manhwa.pdf"
        paginas_finales[0].save(pdf_out, save_all=True, append_images=paginas_finales[1:])
        log(f"=== ÉXITO TOTAL: PDF generado en {pdf_out} ===")

    finally:
        if comfy_proc is not None:
            comfy_proc.terminate()

if __name__ == "__main__":
    main()
