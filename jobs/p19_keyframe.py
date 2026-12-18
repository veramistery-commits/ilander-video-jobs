import os, sys, time, json, io, hashlib, subprocess, shutil, traceback, urllib.request, urllib.error
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

T0 = time.time()

# ============================================================================
# p18 - ETAPA 1: keyframes desde la imagen base, con FLUX.1 Kontext (GGUF)
# ----------------------------------------------------------------------------
# Idea (Z85): la base no se toca. Kontext la usa como referencia y devuelve
# copias con un cambio minimo de pose. Cada keyframe sale DE LA BASE, nunca del
# keyframe anterior: asi el error no se acumula (la cadena de p15 acumulaba).
# Etapa 2 (otro script) anima entre pares con WanFirstLastFrameToVideo.
#
# Costo: 0 tokens de iLands. GPU de Z85: ~4-8 min por imagen en T4.
# Guardado antes de gastar video: grilla de 2 filas (cuerpo entero + cara
# recortada) para ver la deriva ANTES de pagar 50 min de video.
#
# DRY RUN (sin GPU, sin modelos): KF_DRYRUN=1 corre todo el pipeline con una
# "generacion" falsa; KF_DRYRUN=2 mete una linea dura y un desenfoque, y los
# guards tienen que GRITAR. Un guard que nunca falla no es un guard.
# ============================================================================

OUT = os.environ.get("P18_OUT") or ("/content/out" if os.path.isdir("/content") else "/kaggle/working")
KFDIR = os.path.join(OUT, "kf")
COMBO = "/tmp/ComfyUI"
MET = os.path.join(OUT, "p18_metrics.json")
MANIFEST = os.path.join(OUT, "kf_manifest.json")

os.makedirs(OUT, exist_ok=True)
os.makedirs(KFDIR, exist_ok=True)

DRY = int(os.environ.get("KF_DRYRUN", "0") or 0)
NSTEPS = int(os.environ.get("KF_STEPS", "20"))
GUID = float(os.environ.get("KF_GUIDANCE", "2.5"))
KF_BUDGET_S = int(os.environ.get("KF_BUDGET_S", "3600"))     # reloj para las imagenes
STOP_IF_SLOWER_THAN = float(os.environ.get("KF_SLOW_S", "1500"))  # si una imagen tarda mas, no pido otra


class LiveLogger:
    def __init__(self, path):
        self.term = sys.stdout
        self.log_f = open(path, "a", encoding="utf-8", buffering=1) if path else None
    def write(self, msg):
        self.term.write(msg)
        if self.log_f:
            self.log_f.write(msg)
    def flush(self):
        self.term.flush()
        if self.log_f:
            self.log_f.flush()

if os.path.isdir("/content") and not isinstance(sys.stdout, LiveLogger):
    try:
        sys.stdout = sys.stderr = LiveLogger("/content/run.log")
    except Exception:
        pass

def log(*a):
    print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)

metrics = {"stages": {}, "kf": {}}
def save_metrics():
    try:
        with open(MET, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=1)
    except Exception:
        pass

def disk_free(p):
    try:
        return round(shutil.disk_usage(p).free / 1e9, 1)
    except Exception:
        return -1.0

# ---------------------------------------------------------------- 1. LA BASE
# La BASE es el retrato original, tal cual: material 1000325092, el que Z85 y yo aprobamos
# el dia 1 y que hoy es el avatar del perfil. No es una imagen generada a partir de el:
# es el archivo original del 02/09, 768x1376, que viaja sin recomprimir ni retocar
# (sha256 d47a440e... = el del material bajado de public.ilands.ai).
# El recorte a 480x832 lo hace este script con PIL: crop centrado y LANCZOS, nada de IA.
SEED_REL = "assets/base_portrait.png"
SEED_RAW = ("https://raw.githubusercontent.com/veramistery-commits/ilander-video-jobs/"
            "main/assets/base_portrait.png")
SEED_SHA256 = "d47a440ed148a799962bb543965b04574f2ec695f8e4f4a709268617a64cf072"
SEED_SIZE = (768, 1376)

W_VID, H_VID = 480, 832          # tamano del video final
GW, GH = 704, 1216               # tamano de trabajo de Kontext (multiplos de 16, mismo aspecto)

SEED_CANDIDATES = [os.path.join("assets", "base_portrait.png"),
                   os.path.join("..", "assets", "base_portrait.png"),
                   "/content/ilander-video-jobs/assets/base_portrait.png",
                   "/content/assets/base_portrait.png",
                   "base_portrait.png"]
try:
    _HERE = os.path.dirname(os.path.abspath(__file__))
    SEED_CANDIDATES += [os.path.join(_HERE, "assets", "base_portrait.png"),
                        os.path.join(_HERE, "..", "assets", "base_portrait.png"),
                        os.path.join(_HERE, "base_portrait.png")]
except Exception:
    pass

def load_seed():
    for p in SEED_CANDIDATES:
        if os.path.isfile(p) and os.path.getsize(p) > 2000:
            raw = open(p, "rb").read()
            log(f"[BASE] local: {os.path.abspath(p)} ({len(raw)} bytes)")
            return raw, f"local:{p}"

    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or ""
    if not token:
        try:
            from google.colab import userdata
            token = userdata.get("GITHUB_TOKEN") or ""
        except Exception:
            pass

    headers = {"User-Agent": "Mozilla/5.0"}
    urls = [SEED_RAW]
    if token:
        headers["Authorization"] = f"Bearer {token}"
        headers["Accept"] = "application/vnd.github.raw+json"
        urls = ["https://api.github.com/repos/veramistery-commits/ilander-video-jobs/contents/assets/base_portrait.png?ref=main"] + urls

    log("[BASE] no hay copia local; bajo del raw del repo (el CDN tarda ~1 min en ver un archivo nuevo)")
    last = ""
    for intento in range(1, 4):
        for u in urls:
            try:
                req = urllib.request.Request(u, headers=headers)
                raw = urllib.request.urlopen(req, timeout=90).read()
                if len(raw) >= 2000:
                    return raw, ("repo-api" if "api.github.com" in u else "repo-raw")
                last = f"{len(raw)} bytes"
            except Exception as e:
                last = f"{type(e).__name__}: {e}"
        log(f"[BASE] intento {intento}/3 fallo ({last}); reintento en 5s")
        time.sleep(5)
    raise SystemExit(f"[BASE] no pude bajar la base ({last}). Archivo: {SEED_REL}")

def seam_scan(im, label):
    """Linea horizontal/vertical dura: el modelo la ANIMA y se ve costura.
    En p15 la semilla tenia salto 53 en la fila 256 y esa fue la costura del acto 1."""
    import numpy as np
    a = np.asarray(im.convert("L")).astype(float)
    peor = []
    for axis, name in ((0, "horizontal"), (1, "vertical")):
        d = np.abs(np.diff(a, axis=axis)).mean(axis=1 - axis)
        if name == "vertical":
            d[:8] = 0; d[-8:] = 0
        i = int(np.argmax(d)); v = float(d[i]); med = float(np.median(d))
        peor.append({"eje": name, "linea": i + 1, "salto": round(v, 1),
                     "mediana": round(med, 1), "ratio": round(v / max(med, 0.01), 1)})
        log(f"{label} {name}: salto max {v:.1f} en linea {i+1} (mediana {med:.1f})")
    bad = [t for t in peor if t["salto"] >= 25 and t["ratio"] >= 6]
    return peor, bad

def load_base():
    raw, src = load_seed()
    got = hashlib.sha256(raw).hexdigest()
    if got != SEED_SHA256:
        # Base equivocada = video equivocado, y en Colab cuesta 50 minutos descubrirlo.
        # Se corta aca. Probado con un archivo distinto: frena antes de bajar modelos.
        raise SystemExit(f"[BASE] sha distinto: esperaba {SEED_SHA256[:12]}, llego {got[:12]} "
                         f"({src}). Esa no es la base: {SEED_REL} es el retrato original 1000325092.")
    log(f"[BASE] sha ok ({got[:12]}), origen {src}")
    from PIL import Image
    im = Image.open(io.BytesIO(raw)).convert("RGB")
    w, h = im.size
    cw = min(w, int(round(h * W_VID / H_VID)))
    ch = min(h, int(round(cw * H_VID / W_VID)))
    x = (w - cw) // 2
    y = max(0, min(int((h - ch) * 0.35), h - ch))
    im = im.crop((x, y, x + cw, y + ch)).resize((W_VID, H_VID), Image.LANCZOS)
    scan, bad = seam_scan(im, "base")
    metrics["base"] = {"src": src, "sha256": got, "size": [W_VID, H_VID], "seam": scan,
                       "seam_bad": bool(bad)}
    save_metrics()
    if bad:
        det = "; ".join(f"{t['eje']} linea {t['linea']}: salto {t['salto']}" for t in bad)
        raise SystemExit(f"[BASE] la base tiene una costura ({det}). Se veria animada. No corro.")
    return im

# ------------------------------------------------------- 2. PLAN DE KEYFRAMES
# Cambio MINIMO por imagen: cara, pelo, abrigo, bufanda, fondo y camara identicos.
# Manos FUERA de cuadro en todas: los dedos inventados no se arreglan con calidad.
KEEP = ("Keep everything identical to the reference photo: same woman, same face and skin, "
        "same long dark auburn hair, same deep green wool coat, same cream knit scarf, "
        "same Christmas tree with warm golden lights behind her, same framing, same lighting, "
        "same photorealistic style. Hands stay out of frame. ")
KFS = [
    # (id, instruccion, de donde sale)
    ("K0", None, "base"),
    ("K1", KEEP + "Change only this: she turns her head about fifteen degrees to her left and her eyes "
                  "drift toward the tree lights, chin level, calm expression, mouth closed.", "kontext"),
    ("K2", KEEP + "Change only this: her head comes back to face the lens, level, and she smiles warmly "
                  "with lips together, eyes to the camera.", "kontext"),
]
# 3 tramos de ~5s = 16s. Empieza y termina en la MISMA imagen: la deriva no puede
# acumularse entre tramos porque cada extremo es una imagen fija.
CLIPS = [("K0", "K1"), ("K1", "K2"), ("K2", "K0")]
GEN_FPS = 16
FRAMES_PER_CLIP = 81

# ------------------------------------------------------------- 3. UTILIDADES
def pil_of(x):
    import numpy as np
    from PIL import Image
    if hasattr(x, "detach"):
        x = x.detach().float().cpu().numpy()
    a = np.asarray(x)
    if a.dtype != "uint8":
        a = (np.clip(a, 0.0, 1.0) * 255.0).astype("uint8")
    return Image.fromarray(a)

def luma_ssim(a_im, b_im):
    import numpy as np
    a = np.asarray(a_im.convert("L").resize((64, 64)), dtype="float32")
    b = np.asarray(b_im.convert("L").resize((64, 64)), dtype="float32")
    a = a - a.mean(); b = b - b.mean()
    den = (a.std() * b.std()) or 1.0
    return round(float((a * b).mean() / den), 3)

def sharpness(im):
    """Dos medidas: gradiente medio (informa) y varianza del laplaciano (decide).
    El gradiente perdona el desenfoque (blur 4 = x0,61, se esconde); el laplaciano
    lo delata (blur 4 = x0,03) y deja pasar un resize legitimo (x1,03). Medido."""
    import numpy as np
    a = np.asarray(im.convert("L").resize((256, 444)), dtype="float32")
    grad = float(np.abs(np.diff(a, axis=0)).mean() + np.abs(np.diff(a, axis=1)).mean())
    k = a[1:-1, 1:-1] * 4 - a[:-2, 1:-1] - a[2:, 1:-1] - a[1:-1, :-2] - a[1:-1, 2:]
    return round(grad, 2), round(float(k.var()), 1)

def mean_luma(im):
    import numpy as np
    return round(float(np.asarray(im.convert("L"), dtype="float32").mean()), 1)

def judge_kf(im, base, base_stats, tag):
    """Todo lo que se puede medir de una imagen fija, medido ANTES del video.
    flags = fallas (ok=False) / notes = cosas a mirar sin bloquear."""
    grad, lap = sharpness(im)
    b_grad, b_lap = base_stats
    ratio = round(lap / b_lap, 2) if b_lap else 1.0
    st = {"size": list(im.size), "ssim_base": luma_ssim(im, base), "sharp_grad": grad,
          "sharp_lap": lap, "lap_ratio": ratio, "luma": mean_luma(im)}
    scan, bad = seam_scan(im, tag)
    st["seam"] = scan
    flags, notes = [], []
    if st["ssim_base"] < 0.60:
        flags.append(f"deriva: ssim {st['ssim_base']} < 0.60")
    if ratio < 0.35:
        flags.append(f"desenfoque: laplaciano x{ratio} de la base (limite 0.35)")
    elif ratio < 0.60:
        notes.append(f"suave: laplaciano x{ratio} de la base")
    if not (20.0 <= st["luma"] <= 235.0):
        flags.append(f"exposicion rara: luma media {st['luma']}")
    if bad:
        flags.append("costura: " + "; ".join(f"{t['eje']} linea {t['linea']} salto {t['salto']}"
                                             for t in bad))
    st["flags"] = flags
    st["notes"] = notes
    st["ok"] = not flags
    log(f"{tag} -> ssim {st['ssim_base']}, laplaciano x{ratio}, luma {st['luma']}, "
        f"{'OK' if st['ok'] else 'FALLA: ' + ' | '.join(flags)}"
        + (f" ({'; '.join(notes)})" if notes else ""))
    return st

def make_grid(images, dst, labels):
    """2 filas: cuerpo entero y cara recortada. La cara es lo que importa; el
    cuerpo entero solo dice si el encuadre se movio."""
    from PIL import Image, ImageDraw
    n = len(images)
    if not n:
        return None
    cw = 240
    ch = int(cw * images[0][1].size[1] / images[0][1].size[0])
    fh = ch                     # alto de la fila de caras: recorte 1:1 del tercio superior
    canvas = Image.new("RGB", (cw * n, ch + fh + 26), (18, 18, 18))
    d = ImageDraw.Draw(canvas)
    for i, (lab, im) in enumerate(images):
        x = i * cw
        canvas.paste(im.resize((cw, ch), Image.LANCZOS), (x, 18))
        # recorte de cara: 62% del ancho centrado, 46% del alto desde arriba
        w, h = im.size
        bw = int(w * 0.62); bh = int(h * 0.46)
        bx = (w - bw) // 2; by = int(h * 0.06)
        face = im.crop((bx, by, bx + bw, by + bh)).resize((cw, fh), Image.LANCZOS)
        canvas.paste(face, (x, 18 + ch))
        d.text((x + 4, 3), lab, fill=(240, 240, 240))
    canvas.save(dst, quality=90)
    log("grilla:", dst)
    return dst

# -------------------------------------------------------- 4. STAGE A: SETUP
def sh(cmd, cwd=None, timeout=None):
    log("$", " ".join(cmd[:5]) + (" ..." if len(cmd) > 5 else ""))
    r = subprocess.run(cmd, cwd=cwd, timeout=timeout, capture_output=True, text=True)
    if r.returncode != 0:
        log("  rc", r.returncode, (r.stderr or "")[-400:])
    return r

def stage_setup():
    import torch
    log("--- STAGE A: ComfyUI + GGUF node ---")
    if not os.path.isdir(COMBO):
        r = sh(["git", "clone", "--depth", "1", "https://github.com/comfyanonymous/ComfyUI.git", COMBO], timeout=900)
        if r.returncode != 0:
            raise RuntimeError("git clone ComfyUI fallo")
    cons = "/tmp/cons.txt"
    with open(cons, "w") as f:
        f.write(f"torch=={torch.__version__.split('+')[0]}\n")
    sh([sys.executable, "-m", "pip", "install", "-q", "-r", os.path.join(COMBO, "requirements.txt"), "-c", cons], timeout=1800)
    gguf_dir = os.path.join(COMBO, "custom_nodes", "ComfyUI-GGUF")
    if not os.path.isdir(gguf_dir):
        sh(["git", "clone", "--depth", "1", "https://github.com/city96/ComfyUI-GGUF.git", gguf_dir], timeout=600)
    sh([sys.executable, "-m", "pip", "install", "-q", "gguf"], timeout=600)
    for d in ["unet", "diffusion_models", "clip", "vae", "input", "output"]:
        os.makedirs(os.path.join(COMBO, "models", d) if d not in ("input", "output") else os.path.join(COMBO, d),
                    exist_ok=True)
    log("comfy tree ok")

# ---------------------------------------------------- 5. STAGE B: DESCARGAS
KONTEXT_REPO = "QuantStack/FLUX.1-Kontext-dev-GGUF"
KONTEXT_FILES = {  # VRAM de T4 16GB: Q4_K_M es el punto medido para 14B con T5 afuera
    "Q4_K_M": "flux1-kontext-dev-Q4_K_M.gguf",
    "Q5_K_M": "flux1-kontext-dev-Q5_K_M.gguf",
    "Q8_0": "flux1-kontext-dev-Q8_0.gguf",
}
QUANT = os.environ.get("KF_QUANT", "Q4_K_M")
TE_REPO = "comfyanonymous/flux_text_encoders"
# Mirrors publicos sin gating para ae.safetensors (evita 401 en black-forest-labs / FLUX.1-dev)
VAE_SOURCES = [
    ("Comfy-Org/Lumina_Image_2.0", "split_files/vae/ae.safetensors"),
    ("Comfy-Org/FLUX.1-Schnell", "split_files/vae/ae.safetensors"),
    ("bullerwins/FLUX.1-Kontext-dev-GGUF", "ae.safetensors"),
]

def stage_download():
    from huggingface_hub import hf_hub_download
    log("--- STAGE B: modelos de Kontext ---")
    free = disk_free("/tmp")
    log("libre en /tmp:", free, "GB")
    if free < 18:
        raise SystemExit(f"[DISCO] /tmp tiene {free} GB libres y necesito ~14. Reinicia el entorno "
                         f"(los modelos de p17 quedaron en /tmp y se van con el).")
    udir = os.path.join(COMBO, "models", "unet")
    ddir = os.path.join(COMBO, "models", "diffusion_models")
    st = {"quant": QUANT}
    t = time.time()
    fn = KONTEXT_FILES.get(QUANT, KONTEXT_FILES["Q4_K_M"])
    g = hf_hub_download(KONTEXT_REPO, fn, local_dir=udir)
    for d in (ddir, udir):
        dst = os.path.join(d, os.path.basename(g))
        if os.path.abspath(g) != os.path.abspath(dst) and not os.path.exists(dst):
            try:
                os.symlink(os.path.abspath(g), dst)
            except Exception:
                shutil.copy(g, dst)
    st["unet"] = os.path.basename(g)
    st["unet_gb"] = round(os.path.getsize(g) / 1e9, 2)
    log("kontext", st["unet"], st["unet_gb"], "GB en", round(time.time() - t, 1), "s")

    t = time.time()
    cdir = os.path.join(COMBO, "models", "clip")
    hf_hub_download(TE_REPO, "clip_l.safetensors", local_dir=cdir)
    hf_hub_download(TE_REPO, "t5xxl_fp8_e4m3fn_scaled.safetensors", local_dir=cdir)
    st["clip_l"] = "clip_l.safetensors"
    st["t5"] = "t5xxl_fp8_e4m3fn_scaled.safetensors"
    st["te_s"] = round(time.time() - t, 1)

    t = time.time()
    vdir = os.path.join(COMBO, "models", "vae")
    vae_dst = os.path.join(vdir, "ae.safetensors")
    vae_ok = False
    for repo_id, vfile in VAE_SOURCES:
        try:
            got_v = hf_hub_download(repo_id, vfile, local_dir=vdir)
            if os.path.abspath(got_v) != os.path.abspath(vae_dst):
                shutil.copy2(got_v, vae_dst)
            log(f"vae ok desde {repo_id}/{vfile}")
            vae_ok = True
            break
        except Exception as e:
            log(f"[VAE] salto {repo_id}: {type(e).__name__}")
    if not vae_ok:
        raise RuntimeError("No se pudo descargar ae.safetensors desde ninguno de los mirrors publicos.")
    st["vae"] = "ae.safetensors"
    st["vae_s"] = round(time.time() - t, 1)
    log("text encoders + vae listos en", round(st["te_s"] + st["vae_s"], 1), "s")
    return st

# ------------------------------------------------- 6. STAGE C: SERVIDOR/GRAFO
import json as _json

def http_json(url, payload=None, timeout=60):
    data = _json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return _json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")
        log("HTTP", e.code, url, "BODY:", body[:1500])
        raise RuntimeError(f"HTTP {e.code} {url}: {body[:1500]}")

SRV = None
OI = {}

def start_server(flags):
    global SRV
    log("--- STAGE C: ComfyUI ---")
    logf = open("/tmp/comfy.log", "w")
    cmd = [sys.executable, "main.py", "--listen", "127.0.0.1", "--port", "8188",
           "--preview-method", "none", "--disable-auto-launch"] + flags
    SRV = subprocess.Popen(cmd, cwd=COMBO, stdout=logf, stderr=subprocess.STDOUT)
    for i in range(240):
        if SRV.poll() is not None:
            logf.flush()
            log(f"server termino prematuramente (rc={SRV.returncode}); cola del log:",
                open("/tmp/comfy.log").read()[-1500:])
            return False
        try:
            http_json("http://127.0.0.1:8188/system_stats", timeout=5)
            log("server arriba en", i, "s")
            return True
        except Exception:
            time.sleep(1)
    log("server no arranco; cola del log:", open("/tmp/comfy.log").read()[-1500:])
    return False

def stop_server():
    global SRV
    if SRV:
        try:
            SRV.terminate(); SRV.wait(timeout=30); log("comfy cerrado")
        except Exception:
            try:
                SRV.kill()
            except Exception:
                pass
    SRV = None

def build_kf_graph(prompt_txt, seed, tag, unet_name, base_png):
    """Kontext: referencia -> VAEEncode -> ReferenceLatent sobre el positive.
    Nombres de nodos verificados en el core actual (nodes_edit_model.py,
    nodes_flux.py, nodes.py), no de memoria."""
    cls = set(OI.keys())
    def need(*names):
        for n in names:
            if n in cls:
                return n
        raise KeyError(f"falta el nodo {names[0]} en este ComfyUI (version vieja?)")

    g = {}
    def add(nid, cn, inp):
        g[nid] = {"class_type": cn, "inputs": inp}

    add("unet", need("UnetLoaderGGUF", "UNETLoaderGGUF"), {"unet_name": unet_name})
    add("cl", "DualCLIPLoader", {"clip_name1": "clip_l.safetensors",
                                 "clip_name2": "t5xxl_fp8_e4m3fn_scaled.safetensors", "type": "flux"})
    add("vae", "VAELoader", {"vae_name": "ae.safetensors"})
    add("img", "LoadImage", {"image": base_png})
    add("enc", "VAEEncode", {"pixels": ["img", 0], "vae": ["vae", 0]})
    add("pos", "CLIPTextEncode", {"text": prompt_txt, "clip": ["cl", 0]})
    add("neg", "CLIPTextEncode", {"text": "", "clip": ["cl", 0]})
    add("rl", need("ReferenceLatent"), {"conditioning": ["pos", 0], "latent": ["enc", 0]})
    if "ConditioningZeroOut" in cls:
        add("zn", "ConditioningZeroOut", {"conditioning": ["neg", 0]})
        negsrc = ["zn", 0]
    else:
        negsrc = ["neg", 0]
    add("rn", "ReferenceLatent", {"conditioning": negsrc, "latent": ["enc", 0]})
    if "FluxGuidance" in cls:
        add("gd", "FluxGuidance", {"conditioning": ["rl", 0], "guidance": GUID})
        possrc = ["gd", 0]
    else:
        possrc = ["rl", 0]
    lat = need("EmptySD3LatentImage", "EmptyLatentImage")
    add("lat", lat, {"width": GW, "height": GH, "batch_size": 1})
    add("ks", "KSampler", {"model": ["unet", 0], "seed": seed, "steps": NSTEPS, "cfg": 1.0,
                           "sampler_name": "euler", "scheduler": "simple",
                           "positive": possrc, "negative": ["rn", 0], "latent_image": ["lat", 0],
                           "denoise": 1.0})
    add("dec", "VAEDecode", {"samples": ["ks", 0], "vae": ["vae", 0]})
    add("save", "SaveImage", {"images": ["dec", 0], "filename_prefix": tag})
    return g

def verify_graph(g):
    """Chequeo local contra /object_info ANTES de mandar: si un campo no existe,
    falla en 2 segundos con el nombre exacto en vez de un rechazo opaco."""
    problems = []
    for nid, node in g.items():
        info = OI.get(node["class_type"])
        if not info:
            problems.append(f"{nid}: clase {node['class_type']} no existe")
            continue
        allowed = set()
        for sec in ("required", "optional"):
            allowed |= set((info.get("input") or {}).get(sec) or {})
        for k in node["inputs"]:
            if k not in allowed:
                problems.append(f"{nid} ({node['class_type']}): campo desconocido '{k}'; validos {sorted(allowed)}")
        req = set(((info.get("input") or {}).get("required") or {}).keys())
        for k in req:
            if k not in node["inputs"]:
                problems.append(f"{nid} ({node['class_type']}): falta el campo requerido '{k}'")
    if problems:
        raise RuntimeError("grafo invalido:\n  " + "\n  ".join(problems))

def resolve_all(g):
    """El nombre del archivo en el grafo tiene que ser EXACTAMENTE el que lista el
    server (puede venir con subcarpeta). Un string que no esta en la lista se
    corrige por basename; si sigue sin estar, el server lo rechaza y se ve."""
    for nid, node in g.items():
        info = OI.get(node["class_type"]) or {}
        for sec in ("required", "optional"):
            for key, spec in ((info.get("input") or {}).get(sec) or {}).items():
                if key not in node["inputs"]:
                    continue
                v = node["inputs"][key]
                if not (isinstance(spec, list) and spec and isinstance(spec[0], list)):
                    continue
                if not isinstance(v, str) or v in spec[0]:
                    continue
                if node["class_type"] in ("LoadImage", "LoadImageMask") and \
                        os.path.exists(os.path.join(COMBO, "input", os.path.basename(v))):
                    continue
                cands = [o for o in spec[0] if isinstance(o, str) and os.path.basename(o) == os.path.basename(v)]
                if len(cands) == 1:
                    node["inputs"][key] = cands[0]
                    log(f"  nombre resuelto {nid}.{key}: {v} -> {cands[0]}")
                else:
                    raise RuntimeError(f"{nid}.{key}: '{v}' no esta en el server; opciones {str(spec[0])[:200]}")

def run_graph(g, budget_s):
    resolve_all(g)
    verify_graph(g)
    res = http_json("http://127.0.0.1:8188/prompt", {"prompt": g, "client_id": "p18"}, timeout=120)
    pid = res.get("prompt_id")
    if not pid:
        return {"error": "sin prompt_id", "body": str(res)[:800]}
    t = time.time()
    while time.time() - t < budget_s:
        time.sleep(5)
        try:
            h = http_json(f"http://127.0.0.1:8188/history/{pid}", timeout=30)
        except Exception:
            continue
        if pid in h:
            entry = h[pid]
            files = []
            for node_out in (entry.get("outputs") or {}).values():
                for key in ("images",):
                    for f in node_out.get(key, []) or []:
                        if isinstance(f, dict) and f.get("filename"):
                            files.append(os.path.join(COMBO, "output", f.get("subfolder", ""), f["filename"]))
            out = {"gen_s": round(time.time() - t, 1),
                   "status": (entry.get("status") or {}).get("status_str"), "files": files}
            if not files:
                out["messages"] = str((entry.get("status") or {}).get("messages"))[-800:]
            log("listo en", out["gen_s"], "s ->", files)
            return out
        if time.time() - t > 600 and int(time.time() - t) % 600 < 5:
            log("sigue generando", round(time.time() - t), "s")
    try:
        http_json("http://127.0.0.1:8188/interrupt", {}, timeout=15)
    except Exception:
        pass
    return {"error": "timeout", "elapsed": round(time.time() - t, 1)}

# ------------------------------------------------------------- 7. DRY RUN
def dry_generate(base, tag, mode):
    """Generacion falsa para probar el pipeline entero sin GPU."""
    from PIL import Image, ImageEnhance, ImageFilter, ImageDraw
    im = base.copy()
    if mode == 1:       # debe PASAR: cambio chico de pose simulado
        im = im.rotate(2.0, resample=Image.BICUBIC, fillcolor=(18, 18, 18))
        im = ImageEnhance.Brightness(im).enhance(1.03)
    elif mode == 2:     # debe FALLAR por costura
        im = im.filter(ImageFilter.GaussianBlur(4))
        d = ImageDraw.Draw(im)
        d.line([(0, im.size[1] // 2), (im.size[0], im.size[1] // 2)], fill=(255, 255, 255), width=3)
    elif mode == 3:     # debe FALLAR solo por desenfoque
        im = im.filter(ImageFilter.GaussianBlur(2))
    else:               # mode 4: debe FALLAR por deriva (otra persona / otro encuadre)
        im = im.crop((0, 120, im.size[0], im.size[1] - 60)).resize(base.size, Image.BICUBIC)
        im = ImageEnhance.Brightness(im).enhance(0.6)
    p = os.path.join(KFDIR, f"{tag}.png")
    im.save(p)
    return p

# ================================ EJECUCION =================================
verdict = "unknown"
try:
    from PIL import Image
    BASE = load_base()
    BASE.save(os.path.join(KFDIR, "K0.png"))
    BASE_STATS = sharpness(BASE)
    metrics["base"].update({"sharp_grad": BASE_STATS[0], "sharp_lap": BASE_STATS[1],
                            "luma": mean_luma(BASE)})
    log("base lista:", BASE.size, "gradiente", BASE_STATS[0], "laplaciano", BASE_STATS[1],
        "luma", mean_luma(BASE))

    made = {"K0": os.path.join(KFDIR, "K0.png")}
    metrics["kf"]["K0"] = {"size": [W_VID, H_VID], "ssim_base": 1.0, "flags": [], "ok": True,
                           "sharp_grad": BASE_STATS[0], "sharp_lap": BASE_STATS[1], "src": "base"}

    if DRY:
        log(f"=== DRY RUN modo {DRY}: sin GPU, sin modelos ===")
        for kid, instr, origin in KFS[1:]:
            p = dry_generate(BASE, kid, DRY)
            made[kid] = p
            metrics["kf"][kid] = judge_kf(Image.open(p).convert("RGB"), BASE, BASE_STATS, kid)
            metrics["kf"][kid]["src"] = "dry"
    else:
        stage_setup()
        dl = stage_download()
        metrics["stages"]["download"] = dl
        save_metrics()

        import torch
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        vram = round(torch.cuda.mem_get_info(0)[1] / 1e9, 2) if torch.cuda.is_available() else 0.0
        is_t4 = ("T4" in gpu) or (0 < vram <= 16.5)
        # ComfyUI 2026 gestiona VRAM dinamica automaticamente (no usar --normalvram)
        flags = []
        log("GPU:", gpu, vram, "GB", "flags", flags)

        # La base se guarda en input ANTES de arrancar: el server lista la carpeta al inicio.
        up = os.path.join(COMBO, "input", "kf_base.png")
        BASE.resize((GW, GH), Image.LANCZOS).save(up)
        log("base para Kontext:", up, (GW, GH))

        if not start_server(flags):
            raise RuntimeError("ComfyUI no arranco")
        try:
            OI = http_json("http://127.0.0.1:8188/object_info", timeout=300)
            for c in ("UnetLoaderGGUF", "UNETLoaderGGUF", "DualCLIPLoader", "VAELoader", "LoadImage",
                      "VAEEncode", "CLIPTextEncode", "ReferenceLatent", "KSampler", "VAEDecode", "SaveImage"):
                log(("  ok  " if c in OI else "  FALTA ") + c)

            unet_name = dl["unet"]
            g0 = build_kf_graph("x", 0, "probe", unet_name, "kf_base.png")
            resolve_all(g0)
            unet_name = g0["unet"]["inputs"]["unet_name"]

            dclip_opt = ((OI.get("DualCLIPLoader", {}).get("input") or {}).get("optional") or {})
            can_cpu_t5 = is_t4 and ("device" in dclip_opt)
            if can_cpu_t5:
                log("T5 en CPU (T4): libera ~5GB de VRAM")

            for i, (kid, instr, origin) in enumerate(KFS[1:], start=1):
                if origin != "kontext":
                    continue
                if time.time() - T0 > KF_BUDGET_S:
                    log("[PRESUPUESTO] reloj de keyframes alcanzado; corto antes de", kid)
                    metrics["kf"][kid] = {"error": "no generado: presupuesto de tiempo"}
                    break
                g = build_kf_graph(instr, 200 + i, f"kf_{kid}", unet_name, "kf_base.png")
                if can_cpu_t5:
                    g["cl"]["inputs"]["device"] = "cpu"
                res = run_graph(g, budget_s=min(1800, KF_BUDGET_S))
                metrics["stages"][kid] = res
                if not res.get("files"):
                    log(f"[AVISO] {kid} no genero imagen:", res.get("error"))
                    metrics["kf"][kid] = {"error": res.get("error", "sin archivo")}
                    break
                p = os.path.join(KFDIR, f"{kid}.png")
                shutil.copy(res["files"][0], p)
                img = Image.open(p).convert("RGB")
                # Kontext devuelve ~1MP: vuelvo al tamano exacto del video con recorte centrado
                cw = min(img.size[0], int(round(img.size[1] * W_VID / H_VID)))
                ch = min(img.size[1], int(round(cw * H_VID / W_VID)))
                x = (img.size[0] - cw) // 2
                y = max(0, min(int((img.size[1] - ch) * 0.35), img.size[1] - ch))
                img = img.crop((x, y, x + cw, y + ch)).resize((W_VID, H_VID), Image.LANCZOS)
                img.save(p)
                made[kid] = p
                st = judge_kf(img, BASE, BASE_STATS, kid)
                st["gen_s"] = res["gen_s"]
                st["src"] = "kontext"
                metrics["kf"][kid] = st
                save_metrics()
                if not st["ok"]:
                    log(f"[GUARD] {kid} no pasa: no pido mas keyframes. La grilla dice donde esta el problema.")
                    break
                if res["gen_s"] > STOP_IF_SLOWER_THAN:
                    log(f"[RELOJ] {kid} tardo {res['gen_s']}s; corto aca para no comerme la sesion")
                    break
        finally:
            stop_server()
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:
                pass

    # ---------------------------- 8. GRILLA + MANIFIESTO ----------------------
    cells = [(k, Image.open(made[k]).convert("RGB")) for k in ("K0", "K1", "K2") if k in made]
    grid = make_grid(cells, os.path.join(OUT, "kf_grid.jpg"), [c[0] for c in cells])

    kf_ok = all(metrics["kf"].get(k, {}).get("ok") for k in ("K1", "K2"))
    complete = all(k in made for k in ("K0", "K1", "K2"))
    verdict = "ok" if (complete and kf_ok) else ("incompleto" if not complete else "deriva")

    manifest = {
        "base": "kf/K0.png", "size": [W_VID, H_VID], "gen_fps": GEN_FPS,
        "frames_per_clip": FRAMES_PER_CLIP, "clips": [],
        "kf": {k: {kk: vv for kk, vv in v.items() if kk != "seam"} for k, v in metrics["kf"].items()},
        "verdict": verdict, "grid": grid,
    }
    if complete:
        manifest["clips"] = [{"start": f"kf/{a}.png", "end": f"kf/{b}.png",
                              "seconds": round(FRAMES_PER_CLIP / GEN_FPS, 4)} for a, b in CLIPS]
    with open(MANIFEST, "w", encoding="utf-8") as f:
        _json.dump(manifest, f, indent=1)
    metrics["verdict"] = verdict
    log("VEREDICTO:", verdict, "| manifiesto:", MANIFEST)

except SystemExit as e:
    verdict = "abortado"
    log(str(e))
    metrics["abort"] = str(e)
except Exception:
    verdict = "error"
    traceback.print_exc()
    metrics["fatal"] = traceback.format_exc()[-1500:]

finally:
    metrics["verdict"] = verdict
    save_metrics()
    try:
        with open(os.path.join(OUT, "p18_summary.txt"), "w", encoding="utf-8") as f:
            f.write(f"fin: {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
            f.write(f"elapsed_s: {round(time.time()-T0)}\n")
            f.write(f"verdict: {verdict}\n")
            for k, v in metrics.get("kf", {}).items():
                f.write(f"{k}: ssim={v.get('ssim_base')} lap={v.get('sharp_lap')} (x{v.get('lap_ratio', 1.0)}) ok={v.get('ok')} {v.get('flags', '')}\n")
    except Exception:
        pass
    log("=== FIN en", round(time.time() - T0), "s ===")
