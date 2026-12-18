import os, sys, time, json, base64, io, gc, subprocess, shutil, traceback, glob, math, urllib.request
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

T0 = time.time()

# === 1. RUTAS DINAMICAS (Colab /content/out vs Kaggle /kaggle/working) ===
OUT = "/content/out" if os.path.isdir("/content") else "/kaggle/working"
os.makedirs(OUT, exist_ok=True)
COMBO = "/tmp/ComfyUI"
MET = os.path.join(OUT, "p16_metrics.json")

# === 2. LOG EN VIVO ===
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

metrics = {"stages": {}}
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

# === 3. DATOS DEL JOB ===
# SEMILLA: la imagen viaja CON el script, en el mismo repo. Nada de Drive, nada de base64.
#   assets/seed_480x832.png  (rama main)
# El script la busca al lado (repo clonado o corrida desde la raiz); si el notebook bajo
# solo el .py a /content, la trae del raw del mismo repo y avisa si el sha256 no coincide.
SEED_REL = "assets/seed_480x832.png"
SEED_RAW = ("https://raw.githubusercontent.com/veramistery-commits/ilander-video-jobs/"
            "main/assets/seed_480x832.png")
SEED_SHA256 = "f379c0ea2b7f62fcd6ea3995a381d6711d04d69b57a3d61e0cee4da393175074"

# 3 actos de ~5s encadenados por ultimo cuadro (evita deformacion de cara/manos)
PROMPTS = [
    # Acto 1: camara fija. Cero giros (el modelo avisa que los movimientos bruscos rompen la cara).
    ("Photorealistic portrait of a young woman with long dark auburn hair, deep green wool coat and cream knit scarf, "
     "standing still in front of a Christmas tree with warm golden lights, she breathes slowly and her lips relax into "
     "a small warm smile, looking into the lens, body still, hands out of frame, warm lamplight, camera locked on a "
     "tripod, no camera movement, cinematic 9:16"),
    # Acto 2: solo ojos y respiracion. Todo lo demas identico.
    ("Exactly the same woman, same framing, same green coat, same scarf, same Christmas tree behind her: she keeps her "
     "body still and only her eyes drift toward the warm lights and back, one slow breath, hands out of frame, "
     "camera locked on a tripod, no camera movement, consistent face, cinematic 9:16"),
    # Acto 3: un asentimiento corto. Cero hombros, cero giros.
    ("Exactly the same woman, same framing and lighting: she keeps her body still and gives one small slow nod with a "
     "warm closed smile, eyes on the lens, hands out of frame, camera locked on a tripod, no camera movement, "
     "consistent face and outfit, cinematic 9:16")
]

NEG = ("extra fingers, fused fingers, mutated hands, missing limbs, floating objects, disappearing objects, "
       "morphing face, different person, blurry, fast erratic motion, motion blur, jump cut, seam, tiling artifact, "
       "text, watermark, low quality")

AUDIO_PROMPT = "warm cozy christmas jazz, brushed drums, upright bass, mellow piano, 92 bpm, instrumental, clean mix"

TARGET_S = 16.0        # duracion objetivo del master; 0 = sin objetivo
WALL_S = 10800         # reloj duro total (3h): solo es red de seguridad, el limite real es el presupuesto por acto
ACT_START_DEADLINE = 6600  # no arrancar un acto nuevo despues de 110 min


# === 3b. SEMILLA: se baja ANTES de descargar modelos (falla en 5s, no en 20 min) ===
W_VID, H_VID = 480, 832          # resolucion de generacion (Wan 2.2 I2V, vertical)
SEED_IMG = None                  # la setea fetch_seed() y la usa el bloque de generacion

SEED_CANDIDATES = [
    os.path.join("assets", "seed_480x832.png"),                       # corrida desde la raiz
    os.path.join("..", "assets", "seed_480x832.png"),                 # corrida desde jobs/
    "/content/ilander-video-jobs/assets/seed_480x832.png",            # repo clonado en Colab
    "/content/assets/seed_480x832.png",
]
try:  # el archivo puede estar al lado del script, con cualquier CWD
    _HERE = os.path.dirname(os.path.abspath(__file__))
    SEED_CANDIDATES += [os.path.join(_HERE, "assets", "seed_480x832.png"),
                        os.path.join(_HERE, "..", "assets", "seed_480x832.png")]
except Exception:
    pass

def load_seed():
    """Devuelve (bytes, origen). Primero local (viaja en el repo); si no, raw del mismo repo.
    Sin Drive y sin base64: un archivo, una version, y el sha256 a la vista."""
    for p in SEED_CANDIDATES:
        if os.path.isfile(p) and os.path.getsize(p) > 2000:
            raw = open(p, "rb").read()
            log(f"[SEED] local: {os.path.abspath(p)} ({len(raw)} bytes)")
            return raw, f"local:{p}"
    log("[SEED] no hay copia local (el notebook trae el .py suelto); bajo del raw del repo:")
    log("[SEED] " + SEED_RAW)
    last = ""
    for intento in range(1, 4):        # el CDN tarda hasta un minuto en ver un archivo nuevo
        try:
            raw = urllib.request.urlopen(SEED_RAW, timeout=90).read()
            if len(raw) >= 2000:
                return raw, "repo-raw"
            last = f"{len(raw)} bytes: " + raw[:120].decode("utf-8", "ignore")
        except Exception as e:
            last = f"{type(e).__name__}: {e}"
        log(f"[SEED] intento {intento}/3 fallo ({last}); reintento en 5s")
        time.sleep(5)
    raise SystemExit(f"[SEED] no pude bajar el raw del repo ({last}). Repo publico: "
                     f"veramistery-commits/ilander-video-jobs, archivo {SEED_REL}.")

def fetch_seed(raw, src):
    """Valida que sea imagen, verifica sha256, la recorta EXACTA a W_VID x H_VID y la guarda visible."""
    import hashlib
    from PIL import Image
    got = hashlib.sha256(raw).hexdigest()
    if got != SEED_SHA256:
        log(f"[SEED][AVISO] sha256 distinto del medido: esperaba {SEED_SHA256[:12]}, llego {got[:12]}")
    else:
        log(f"[SEED] sha256 ok ({got[:12]}), origen {src}")
    metrics["seed_sha256"] = got
    try:
        im = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception as e:
        raise SystemExit(f"[SEED] el archivo no es una imagen legible ({e})")
    w, h = im.size
    log("seed descargada:", w, "x", h, len(raw), "bytes")
    if w >= h:
        log(f"[AVISO] la semilla es apaisada ({w}x{h}); el recorte central se va a comer los costados")
    # recorte central exacto a la resolucion de generacion: lo que miro es lo que ve el modelo
    cw = min(w, int(round(h * W_VID / H_VID)))
    ch = min(h, int(round(cw * H_VID / W_VID)))
    x = (w - cw) // 2
    y = int((h - ch) * 0.35)      # un poco arriba del centro: la cara pesa mas que el torso
    y = max(0, min(y, h - ch))
    im = im.crop((x, y, x + cw, y + ch)).resize((W_VID, H_VID), Image.LANCZOS)

    # GUARD anti-costura: una linea horizontal/vertical dura en la semilla el modelo la ANIMA.
    # La semilla del p15 tenia un salto de luma de 53 en la fila 256 (mediana 3,5) y esa fue la
    # costura del primer acto. Se mide aca, antes de gastar una hora de GPU.
    import numpy as np
    a = np.asarray(im.convert("L")).astype(float)
    peor = []
    for axis, name in ((0, "horizontal"), (1, "vertical")):
        d = np.abs(np.diff(a, axis=axis)).mean(axis=1 - axis)
        if name == "vertical":
            d[:8] = 0; d[-8:] = 0            # los bordes del recorte no cuentan
        i = int(np.argmax(d)); v = float(d[i]); med = float(np.median(d))
        peor.append((name, i + 1, v, med, v / max(med, 0.01)))
        log(f"semilla {name}: salto max {v:.1f} en la linea {i+1} (mediana {med:.1f}, x{v/max(med,0.01):.1f})")
    malas = [t for t in peor if t[2] >= 25 and t[4] >= 6]
    if malas:
        det = "; ".join(f"{n} en la linea {l}: salto {v:.1f} contra mediana {m:.1f} (x{r:.1f})"
                        for n, l, v, m, r in malas)
        raise SystemExit(f"[SEED] la imagen tiene una costura ({det}). Esa linea se ve en el video, animada. "
                         f"Cambia la semilla antes de correr.")
    os.makedirs(OUT, exist_ok=True)
    dst = os.path.join(OUT, "seed_used.png")
    im.save(dst)
    log("seed lista para el modelo:", im.size, "->", dst)
    return im

# === 4. AUDITORIA DE HARDWARE Y PERFIL ===
import torch
log("=== p17: 16s 3-act chained video + audio, Wan2.2 I2V-A14B GGUF ===")
for p in ["/", "/tmp", OUT]:
    log("free GB", p, disk_free(p))

GPU_NAME = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
GPU_VRAM_GB = round(torch.cuda.mem_get_info(0)[1] / 1e9, 2) if torch.cuda.is_available() else 0.0
IS_T4 = ("T4" in GPU_NAME) or (0 < GPU_VRAM_GB <= 16.5)
FREE_TMP = disk_free("/tmp")

# Q4_K_M medido el 17/12 en una T4 de 15,64GB: 121f a 480x832 terminaron en 3.500s.
# Bajamos a 81f por acto, asi que no hace falta bajar la cuantizacion.
CFG_PROFILE = {
    "gpu": GPU_NAME,
    "vram_gb": GPU_VRAM_GB,
    "is_t4": IS_T4,
    "quant": "Q4_K_M",
    "frames_per_act": 81,       # 81f @ 16fps = 5.06s
    "gen_fps": 16,              # fps nativo de Wan 2.2
    "out_fps": 30,              # entrega
    "steps": 4,                 # Lightning rank64 esta entrenado a 4 pasos; subir a 6 cuesta +50%
    "budget_per_act": 2700 if IS_T4 else 1500,   # 81f x 4 pasos x 7,2 s/cuadro-paso = ~2.340s en T4
    "comfy_flags": ["--lowvram"] if IS_T4 else ["--normalvram"],
}
log("GPU PROFILE:", json.dumps(CFG_PROFILE))
metrics["stages"]["audit"] = {"free_tmp_gb": FREE_TMP, "profile": CFG_PROFILE}
save_metrics()

# ---------------- UTILIDADES ----------------
def pil_of(x):
    import numpy as np
    from PIL import Image
    if isinstance(x, torch.Tensor):
        x = x.detach().float().cpu().numpy()
    a = np.asarray(x)
    if a.dtype != "uint8":
        a = (np.clip(a, 0.0, 1.0) * 255.0).astype("uint8")
    return Image.fromarray(a)

def luma_ssim(frame, ref):
    import numpy as np
    a = np.asarray(pil_of(frame).convert("L").resize((64, 64)), dtype="float32")
    b = np.asarray(pil_of(ref).convert("L").resize((64, 64)), dtype="float32")
    a = a - a.mean(); b = b - b.mean()
    den = (a.std() * b.std()) or 1.0
    return round(float((a * b).mean() / den), 3)

def sh(cmd, cwd=None, timeout=None, env=None):
    log("$", " ".join(cmd[:6]), "..." if len(cmd) > 6 else "")
    r = subprocess.run(cmd, cwd=cwd, env=env, timeout=timeout, capture_output=True, text=True)
    if r.returncode != 0:
        log("  rc", r.returncode, (r.stderr or "")[-400:])
    return r

# ---------------- STAGE A: SETUP COMFYUI + GGUF ----------------
def stage_setup():
    log("--- STAGE A: ComfyUI + GGUF node ---")
    if not os.path.isdir(COMBO):
        r = sh(["git", "clone", "--depth", "1", "https://github.com/comfyanonymous/ComfyUI.git", COMBO], timeout=600)
        if r.returncode != 0:
            raise RuntimeError("git clone ComfyUI failed")
    cons = "/tmp/cons.txt"
    tor = torch.__version__.split("+")[0]
    with open(cons, "w") as f:
        f.write(f"torch=={tor}\n")
    sh([sys.executable, "-m", "pip", "install", "-q", "-r", os.path.join(COMBO, "requirements.txt"), "-c", cons], timeout=1800)
    gguf_dir = os.path.join(COMBO, "custom_nodes", "ComfyUI-GGUF")
    if not os.path.isdir(gguf_dir):
        sh(["git", "clone", "--depth", "1", "https://github.com/city96/ComfyUI-GGUF.git", gguf_dir], timeout=600)
    sh([sys.executable, "-m", "pip", "install", "-q", "gguf"], timeout=600)
    for d in ["unet", "diffusion_models", "clip", "vae"]:
        os.makedirs(os.path.join(COMBO, "models", d), exist_ok=True)
    for d in ["input", "output"]:
        os.makedirs(os.path.join(COMBO, d), exist_ok=True)
    log("comfy tree ok")

# ---------------- STAGE B: DESCARGA ----------------
def stage_download():
    log("--- STAGE B: model download ---")
    from huggingface_hub import hf_hub_download
    quant = CFG_PROFILE["quant"]
    log("quant", quant, "with", disk_free("/tmp"), "GB free")
    st = {"quant": quant, "free_tmp_gb": disk_free("/tmp")}
    t = time.time()
    hi = hf_hub_download("QuantStack/Wan2.2-I2V-A14B-GGUF",
                         f"HighNoise/Wan2.2-I2V-A14B-HighNoise-{quant}.gguf",
                         local_dir=os.path.join(COMBO, "models", "unet"))
    lo = hf_hub_download("QuantStack/Wan2.2-I2V-A14B-GGUF",
                         f"LowNoise/Wan2.2-I2V-A14B-LowNoise-{quant}.gguf",
                         local_dir=os.path.join(COMBO, "models", "unet"))
    st["gguf_high"] = os.path.basename(hi)
    st["gguf_low"] = os.path.basename(lo)
    st["gguf_gb"] = round((os.path.getsize(hi) + os.path.getsize(lo)) / 1e9, 2)
    log("gguf ok", st["gguf_gb"], "GB in", round(time.time() - t, 1), "s")

    t = time.time()
    te = hf_hub_download("Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
                         "split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
                         local_dir=os.path.join(COMBO, "models", "clip"))
    vae = hf_hub_download("Comfy-Org/Wan_2.1_ComfyUI_repackaged",
                          "split_files/vae/wan_2.1_vae.safetensors",
                          local_dir=os.path.join(COMBO, "models", "vae"))
    st["te_gb"] = round(os.path.getsize(te) / 1e9, 2)
    st["vae_gb"] = round(os.path.getsize(vae) / 1e9, 2)
    st["dl_te_vae_s"] = round(time.time() - t, 1)

    t = time.time()
    ldir = os.path.join(COMBO, "models", "loras", "lightning")
    os.makedirs(ldir, exist_ok=True)
    REQ = "Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1"
    for src, dst in [("high_noise_model.safetensors", "wan22_i2v_light_hi.safetensors"),
                     ("low_noise_model.safetensors", "wan22_i2v_light_lo.safetensors")]:
        got = hf_hub_download("lightx2v/Wan2.2-Lightning", f"{REQ}/{src}", local_dir="/tmp/lora_dl")
        shutil.copy(got, os.path.join(ldir, dst))
    st["lora_s"] = round(time.time() - t, 1)
    log("all models ready in", COMBO)
    return st

# ---------------- STAGE C: SERVIDOR Y GRAFO ----------------
def http_json(url, payload=None, timeout=60):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")
        log("HTTP", e.code, url, "BODY:", body[:2000])
        raise RuntimeError(f"HTTP {e.code} {url}: {body[:2000]}")

SRV = None
OI = {}

def start_server():
    global SRV
    log("--- STAGE C: start ComfyUI ---")
    logf = open("/tmp/comfy.log", "w")
    cmd = [sys.executable, "main.py", "--listen", "127.0.0.1", "--port", "8188",
           "--preview-method", "none", "--disable-auto-launch"] + CFG_PROFILE["comfy_flags"]
    SRV = subprocess.Popen(cmd, cwd=COMBO, stdout=logf, stderr=subprocess.STDOUT)
    for i in range(180):
        try:
            http_json("http://127.0.0.1:8188/system_stats", timeout=5)
            log("server up after", i, "s")
            return True
        except Exception:
            time.sleep(1)
    log("server failed; tail:", open("/tmp/comfy.log").read()[-1500:])
    return False

def stop_server():
    global SRV
    if not SRV:
        return
    try:
        SRV.terminate()
        SRV.wait(timeout=30)
        log("comfy stopped cleanly")
    except Exception:
        try:
            SRV.kill()
        except Exception:
            pass
    SRV = None

def build_graph(LEN, STEPS, W, H, cfg, seed, tag, prompt_txt, hi_name, lo_name, lora_hi, lora_lo, img_name="start.png"):
    cls = set(OI.keys())
    def pick(*names):
        for n in names:
            if n in cls:
                return n
        raise KeyError(f"no node class among {names}")

    UNET = pick("UNETLoaderGGUF", "UnetLoaderGGUF")
    CLIPL = pick("CLIPLoader")
    VAEL = pick("VAELoader")
    TXT = pick("CLIPTextEncode")
    IMG = pick("LoadImage")
    I2V = pick("WanImageToVideo")
    KSA = pick("KSamplerAdvanced")
    # VAEDecode estandar: el tiled de 256px partia el pecho en horizontal
    DEC = pick("VAEDecode", "VAEDecodeTiled")

    g = {}
    def add(nid, cn, inp):
        g[nid] = {"class_type": cn, "inputs": inp}

    add("u1", UNET, {"unet_name": hi_name})
    add("u2", UNET, {"unet_name": lo_name})
    add("cl", CLIPL, {"clip_name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors", "type": "wan"})
    add("vae", VAEL, {"vae_name": "wan_2.1_vae.safetensors"})
    add("pos", TXT, {"text": prompt_txt, "clip": ["cl", 0]})
    add("neg", TXT, {"text": NEG, "clip": ["cl", 0]})
    add("img", IMG, {"image": img_name})
    add("i2v", I2V, {"width": W, "height": H, "length": LEN, "batch_size": 1,
                     "positive": ["pos", 0], "negative": ["neg", 0],
                     "vae": ["vae", 0], "start_image": ["img", 0]})

    hsrc, lsrc = ["u1", 0], ["u2", 0]
    if lora_hi and "LoraLoaderModelOnly" in cls:
        add("lh", "LoraLoaderModelOnly", {"model": hsrc, "lora_name": lora_hi, "strength_model": 1.0})
        add("ll", "LoraLoaderModelOnly", {"model": lsrc, "lora_name": lora_lo, "strength_model": 1.0})
        hsrc, lsrc = ["lh", 0], ["ll", 0]

    if "ModelSamplingSD3" in cls:
        add("m1", "ModelSamplingSD3", {"model": hsrc, "shift": 5.0})
        add("m2", "ModelSamplingSD3", {"model": lsrc, "shift": 5.0})
        m1, m2 = ["m1", 0], ["m2", 0]
    else:
        m1, m2 = hsrc, lsrc

    mid = max(1, STEPS // 2)
    add("s1", KSA, {"model": m1, "add_noise": "enable", "noise_seed": seed, "steps": STEPS,
                    "cfg": cfg, "sampler_name": "euler", "scheduler": "simple",
                    "positive": ["i2v", 0], "negative": ["i2v", 1], "latent_image": ["i2v", 2],
                    "start_at_step": 0, "end_at_step": mid, "return_with_leftover_noise": "enable"})
    add("s2", KSA, {"model": m2, "add_noise": "disable", "noise_seed": seed, "steps": STEPS,
                    "cfg": cfg, "sampler_name": "euler", "scheduler": "simple",
                    "positive": ["i2v", 0], "negative": ["i2v", 1], "latent_image": ["s1", 0],
                    "start_at_step": mid, "end_at_step": 10000, "return_with_leftover_noise": "disable"})

    if DEC == "VAEDecode":
        add("dec", "VAEDecode", {"samples": ["s2", 0], "vae": ["vae", 0]})
    else:
        add("dec", "VAEDecodeTiled", {"samples": ["s2", 0], "vae": ["vae", 0], "tile_size": 1024,
                                      "overlap": 64, "temporal_size": 16, "temporal_overlap": 4})

    gen_fps = CFG_PROFILE["gen_fps"]
    if "CreateVideo" in cls and "SaveVideo" in cls:
        add("cv", "CreateVideo", {"images": ["dec", 0], "fps": gen_fps})
        add("out", "SaveVideo", {"video": ["cv", 0], "filename_prefix": tag, "format": "mp4", "codec": "h264"})
    elif "SaveWEBM" in cls:
        add("out", "SaveWEBM", {"images": ["dec", 0], "filename_prefix": tag, "codec": "vp9", "fps": gen_fps, "crf": 18})
    else:
        add("out", "SaveAnimatedWEBP", {"images": ["dec", 0], "filename_prefix": tag, "fps": gen_fps,
                                        "lossless": False, "quality": 90, "method": "default"})
    return g

def resolve_combos(g):
    for nid, node in g.items():
        ct = node["class_type"]
        info = (OI.get(ct, {}).get("input") or {})
        for sec in ("required", "optional"):
            for k, spec in (info.get(sec) or {}).items():
                if k not in node["inputs"]:
                    continue
                if isinstance(spec, list) and spec and isinstance(spec[0], list):
                    v = node["inputs"][k]
                    if not isinstance(v, str) or v in spec[0]:
                        continue
                    cands = [o for o in spec[0] if isinstance(o, str)
                             and (o == v or o.endswith("/" + v) or os.path.basename(o) == v)]
                    if len(cands) == 1:
                        node["inputs"][k] = cands[0]

def run_graph(LEN, STEPS, W, H, cfg, seed, tag, prompt_txt, hi_name, lo_name, budget_s, lora_hi, lora_lo, img_name="start.png"):
    g = build_graph(LEN, STEPS, W, H, cfg, seed, tag, prompt_txt, hi_name, lo_name, lora_hi, lora_lo, img_name)
    resolve_combos(g)
    log("submitting", tag, f"({LEN}f @ {CFG_PROFILE['gen_fps']}fps, {STEPS} steps, img={img_name}, budget={budget_s}s)")
    t = time.time()
    try:
        res = http_json("http://127.0.0.1:8188/prompt", {"prompt": g, "client_id": "p15"}, timeout=120)
    except Exception as e:
        return {"error": "prompt rejected", "body": str(e)[:1500]}
    pid = res.get("prompt_id")
    if not pid:
        return {"error": "no prompt_id"}
    last_log = time.time()
    while time.time() - t < budget_s:
        time.sleep(10)
        try:
            h = http_json(f"http://127.0.0.1:8188/history/{pid}", timeout=30)
        except Exception:
            continue
        if pid in h:
            entry = h[pid]
            status = entry.get("status", {})
            files = []
            for node_out in (entry.get("outputs") or {}).values():
                for key in ("images", "gifs", "videos", "video"):
                    for f in node_out.get(key, []) or []:
                        if isinstance(f, dict) and f.get("filename"):
                            files.append(os.path.join(COMBO, "output", f.get("subfolder", ""), f["filename"]))
            out = {"gen_s": round(time.time() - t, 1), "status": status.get("status_str"), "files": files}
            if not files:
                out["messages"] = str(status.get("messages"))[-800:]
            log("done", tag, "in", out["gen_s"], "s ->", files)
            return out
        if time.time() - last_log > 180:
            last_log = time.time()
            log("still running", tag, round(time.time() - t, 1), "s")
        if time.time() - T0 > WALL_S:
            log("[WALL] reloj duro alcanzado durante", tag)
            try:
                http_json("http://127.0.0.1:8188/interrupt", {}, timeout=15)
            except Exception:
                pass
            return {"error": "wall clock hit", "elapsed": round(time.time() - t, 1)}
    return {"error": "timeout", "elapsed": round(time.time() - t, 1)}

# ---------------- VIDEO Y AUDIO ----------------
def ffdur(p):
    d = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                        "-of", "default=nk=1:nw=1", p], capture_output=True, text=True).stdout.strip()
    try:
        return float(d)
    except Exception:
        return 0.0

def extract_last_frame_png(mp4, dst_png):
    subprocess.run(["ffmpeg", "-y", "-sseof", "-0.08", "-i", mp4, "-frames:v", "1", dst_png],
                   capture_output=True)
    ok = os.path.exists(dst_png) and os.path.getsize(dst_png) > 5000
    log("last_frame PNG", os.path.basename(dst_png), "ok" if ok else "FAILED")
    return dst_png if ok else None

def measure(mp4, still_img, tag):
    st = {}
    dur = ffdur(mp4)
    st["duration"] = round(dur, 3)
    st["mb"] = round(os.path.getsize(mp4) / 1e6, 2)
    for name, ss in [("first", "0"), ("mid", str(dur / 2))]:
        p = f"/tmp/{tag}_{name}.png"
        subprocess.run(["ffmpeg", "-y", "-ss", ss, "-i", mp4, "-frames:v", "1", p], capture_output=True)
        if os.path.exists(p):
            from PIL import Image
            im = Image.open(p).convert("RGB")
            st[f"ssim_still_{name}"] = luma_ssim(im, still_img)
            if name == "first":
                st["size"] = im.size
    # ultimo cuadro con -sseof: restar 0.06s caia FUERA del clip (dur-0.06 = 5.002 > inicio del ultimo
    # cuadro 5.000, porque 1/16s = 0.0625 por cuadro) y ffmpeg devolvia cero frames sin error.
    pl = f"/tmp/{tag}_last.png"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-sseof", "-0.20", "-i", mp4,
                    "-frames:v", "1", "-update", "1", pl], capture_output=True)
    if os.path.exists(pl):
        from PIL import Image
        st["ssim_still_last"] = luma_ssim(Image.open(pl).convert("RGB"), still_img)
    else:
        st["ssim_still_last"] = None
        log(f"[WARN] sin ultimo cuadro en {tag}: el guard va a re-anclar por las dudas")
    return st

def stage_audio(target_seconds):
    max_tokens = max(250, int((target_seconds + 0.5) * 50))
    log(f"--- STAGE D: MusicGen-medium ({target_seconds:.1f}s -> {max_tokens} tokens) ---")
    st = {}
    t = time.time()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers", "accelerate", "scipy", "sentencepiece"],
                   capture_output=True, text=True)
    import numpy as np
    import scipy.io.wavfile as wav
    from transformers import AutoProcessor, MusicgenForConditionalGeneration
    mid = "facebook/musicgen-medium"
    proc = AutoProcessor.from_pretrained(mid)
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = MusicgenForConditionalGeneration.from_pretrained(mid, torch_dtype=dtype).to(dev).eval()
    st["load_s"] = round(time.time() - t, 1)

    inputs = proc(text=[AUDIO_PROMPT], return_tensors="pt", padding=True).to(dev)
    t = time.time()
    with torch.no_grad():
        audio = model.generate(**inputs, do_sample=True, guidance_scale=3.0, max_new_tokens=max_tokens)
    st["gen_s"] = round(time.time() - t, 1)
    sr = model.config.audio_encoder.sampling_rate
    ar = audio[0, 0].float().cpu().numpy()
    path = os.path.join(OUT, "p16_audio.wav")
    wav.write(path, rate=sr, data=(np.clip(ar, -1, 1) * 32767).astype("int16"))
    st.update(sample_rate=sr, seconds=round(len(ar) / sr, 2), path=path)
    log("audio ok", json.dumps(st))
    del model
    gc.collect(); torch.cuda.empty_cache()
    return st

def assemble_final(clips, wav_path):
    trimmed = [clips[0]]
    for idx, c in enumerate(clips[1:], start=2):
        tc = f"/tmp/trim_{idx}.mp4"
        trim_s = round(1.0 / CFG_PROFILE["gen_fps"], 4)
        subprocess.run(["ffmpeg", "-y", "-ss", str(trim_s), "-i", c, "-c:v", "libx264",
                        "-crf", "16", "-pix_fmt", "yuv420p", "-an", tc], capture_output=True)
        trimmed.append(tc if os.path.exists(tc) else c)

    lst = os.path.join(OUT, "p16_list.txt")
    with open(lst, "w") as f:
        for c in trimmed:
            f.write(f"file '{c}'\n")

    cat = os.path.join(OUT, "p16_cat.mp4")
    subprocess.run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", lst,
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", "-an", cat], capture_output=True)
    dur = ffdur(cat)

    # Duracion objetivo: estirar con tpad (congela el ultimo cuadro) o recortar. 0 tokens.
    if TARGET_S and dur > 0:
        if 0 < TARGET_S - dur <= 1.6:
            padf = os.path.join(OUT, "p16_pad.mp4")
            pad = TARGET_S - dur
            subprocess.run(["ffmpeg", "-y", "-i", cat, "-vf", f"tpad=stop_mode=clone:stop_duration={pad:.4f}",
                            "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p", "-an", padf], capture_output=True)
            if os.path.exists(padf) and ffdur(padf) > dur:
                cat = padf
                dur = ffdur(cat)
                log("padded to target", round(dur, 3), "s with", round(pad, 3), "s of tail")
        elif dur > TARGET_S + 0.02:
            trimf = os.path.join(OUT, "p16_trim.mp4")
            subprocess.run(["ffmpeg", "-y", "-t", f"{TARGET_S:.4f}", "-i", cat,
                            "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p", "-an", trimf], capture_output=True)
            if os.path.exists(trimf) and ffdur(trimf) > 0:
                cat = trimf
                dur = ffdur(cat)
                log("trimmed to target", round(dur, 3), "s")
        else:
            log("[WARN] concat", round(dur, 3), "s too far from target", TARGET_S, "- no pad/trim")
    dur = ffdur(cat)

    final_720 = os.path.join(OUT, "p16_720.mp4")
    vf = f"scale=720:1280:force_original_aspect_ratio=increase,crop=720:1280,fps={CFG_PROFILE['out_fps']}"
    if wav_path and os.path.exists(wav_path):
        fade_out = max(0.0, dur - 0.8)
        af = f"afade=t=in:st=0:d=0.4,afade=t=out:st={fade_out:.2f}:d=0.8,volume=0.85"
        subprocess.run(["ffmpeg", "-y", "-i", cat, "-i", wav_path,
                        "-vf", vf, "-c:v", "libx264", "-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p",
                        "-c:a", "aac", "-b:a", "128k", "-af", af, "-shortest", "-movflags", "+faststart", final_720],
                       capture_output=True)
    else:
        subprocess.run(["ffmpeg", "-y", "-i", cat,
                        "-vf", vf, "-c:v", "libx264", "-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", final_720], capture_output=True)

    return {"file": final_720, "duration_s": round(ffdur(final_720), 3),
            "mb": round(os.path.getsize(final_720) / 1e6, 2) if os.path.exists(final_720) else 0}

def contact_sheet(mp4, dst, n=9):
    d = ffdur(mp4)
    if not d:
        return None
    cmd = ["ffmpeg", "-y"]
    for i in range(n):
        cmd += ["-ss", f"{d * i / n:.2f}", "-i", mp4]
    filt = "".join(f"[{i}:v]scale=180:-1[v{i}];" for i in range(n)) + "".join(f"[v{i}]" for i in range(n)) + f"hstack=inputs={n}"
    cmd += ["-filter_complex", filt, "-frames:v", "1", dst]
    subprocess.run(cmd, capture_output=True)
    return dst if os.path.exists(dst) else None

# ==================== EJECUCION PRINCIPAL ====================
try:
    _raw, _src = load_seed()
    SEED_IMG = fetch_seed(_raw, _src)
    metrics["seed"] = {"src": _src, "size": list(SEED_IMG.size)}
    save_metrics()
    stage_setup()
    metrics["stages"]["setup"] = {"ok": True}
    GGUF = stage_download()
    metrics["stages"]["download"] = GGUF
    save_metrics()

    from PIL import Image
    # La URL manda: un archivo descargado es inspeccionable y falla fuerte si esta mal.
    # El base64 queda solo de respaldo (se decodifica, pero no se puede volver a mirar).
    STILL = SEED_IMG
    STILL_SRC = _src
    if STILL is None:
        raise ValueError("No hay imagen semilla: load_seed() no devolvio ninguna imagen.")
    STILL.save(os.path.join(COMBO, "input", "start.png"))
    os.makedirs(OUT, exist_ok=True)
    STILL.save(os.path.join(OUT, "seed_used.png"))
    metrics["seed"] = {"src": STILL_SRC, "size": list(STILL.size)}

    if start_server():
        try:
            OI = http_json("http://127.0.0.1:8188/object_info", timeout=300)
            hi = GGUF["gguf_high"]; lo = GGUF["gguf_low"]
            hi_name = "HighNoise/" + hi if os.path.exists(os.path.join(COMBO, "models", "unet", "HighNoise", hi)) else hi
            lo_name = "LowNoise/" + lo if os.path.exists(os.path.join(COMBO, "models", "unet", "LowNoise", lo)) else lo
            lh = "lightning/wan22_i2v_light_hi.safetensors"
            ll = "lightning/wan22_i2v_light_lo.safetensors"

            W, H = 480, 832
            FRAMES = CFG_PROFILE["frames_per_act"]
            STEPS = CFG_PROFILE["steps"]
            BUDGET = CFG_PROFILE["budget_per_act"]

            T_GEN = time.time()
            clips = []
            current_img = "start.png"

            for act_idx, act_prompt in enumerate(PROMPTS, start=1):
                if time.time() - T0 > ACT_START_DEADLINE:
                    log("[WALL] sin tiempo para el acto", act_idx, "- corto la cadena con", len(clips), "actos")
                    break
                tag = f"p16_act{act_idx}"
                res = run_graph(FRAMES, STEPS, W, H, 1.0, 100 + act_idx, tag, act_prompt,
                                hi_name, lo_name, BUDGET, lh, ll, img_name=current_img)
                metrics["stages"][tag] = res
                save_metrics()

                if not res.get("files"):
                    log(f"[AVISO] {tag} no genero archivo, deteniendo cadena en {len(clips)} actos.")
                    break

                mp4_act = os.path.join(OUT, f"{tag}.mp4")
                shutil.copy(res["files"][0], mp4_act)
                m = measure(mp4_act, STILL, tag)
                res["measure"] = m
                log(f"{tag} metrics:", json.dumps(m))
                clips.append(mp4_act)

                if act_idx < len(PROMPTS):
                    next_img_name = f"start_act{act_idx + 1}.png"
                    next_img_path = os.path.join(COMBO, "input", next_img_name)
                    last_ssim = m.get("ssim_still_last")
                    if last_ssim is None or last_ssim < 0.45:
                        log(f"[GUARD] SSIM ultimo cuadro = {last_ssim} (<0.45 o faltante), re-anclo el acto {act_idx+1} a start.png")
                        current_img = "start.png"
                    elif extract_last_frame_png(mp4_act, next_img_path):
                        current_img = next_img_name
                    else:
                        current_img = "start.png"

            log("Total video acts:", len(clips), "GPU time:", round(time.time() - T_GEN), "s")
            metrics["chain"] = {"clips": clips, "gen_s": round(time.time() - T_GEN)}
            save_metrics()

            if clips:
                stop_server()
                gc.collect(); torch.cuda.empty_cache()

                temp_fin = assemble_final(clips, None)
                total_dur = temp_fin["duration_s"]
                try:
                    au = stage_audio(total_dur)
                except Exception as e:
                    log("[WARN] audio fallo, entrego sin audio:", str(e)[:400])
                    au = {}
                    metrics["stages"]["audio"] = {"error": str(e)[:800]}
                    gc.collect(); torch.cuda.empty_cache()
                else:
                    metrics["stages"]["audio"] = au
                save_metrics()

                fin = assemble_final(clips, au.get("path") if au else None)
                fin["sheet"] = contact_sheet(fin["file"], os.path.join(OUT, "p16_sheet.jpg"))
                fin["ssim_final"] = measure(fin["file"], STILL, "p16_final")
                metrics["final"] = fin
                save_metrics()
                log("FINAL DELIVERABLE:", json.dumps(fin))
            else:
                metrics["chain"] = {"clips": [], "error": "ningun acto genero archivo"}
                save_metrics()
        finally:
            stop_server()
    else:
        metrics["stages"]["server"] = {"error": "server did not start"}

except Exception:
    traceback.print_exc()
    metrics["stages"]["fatal_error"] = traceback.format_exc()[-1200:]

finally:
    save_metrics()
    try:
        sump = os.path.join(OUT, "p16_summary.txt")
        with open(sump, "w") as f:
            f.write(f"fin: {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
            f.write(f"elapsed_s: {round(time.time()-T0)}\n")
            f.write(json.dumps(metrics.get("final", {}), indent=1) + "\n")
            f.write(json.dumps(metrics.get("chain", {}), indent=1) + "\n")
    except Exception:
        pass
    log("=== DONE in", round(time.time() - T0), "s ===")
