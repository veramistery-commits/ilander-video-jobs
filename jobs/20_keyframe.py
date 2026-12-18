import os, sys, time, json, io, gc, subprocess, shutil, traceback, hashlib, urllib.request
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

T0 = time.time()

# === 1. RUTAS DINAMICAS ===
OUT = "/content/out" if os.path.isdir("/content") else "/kaggle/working"
os.makedirs(OUT, exist_ok=True)
COMBO = "/tmp/ComfyUI"
MET = os.path.join(OUT, "p19_metrics.json")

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

# === 3. DATOS DEL JOB (MISION) ===
SEED_REL = "assets/seed_480x832.png"
SEED_RAW = (
    "https://raw.githubusercontent.com/veramistery-commits/ilander-video-jobs/"
    "main/assets/seed_480x832.png"
)
SEED_SHA256 = "d47a440ed148"  # prefijo o hash completo esperado (solo avisa si difiere)

# Resolucion de generacion de keyframes (multiplo de 64, proporcion exacta 9:16)
W_KF, H_KF = 704, 1216
STEPS_KF = 20
GUIDANCE_KF = 2.5
BASE_SEED = 4201

# Ediciones encadenadas con FLUX.1 Kontext: cada paso parte del keyframe anterior
KEYFRAME_STEPS = [
    {
        "name": "kf1",
        "from_prev": False,  # parte de la imagen base limpia (kf_base.png)
        "prompt": (
            "Keep the exact same woman, face, dark auburn wavy hair, deep green wool coat and cream knit scarf "
            "from the reference image; place her standing still in a cozy warm living room in front of a decorated "
            "Christmas tree with warm golden lights, soft indoor lamplight, photorealistic portrait, sharp focus, 9:16"
        ),
    },
    {
        "name": "kf2",
        "from_prev": True,   # parte de kf1
        "prompt": (
            "Keep the exact same woman, face, outfit, lighting and Christmas tree background from the reference image; "
            "she gently turns her head and gaze slightly to the right to admire the warm golden lights on the tree, "
            "serene expression, natural photorealistic photography, 9:16"
        ),
    },
    {
        "name": "kf3",
        "from_prev": True,   # parte de kf2
        "prompt": (
            "Keep the exact same woman, face, outfit, lighting and Christmas tree background from the reference image; "
            "she raises one hand gracefully to gently point toward a glowing golden ornament on the Christmas tree, "
            "natural hand anatomy, photorealistic portrait, 9:16"
        ),
    },
    {
        "name": "kf4",
        "from_prev": True,   # parte de kf3
        "prompt": (
            "Keep the exact same woman, face, outfit, lighting and Christmas tree background from the reference image; "
            "she lowers her hand back to a relaxed posture and looks directly into the camera lens with a warm gentle smile, "
            "photorealistic portrait, sharp focus, 9:16"
        ),
    },
]

# === 4. CARGA Y AUDITORIA DE IMAGEN BASE ===
SEED_CANDIDATES = [
    os.path.join("assets", "seed_480x832.png"),
    os.path.join("..", "assets", "seed_480x832.png"),
    "/content/ilander-video-jobs/assets/seed_480x832.png",
    "/content/assets/seed_480x832.png",
]
try:
    _HERE = os.path.dirname(os.path.abspath(__file__))
    SEED_CANDIDATES += [
        os.path.join(_HERE, "assets", "seed_480x832.png"),
        os.path.join(_HERE, "..", "assets", "seed_480x832.png"),
    ]
except Exception:
    pass

def load_base():
    for p in SEED_CANDIDATES:
        if os.path.isfile(p) and os.path.getsize(p) > 2000:
            raw = open(p, "rb").read()
            log(f"[BASE] local: {os.path.abspath(p)} ({len(raw)} bytes)")
            return raw, f"local:{p}"
    log("[BASE] no hay copia local; bajo del raw del repo")
    last = ""
    for intento in range(1, 4):
        try:
            req = urllib.request.Request(SEED_RAW, headers={"User-Agent": "Mozilla/5.0"})
            raw = urllib.request.urlopen(req, timeout=90).read()
            if len(raw) >= 2000:
                return raw, "repo-raw"
            last = f"{len(raw)} bytes: " + raw[:120].decode("utf-8", "ignore")
        except Exception as e:
            last = f"{type(e).__name__}: {e}"
        log(f"[BASE] intento {intento}/3 fallo ({last}); reintento en 5s")
        time.sleep(5)
    raise SystemExit(f"[BASE] no pude bajar el raw del repo ({last}).")

def prepare_base(raw, src):
    from PIL import Image
    import numpy as np

    got = hashlib.sha256(raw).hexdigest()
    if SEED_SHA256 and not got.startswith(SEED_SHA256):
        log(f"[BASE][AVISO] sha distinto: esperaba {SEED_SHA256[:12]}, llego {got[:12]}")
    else:
        log(f"[BASE] sha ok ({got[:12]}), origen {src}")
    metrics["base_sha256"] = got

    im = Image.open(io.BytesIO(raw)).convert("RGB")
    w, h = im.size
    cw = min(w, int(round(h * W_KF / H_KF)))
    ch = min(h, int(round(cw * H_KF / W_KF)))
    x = (w - cw) // 2
    y = max(0, min(int((h - ch) * 0.35), h - ch))
    im = im.crop((x, y, x + cw, y + ch)).resize((W_KF, H_KF), Image.LANCZOS)

    # Guard anti-costura
    a = np.asarray(im.convert("L")).astype(float)
    for axis, name in ((0, "horizontal"), (1, "vertical")):
        d = np.abs(np.diff(a, axis=axis)).mean(axis=1 - axis)
        if name == "vertical":
            d[:8] = 0
            d[-8:] = 0
        i = int(np.argmax(d))
        v = float(d[i])
        med = float(np.median(d))
        log(f"base {name}: salto max {v:.1f} en linea {i+1} (mediana {med:.1f})")
        if v >= 35 and (v / max(med, 0.01)) >= 8:
            raise SystemExit(f"[BASE] costura detectada ({name} linea {i+1}: {v:.1f} vs {med:.1f}).")

    log(f"base lista: {im.size}")
    return im

# === 5. SETUP Y DESCARGA DE MODELOS KONTEXT ===
import torch

def sh(cmd, cwd=None, timeout=None):
    log("$", " ".join(cmd[:6]), "..." if len(cmd) > 6 else "")
    r = subprocess.run(cmd, cwd=cwd, timeout=timeout, capture_output=True, text=True)
    if r.returncode != 0:
        log("  rc", r.returncode, (r.stderr or "")[-600:])
    return r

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

def stage_download():
    log("--- STAGE B: modelos de Kontext ---")
    from huggingface_hub import hf_hub_download
    log("libre en /tmp:", disk_free("/tmp"), "GB")

    t = time.time()
    unet_path = hf_hub_download(
        "bullerwins/FLUX.1-Kontext-dev-GGUF",
        "flux1-kontext-dev-Q4_K_M.gguf",
        local_dir=os.path.join(COMBO, "models", "unet"),
    )
    log("kontext", os.path.basename(unet_path), round(os.path.getsize(unet_path) / 1e9, 2), "GB en", round(time.time() - t, 1), "s")

    t = time.time()
    clip_l = hf_hub_download(
        "comfyanonymous/flux_text_encoders",
        "clip_l.safetensors",
        local_dir=os.path.join(COMBO, "models", "clip"),
    )
    t5 = hf_hub_download(
        "comfyanonymous/flux_text_encoders",
        "t5xxl_fp8_e4m3fn_scaled.safetensors",
        local_dir=os.path.join(COMBO, "models", "clip"),
    )
    vae = hf_hub_download(
        "Comfy-Org/flux_dev",
        "split_files/vae/ae.safetensors",
        local_dir=os.path.join(COMBO, "models", "vae"),
    )
    log("text encoders + vae listos en", round(time.time() - t, 1), "s")
    return {
        "unet": os.path.basename(unet_path),
        "clip_l": os.path.basename(clip_l),
        "t5": os.path.basename(t5),
        "vae": os.path.relpath(vae, os.path.join(COMBO, "models", "vae")),
    }

# === 6. SERVIDOR COMFYUI Y GRAFO KONTEXT ===
SRV = None
OI = {}

def http_json(url, payload=None, timeout=60):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")
        raise RuntimeError(f"HTTP {e.code} {url}: {body[:2000]}")

def start_server():
    global SRV
    GPU_NAME = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    VRAM_GB = round(torch.cuda.mem_get_info(0)[1] / 1e9, 2) if torch.cuda.is_available() else 0.0
    # ComfyUI 2026 ya no usa --normalvram; gestiona dynamic VRAM automaticamente
    flags = []
    log(f"GPU: {GPU_NAME} {VRAM_GB} GB flags {flags}")
    log("--- STAGE C: ComfyUI ---")

    logf = open("/tmp/comfy.log", "w")
    cmd = [
        sys.executable, "main.py",
        "--listen", "127.0.0.1",
        "--port", "8188",
        "--preview-method", "none",
        "--disable-auto-launch",
    ] + flags
    SRV = subprocess.Popen(cmd, cwd=COMBO, stdout=logf, stderr=subprocess.STDOUT)

    for i in range(180):
        # Si el proceso murio, abortar en 1s en vez de esperar los 3 minutos
        if SRV.poll() is not None:
            logf.flush()
            tail = open("/tmp/comfy.log").read()[-1500:]
            log(f"server termino prematuramente (rc={SRV.returncode}); cola del log:\n{tail}")
            return False
        try:
            http_json("http://127.0.0.1:8188/system_stats", timeout=5)
            log("server arriba en", i, "s")
            return True
        except Exception:
            time.sleep(1)

    log("server timeout; cola del log:", open("/tmp/comfy.log").read()[-1500:])
    return False

def stop_server():
    global SRV
    if not SRV:
        return
    try:
        SRV.terminate()
        SRV.wait(timeout=20)
        log("comfy detenido")
    except Exception:
        try:
            SRV.kill()
        except Exception:
            pass
    SRV = None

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
                    cands = [
                        o for o in spec[0]
                        if isinstance(o, str) and (o == v or o.endswith("/" + v) or os.path.basename(o) == v)
                    ]
                    if len(cands) == 1:
                        node["inputs"][k] = cands[0]

def build_kontext_graph(models, ref_image_name, prompt_txt, seed, tag):
    cls = set(OI.keys())
    UNET = "UnetLoaderGGUF" if "UnetLoaderGGUF" in cls else "UNETLoaderGGUF"

    g = {
        "1": {"class_type": UNET, "inputs": {"unet_name": models["unet"]}},
        "2": {
            "class_type": "DualCLIPLoader",
            "inputs": {
                "clip_name1": models["clip_l"],
                "clip_name2": models["t5"],
                "type": "flux",
            },
        },
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": models["vae"]}},
        "4": {"class_type": "LoadImage", "inputs": {"image": ref_image_name}},
        "5": {"class_type": "VAEEncode", "inputs": {"pixels": ["4", 0], "vae": ["3", 0]}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": prompt_txt}},
        "7": {"class_type": "FluxGuidance", "inputs": {"conditioning": ["6", 0], "guidance": GUIDANCE_KF}},
        "8": {
            "class_type": "ReferenceLatent",
            "inputs": {"conditioning": ["7", 0], "latent": ["5", 0]},
        },
        "9": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": ""}},
        "10": {"class_type": "EmptySD3LatentImage", "inputs": {"width": W_KF, "height": H_KF, "batch_size": 1}},
        "11": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["1", 0],
                "seed": seed,
                "steps": STEPS_KF,
                "cfg": 1.0,
                "sampler_name": "euler",
                "scheduler": "simple",
                "positive": ["8", 0],
                "negative": ["9", 0],
                "latent_image": ["10", 0],
                "denoise": 1.0,
            },
        },
        "12": {"class_type": "VAEDecode", "inputs": {"samples": ["11", 0], "vae": ["3", 0]}},
        "13": {"class_type": "SaveImage", "inputs": {"images": ["12", 0], "filename_prefix": tag}},
    }
    resolve_combos(g)
    return g

def run_kontext_step(models, ref_img, prompt_txt, seed, tag, timeout_s=600):
    g = build_kontext_graph(models, ref_img, prompt_txt, seed, tag)
    log(f"generando {tag} (ref={ref_img}, seed={seed}, steps={STEPS_KF})...")
    t0 = time.time()
    res = http_json("http://127.0.0.1:8188/prompt", {"prompt": g, "client_id": "p19"}, timeout=60)
    pid = res["prompt_id"]

    while time.time() - t0 < timeout_s:
        time.sleep(3)
        h = http_json(f"http://127.0.0.1:8188/history/{pid}", timeout=30)
        if pid in h:
            entry = h[pid]
            imgs = entry.get("outputs", {}).get("13", {}).get("images", [])
            if not imgs:
                raise RuntimeError(f"{tag} termino sin imagen: {entry.get('status')}")
            fname = imgs[0]["filename"]
            sub = imgs[0].get("subfolder", "")
            src_path = os.path.join(COMBO, "output", sub, fname)
            log(f"{tag} listo en {round(time.time() - t0, 1)}s -> {fname}")
            return src_path
    raise TimeoutError(f"Timeout generando {tag}")

def make_grid(img_paths, dst_jpg):
    from PIL import Image
    ims = [Image.open(p).convert("RGB").resize((352, 608), Image.LANCZOS) for p in img_paths]
    grid = Image.new("RGB", (352 * len(ims), 608))
    for idx, im in enumerate(ims):
        grid.paste(im, (idx * 352, 0))
    grid.save(dst_jpg, quality=92)
    return dst_jpg

# === 7. EJECUCION PRINCIPAL ===
try:
    raw, src = load_base()
    base_im = prepare_base(raw, src)

    stage_setup()
    models = stage_download()

    base_in = os.path.join(COMBO, "input", "kf_base.png")
    base_im.save(base_in)
    base_im.save(os.path.join(OUT, "kf_base.png"))
    log(f"base para Kontext: {base_in} {base_im.size}")

    if not start_server():
        raise RuntimeError("ComfyUI no arranco")

    try:
        OI = http_json("http://127.0.0.1:8188/object_info", timeout=180)
        if "ReferenceLatent" not in OI:
            raise RuntimeError("Esta version de ComfyUI no tiene el nodo ReferenceLatent requerido por Kontext.")

        generated_out = []
        prev_input_name = "kf_base.png"

        for idx, step in enumerate(KEYFRAME_STEPS):
            name = step["name"]
            ref_name = prev_input_name if step["from_prev"] else "kf_base.png"
            out_png = run_kontext_step(models, ref_name, step["prompt"], BASE_SEED + idx, name)

            # Guardar en /content/out/ y copiar a ComfyUI/input/ para el siguiente paso
            dst_out = os.path.join(OUT, f"{name}.png")
            shutil.copy2(out_png, dst_out)
            generated_out.append(dst_out)

            next_in_name = f"{name}.png"
            shutil.copy2(out_png, os.path.join(COMBO, "input", next_in_name))
            prev_input_name = next_in_name
            metrics["stages"][name] = {"file": dst_out, "ref": ref_name}
            save_metrics()

        grid_path = make_grid(generated_out, os.path.join(OUT, "keyframes_grid.jpg"))
        metrics["final"] = {"keyframes": generated_out, "grid": grid_path}
        save_metrics()
        log("KEYFRAMES COMPLETADOS:", json.dumps(metrics["final"]))
    finally:
        stop_server()

except Exception:
    traceback.print_exc()
    metrics["stages"]["fatal_error"] = traceback.format_exc()[-1500:]
finally:
    save_metrics()
    log("=== FIN en", round(time.time() - T0), "s ===")
