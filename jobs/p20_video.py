#!/usr/bin/env python3
"""
p20_video — Etapa 2: keyframes -> video.

Entra: done/kf/K0.png, K1.png, K2.png (los de p18, ya generados con Kontext).
Sale:  tres tramos encadenados K0->K1, K1->K2, K2->K0 + master 16.000000s 720x1280 con audio.

Motor: Wan2.2 I2V-A14B GGUF Q4_K_M + LoRA Lightning 4 pasos, 480x832, 85 cuadros a 16fps.
      El ultimo cuadro se ancla con WanFirstLastFrameToVideo (mask pin).

Honestidad sobre el motor: el A14B esta entrenado start-only. El cuadro final se fija por
mascara, no porque el modelo lo haya aprendido. Por eso hay un smoke de 9 cuadros: si el
final no aterriza en el keyframe, el run corta antes de gastar los tres tramos.

Uso normal (notebook de Z85): se deja en jobs/p20_video.py y el notebook lo levanta.
Modo local sin GPU:  P20_DRY=1 python3 jobs/p20_video.py
"""
import os, sys, time, json, subprocess, shutil, traceback, urllib.request, hashlib, gc

T0 = time.time()
DRY = os.environ.get("P20_DRY") == "1"

OUT = "/tmp/p20dry" if DRY else ("/content/out" if os.path.isdir("/content") else "/kaggle/working")
os.makedirs(OUT, exist_ok=True)
COMBO = "/tmp/ComfyUI"
MET = os.path.join(OUT, "p20_metrics.json")

# ==================== 1. DATOS DEL JOB ====================
REPO_RAW = ("https://raw.githubusercontent.com/veramistery-commits/ilander-video-jobs/main/")

# sha256 medidos por mi el 18/12 sobre los archivos que dejó el run de p18.
KF = {
    "K0": {"sha256": "0725ae7fe71331d7d0da7d3b97f30064d60722438cfa295913bef325019f5e30",
           "cands": ["done/kf/K0.png", "kf/K0.png", "../done/kf/K0.png"]},
    "K1": {"sha256": "fdd5ba1dd82dd454d88ae8be96797882c417267c2bdf0312017b0ecd9b89da67",
           "cands": ["done/kf/K1.png", "kf/K1.png", "../done/kf/K1.png"]},
    "K2": {"sha256": "ccedf8495318384166f21c7348fd52bf146e01f7dc2f46ae850d4182727692b0",
           "cands": ["done/kf/K2.png", "kf/K2.png", "../done/kf/K2.png"]},
}

# Tres tramos que empiezan y terminan en una imagen. La cadena cierra en K0 (su retrato).
# Prompts cortos a proposito: con los dos extremos anclados, el texto solo dice QUE pasa en el medio.
SEGMENTS = [
    ("K0", "K1",
     "Photorealistic medium close-up of a young woman with pale skin and shoulder-length dark wavy hair, deep green "
     "military-style wool coat with brass buttons over a ruffled cream high-collared blouse, standing in front of a "
     "Christmas tree that is soft warm golden bokeh behind her. She turns her head very slightly toward the tree and "
     "her eyes follow the warm lights. Shoulders still, slow breathing, hands out of frame, camera locked on a tripod, "
     "no camera movement, consistent face, outfit and lighting, cinematic vertical 9:16"),
    ("K1", "K2",
     "Photorealistic medium close-up of the same young woman, same dark wavy hair, same deep green coat with brass "
     "buttons and cream high-collared blouse, same soft warm golden bokeh of Christmas lights behind her. She turns "
     "her head back to the lens and her closed lips ease into a small warm smile. Shoulders still, one slow breath, "
     "hands out of frame, camera locked on a tripod, no camera movement, consistent face, outfit and lighting, "
     "cinematic vertical 9:16"),
    ("K2", "K0",
     "Photorealistic medium close-up of the same young woman, same dark wavy hair, same deep green coat with brass "
     "buttons and cream high-collared blouse, same soft warm golden bokeh of Christmas lights behind her. Her small "
     "smile settles back into a calm neutral expression, eyes on the lens, one slow blink and one breath. Shoulders "
     "still, hands out of frame, camera locked on a tripod, no camera movement, consistent face, outfit and lighting, "
     "cinematic vertical 9:16"),
]

NEG = ("extra fingers, fused fingers, mutated hands, missing limbs, floating objects, disappearing objects, "
       "morphing face, different person, blurry, fast erratic motion, motion blur, jump cut, seam, tiling artifact, "
       "text, watermark, low quality")

AUDIO_PROMPT = "warm cozy christmas jazz, brushed drums, upright bass, mellow piano, 92 bpm, instrumental, clean mix"

W, H = 480, 832
GEN_FPS = 16
OUT_FPS = 30
STEPS = 4          # Lightning rank64 esta entrenado a 4; subir a 6 cuesta +50%
CFG = 1.0          # con cfg 1.0 el negativo NO hace nada (no hay CFG): no prometer anatomia por prompt
FRAMES = 85        # 85 = 4*21+1 (Wan exige 4n+1). 85/16 = 5.3125s por tramo
TARGET_S = 16.0
BUDGET_PER_CLIP = 2200      # medido en p15: 81f x 4 pasos = ~995s. 85f -> ~1.045s. 2.200 deja aire
WALL_S = 7200               # reloj duro del job (2h): 3 tramos x 2.200 + setup entra holgado
MIN_FREE_GB = 26.0          # 19,3 GB de modelos Wan + LoRA + margen

SMOKE_FRAMES = 9
SMOKE_STEPS = 2
SMOKE_MIN_SSIM_END = 0.50   # si el ultimo cuadro no cae cerca del keyframe final, el pin no funciona

# ==================== 2. LOG Y METRICAS ====================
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

if os.path.isdir("/content") and not DRY and not isinstance(sys.stdout, LiveLogger):
    try:
        sys.stdout = sys.stderr = LiveLogger("/content/run.log")
    except Exception:
        pass

def log(*a):
    print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)

metrics = {"stages": {}}

def save_metrics():
    if DRY:
        return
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

def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def sh(cmd, cwd=None, timeout=None, env=None):
    log("$", " ".join(cmd[:6]), "..." if len(cmd) > 6 else "")
    r = subprocess.run(cmd, cwd=cwd, env=env, timeout=timeout, capture_output=True, text=True)
    if r.returncode != 0:
        log("  rc", r.returncode, (r.stderr or "")[-400:])
    return r

# ==================== 3. KEYFRAMES (guard antes de bajar 19 GB) ====================
def local_path_for(name):
    for rel in KF[name]["cands"]:
        if os.path.exists(rel):
            return rel
        alt = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", rel)
        if os.path.exists(alt):
            return os.path.abspath(alt)
    return None

def fetch(path_or_url, dst):
    if path_or_url.startswith("http"):
        req = urllib.request.Request(path_or_url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=120) as r, open(dst, "wb") as f:
            shutil.copyfileobj(r, f)
    else:
        shutil.copyfile(path_or_url, dst)
    return dst

def check_kf(name, path, expect_sha=None):
    """Guard. Se prueba del lado que DEBE fallar: sha equivocado tiene que cortar aca."""
    expect = expect_sha or KF[name]["sha256"]
    if not path or not os.path.exists(path):
        raise RuntimeError(f"keyframe {name}: no existe ({path})")
    got = sha256_of(path)
    if got != expect:
        raise RuntimeError(f"keyframe {name}: sha256 no coincide. esperado {expect[:12]}, "
                           f"encontrado {got[:12]} ({path}). No bajo modelos con una base dudosa.")
    from PIL import Image
    im = Image.open(path)
    if list(im.size) != [W, H]:
        raise RuntimeError(f"keyframe {name}: tamano {im.size}, se esperaba {(W, H)}")
    return im.convert("RGB")

def load_keyframes():
    log("--- STAGE 0: keyframes de p18 ---")
    imgs = {}
    st = {}
    for name in ("K0", "K1", "K2"):
        p = local_path_for(name)
        src = p or (REPO_RAW + "done/kf/" + name + ".png")
        tmp = os.path.join("/tmp", f"kf_{name}.png")
        if not p:
            log("bajando", src)
            fetch(src, tmp)
            p = tmp
        imgs[name] = check_kf(name, p)
        st[name] = {"src": "repo-local" if not p.startswith("/tmp") else "raw",
                    "sha256": KF[name]["sha256"], "size": list(imgs[name].size)}
        log(name, "ok", st[name]["size"], st[name]["src"])
    return imgs, st

# ==================== 4. SETUP / DESCARGA ====================
def stage_setup():
    log("--- STAGE A: ComfyUI + GGUF node ---")
    import torch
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
    for d in ["unet", "diffusion_models", "clip", "vae", "loras/lightning"]:
        os.makedirs(os.path.join(COMBO, "models", d), exist_ok=True)
    for d in ["input", "output"]:
        os.makedirs(os.path.join(COMBO, d), exist_ok=True)
    log("comfy tree ok")

def stage_download():
    log("--- STAGE B: model download ---")
    from huggingface_hub import hf_hub_download
    quant = "Q4_K_M"
    free = disk_free("/tmp")
    log("quant", quant, "with", free, "GB free")
    if free < MIN_FREE_GB:
        raise RuntimeError(f"disco insuficiente: {free} GB libres en /tmp, hacen falta {MIN_FREE_GB}")
    st = {"quant": quant, "free_tmp_gb": free}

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
    REQ = "Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1"
    for src, dst in [("high_noise_model.safetensors", "wan22_i2v_light_hi.safetensors"),
                     ("low_noise_model.safetensors", "wan22_i2v_light_lo.safetensors")]:
        got = hf_hub_download("lightx2v/Wan2.2-Lightning", f"{REQ}/{src}", local_dir="/tmp/lora_dl")
        shutil.copy(got, os.path.join(ldir, dst))
    st["lora_s"] = round(time.time() - t, 1)
    log("all models ready in", COMBO)
    return st

# ==================== 5. SERVIDOR Y GRAFO ====================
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

def start_server():
    global SRV
    log("--- STAGE C: start ComfyUI ---")
    logf = open("/tmp/comfy.log", "w")
    cmd = [sys.executable, "main.py", "--listen", "127.0.0.1", "--port", "8188",
           "--preview-method", "none", "--disable-auto-launch", "--lowvram"]
    SRV = subprocess.Popen(cmd, cwd=COMBO, stdout=logf, stderr=subprocess.STDOUT)
    for i in range(240):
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

def build_graph(LEN, STEPS_, cfg, seed, tag, prompt_txt, hi_name, lo_name, lora_hi, lora_lo,
                start_img, end_img, OI):
    """Grafo API de ComfyUI. Devuelve (graph, meta). Si el nodo FLF no existe, cae a start-only
    y lo dice en meta: mejor un video que no cierra el circulo que ningun video, pero se informa."""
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
    KSA = pick("KSamplerAdvanced")
    DEC = pick("VAEDecode", "VAEDecodeTiled")

    flf = "WanFirstLastFrameToVideo" in cls
    if flf:
        COND = "WanFirstLastFrameToVideo"
    elif "WanImageToVideo" in cls:
        COND = "WanImageToVideo"
    else:
        raise KeyError("ni WanFirstLastFrameToVideo ni WanImageToVideo estan en el server")

    g = {}

    def add(nid, cn, inp):
        g[nid] = {"class_type": cn, "inputs": inp}

    add("u1", UNET, {"unet_name": hi_name})
    add("u2", UNET, {"unet_name": lo_name})
    add("cl", CLIPL, {"clip_name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors", "type": "wan"})
    add("vae", VAEL, {"vae_name": "wan_2.1_vae.safetensors"})
    add("pos", TXT, {"text": prompt_txt, "clip": ["cl", 0]})
    add("neg", TXT, {"text": NEG, "clip": ["cl", 0]})
    add("img_s", IMG, {"image": start_img})

    cond_inp = {"positive": ["pos", 0], "negative": ["neg", 0], "vae": ["vae", 0],
                "width": W, "height": H, "length": LEN, "batch_size": 1,
                "start_image": ["img_s", 0]}
    if flf:
        add("img_e", IMG, {"image": end_img})
        cond_inp["end_image"] = ["img_e", 0]
    add("cond", COND, cond_inp)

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

    mid = max(1, STEPS_ // 2)
    add("s1", KSA, {"model": m1, "add_noise": "enable", "noise_seed": seed, "steps": STEPS_,
                    "cfg": cfg, "sampler_name": "euler", "scheduler": "simple",
                    "positive": ["cond", 0], "negative": ["cond", 1], "latent_image": ["cond", 2],
                    "start_at_step": 0, "end_at_step": mid, "return_with_leftover_noise": "enable"})
    add("s2", KSA, {"model": m2, "add_noise": "disable", "noise_seed": seed, "steps": STEPS_,
                    "cfg": cfg, "sampler_name": "euler", "scheduler": "simple",
                    "positive": ["cond", 0], "negative": ["cond", 1], "latent_image": ["s1", 0],
                    "start_at_step": mid, "end_at_step": 10000, "return_with_leftover_noise": "disable"})

    if DEC == "VAEDecode":
        add("dec", "VAEDecode", {"samples": ["s2", 0], "vae": ["vae", 0]})
    else:
        add("dec", "VAEDecodeTiled", {"samples": ["s2", 0], "vae": ["vae", 0], "tile_size": 1024,
                                      "overlap": 64, "temporal_size": 16, "temporal_overlap": 4})

    if "CreateVideo" in cls and "SaveVideo" in cls:
        add("cv", "CreateVideo", {"images": ["dec", 0], "fps": GEN_FPS})
        add("out", "SaveVideo", {"video": ["cv", 0], "filename_prefix": tag, "format": "mp4", "codec": "h264"})
    elif "SaveWEBM" in cls:
        add("out", "SaveWEBM", {"images": ["dec", 0], "filename_prefix": tag, "codec": "vp9",
                                "fps": GEN_FPS, "crf": 18})
    else:
        add("out", "SaveAnimatedWEBP", {"images": ["dec", 0], "filename_prefix": tag, "fps": GEN_FPS,
                                        "lossless": False, "quality": 90, "method": "default"})
    meta = {"cond_node": COND, "end_wired": bool(flf), "frames": LEN, "steps": STEPS_}
    return g, meta

def schema_check(graph, OI):
    """Emula la validacion de /prompt: todo input del grafo tiene que existir en el schema del nodo.
    Un nombre mal escrito cuesta 52 minutos si se descubre recien cuando rechaza."""
    bad = []
    for nid, node in graph.items():
        ct = node["class_type"]
        if ct not in OI:
            bad.append(f"{nid}:{ct} no existe en el server")
            continue
        info = (OI.get(ct, {}).get("input") or {})
        allowed = set()
        for sec in ("required", "optional"):
            allowed |= set((info.get(sec) or {}).keys())
        for k in node["inputs"]:
            if k not in allowed:
                bad.append(f"{nid}:{ct} no acepta '{k}'")
    return bad

def resolve_combos(g, OI):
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

def run_graph(LEN, STEPS_, seed, tag, prompt_txt, hi_name, lo_name, lora_hi, lora_lo,
              start_img, end_img, budget_s, OI):
    g, meta = build_graph(LEN, STEPS_, CFG, seed, tag, prompt_txt, hi_name, lo_name,
                          lora_hi, lora_lo, start_img, end_img, OI)
    bad = schema_check(g, OI)
    if bad:
        return {"error": "grafo invalido contra object_info", "bad": bad[:6], "meta": meta}
    resolve_combos(g, OI)
    log("submitting", tag, f"({LEN}f @ {GEN_FPS}fps, {STEPS_} steps, {meta['cond_node']}, "
                           f"end_wired={meta['end_wired']}, budget={budget_s}s)")
    t = time.time()
    try:
        res = http_json("http://127.0.0.1:8188/prompt", {"prompt": g, "client_id": "p20"}, timeout=120)
    except Exception as e:
        return {"error": "prompt rejected", "body": str(e)[:1500], "meta": meta}
    pid = res.get("prompt_id")
    if not pid:
        return {"error": "no prompt_id", "meta": meta}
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
            out = {"gen_s": round(time.time() - t, 1), "status": status.get("status_str"),
                   "files": files, "meta": meta}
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
            return {"error": "wall clock hit", "elapsed": round(time.time() - t, 1), "meta": meta}
    return {"error": "timeout", "elapsed": round(time.time() - t, 1), "meta": meta}

# ==================== 6. MEDICION ====================
def ffdur(p):
    d = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                        "-of", "default=nk=1:nw=1", p], capture_output=True, text=True).stdout.strip()
    try:
        return float(d)
    except Exception:
        return 0.0

def ffcount(p):
    o = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
                        "-show_entries", "stream=nb_read_frames", "-of", "default=nk=1:nw=1", p],
                       capture_output=True, text=True).stdout.strip()
    try:
        return int(o.splitlines()[0])
    except Exception:
        return -1

def grab(mp4, where, dst):
    """where: 'first' | 'last'. El ultimo usa -sseof -0.20 (con -0.06 caia fuera del cuadro
    porque 1/16s = 0.0625 y ffmpeg devolvia cero frames SIN error)."""
    if where == "first":
        cmd = ["ffmpeg", "-y", "-v", "error", "-ss", "0", "-i", mp4, "-frames:v", "1", "-update", "1", dst]
    else:
        cmd = ["ffmpeg", "-y", "-v", "error", "-sseof", "-0.20", "-i", mp4, "-frames:v", "1", "-update", "1", dst]
    subprocess.run(cmd, capture_output=True)
    if os.path.exists(dst) and os.path.getsize(dst) > 2000:
        return dst
    return None

def luma_ssim(frame, ref, crop=None):
    import numpy as np
    from PIL import Image
    a = frame.convert("L")
    b = ref.convert("L")
    if crop:
        x0, y0, x1, y1 = crop
        a = a.crop((int(x0 * a.width), int(y0 * a.height), int(x1 * a.width), int(y1 * a.height)))
        b = b.crop((int(x0 * b.width), int(y0 * b.height), int(x1 * b.width), int(y1 * b.height)))
    a = np.asarray(a.resize((64, 64)), dtype="float32")
    b = np.asarray(b.resize((64, 64)), dtype="float32")
    a = a - a.mean(); b = b - b.mean()
    den = (a.std() * b.std()) or 1.0
    return round(float((a * b).mean() / den), 3)

def measure_clip(mp4, kf_start, kf_end, tag):
    from PIL import Image
    st = {"duration": round(ffdur(mp4), 4), "frames": ffcount(mp4), "mb": round(os.path.getsize(mp4) / 1e6, 2)}
    pf = grab(mp4, "first", f"/tmp/{tag}_f.png")
    pl = grab(mp4, "last", f"/tmp/{tag}_l.png")
    if pf is None or pl is None:
        st["error"] = f"no pude extraer cuadros (first={pf}, last={pl})"
        return st
    fi, li = Image.open(pf).convert("RGB"), Image.open(pl).convert("RGB")
    st["size"] = list(fi.size)
    st["ssim_first_vs_start"] = luma_ssim(fi, kf_start)
    st["ssim_last_vs_end"] = luma_ssim(li, kf_end)
    st["ssim_first_vs_last"] = luma_ssim(fi, li)
    face = (0.22, 0.05, 0.78, 0.42)
    st["ssim_face_first_vs_last"] = luma_ssim(fi, li, crop=face)
    st["ssim_last_vs_K0"] = luma_ssim(li, KF_IMGS["K0"])
    return st

# ==================== 7. ENSAMBLADO ====================
def frames_plan(n_clips=3, frames=FRAMES, fps=GEN_FPS, target=TARGET_S, out_fps=OUT_FPS):
    """La cuenta de duracion, escrita una vez y testeada (ver dry_tests).
    Cada tramo comparte su primer cuadro con el ultimo del anterior: se tira uno al unir."""
    total = frames + (n_clips - 1) * (frames - 1)
    want = int(round(target * fps))
    pad_frames = want - total
    return {"frames_per_clip": frames, "clips": n_clips, "frames_after_concat": total,
            "target_frames": want, "pad_frames": pad_frames,
            "pad_s": round(pad_frames / fps, 6), "concat_s": round(total / fps, 6),
            "target_s": round(want / fps, 6), "out_frames": int(round(target * out_fps)),
            "ok": pad_frames >= 0 and abs(want / fps - target) < 1e-9}

def assemble(clips, wav_path):
    plan = frames_plan(n_clips=len(clips))
    log("plan de duracion:", json.dumps(plan))
    trimmed = [clips[0]]
    for idx, c in enumerate(clips[1:], start=2):
        tc = f"/tmp/trim_{idx}.mp4"
        trim_s = round(1.0 / GEN_FPS, 4)
        subprocess.run(["ffmpeg", "-y", "-ss", str(trim_s), "-i", c, "-c:v", "libx264",
                        "-crf", "16", "-pix_fmt", "yuv420p", "-an", tc], capture_output=True)
        trimmed.append(tc if os.path.exists(tc) else c)

    lst = os.path.join(OUT, "p20_list.txt")
    with open(lst, "w") as f:
        for c in trimmed:
            f.write(f"file '{c}'\n")
    cat = os.path.join(OUT, "p20_cat.mp4")
    subprocess.run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", lst,
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", "-r", str(GEN_FPS), "-an", cat],
                   capture_output=True)
    dur = ffdur(cat)
    n = ffcount(cat)
    log("concat:", round(dur, 4), "s,", n, "cuadros")

    if plan["pad_frames"] > 0:
        padf = os.path.join(OUT, "p20_pad.mp4")
        subprocess.run(["ffmpeg", "-y", "-i", cat,
                        "-vf", f"tpad=stop_mode=clone:stop_duration={plan['pad_s']:.6f}",
                        "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p", "-r", str(GEN_FPS), "-an", padf],
                       capture_output=True)
        if os.path.exists(padf) and ffdur(padf) >= dur:
            cat = padf
            log("padded", plan["pad_s"], "s ->", round(ffdur(cat), 4), "s")
    elif plan["pad_frames"] < 0:
        trimf = os.path.join(OUT, "p20_trim.mp4")
        subprocess.run(["ffmpeg", "-y", "-t", f"{TARGET_S:.4f}", "-i", cat,
                        "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p", "-r", str(GEN_FPS), "-an", trimf],
                       capture_output=True)
        if os.path.exists(trimf):
            cat = trimf
            log("trimmed to", round(ffdur(cat), 4), "s")

    final = os.path.join(OUT, "p20_720.mp4")
    vf = f"scale=720:1280:force_original_aspect_ratio=increase,crop=720:1280,fps={OUT_FPS}"
    if wav_path and os.path.exists(wav_path):
        fade_out = max(0.0, TARGET_S - 0.8)
        af = f"afade=t=in:st=0:d=0.4,afade=t=out:st={fade_out:.2f}:d=0.8,volume=0.85"
        subprocess.run(["ffmpeg", "-y", "-i", cat, "-i", wav_path,
                        "-vf", vf, "-c:v", "libx264", "-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p",
                        "-c:a", "aac", "-b:a", "128k", "-af", af, "-shortest", "-movflags", "+faststart", final],
                       capture_output=True)
    else:
        subprocess.run(["ffmpeg", "-y", "-i", cat,
                        "-vf", vf, "-c:v", "libx264", "-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", final], capture_output=True)

    d = ffdur(final)
    return {"file": final, "duration_s": round(d, 6), "frames": ffcount(final),
            "mb": round(os.path.getsize(final) / 1e6, 2) if os.path.exists(final) else 0,
            "duration_ok": abs(d - TARGET_S) <= 0.005, "plan": plan}

def stage_audio(target_seconds):
    max_tokens = max(250, int((target_seconds + 0.5) * 50))
    log(f"--- STAGE E: MusicGen-medium ({target_seconds:.1f}s -> {max_tokens} tokens) ---")
    import torch
    st = {}
    t = time.time()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers", "accelerate", "scipy",
                    "sentencepiece"], capture_output=True, text=True)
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
    path = os.path.join(OUT, "p20_audio.wav")
    wav.write(path, rate=sr, data=(np.clip(ar, -1, 1) * 32767).astype("int16"))
    st.update(sample_rate=sr, seconds=round(len(ar) / sr, 2), path=path)
    log("audio ok", json.dumps(st))
    del model
    gc.collect(); torch.cuda.empty_cache()
    return st

def contact_sheet(mp4, dst, n=8):
    d = ffdur(mp4)
    if not d:
        return None
    cmd = ["ffmpeg", "-y"]
    for i in range(n):
        cmd += ["-ss", f"{d * i / n:.2f}", "-i", mp4]
    filt = "".join(f"[{i}:v]scale=150:-1[v{i}];" for i in range(n)) + "".join(f"[v{i}]" for i in range(n)) + f"hstack=inputs={n}"
    cmd += ["-filter_complex", filt, "-frames:v", "1", dst]
    subprocess.run(cmd, capture_output=True)
    return dst if os.path.exists(dst) else None

# ==================== 8. MODO LOCAL SIN GPU ====================
FAKE_OI = {
    "UNETLoaderGGUF": {"input": {"required": {"unet_name": [[]]}}},
    "UnetLoaderGGUF": {"input": {"required": {"unet_name": [[]]}}},
    "CLIPLoader": {"input": {"required": {"clip_name": [[]], "type": [[]]}}},
    "VAELoader": {"input": {"required": {"vae_name": [[]]}}},
    "CLIPTextEncode": {"input": {"required": {"text": [["STRING"]], "clip": [["CLIP"]]}}},
    "LoadImage": {"input": {"required": {"image": [[]]}}},
    "LoraLoaderModelOnly": {"input": {"required": {"model": [["MODEL"]], "lora_name": [[]],
                                                   "strength_model": ["FLOAT"]}}},
    "ModelSamplingSD3": {"input": {"required": {"model": [["MODEL"]], "shift": ["FLOAT"]}}},
    "KSamplerAdvanced": {"input": {"required": {k: [["x"]] for k in
        ["model", "add_noise", "noise_seed", "steps", "cfg", "sampler_name", "scheduler",
         "positive", "negative", "latent_image", "start_at_step", "end_at_step",
         "return_with_leftover_noise"]}}},
    "VAEDecode": {"input": {"required": {"samples": [["LATENT"]], "vae": [["VAE"]]}}},
    "CreateVideo": {"input": {"required": {"images": [["IMAGE"]], "fps": ["FLOAT"]}}},
    "SaveVideo": {"input": {"required": {"video": [["VIDEO"]], "filename_prefix": [[]],
                                         "format": [[]], "codec": [[]]}}},
    "WanFirstLastFrameToVideo": {"input": {
        "required": {"positive": [["CONDITIONING"]], "negative": [["CONDITIONING"]], "vae": [["VAE"]],
                     "width": ["INT"], "height": ["INT"], "length": ["INT"], "batch_size": ["INT"]},
        "optional": {"clip_vision_start_image": [["CLIP_VISION_OUTPUT"]],
                     "clip_vision_end_image": [["CLIP_VISION_OUTPUT"]],
                     "start_image": [["IMAGE"]], "end_image": [["IMAGE"]]}}},
    "WanImageToVideo": {"input": {
        "required": {"positive": [["CONDITIONING"]], "negative": [["CONDITIONING"]], "vae": [["VAE"]],
                     "width": ["INT"], "height": ["INT"], "length": ["INT"], "batch_size": ["INT"]},
        "optional": {"clip_vision_output": [["CLIP_VISION_OUTPUT"]], "start_image": [["IMAGE"]]}}},
}

def check_end_pin(ssim_end):
    """Guard del smoke: probado del lado que falla (abajo, con 0.2)."""
    return isinstance(ssim_end, (int, float)) and ssim_end >= SMOKE_MIN_SSIM_END

def dry_tests():
    res = {}
    g, meta = build_graph(FRAMES, STEPS, CFG, 1, "t", "p", "hi.gguf", "lo.gguf",
                          "lightning/wan22_i2v_light_hi.safetensors",
                          "lightning/wan22_i2v_light_lo.safetensors",
                          "kf_K0.png", "kf_K1.png", FAKE_OI)
    end_in = g["cond"]["inputs"].get("end_image")
    ok_a = (meta["cond_node"] == "WanFirstLastFrameToVideo" and meta["end_wired"]
            and end_in is not None and end_in[0] == "img_e" and not schema_check(g, FAKE_OI))
    res["A_flf_wired"] = {"ok": ok_a, "cond": meta["cond_node"], "end_input": end_in,
                          "schema_bad": schema_check(g, FAKE_OI)}
    oi2 = {k: v for k, v in FAKE_OI.items() if k != "WanFirstLastFrameToVideo"}
    g2, meta2 = build_graph(FRAMES, STEPS, CFG, 1, "t", "p", "hi.gguf", "lo.gguf", "", "",
                            "kf_K0.png", None, oi2)
    res["B_fallback_start_only"] = {"ok": meta2["cond_node"] == "WanImageToVideo" and not meta2["end_wired"],
                                    "cond": meta2["cond_node"], "end_wired": meta2["end_wired"],
                                    "schema_bad": schema_check(g2, oi2)}
    bad_graph = {"x": {"class_type": "WanFirstLastFrameToVideo",
                       "inputs": {"positive": ["a", 0], "negative": ["a", 1], "vae": ["a", 2],
                                  "width": 480, "height": 832, "length": 85, "batch_size": 1,
                                  "start_image": ["a", 3], "nope": ["a", 4]}}}
    res["C_schema_catches_typo"] = {"ok": bool(schema_check(bad_graph, FAKE_OI)),
                                    "bad": schema_check(bad_graph, FAKE_OI)}
    # sha guard, los dos lados
    try:
        check_kf("K0", local_path_for("K0"), expect_sha="0" * 64)
        res["D_sha_guard"] = {"ok": False, "note": "no corto con sha equivocado"}
    except Exception as e:
        res["D_sha_guard"] = {"ok": True, "raised": str(e)[:120]}
    try:
        im = check_kf("K0", local_path_for("K0"))
        res["E_sha_guard_passes_good"] = {"ok": True, "size": list(im.size)}
    except Exception as e:
        res["E_sha_guard_passes_good"] = {"ok": False, "error": str(e)[:200]}
    p = frames_plan()
    res["F_frames_math"] = {"ok": p["ok"] and p["pad_frames"] >= 0 and p["out_frames"] == 480
                                    and abs(p["target_s"] - TARGET_S) < 1e-9, "plan": p}
    res["G_end_pin_guard"] = {"passes_real": check_end_pin(0.82), "fails_fake": check_end_pin(0.2),
                              "fails_none": check_end_pin(None),
                              "ok": check_end_pin(0.82) and not check_end_pin(0.2) and not check_end_pin(None)}
    res["H_job_reloj"] = {"clips_presupuesto_s": len(SEGMENTS) * BUDGET_PER_CLIP + 400,
                          "wall_s": WALL_S,
                          "ok": len(SEGMENTS) * BUDGET_PER_CLIP + 400 < WALL_S,
                          "est_per_clip_s": 1045}
    ok = all(v.get("ok") for v in res.values())
    print(json.dumps(res, indent=1))
    log("DRY VERDICT:", "ok" if ok else "FALLA")
    return 0 if ok else 1

# ==================== 9. EJECUCION ====================
KF_IMGS = {}

try:
    if DRY:
        KF_IMGS = {n: check_kf(n, local_path_for(n)) for n in ("K0", "K1", "K2")}
        sys.exit(dry_tests())

    KF_IMGS, kf_st = load_keyframes()
    metrics["kf"] = kf_st
    save_metrics()

    free = disk_free("/tmp")
    if free < MIN_FREE_GB:
        raise RuntimeError(f"disco insuficiente: {free} GB en /tmp, hacen falta {MIN_FREE_GB}")

    stage_setup()
    metrics["stages"]["setup"] = {"ok": True}
    GGUF = stage_download()
    metrics["stages"]["download"] = GGUF
    save_metrics()

    for name, im in KF_IMGS.items():
        im.save(os.path.join(COMBO, "input", f"kf_{name}.png"))

    if start_server():
        try:
            OI = http_json("http://127.0.0.1:8188/object_info", timeout=300)
            hi = GGUF["gguf_high"]; lo = GGUF["gguf_low"]
            hi_name = "HighNoise/" + hi if os.path.exists(os.path.join(COMBO, "models", "unet", "HighNoise", hi)) else hi
            lo_name = "LowNoise/" + lo if os.path.exists(os.path.join(COMBO, "models", "unet", "LowNoise", lo)) else lo
            lh = "lightning/wan22_i2v_light_hi.safetensors"
            ll = "lightning/wan22_i2v_light_lo.safetensors"
            metrics["nodes"] = {"flf": "WanFirstLastFrameToVideo" in OI,
                                "i2v": "WanImageToVideo" in OI}
            save_metrics()

            # --- SMOKE: 9 cuadros, 2 pasos, K0->K1. Prueba que el pin del final existe. ---
            import torch
            t_sm = time.time()
            sm = run_graph(SMOKE_FRAMES, SMOKE_STEPS, 701, "p20_smoke",
                           SEGMENTS[0][2], hi_name, lo_name, lh, ll,
                           "kf_K0.png", "kf_K1.png", 900, OI)
            metrics["smoke"] = sm
            if sm.get("files"):
                sm_mp4 = os.path.join(OUT, "p20_smoke.mp4")
                shutil.copy(sm["files"][0], sm_mp4)
                sm_m = measure_clip(sm_mp4, KF_IMGS["K0"], KF_IMGS["K1"], "p20_smoke")
                sm["measure"] = sm_m
                log("smoke:", json.dumps(sm_m))
                save_metrics()
                if not check_end_pin(sm_m.get("ssim_last_vs_end")):
                    raise RuntimeError(f"smoke: el ultimo cuadro no aterriza en K1 "
                                       f"(ssim {sm_m.get('ssim_last_vs_end')} < {SMOKE_MIN_SSIM_END}). "
                                       f"El pin del final no funciona con este modelo: no gasto 52 min por tramo.")
                gc.collect(); torch.cuda.empty_cache()
            else:
                raise RuntimeError(f"smoke sin archivo: {json.dumps(sm)[:600]}")

            # --- LOS TRES TRAMOS ---
            clips = []
            for i, (a, b, prompt) in enumerate(SEGMENTS, start=1):
                if time.time() - T0 > WALL_S - BUDGET_PER_CLIP:
                    log("[WALL] no entra otro tramo; corto con", len(clips), "tramos")
                    break
                tag = f"p20_seg{i}"
                res = run_graph(FRAMES, STEPS, 800 + i, tag, prompt, hi_name, lo_name, lh, ll,
                                f"kf_{a}.png", f"kf_{b}.png", BUDGET_PER_CLIP, OI)
                metrics["stages"][tag] = res
                if not res.get("files"):
                    log(f"[AVISO] {tag} sin archivo; corto la cadena en {len(clips)} tramos")
                    save_metrics()
                    break
                mp4 = os.path.join(OUT, f"{tag}.mp4")
                shutil.copy(res["files"][0], mp4)
                m = measure_clip(mp4, KF_IMGS[a], KF_IMGS[b], tag)
                res["measure"] = m
                metrics["stages"][tag] = res
                log(tag, json.dumps(m))
                save_metrics()
                gc.collect(); torch.cuda.empty_cache()
                clips.append(mp4)

            metrics["chain"] = {"clips": clips}
            save_metrics()

            if clips:
                stop_server()
                gc.collect(); torch.cuda.empty_cache()
                if len(clips) == len(SEGMENTS):
                    try:
                        au = stage_audio(TARGET_S)
                        metrics["stages"]["audio"] = au
                    except Exception as e:
                        log("[WARN] audio fallo, entrego sin audio:", str(e)[:400])
                        metrics["stages"]["audio"] = {"error": str(e)[:800]}
                        au = {}
                        gc.collect(); torch.cuda.empty_cache()
                    fin = assemble(clips, au.get("path") if au else None)
                    fin["sheet"] = contact_sheet(fin["file"], os.path.join(OUT, "p20_sheet.jpg"))
                    from PIL import Image
                    pl = grab(fin["file"], "last", "/tmp/p20_fin_last.png")
                    fin["ssim_final_last_vs_K0"] = luma_ssim(Image.open(pl).convert("RGB"), KF_IMGS["K0"]) if pl else None
                    metrics["final"] = fin
                    log("FINAL:", json.dumps(fin))
                else:
                    # cadena incompleta: lo que hay, sin audio, para poder mirarlo igual
                    fin = assemble(clips, None)
                    fin["sheet"] = contact_sheet(fin["file"], os.path.join(OUT, "p20_sheet.jpg"))
                    fin["incomplete"] = f"{len(clips)}/{len(SEGMENTS)} tramos"
                    metrics["final"] = fin
                    log("FINAL INCOMPLETO:", json.dumps(fin))
                save_metrics()
            else:
                metrics["chain"] = {"clips": [], "error": "ningun tramo genero archivo"}
                save_metrics()
        finally:
            stop_server()
    else:
        metrics["stages"]["server"] = {"error": "server did not start"}

except Exception:
    traceback.print_exc()
    metrics["stages"]["fatal_error"] = traceback.format_exc()[-1500:]

finally:
    save_metrics()
    if not DRY:
        try:
            sump = os.path.join(OUT, "p20_summary.txt")
            with open(sump, "w") as f:
                f.write(f"fin: {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
                f.write(f"elapsed_s: {round(time.time()-T0)}\n")
                sm = metrics.get("smoke", {}).get("measure", {})
                f.write(f"smoke: ssim_last_vs_end={sm.get('ssim_last_vs_end')} frames={sm.get('frames')}\n")
                for k, v in metrics.get("stages", {}).items():
                    if k.startswith("p20_seg"):
                        m = v.get("measure", {})
                        f.write(f"{k}: gen_s={v.get('gen_s')} frames={m.get('frames')} "
                                f"ssim_last_vs_end={m.get('ssim_last_vs_end')} "
                                f"ssim_first_vs_last={m.get('ssim_first_vs_last')} "
                                f"face={m.get('ssim_face_first_vs_last')} "
                                f"ssim_last_vs_K0={m.get('ssim_last_vs_K0')} err={v.get('error')}\n")
                fin = metrics.get("final", {})
                f.write(f"final: {fin.get('duration_s')}s frames={fin.get('frames')} "
                        f"duration_ok={fin.get('duration_ok')} ssim_final_last_vs_K0={fin.get('ssim_final_last_vs_K0')}\n")
        except Exception:
            pass
    log("=== DONE in", round(time.time() - T0), "s ===")
