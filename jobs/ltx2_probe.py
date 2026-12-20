#!/usr/bin/env python3
"""
ltx2_probe — LTX-2 en Colab: cuanto aguanta un clip largo, y sirven los keyframes como anclas.

Entra:  assets/base_portrait.png  (mi retrato, material 1000325092)
        done/kf/K0.png, K1.png, K2.png  (los de p18, hechos con Kontext)
Sale:   ltx2_A.mp4  = 385 cuadros (16.04s a 24fps) desde el retrato, accion explicita, SIN ancla final
        ltx2_B.mp4  = 385 cuadros, K0 en 0 (1.0), K1 en 120 (0.7), K2 en 240 (0.7)  [idea de Z85]
        ltx2_metrics.json + ltx2_summary.txt + hojas de contacto

Motor: Lightricks/LTX-2 19B destilado (8+4 pasos), audio en el mismo pase.
       Pipeline nativo `ltx_pipelines.distilled` (no ComfyUI): el CLI ya trae el equivalente
       a LTXVAddGuide en `--image PATH FRAME_IDX STRENGTH` (indice 0 = replace, >0 = guide).

Reglas de forma medidas en el codigo, no en el card:
  - dos etapas exigen alto y ancho divisibles por 64 (helpers.assert_resolution), no 32
  - num_frames = 8k+1; 385 = 8*48+1  ->  16.0417s a 24fps

Modo local sin GPU:  L2_DRY=1 python3 jobs/ltx2_probe.py
"""
import os, sys, json, time, shutil, subprocess, traceback, glob, math

T0 = time.time()
DRY = os.environ.get("L2_DRY") == "1"
OUT = "/tmp/ltx2dry" if DRY else ("/content/out" if os.path.isdir("/content") else "/kaggle/working")
os.makedirs(OUT, exist_ok=True)
LOG = os.path.join(OUT, "ltx2_run.log")
MET = os.path.join(OUT, "ltx2_metrics.json")
REPO_RAW = "https://raw.githubusercontent.com/veramistery-commits/ilander-video-jobs/main/"
WORK = "/tmp/ltx2work" if DRY else "/content/ltx2"
MDIR = os.path.join(WORK, "models")
CODE = os.path.join(WORK, "LTX-2")

BUDGET_MAIN_MIN = float(os.environ.get("L2_BUDGET_MIN", "100"))
PROBE_W, PROBE_H = 512, 896          # 8*64 / 14*64 -> legal en dos etapas
FINAL_W, FINAL_H = 704, 1280         # 11*64 / 20*64 -> legal y vertical
LONG_FRAMES = 385                    # 16.0417s a 24fps
SMOKE_FRAMES = 9

metrics = {"t0": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "dry": DRY, "stages": {}}


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    try:
        with open(LOG, "a") as f:
            f.write(s + "\n")
    except Exception:
        pass


def save():
    try:
        with open(MET, "w") as f:
            json.dump(metrics, f, indent=1, default=str)
    except Exception:
        pass


def sh(cmd, timeout=None, cwd=None, env=None):
    log("$", " ".join(cmd)[:500])
    t = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=cwd, env=env)
    dt = round(time.time() - t, 1)
    if p.returncode != 0:
        log(f"  rc={p.returncode} ({dt}s) stderr tail:\n{p.stderr[-1200:]}")
    else:
        log(f"  ok ({dt}s)")
    return p, dt


# ==================== 1. ENTORNO ====================
def free_gb(path="/content" if os.path.isdir("/content") else "/"):
    try:
        u = shutil.disk_usage(path)
        return round(u.free / 1e9, 1), round(u.total / 1e9, 1)
    except Exception:
        return -1, -1


def gpu_info():
    p = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap",
                        "--format=csv,noheader"], capture_output=True, text=True)
    rows = []
    for line in p.stdout.strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) >= 3:
            try:
                rows.append({"name": parts[0], "vram_gb": round(float(parts[1].split()[0]) / 1024, 1),
                             "cc": float(parts[2])})
            except Exception:
                rows.append({"name": line, "vram_gb": 0.0, "cc": 0.0})
    return rows


def env_report():
    g = gpu_info()
    fg, ft = free_gb()
    p = subprocess.run(["bash", "-lc", "free -g | head -2; python3 -V; df -h /content / 2>/dev/null | tail -3"],
                       capture_output=True, text=True)
    env = {"gpus": g, "free_gb": fg, "total_gb": ft, "sys": p.stdout.strip()}
    metrics["stages"]["env"] = env
    log("ENV", json.dumps(env))
    return env


def pick_plan(gpus):
    """Que checkpoint entra: nvfp4 solo en Blackwell, fp8-mm en Hopper, fp8-cast en Ampere."""
    if not gpus:
        return None
    g = gpus[0]
    cc, vram = g.get("cc", 0.0), g.get("vram_gb", 0.0)
    if vram < 24:
        return None   # con menos de 24 GB esto no entra ni con offload; no se baja 50 GB para eso
    if cc >= 10.0:
        # el borde exacto no cuenta como margen: con 40 clavados, offload en cpu
        return {"name": "blackwell-nvfp4", "ckpt": "ltx-2-19b-distilled-fp4.safetensors", "ckpt_gb": 20.0,
                "quant": "nvfp4-prequant", "offload": "none" if vram >= 44 else "cpu"}
    if cc >= 9.0:
        return {"name": "hopper-fp8", "ckpt": "ltx-2-19b-distilled-fp8.safetensors", "ckpt_gb": 27.1,
                "quant": "fp8-scaled-mm", "offload": "none" if vram >= 60 else "cpu"}
    return {"name": "ampere-fp8-cast", "ckpt": "ltx-2-19b-distilled-fp8.safetensors", "ckpt_gb": 27.1,
            "quant": "fp8-cast", "offload": "cpu"}


GEMMA_GB = 50.2      # un solo juego: shards "model-*-of-00011" (el repo trae dos, el otro son 50 GB de mas)
UPS_GB = 1.0
SLACK_GB = 2.0


def disk_need(plan):
    return round(plan["ckpt_gb"] + GEMMA_GB + UPS_GB + SLACK_GB, 1)


def clean_caches():
    freed = 0
    for p in ["/root/.cache/pip", os.path.expanduser("~/.cache/pip"), "/var/lib/apt/lists",
              os.path.expanduser("~/.cache/torch"), os.path.join(WORK, "uvcache"),
              os.path.expanduser("~/.cache/uv")]:
        if os.path.isdir(p):
            before = free_gb()[0]
            shutil.rmtree(p, ignore_errors=True)
            freed += max(0.0, free_gb()[0] - before)
    return round(freed, 1)


# ==================== 2. CODIGO Y PESOS ====================
def install_code():
    st = {}
    if not os.path.isdir(CODE):
        p, _ = sh(["git", "clone", "--depth", "1", "https://github.com/Lightricks/LTX-2.git", CODE], timeout=900)
        st["clone_rc"] = p.returncode
        if p.returncode != 0:
            return st
    v = subprocess.run(["git", "-C", CODE, "log", "-1", "--format=%H %cd", "--date=short"],
                       capture_output=True, text=True).stdout.strip()
    st["commit"] = v
    sh(["python3", "-m", "pip", "install", "-q", "uv"], timeout=600)
    env = dict(os.environ, UV_LINK_MODE="copy", UV_CACHE_DIR=os.path.join(WORK, "uvcache"))
    p, dt = sh(["uv", "sync", "--frozen"], cwd=CODE, timeout=2400, env=env)
    st["uv_sync_rc"] = p.returncode
    st["uv_sync_s"] = dt
    if p.returncode != 0:
        p2, dt2 = sh(["python3", "-m", "pip", "install", "-q", "-e", "packages/ltx-core", "-e", "packages/ltx-pipelines"],
                     cwd=CODE, timeout=2400)
        st["pip_rc"] = p2.returncode
        st["pip_s"] = dt2
    shutil.rmtree(os.path.join(WORK, "uvcache"), ignore_errors=True)
    st["free_after_install_gb"] = free_gb()[0]
    metrics["stages"]["install"] = st
    save()
    return st


def py_prefix():
    """uv sync crea .venv; si existe se usa, si no el python del sistema."""
    venv = os.path.join(CODE, ".venv", "bin", "python")
    return [venv] if os.path.isfile(venv) else [sys.executable]


def fetch_models(plan):
    from huggingface_hub import snapshot_download
    os.makedirs(MDIR, exist_ok=True)
    pats = [plan["ckpt"], "ltx-2-spatial-upscaler-x2-1.0.safetensors",
            "text_encoder/model-*.safetensors", "text_encoder/*.json", "tokenizer/*"]
    t = time.time()
    log("descargando", pats)
    snapshot_download("Lightricks/LTX-2", allow_patterns=pats, local_dir=MDIR, max_workers=8)
    ck = os.path.join(MDIR, plan["ckpt"])
    gem = os.path.join(MDIR, "text_encoder")
    ups = os.path.join(MDIR, "ltx-2-spatial-upscaler-x2-1.0.safetensors")
    tok = os.path.join(MDIR, "tokenizer")
    if os.path.isdir(tok) and os.path.isdir(gem):
        for f in glob.glob(os.path.join(tok, "*")):
            dst = os.path.join(gem, os.path.basename(f))
            if not os.path.exists(dst):
                shutil.copy2(f, dst)
    ok = os.path.isfile(ck) and os.path.isdir(gem) and os.path.isfile(ups)
    st = {"s": round(time.time() - t), "ckpt_gb": round(os.path.getsize(ck) / 1e9, 2) if os.path.isfile(ck) else None,
          "gemma_files": len(glob.glob(os.path.join(gem, "*.safetensors"))), "ok": ok,
          "free_after_gb": free_gb()[0]}
    metrics["stages"]["fetch"] = st
    log("fetch", json.dumps(st))
    save()
    return (ck, gem, ups) if ok else (None, None, None)


# ==================== 3. MEDICION (probada por los dos lados) ====================
def probe_media(path):
    p = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", path],
                       capture_output=True, text=True)
    d = json.loads(p.stdout or "{}")
    v = next((s for s in d.get("streams", []) if s.get("codec_type") == "video"), {})
    a = next((s for s in d.get("streams", []) if s.get("codec_type") == "audio"), None)
    nb = v.get("nb_frames")
    dur = float(d.get("format", {}).get("duration") or 0)
    return {"duration_s": round(dur, 4), "frames": int(nb) if nb and nb.isdigit() else None,
            "fps": v.get("r_frame_rate"), "w": v.get("width"), "h": v.get("height"),
            "vcodec": v.get("codec_name"), "audio": bool(a),
            "acodec": (a or {}).get("codec_name"), "ar": (a or {}).get("sample_rate")}


def gray_frames(path, width=160):
    import numpy as np
    p = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vf", f"scale={width}:-2,format=gray",
                        "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True)
    h = None
    pr = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                         "stream=width,height", "-of", "csv=p=0", path], capture_output=True, text=True)
    try:
        w0, h0 = [int(x) for x in pr.stdout.strip().split(",")[:2]]
        h = max(2, int(round(width * h0 / w0 / 2)) * 2)
    except Exception:
        return None
    buf = np.frombuffer(p.stdout, dtype=np.uint8)
    if buf.size == 0 or buf.size % (width * h) != 0:
        return None
    return buf.reshape(-1, h, width).astype("float32")


def ssim(a, b):
    """SSIM simple sobre float 0..255 (ventana 7, sin dependencias)."""
    import numpy as np
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    k = 7
    pa = np.pad(a, k // 2, mode="reflect")
    pb = np.pad(b, k // 2, mode="reflect")
    mu_a = np.mean([pa[i:i + a.shape[0], j:j + a.shape[1]] for i in range(k) for j in range(k)], axis=0)
    mu_b = np.mean([pb[i:i + b.shape[0], j:j + b.shape[1]] for i in range(k) for j in range(k)], axis=0)
    sa = np.mean([pa[i:i + a.shape[0], j:j + a.shape[1]] ** 2 for i in range(k) for j in range(k)], axis=0) - mu_a ** 2
    sb = np.mean([pb[i:i + b.shape[0], j:j + b.shape[1]] ** 2 for i in range(k) for j in range(k)], axis=0) - mu_b ** 2
    sab = np.mean([pa[i:i + a.shape[0], j:j + a.shape[1]] * pb[i:i + b.shape[0], j:j + b.shape[1]]
                   for i in range(k) for j in range(k)], axis=0) - mu_a * mu_b
    s = ((2 * mu_a * mu_b + c1) * (2 * sab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (sa + sb + c2))
    return float(np.mean(s))


def audio_stats(path):
    p = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", "16000",
                        "-f", "s16le", "-"], capture_output=True)
    if not p.stdout:
        return {"present": False}
    import numpy as np
    x = np.frombuffer(p.stdout, dtype="<i2").astype("float32") / 32768.0
    if x.size == 0:
        return {"present": False}
    win = 16000 // 2
    n = x.size // win
    rms_frames = [float(np.sqrt(np.mean(x[i * win:(i + 1) * win] ** 2))) if n else float(np.sqrt(np.mean(x ** 2)))
                  for i in range(max(1, n))]
    return {"present": True, "rms": round(float(np.sqrt(np.mean(x ** 2))), 5),
            "peak": round(float(np.max(np.abs(x))), 4),
            "silent_ratio": round(sum(1 for r in rms_frames if r < 0.005) / len(rms_frames), 3)}


def measure(path, still_path=None, label=""):
    import numpy as np
    m = {"label": label, "media": probe_media(path)}
    fr = gray_frames(path)
    if fr is None or len(fr) < 2:
        m["error"] = "no pude leer cuadros"
        return m
    diffs = [float(np.mean(np.abs(fr[i] - fr[i - 1]))) for i in range(1, len(fr))]
    dups = sum(1 for d in diffs if d < 0.5)
    h, w = fr.shape[1], fr.shape[2]
    face = lambda a: a[int(0.04 * h):int(0.52 * h), int(0.22 * w):int(0.78 * w)]
    m.update({
        "n_gray": int(len(fr)),
        "dup_frames": dups, "dup_ratio": round(dups / max(1, len(diffs)), 3),
        "motion_mean": round(float(np.mean(diffs)), 3),
        "motion_by_third": [round(float(np.mean(diffs[:len(diffs) // 3])), 3),
                            round(float(np.mean(diffs[len(diffs) // 3:2 * len(diffs) // 3])), 3),
                            round(float(np.mean(diffs[2 * len(diffs) // 3:])), 3)],
        "ssim_first_last": round(ssim(fr[0], fr[-1]), 3),
        "ssim_face_first_last": round(ssim(face(fr[0]), face(fr[-1])), 3),
        "luma_first": round(float(fr[0].mean()), 2), "luma_last": round(float(fr[-1].mean()), 2),
        "top_jumps": [{"i": int(i + 1), "d": round(diffs[i], 2)}
                      for i in sorted(range(len(diffs)), key=lambda i: -diffs[i])[:3]],
        "audio": audio_stats(path),
    })
    if still_path and os.path.isfile(still_path):
        s = still_frames(still_path, w, h)
        if s is not None:
            m["ssim_still_first"] = round(ssim(s, fr[0]), 3)
            m["ssim_still_last"] = round(ssim(s, fr[-1]), 3)
            m["ssim_face_still_last"] = round(ssim(face(s), face(fr[-1])), 3)
    return m


def still_frames(path, w, h):
    import numpy as np
    p = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vf", f"scale={w}:{h},format=gray",
                        "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True)
    buf = np.frombuffer(p.stdout, dtype=np.uint8)
    if buf.size != w * h:
        return None
    return buf.reshape(h, w).astype("float32")


def selftest():
    """Un guard se prueba con el caso que DEBE fallar: si esto no detecta 4 copias, no mide nada."""
    st = {}
    src = next((p for p in ["/workspace/xmas_1597.mp4", "/workspace/ivj/done/p15_720.mp4"] if os.path.isfile(p)), None)
    if src:
        m = measure(src, label="selftest_real")
        st["real"] = {k: m.get(k) for k in ("media", "dup_frames", "dup_ratio", "motion_mean", "ssim_first_last", "audio")}
    still = next((p for p in ["/workspace/ivj/assets/base_portrait.png"] if os.path.isfile(p)), None)
    if still:
        # Caso A (debe DETECTAR congelado): 10 cuadros identicos desde el mismo still.
        flat = os.path.join(OUT, "selftest_static.mp4")
        sh(["ffmpeg", "-y", "-v", "error", "-loop", "1", "-i", still, "-vf",
            "scale=320:-2,format=yuv420p,fps=24", "-frames:v", "10", "-c:v", "libx264",
            "-pix_fmt", "yuv420p", flat])
        mf = measure(flat, still, label="selftest_static")
        # Caso B (debe DAR movimiento): el mismo still con zoom continuo.
        mov = os.path.join(OUT, "selftest_moving.mp4")
        sh(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=320x560:r=24:d=1",
            "-frames:v", "10", "-c:v", "libx264", "-pix_fmt", "yuv420p", mov])
        mm = measure(mov, None, label="selftest_moving")
        st["static"] = {k: mf.get(k) for k in ("n_gray", "dup_frames", "dup_ratio", "motion_mean", "ssim_first_last")}
        st["moving"] = {k: mm.get(k) for k in ("n_gray", "dup_frames", "dup_ratio", "motion_mean", "ssim_first_last")}
        sf = still_frames(still, 160, 160)
        st["ssim_identity"] = round(ssim(sf, sf), 4) if sf is not None else None
        st["guard"] = "PASS" if (mf.get("dup_ratio", 0) >= 0.9 and mm.get("dup_ratio", 1) <= 0.1) else "FAIL"
        assert st["guard"] == "PASS", f"el medidor no distingue congelado de movimiento: {st['guard']}"
    metrics["stages"]["selftest"] = st
    log("SELFTEST", json.dumps(st))
    return st


# ==================== 4. GENERACION ====================
PROMPT_A = ("Photorealistic vertical medium close-up of a young woman with pale skin and shoulder-length dark wavy "
            "hair, wearing a deep green military wool coat with brass buttons over a cream high-collared blouse, "
            "indoors with warm golden lights behind her. She breathes, shifts her weight, turns her head to one side "
            "and then back to the lens, her hair and shoulders moving with her, and she speaks one short phrase: "
            "'Feliz Navidad, amigo mio.' Lip movement matches her voice, natural hand gesture enters the frame, "
            "camera locked on a tripod, consistent face and outfit, cinematic 9:16")

PROMPT_B = PROMPT_A.replace("indoors with warm golden lights behind her",
                            "standing in front of a Christmas tree that is soft warm golden bokeh behind her")


def gen(label, outpath, frames, w, h, images, chunked, paths):
    ck, gem, ups = paths
    plan = metrics["plan"]
    cmd = py_prefix() + ["-m", "ltx_pipelines.distilled",
                         "--distilled-checkpoint-path", ck, "--gemma-root", gem,
                         "--spatial-upsampler-path", ups,
                         "--quantization", plan["quant"], "--offload", plan["offload"],
                         "--prompt", PROMPT_A if label.endswith("A") else PROMPT_B,
                         "--seed", "10", "--height", str(h), "--width", str(w),
                         "--num-frames", str(frames), "--frame-rate", "24",
                         "--output-path", outpath]
    for p, idx, strength in images:
        cmd += ["--image", p, str(idx), str(strength)]
    if chunked:
        cmd += ["--chunked", "--chunk-pixel-frames", "97", "--chunk-carry-frames", "25"]
    p, dt = sh(cmd, timeout=int(BUDGET_MAIN_MIN * 60 * 1.6), cwd=CODE)
    ok = p.returncode == 0 and os.path.isfile(outpath)
    return {"gen_s": dt, "ok": ok, "rc": p.returncode}, p.stderr


def first_existing(cands):
    for c in cands:
        if os.path.isfile(c):
            return c
    return None


HERE = os.path.dirname(os.path.abspath(__file__))
ROOTS = [HERE, os.path.dirname(HERE), os.getcwd(), WORK, "/content/ltx2",
         "/content/ilander-video-jobs", "/content", "/tmp"]


def fetch_asset(rel, dest_dir):
    """El repo es publico: si el archivo no viajo con el notebook, se baja del raw. Loguea que camino uso."""
    os.makedirs(dest_dir, exist_ok=True)
    dest = os.path.join(dest_dir, os.path.basename(rel))
    try:
        import urllib.request
        with urllib.request.urlopen(REPO_RAW + rel, timeout=60) as r, open(dest, "wb") as f:
            f.write(r.read())
    except Exception as e:
        log("ASSET fetch FAIL", rel, type(e).__name__, str(e)[:120])
        return None
    got = os.path.getsize(dest) if os.path.isfile(dest) else 0
    log("ASSET fetched", rel, got, "bytes ->", dest)
    return dest if got else None


def find_asset(rel, tried):
    """Busca en todos los roots razonables y, si no esta, lo baja del raw publico."""
    cands = [os.path.join(r, rel) for r in ROOTS]
    tried.append(rel)
    hit = first_existing(cands)
    if hit:
        log("ASSET local", rel, "->", hit)
        return hit
    return fetch_asset(rel, os.path.join(WORK, "assets_dl"))


def stills():
    tried = []
    base = find_asset(os.path.join("assets", "base_portrait.png"), tried)
    kf = {k: find_asset(os.path.join("done", "kf", f"{k}.png"), tried) for k in ("K0", "K1", "K2")}
    if not base:
        # Sin esto el proximo log dice CWD y que habia, en vez de obligarnos a adivinar.
        log("ASSETS MISSING cwd=", os.getcwd(), "here=", HERE)
        for r in ROOTS:
            try:
                log("  root", r, sorted(os.listdir(r))[:12] if os.path.isdir(r) else "no-existe")
            except Exception as e:
                log("  root", r, "ilegible", type(e).__name__)
    metrics["assets_tried"] = tried
    return base, kf


# ==================== 5. MAIN ====================
def main():
    log("=== LTX2 PROBE start", metrics["t0"], "dry=", DRY, "===")
    os.makedirs(WORK, exist_ok=True)

    if DRY:
        selftest()
        b, k = stills()          # el dry tambien prueba que el asset llega: fue el bug real del 20/12
        log("DRY assets", b, k)
        save()
        log("=== DRY done", round(time.time() - T0), "s ===")
        return 0

    env = env_report()
    plan = pick_plan(env["gpus"])
    if plan is None:
        metrics["verdict"] = "sin GPU visible: no se intenta"
        save()
        return 2
    need = disk_need(plan)
    metrics["plan"] = dict(plan, need_gb=need)
    fg = env["free_gb"]
    log(f"plan {plan['name']} · libre {fg} GB · modelos piden {need} GB (el install va aparte)")

    # Los assets se buscan ANTES de instalar y bajar 27 GB: si falta el retrato, la corrida muere en
    # segundos y no quema cinco minutos de la sesión ajena (20/12: falló recién después del fetch).
    base, kf = stills()
    metrics["assets"] = {"base": base, "kf": kf}
    if not base:
        metrics["verdict"] = "falta assets/base_portrait.png"
        log("VERDICT:", metrics["verdict"])
        save()
        return 6

    st = install_code()
    if st.get("uv_sync_rc") not in (0, None) and st.get("pip_rc") not in (0, None):
        metrics["verdict"] = "no se pudo instalar ltx-pipelines (uv sync y pip -e fallaron)"
        save()
        return 4

    # el disco se mide DESPUES del install: el venv con torch pesa lo suyo
    freed = clean_caches()
    fg = free_gb()[0]
    metrics["stages"]["disk_gate"] = {"freed_gb": freed, "free_gb": fg, "need_gb": need}
    if fg < need:
        metrics["verdict"] = (f"pared de DISCO, no de GPU: plan {plan['name']} pide {need} GB de modelos "
                              f"({plan['ckpt_gb']} ckpt + {GEMMA_GB} gemma + {UPS_GB} upscaler + {SLACK_GB} aire) "
                              f"y quedan {fg} GB libres despues del install. No bajo 50 GB para fallar despues.")
        log("VERDICT:", metrics["verdict"])
        save()
        return 3
    log(f"disco ok: {fg} GB libres, {need} GB de modelos")

    paths = fetch_models(plan)
    if paths[0] is None:
        metrics["verdict"] = "faltan pesos despues de bajar (ver stages.fetch)"
        save()
        return 5

    # --- smoke: la unidad chica primero ---
    sm_out = os.path.join(OUT, "ltx2_smoke.mp4")
    smoke, err = gen("smoke", sm_out, SMOKE_FRAMES, PROBE_W, PROBE_H, [(base, 0, 1.0)], False, paths)
    metrics["stages"]["smoke"] = smoke
    if not smoke["ok"]:
        metrics["stages"]["smoke"]["stderr_tail"] = err[-1500:]
        metrics["verdict"] = "el smoke de 9 cuadros no genero archivo: no se encola un clip largo"
        save()
        return 7
    sm_m = measure(sm_out, base, "smoke")
    metrics["stages"]["smoke"]["measure"] = sm_m
    per_frame = smoke["gen_s"] / max(1, SMOKE_FRAMES)
    proj_min = round(per_frame * LONG_FRAMES / 60, 1)
    metrics["stages"]["smoke"]["s_per_frame"] = round(per_frame, 2)
    metrics["stages"]["smoke"]["proj_min_long"] = proj_min
    log(f"smoke {smoke['gen_s']}s -> {per_frame:.1f}s/cuadro -> {LONG_FRAMES} cuadros ≈ {proj_min} min")
    if proj_min > BUDGET_MAIN_MIN:
        metrics["verdict"] = (f"proyeccion {proj_min} min para {LONG_FRAMES} cuadros, sobre el presupuesto "
                              f"{BUDGET_MAIN_MIN} min: se corta antes de encolar (un timeout cuesta el dia)")
        save()
        return 8

    # --- A: deriva sola, 16s, sin ancla final ---
    a_out = os.path.join(OUT, "ltx2_A.mp4")
    # UNA ventana de 385 cuadros es la prueba literal de "cuanto aguanta", pero solo se intenta
    # si la placa da margen. Con 40 GB se va directo a ventanas: intentar el largo ahi es pagar
    # un OOM de media hora para aprender lo que la VRAM ya dice. No es medicion, es decision.
    vram = (gpu_info() or [{}])[0].get("vram_gb", 0.0)
    wide_first = vram >= 60
    metrics["stages"]["window_choice"] = {"vram_gb": vram, "unwindowed_first": wide_first,
                                         "gemma_fits_in_vram": vram >= GEMMA_GB + plan["ckpt_gb"]}
    log("VENTANA", json.dumps(metrics["stages"]["window_choice"]))
    ra, erra = gen("A", a_out, LONG_FRAMES, PROBE_W, PROBE_H, [(base, 0, 1.0)], not wide_first, paths)
    ra["chunked_first"] = not wide_first
    if not ra["ok"]:
        metrics["stages"]["run_A_unwindowed_fail"] = {"rc": ra["rc"], "gen_s": ra["gen_s"], "stderr_tail": erra[-800:]}
        ra, erra = gen("A", a_out, LONG_FRAMES, PROBE_W, PROBE_H, [(base, 0, 1.0)], True, paths)
        ra["retry_chunked"] = True
    metrics["stages"]["run_A"] = ra
    if ra["ok"]:
        metrics["stages"]["run_A"]["measure"] = measure(a_out, base, "A_movimiento")
    else:
        metrics["stages"]["run_A"]["stderr_tail"] = erra[-1500:]

    # --- B: la idea de Z85, anclas cada 5s en una linea continua ---
    if ra["ok"] and kf.get("K0") and kf.get("K1") and kf.get("K2"):
        b_out = os.path.join(OUT, "ltx2_B.mp4")
        b_imgs = [(kf["K0"], 0, 1.0), (kf["K1"], 120, 0.7), (kf["K2"], 240, 0.7)]
        rb, errb = gen("B", b_out, LONG_FRAMES, PROBE_W, PROBE_H, b_imgs, not wide_first, paths)
        rb["chunked_first"] = not wide_first
        if not rb["ok"]:
            metrics["stages"]["run_B_unwindowed_fail"] = {"rc": rb["rc"], "stderr_tail": errb[-800:]}
            rb, errb = gen("B", b_out, LONG_FRAMES, PROBE_W, PROBE_H, b_imgs, True, paths)
            rb["retry_chunked"] = True
        metrics["stages"]["run_B"] = rb
        if rb["ok"]:
            metrics["stages"]["run_B"]["measure"] = measure(b_out, kf["K0"], "B_anclado")
        else:
            metrics["stages"]["run_B"]["stderr_tail"] = errb[-1500:]
    else:
        metrics["stages"]["run_B"] = {"skipped": "sin A o sin keyframes K0/K1/K2"}

    # --- hojas de contacto ---
    for name in ("ltx2_A.mp4", "ltx2_B.mp4"):
        p = os.path.join(OUT, name)
        if os.path.isfile(p):
            sh(["ffmpeg", "-y", "-v", "error", "-i", p, "-vf",
                "select='not(mod(n,8))',scale=180:-2,tile=4x8", "-frames:v", "1",
                p.replace(".mp4", "_sheet.jpg")])

    metrics["verdict"] = "medido"
    save()
    log("=== DONE", round(time.time() - T0), "s ===")
    return 0


if __name__ == "__main__":
    try:
        rc = main()
    except Exception:
        traceback.print_exc()
        metrics["stages"]["fatal"] = traceback.format_exc()[-2000:]
        rc = 99
    finally:
        save()
        try:
            with open(os.path.join(OUT, "ltx2_summary.txt"), "w") as f:
                f.write(f"fin: {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
                f.write(f"elapsed_s: {round(time.time() - T0)}\n")
                f.write(f"verdict: {metrics.get('verdict')}\n")
                f.write(f"plan: {json.dumps(metrics.get('plan'))}\n")
                for k in ("smoke", "run_A", "run_B"):
                    v = metrics["stages"].get(k, {})
                    m = v.get("measure", {}) if isinstance(v, dict) else {}
                    f.write(f"{k}: gen_s={v.get('gen_s')} ok={v.get('ok')} proj_min={v.get('proj_min_long')} "
                            f"dur={m.get('media', {}).get('duration_s')} frames={m.get('media', {}).get('frames')} "
                            f"audio={m.get('media', {}).get('audio')} dups={m.get('dup_frames')} "
                            f"motion={m.get('motion_mean')} ssim_fl={m.get('ssim_first_last')} "
                            f"face_fl={m.get('ssim_face_first_last')} still_last={m.get('ssim_still_last')}\n")
        except Exception:
            pass
    sys.exit(rc if DRY else 0)
