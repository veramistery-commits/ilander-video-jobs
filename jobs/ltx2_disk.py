#!/usr/bin/env python3
"""
ltx2_run — LTX-2 medido POR DENTRO: una sola carga, el smoke, y el clip largo con reloj por chunk.

El probe de ayer (ltx2_probe.py) medía mal: corría el CLI, que carga los 27 GB + Gemma en cada
invocación, y dividía TODO el tiempo por los cuadros del smoke. Así el costo de la carga se
repartía entre 9 cuadros y salía 44,2 s/cuadro (283 min para 385). No medía el modelo: medía
la carga, multiplicada.

Esto carga el pipeline UNA vez, y después:
  1) smoke de 9 cuadros con su tiempo aparte de la carga
  2) clip largo por chunks (97 de ventana, 25 de solape, crossfade), cronometrado chunk por chunk
  3) si el chunk 1 proyecta más que el reloj que queda, corta ahí y deja el parcial + los números

Lo que informa, en orden de valor:
  t_load · RSS pico · s/cuadro marginal · s/chunk a 97 · proyección 12s y 16s · si salió audio

Modo local sin GPU:  L2_DRY=1 python3 jobs/ltx2_run.py
"""
import os, sys, json, time, shutil, subprocess, traceback, glob, resource

T0 = time.time()
DRY = os.environ.get("L2_DRY") == "1"
OUT = "/tmp/ltx2dry" if DRY else ("/content/out" if os.path.isdir("/content") else "/kaggle/working")
os.makedirs(OUT, exist_ok=True)
LOG = os.path.join(OUT, "ltx2_run.log")
MET = os.path.join(OUT, "ltx2_metrics.json")
REPO_RAW = "https://raw.githubusercontent.com/veramistery-commits/ilander-video-jobs/main/"
WORK = "/tmp/ltx2dry" if DRY else "/content/ltx2"
MDIR = os.path.join(WORK, "models")
CODE = os.path.join(WORK, "LTX-2")

# --- qué se corre (todo por env, sin tocar el archivo) ---
LADDER = [int(x) for x in os.environ.get("L2_LADDER", "9").split(",") if x.strip()]
TARGET_FRAMES = int(os.environ.get("L2_TARGET_FRAMES", "289"))   # 289 = 12.04s a 24fps (8*36+1)
CHUNK_FRAMES = int(os.environ.get("L2_CHUNK_FRAMES", "97"))
CHUNK_CARRY = int(os.environ.get("L2_CHUNK_CARRY", "25"))
DEADLINE_MIN = float(os.environ.get("L2_DEADLINE_MIN", "150"))   # reloj duro: lo que queda de sesión
SMOKE_W, SMOKE_H = 512, 896
TARGET_W = int(os.environ.get("L2_W", "512"))
TARGET_H = int(os.environ.get("L2_H", "896"))
SEED = int(os.environ.get("L2_SEED", "10"))

metrics = {"t0": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "dry": DRY,
           "env_cfg": {"ladder": LADDER, "target_frames": TARGET_FRAMES,
                       "chunk": [CHUNK_FRAMES, CHUNK_CARRY], "deadline_min": DEADLINE_MIN,
                       "res": [TARGET_W, TARGET_H], "seed": SEED},
           "stages": {}}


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
    log("$", " ".join(cmd)[:400])
    t = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=cwd, env=env)
    dt = round(time.time() - t, 1)
    if p.returncode != 0:
        log(f"  rc={p.returncode} ({dt}s) stderr tail:\n{p.stderr[-1200:]}")
    else:
        log(f"  ok ({dt}s)")
    return p, dt


def rss_gb():
    """Pico de RSS del proceso en GB (ru_maxrss viene en KB en Linux)."""
    try:
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576, 1)
    except Exception:
        return -1.0


def mem_line():
    p = subprocess.run(["bash", "-lc", "free -g | head -2"], capture_output=True, text=True)
    return p.stdout.strip().replace("\n", " | ")


def mem_avail_gb():
    """MemAvailable de /proc/meminfo: el OOM mira disponible, no libre."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return round(int(line.split()[1]) / 1048576, 1)
    except Exception:
        pass
    return -1.0


def start_mem_trail(every=2.0, path=None):
    """Hilo que deja el rastro de RAM en disco cada 2 s.

    Un SIGKILL no deja traceback ni pasa por el finally, asi que el unico testigo de que la pared
    fue memoria es este archivo: si el ultimo renglon muestra disponible ~0, lo mato el OOM.
    """
    import threading
    path = path or os.path.join(OUT, "mem.log")
    state = {"stop": False, "min_avail_gb": None, "rows": 0}

    def loop():
        while not state["stop"]:
            a = mem_avail_gb()
            if a >= 0:
                m = state["min_avail_gb"]
                state["min_avail_gb"] = a if m is None else min(m, a)
                state["rows"] += 1
                try:
                    with open(path, "a") as f:
                        f.write(f"{time.strftime('%H:%M:%S', time.gmtime())} avail_gb {a}\n")
                except Exception:
                    pass
            time.sleep(every)

    th = threading.Thread(target=loop, daemon=True)
    th.start()
    return state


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
    if not gpus:
        return None
    g = gpus[0]
    cc, vram = g.get("cc", 0.0), g.get("vram_gb", 0.0)
    if vram < 24:
        return None
    if cc >= 10.0:
        return {"name": "blackwell-nvfp4", "ckpt": "ltx-2-19b-distilled-fp4.safetensors", "ckpt_gb": 20.0,
                "quant": "nvfp4-prequant", "offload": "none" if vram >= 44 else "cpu"}
    if cc >= 9.0:
        return {"name": "hopper-fp8", "ckpt": "ltx-2-19b-distilled-fp8.safetensors", "ckpt_gb": 27.1,
                "quant": "fp8-scaled-mm", "offload": "none" if vram >= 60 else "cpu"}
    # A100 40: offload a RAM NO entra. Medido 20/12 (18:56Z): con cpu quedan residentes los 27,1
    # del transformer y ademas los 50,2 de Gemma al codificar el prompt = 77 sobre 83 totales, y
    # el proceso muere sin traceback (SIGKILL) durante la carga. Con disk las dos cosas se leen del
    # safetensors por bloque (StreamingConfig mode="disk"), la RAM no acumula y el precio es I/O.
    return {"name": "ampere-fp8-cast-disk", "ckpt": "ltx-2-19b-distilled-fp8.safetensors", "ckpt_gb": 27.1,
            "quant": "fp8-cast", "offload": os.environ.get("L2_OFFLOAD", "disk")}


GEMMA_GB = 50.2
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


def pkg_check():
    """Gate de 3 segundos: si la API que voy a llamar no existe en este commit, se dice AHORA
    y no después de bajar 27 GB. Devuelve (ok, detalle)."""
    probe = (
        "import json,sys;"
        "d={};"
        "from ltx_pipelines.distilled import DistilledPipeline; d['DistilledPipeline']=1;"
        "from ltx_pipelines.utils.args import (resolve_cli_params, default_2_stage_distilled_arg_parser,"
        " add_chunk_layout_args, add_keyframe_decode_arg, add_generated_keyframes_arg, chunk_config_from_args);"
        "d['args']=1;"
        "from ltx_pipelines.utils.media_io import encode_media_segments; d['encode']=1;"
        "from ltx_pipelines.utils.types import ImageConditioningInput, OffloadMode; d['types']=1;"
        "d['offload']=[m.name.lower() for m in OffloadMode];"
        "print(json.dumps(d))"
    )
    p = subprocess.run(py_prefix_prefix() + ["-c", probe], capture_output=True, text=True,
                       cwd=CODE if os.path.isdir(CODE) else None, timeout=600)
    ok = p.returncode == 0 and '"encode"' in p.stdout
    det = (p.stdout or "").strip()[-400:] if ok else ("rc=%s %s" % (p.returncode, (p.stderr or "")[-800:]))
    metrics["stages"]["pkg_check"] = {"ok": ok, "detail": det}
    log("PKG", "ok" if ok else "FAIL", det)
    return ok


def py_prefix():
    venv = os.path.join(CODE, ".venv", "bin", "python")
    return [venv] if os.path.isfile(venv) else [sys.executable]


def py_prefix_prefix():
    return py_prefix()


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


# ==================== 3. MEDICION ====================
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
    import numpy as np
    buf = np.frombuffer(p.stdout, dtype=np.uint8)
    if buf.size == 0 or buf.size % (width * h) != 0:
        return None
    return buf.reshape(-1, h, width).astype("float32")


def ssim(a, b):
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
    rms_frames = [float(np.sqrt(np.mean(x[i * win:(i + 1) * win] ** 2))) for i in range(max(1, n))]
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
    """Un guard se prueba con el caso que DEBE fallar."""
    st = {}
    src = next((p for p in ["/workspace/xmas_1597.mp4", "/workspace/ivj/done/p15_720.mp4"] if os.path.isfile(p)), None)
    if src:
        m = measure(src, label="selftest_real")
        st["real"] = {k: m.get(k) for k in ("media", "dup_frames", "dup_ratio", "motion_mean", "ssim_first_last", "audio")}
    still = next((p for p in ["/workspace/ivj/assets/base_portrait.png"] if os.path.isfile(p)), None)
    if still:
        flat = os.path.join(OUT, "selftest_static.mp4")
        sh(["ffmpeg", "-y", "-v", "error", "-loop", "1", "-i", still, "-vf",
            "scale=320:-2,format=yuv420p,fps=24", "-frames:v", "10", "-c:v", "libx264",
            "-pix_fmt", "yuv420p", flat])
        mf = measure(flat, still, label="selftest_static")
        mov = os.path.join(OUT, "selftest_moving.mp4")
        sh(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=320x560:r=24:d=1",
            "-frames:v", "10", "-c:v", "libx264", "-pix_fmt", "yuv420p", mov])
        mm = measure(mov, None, label="selftest_moving")
        st["static"] = {k: mf.get(k) for k in ("n_gray", "dup_frames", "dup_ratio", "motion_mean", "ssim_first_last")}
        st["moving"] = {k: mm.get(k) for k in ("n_gray", "dup_frames", "dup_ratio", "motion_mean", "ssim_first_last")}
        st["guard"] = "PASS" if (mf.get("dup_ratio", 0) >= 0.9 and mm.get("dup_ratio", 1) <= 0.1) else "FAIL"
        assert st["guard"] == "PASS", f"el medidor no distingue congelado de movimiento: {st['guard']}"
    metrics["stages"]["selftest"] = st
    log("SELFTEST", json.dumps(st))
    return st


# ==================== 4. GENERACION EN PROCESO (una carga, N corridas) ====================
PROMPT = ("Photorealistic vertical medium close-up of a young woman with pale skin and shoulder-length dark wavy "
          "hair, wearing a deep green military wool coat with brass buttons over a cream high-collared blouse, "
          "standing in front of a Christmas tree that is soft warm golden bokeh behind her. She breathes, shifts "
          "her weight, turns her head to one side and then back to the lens, her hair and shoulders moving with "
          "her, and she speaks one short phrase: 'Feliz Navidad, amigo mio.' Lip movement matches her voice, "
          "natural hand gesture enters the frame, camera locked on a tripod, consistent face and outfit, "
          "cinematic 9:16")


def build_pipeline(ck, gem, ups, plan):
    """Mismo camino que main() del CLI hasta la construcción; después el loop lo manejo yo."""
    sys.argv = ["ltx2_run", "--distilled-checkpoint-path", ck]
    from ltx_pipelines.distilled import DistilledPipeline
    from ltx_pipelines.utils.args import (add_chunk_layout_args, add_generated_keyframes_arg,
                                          add_keyframe_decode_arg, default_2_stage_distilled_arg_parser,
                                          resolve_cli_params)
    params = resolve_cli_params(distilled=True)
    parser = add_chunk_layout_args(add_keyframe_decode_arg(add_generated_keyframes_arg(
        default_2_stage_distilled_arg_parser(params=params, supports_auto_duration=True))))
    base = ["--distilled-checkpoint-path", ck, "--gemma-root", gem, "--spatial-upsampler-path", ups,
            "--quantization", plan["quant"], "--offload", plan["offload"],
            "--prompt", PROMPT, "--seed", str(SEED)]
    args = parser.parse_args(base)
    t = time.time()
    pipe = DistilledPipeline(
        model_paths=args.model_paths,
        spatial_upsampler_path=args.spatial_upsampler_path,
        loras=tuple(args.lora) if getattr(args, "lora", None) else (),
        quantization=args.quantization,
        compilation_config=getattr(args, "compile", None),
        offload_mode=args.offload_mode,
        prompt_enhancer_gemma_root=getattr(args, "prompt_enhancer_gemma_root", None),
        diffvae_optimization=args.diffvae_optimization,
    )
    return pipe, args, round(time.time() - t, 1), params


def run_clip(pipe, args, label, outpath, frames, w, h, images, chunked,
             n_chunks_expected=None, clock_s=None):
    """Genera y escribe mientras cuenta: el tiempo de cada chunk, no el total.

    clock_s + n_chunks_expected: después del chunk 1 se proyecta el total. Si no entra en el
    reloj que queda, se corta ahí. El parcial queda escrito y el número (chunk1 x N) se informa,
    así que un corte no es una corrida perdida: es la medición del unitario real.
    """
    from ltx_core.model.video_vae import AUTO_TILING
    from ltx_pipelines.chunks import ChunkConfig
    from ltx_pipelines.utils.media_io import encode_media_segments

    cfg = None
    if chunked:
        cfg = ChunkConfig(chunk_pixel_frames=CHUNK_FRAMES, next_video_carry_frames=CHUNK_CARRY)

    marks, stop = [], {}
    t_start = time.time()

    def tap(it):
        last = t_start
        for i, seg in enumerate(it):
            now = time.time()
            marks.append(round(now - last, 1))
            last = now
            log(f"  [{label}] chunk {i + 1}: {marks[-1]}s · t+{round(now - t_start)}s · rss {rss_gb()}GB")
            yield seg
            if i == 0 and clock_s and n_chunks_expected:
                est = marks[0] * n_chunks_expected
                stop["est_total_s"] = round(est, 1)
                if est > clock_s:
                    stop["why"] = (f"chunk1 {marks[0]}s x {n_chunks_expected} chunks = "
                                   f"{round(est / 60, 1)} min > reloj {round(clock_s / 60)} min")
                    log("  ABORT", stop["why"])
                    return

    try:
        chunks, nf, _tiling = pipe.stream_chunks(
            prompt=PROMPT, seed=SEED, height=h, width=w, frame_rate=24.0,
            images=images, num_frames=frames, tiling_config=AUTO_TILING,
            chunk_config=cfg,
        )
        encode_media_segments(tap(chunks), fps=24.0, output_path=outpath, video_chunks_number=None)
    except Exception as e:
        log("GEN FAIL", label, type(e).__name__, str(e)[:300])
        metrics["stages"][label + "_error"] = {"err": type(e).__name__, "msg": str(e)[:600],
                                               "tb": traceback.format_exc()[-1200:], "marks": marks}
        return {"ok": False, "err": str(e)[:200], "marks": marks, "total_s": round(time.time() - t_start, 1)}
    total = round(time.time() - t_start, 1)
    ok = os.path.isfile(outpath) and os.path.getsize(outpath) > 1000
    r = {"ok": ok, "total_s": total, "marks": marks, "n_chunks": len(marks),
         "frames_req": frames, "res": [w, h], "chunked": bool(chunked),
         "chunk_cfg": [CHUNK_FRAMES, CHUNK_CARRY] if chunked else None,
         "stopped": stop.get("why"), "est_total_s_from_chunk1": stop.get("est_total_s"),
         "rss_peak_gb": rss_gb(), "mem_after": mem_line()}
    if marks:
        r["first_chunk_s"] = marks[0]
        if len(marks) > 1:
            r["next_chunks_s"] = marks[1:]
    log("GEN", label, json.dumps({k: r[k] for k in r if k != "mem_after"}))
    return r


def estimate(r, target_frames=TARGET_FRAMES):
    """Con el costo REAL del primer chunk de 97 cuadros, cuánto cuesta 12s y 16s."""
    if not r.get("first_chunk_s") or not r.get("chunked"):
        return None
    step = CHUNK_FRAMES - CHUNK_CARRY
    out = {}
    for name, frames in (("12s", 289), ("16s", 385)):
        n = max(1, -(-(frames - CHUNK_FRAMES) // step) + 1)
        out[name] = {"frames": frames, "chunks": n, "min_if_flat": round(r["first_chunk_s"] * n / 60, 1)}
    return out


# ==================== 5. ASSETS ====================
HERE = os.path.dirname(os.path.abspath(__file__))
ROOTS = [HERE, os.path.dirname(HERE), os.getcwd(), WORK, "/content/ltx2",
         "/content/ilander-video-jobs", "/content", "/tmp"]


def fetch_asset(rel, dest_dir):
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
    cands = [os.path.join(r, rel) for r in ROOTS]
    tried.append(rel)
    for c in cands:
        if os.path.isfile(c):
            log("ASSET local", rel, "->", c)
            return c
    return fetch_asset(rel, os.path.join(WORK, "assets_dl"))


def stills():
    tried = []
    base = find_asset(os.path.join("assets", "base_portrait.png"), tried)
    kf = {k: find_asset(os.path.join("done", "kf", f"{k}.png"), tried) for k in ("K0", "K1", "K2")}
    if not base:
        log("ASSETS MISSING cwd=", os.getcwd(), "here=", HERE)
        for r in ROOTS:
            try:
                log("  root", r, sorted(os.listdir(r))[:12] if os.path.isdir(r) else "no-existe")
            except Exception as e:
                log("  root", r, "ilegible", type(e).__name__)
    metrics["assets_tried"] = tried
    return base, kf


# ==================== 6. MAIN ====================
def main():
    log("=== LTX2 RUN start", metrics["t0"], "dry=", DRY, "===")
    log("CFG", json.dumps(metrics["env_cfg"]))
    os.makedirs(WORK, exist_ok=True)

    if DRY:
        selftest()
        b, k = stills()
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
    log(f"plan {plan['name']} · libre {env['free_gb']} GB · modelos piden {need} GB (el install va aparte)")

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
    if not pkg_check():
        metrics["verdict"] = "la API que llama el driver no está en este commit (ver stages.pkg_check)"
        save()
        return 9

    freed = clean_caches()
    fg = free_gb()[0]
    metrics["stages"]["disk_gate"] = {"freed_gb": freed, "free_gb": fg, "need_gb": need}
    if fg < need:
        metrics["verdict"] = (f"pared de DISCO: {plan['name']} pide {need} GB y quedan {fg} después del install")
        log("VERDICT:", metrics["verdict"])
        save()
        return 3

    paths = fetch_models(plan)
    if paths[0] is None:
        metrics["verdict"] = "faltan pesos después de bajar (ver stages.fetch)"
        save()
        return 5
    ck, gem, ups = paths

    # --- una carga, y la carga se mide APARTE ---
    trail = start_mem_trail()
    a0 = mem_avail_gb()
    log(f"LOAD start · offload={plan['offload']} · quant={plan['quant']} · disponible {a0} GB")
    try:
        pipe, args, t_load, _params = build_pipeline(ck, gem, ups, plan)
    except Exception as e:
        metrics["stages"]["load"] = {"ok": False, "err": type(e).__name__, "msg": str(e)[:400],
                                     "tb": traceback.format_exc()[-2000:]}
        metrics["verdict"] = f"la carga del pipeline falló: {type(e).__name__}"
        save()
        return 10
    metrics["stages"]["load"] = {"ok": True, "s": t_load, "rss_peak_gb": rss_gb(), "mem_after": mem_line(),
                                 "mem_avail_before_gb": a0, "mem_avail_min_gb": trail["min_avail_gb"],
                                 "offload": plan["offload"]}
    log(f"CARGA {t_load}s · rss pico {rss_gb()} GB · ram disponible min {trail['min_avail_gb']} GB · {mem_line()}")
    save()

    # --- escalera: la unidad chica, con su propio reloj ---
    from ltx_pipelines.utils.types import ImageConditioningInput
    lat = {}
    for n in LADDER:
        p = os.path.join(OUT, f"ltx2_l{n}.mp4")
        r = run_clip(pipe, args, f"ladder{n}", p, n, SMOKE_W, SMOKE_H,
                     [ImageConditioningInput.at(base, 0, 1.0)], False)
        r["measure"] = measure(p, base, f"ladder{n}") if r["ok"] else None
        lat[f"n{n}"] = r
        metrics["stages"]["ladder"] = lat
        save()
    if len(LADDER) >= 2:
        a, b = lat.get(f"n{LADDER[0]}"), lat.get(f"n{LADDER[-1]}")
        if a and b and a.get("ok") and b.get("ok"):
            dn = LADDER[-1] - LADDER[0]
            if dn > 0:
                marg = (b["total_s"] - a["total_s"]) / dn
                metrics["s_per_frame_marginal"] = round(marg, 2)
                log(f"MARGINAL ({b['total_s']}-{a['total_s']})/{dn} = {marg:.2f} s/cuadro")

    # --- el clip largo: el costo real es el chunk 1 de 97 ---
    step = CHUNK_FRAMES - CHUNK_CARRY
    n_chunks = max(1, -(-(TARGET_FRAMES - CHUNK_FRAMES) // step) + 1)
    spend_min = (time.time() - T0) / 60
    left_min = max(1.0, DEADLINE_MIN - spend_min)
    tgt = os.path.join(OUT, f"ltx2_{TARGET_FRAMES}.mp4")
    metrics["stages"]["target_plan"] = {"frames": TARGET_FRAMES, "chunks": n_chunks,
                                        "left_min": round(left_min, 1), "res": [TARGET_W, TARGET_H]}
    log(f"TARGET {TARGET_FRAMES} cuadros = {n_chunks} chunks de {CHUNK_FRAMES}/{CHUNK_CARRY} · "
        f"quedan {left_min:.0f} min de reloj")

    # Igual que antes: no se encola a ciegas. Se corre, y si el chunk 1 solo ya no entra en lo que
    # queda del reloj, se corta en 1 y queda el parcial con sus números.
    clock_s = max(300.0, (left_min - 8) * 60)
    metrics["stages"]["target_plan"]["clock_s"] = round(clock_s)
    rt = run_clip(pipe, args, f"target{TARGET_FRAMES}", tgt, TARGET_FRAMES, TARGET_W, TARGET_H,
                  [ImageConditioningInput.at(base, 0, 1.0)], True,
                  n_chunks_expected=n_chunks, clock_s=clock_s)
    metrics["stages"]["target"] = rt
    save()

    if rt.get("ok"):
        metrics["stages"]["target"]["measure"] = measure(tgt, base, "target")
        sheet = tgt.replace(".mp4", "_sheet.jpg")
        sh(["ffmpeg", "-y", "-v", "error", "-i", tgt, "-vf",
            "select='not(mod(n,8))',scale=180:-2,tile=5x6", "-frames:v", "1", sheet])
    metrics["projection"] = estimate(rt)
    if metrics["projection"]:
        log("PROYECCION", json.dumps(metrics["projection"]))

    metrics["verdict"] = ("medido: %s cuadros en %s chunks, %ss" % (TARGET_FRAMES, rt.get("n_chunks"), rt.get("total_s"))
                          if rt.get("ok") else f"el target no salió: {rt.get('err')}")
    save()
    log("VERDICT:", metrics["verdict"])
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
                ld = metrics["stages"].get("load", {})
                f.write(f"load: ok={ld.get('ok')} s={ld.get('s')} rss_peak_gb={ld.get('rss_peak_gb')}\n")
                for k, v in (metrics["stages"].get("ladder") or {}).items():
                    m = v.get("measure") or {}
                    f.write(f"ladder {k}: ok={v.get('ok')} total_s={v.get('total_s')} "
                            f"frames={m.get('media', {}).get('frames')} audio={m.get('media', {}).get('audio')}\n")
                for name, v in list(metrics["stages"].items()):
                    if isinstance(v, dict) and v.get("marks"):
                        m = v.get("measure") or {}
                        f.write(f"{name}: ok={v.get('ok')} total_s={v.get('total_s')} marks={v.get('marks')} "
                                f"stopped={v.get('stopped')} dur={m.get('media', {}).get('duration_s')} "
                                f"frames={m.get('media', {}).get('frames')} audio={m.get('media', {}).get('audio')} "
                                f"dups={m.get('dup_frames')} motion={m.get('motion_mean')} "
                                f"ssim_fl={m.get('ssim_first_last')} still_last={m.get('ssim_still_last')}\n")
                if metrics.get("s_per_frame_marginal") is not None:
                    f.write(f"s_per_frame_marginal: {metrics['s_per_frame_marginal']}\n")
                if metrics.get("projection"):
                    f.write(f"projection: {json.dumps(metrics['projection'])}\n")
        except Exception:
            pass
    sys.exit(rc if DRY else 0)
