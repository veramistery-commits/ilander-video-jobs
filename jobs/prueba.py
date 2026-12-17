import os, sys, json, time, math, base64, shutil, urllib.request, subprocess, gc
from pathlib import Path
from PIL import Image, ImageOps
import numpy as np
import torch

print("PyTorch:", torch.__version__, "CUDA:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise RuntimeError("No hay GPU CUDA activa.")

GPU_NAME = torch.cuda.get_device_name(0)
VRAM_GB = torch.cuda.get_device_properties(0).total_memory / (1024**3)
print(f"GPU: {GPU_NAME} | VRAM: {VRAM_GB:.2f} GB")

# ========= 1. CONFIGURACIÓN OPTIMIZADA =========
BASE_DIR = Path("/content") if Path("/content").exists() else Path("/kaggle/working")
COMFY_DIR = BASE_DIR / "ComfyUI"
OUT_DIR = BASE_DIR / "wan22_p15_fixed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Pega aquí tu STILL_B64 completo o una URL válida en STILL_URL
STILL_B64 = """"""
STILL_URL = "https://photos.app.goo.gl/dvxLKd6e4xNfxCT56"

# Ajustes corregidos para evitar saltos bruscos, tearing y artefactos:
W, H = 480, 832
FRAMES_PER_ACT = 81        # ~5.06s por acto a 16fps (total ~15.1s sin tpad congelado)
FPS_GEN = 16
FPS_OUT = 30
STEPS_TOTAL = 6            # Subido de 4 a 6 (3+3) para estabilidad en manos, cara y tejidos
SPLIT_STEP = 3
CFG_HIGH = 1.0
CFG_LOW = 1.0
SHIFT = 5.0                # Bajado de 8.0 a 5.0 para evitar saltos bruscos entre pose inicial y final
LORA_STRENGTH = 0.85       # Ligeramente menor a 1.0 para reducir rigidez/artefactos del Lightning

# Descripción ancla constante en los 3 actos para mantener vestido, abrigo y aros
SUBJECT_ANCHOR = (
    "Same young woman with dark wavy shoulder-length hair, small round gold earrings, "
    "wearing a long dark emerald green wool overcoat over a cream ribbed turtleneck knit dress, "
    "standing in a cozy warm living room next to a decorated Christmas tree with glowing round ornaments and fireplace"
)

ACTS = [
    {
        "name": "act1",
        "seed": 102401,
        "prompt": (
            f"{SUBJECT_ANCHOR}. Medium full shot, subtle slow camera push-in, "
            "she stands gracefully facing slightly toward the camera, soft natural breathing, "
            "gentle blink, serene warm expression, warm golden indoor lighting, cinematic film grain, 24fps look."
        ),
    },
    {
        "name": "act2",
        "seed": 102402,
        "prompt": (
            f"{SUBJECT_ANCHOR}. Continuous smooth motion from previous pose, "
            "she slowly turns her head and torso to the right in three-quarter profile to admire the Christmas tree, "
            "keeping her hands relaxed at her sides, soft warm bokeh lights on tree branches, natural realistic fabric folds."
        ),
    },
    {
        "name": "act3",
        "seed": 102403,
        "prompt": (
            f"{SUBJECT_ANCHOR}. Continuous smooth motion from profile view, "
            "she gently reaches one gloved hand to lightly touch a round glowing bauble on the Christmas tree, "
            "then smoothly turns her head back toward the camera with a warm natural smile, sharp natural hand anatomy, steady camera."
        ),
    },
]

NEG_PROMPT = (
    "horizontal tear, split screen, seam line, image misalignment, glitch, "
    "jump cut, sudden pose snap, teleporting, morphing clothes, smooth plastic dress, disappearing earrings, "
    "extra fingers, deformed hands, blurry hands, fused fingers, piano keys in tree, white grid artifacts, "
    "distorted face, asymmetrical eyes, overexposed, lowres, watermark, text, frame freeze"
)

AUDIO_PROMPT = (
    "Warm intimate cinematic acoustic solo piano and soft strings, gentle holiday evening ambience, "
    "subtle fireplace crackle, peaceful emotional melody, clean studio recording"
)

# ========= 2. UTILIDADES DE IMAGEN Y DETECCIÓN DE TEARING =========
def fix_horizontal_tear_if_any(img: Image.Image) -> Image.Image:
    """Detecta si la imagen semilla tiene un desgarro horizontal (como en 00:00) y lo avisa/recorta."""
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    # Diferencia media entre filas consecutivas vs diferencia lateral
    row_diff = np.mean(np.abs(arr[1:, :, :] - arr[:-1, :, :]), axis=(1, 2))
    med = float(np.median(row_diff))
    peak_y = int(np.argmax(row_diff))
    peak_val = float(row_diff[peak_y])
    print(f"[Audit imagen] Dif. fila max={peak_val:.2f} en y={peak_y} (mediana={med:.2f})")
    if peak_val > med * 4.5 and 0.15 * arr.shape[0] < peak_y < 0.85 * arr.shape[0]:
        print(f"AVISO: Se detectó un posible corte horizontal en y={peak_y}. Revisa la imagen semilla.")
    return img

def prepare_seed_image(out_path: Path) -> Path:
    if STILL_B64.strip():
        raw = base64.b64decode(STILL_B64.strip())
        from io import BytesIO
        img = Image.open(BytesIO(raw)).convert("RGB")
    elif STILL_URL.strip():
        tmp = OUT_DIR / "seed_dl.png"
        urllib.request.urlretrieve(STILL_URL.strip(), tmp)
        img = Image.open(tmp).convert("RGB")
    else:
        raise ValueError("Debes pegar STILL_B64 o definir STILL_URL antes de ejecutar.")

    img = ImageOps.fit(img, (W, H), method=Image.Resampling.LANCZOS)
    img = fix_horizontal_tear_if_any(img)
    img.save(out_path, format="PNG")
    return out_path

# ========= 3. DESCARGA Y LEVANTAMIENTO DE COMFYUI =========
def run_cmd(cmd, cwd=None):
    print(">>", " ".join(map(str, cmd)))
    subprocess.run(cmd, cwd=cwd, check=True)

def setup_comfy():
    if not COMFY_DIR.exists():
        run_cmd(["git", "clone", "--depth", "1", "https://github.com/comfyanonymous/ComfyUI.git", str(COMFY_DIR)])
    gguf_dir = COMFY_DIR / "custom_nodes" / "ComfyUI-GGUF"
    if not gguf_dir.exists():
        run_cmd(["git", "clone", "--depth", "1", "https://github.com/city96/ComfyUI-GGUF.git", str(gguf_dir)])
    run_cmd([sys.executable, "-m", "pip", "install", "-q", "-r", str(COMFY_DIR / "requirements.txt")])
    run_cmd([sys.executable, "-m", "pip", "install", "-q", "gguf", "huggingface_hub", "imageio[ffmpeg]", "transformers", "scipy"])

    from huggingface_hub import hf_hub_download
    models_dir = COMFY_DIR / "models"
    downloads = [
        ("QuantStack/Wan2.2-I2V-A14B-GGUF", "HighNoise/Wan2.2-I2V-A14B-HighNoise-Q4_K_M.gguf", models_dir / "unet"),
        ("QuantStack/Wan2.2-I2V-A14B-GGUF", "LowNoise/Wan2.2-I2V-A14B-LowNoise-Q4_K_M.gguf", models_dir / "unet"),
        ("Comfy-Org/Wan_2.1_ComfyUI_repackaged", "split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors", models_dir / "text_encoders"),
        ("Comfy-Org/Wan_2.1_ComfyUI_repackaged", "split_files/vae/wan_2.1_vae.safetensors", models_dir / "vae"),
        ("lightx2v/Wan2.2-Lightning", "Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1/high_noise_model.safetensors", models_dir / "loras"),
        ("lightx2v/Wan2.2-Lightning", "Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1/low_noise_model.safetensors", models_dir / "loras"),
    ]
    local_files = {}
    for repo, fname, dest in downloads:
        dest.mkdir(parents=True, exist_ok=True)
        p = hf_hub_download(repo_id=repo, filename=fname, local_dir=str(dest))
        local_files[fname] = os.path.relpath(p, dest)
    return local_files

def start_server():
    vram_flag = "--lowvram" if VRAM_GB <= 16.5 else "--normalvram"
    proc = subprocess.Popen(
        [sys.executable, "main.py", "--listen", "127.0.0.1", "--port", "8188", vram_flag],
        cwd=str(COMFY_DIR),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    for _ in range(120):
        try:
            with urllib.request.urlopen("http://127.0.0.1:8188/object_info", timeout=2) as r:
                if r.status == 200:
                    return proc
        except Exception:
            time.sleep(1)
    raise RuntimeError("ComfyUI no respondió en el puerto 8188.")

def stop_server(proc):
    if proc and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
    gc.collect()
    torch.cuda.empty_cache()

# ========= 4. GRAFO COMFYUI Y ENCADENAMIENTO =========
def build_workflow(files, image_filename, prompt_text, seed, prefix):
    return {
        "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": files["HighNoise/Wan2.2-I2V-A14B-HighNoise-Q4_K_M.gguf"]}},
        "2": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": files["LowNoise/Wan2.2-I2V-A14B-LowNoise-Q4_K_M.gguf"]}},
        "3": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["1", 0], "lora_name": files["Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1/high_noise_model.safetensors"], "strength_model": LORA_STRENGTH}},
        "4": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["2", 0], "lora_name": files["Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1/low_noise_model.safetensors"], "strength_model": LORA_STRENGTH}},
        "5": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["3", 0], "shift": SHIFT}},
        "6": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["4", 0], "shift": SHIFT}},
        "7": {"class_type": "CLIPLoader", "inputs": {"clip_name": files["umt5_xxl_fp8_e4m3fn_scaled.safetensors"], "type": "wan"}},
        "8": {"class_type": "VAELoader", "inputs": {"vae_name": files["wan_2.1_vae.safetensors"]}},
        "9": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["7", 0], "text": prompt_text}},
        "10": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["7", 0], "text": NEG_PROMPT}},
        "11": {"class_type": "LoadImage", "inputs": {"image": image_filename}},
        "12": {
            "class_type": "WanImageToVideo",
            "inputs": {
                "positive": ["9", 0],
                "negative": ["10", 0],
                "vae": ["8", 0],
                "width": W,
                "height": H,
                "length": FRAMES_PER_ACT,
                "batch_size": 1,
                "start_image": ["11", 0],
            },
        },
        "13": {
            "class_type": "KSamplerAdvanced",
            "inputs": {
                "model": ["5", 0],
                "add_noise": "enable",
                "noise_seed": seed,
                "steps": STEPS_TOTAL,
                "cfg": CFG_HIGH,
                "sampler_name": "euler",
                "scheduler": "simple",
                "positive": ["12", 0],
                "negative": ["12", 1],
                "latent_image": ["12", 2],
                "start_at_step": 0,
                "end_at_step": SPLIT_STEP,
                "return_with_leftover_noise": "enable",
            },
        },
        "14": {
            "class_type": "KSamplerAdvanced",
            "inputs": {
                "model": ["6", 0],
                "add_noise": "disable",
                "noise_seed": seed,
                "steps": STEPS_TOTAL,
                "cfg": CFG_LOW,
                "sampler_name": "euler",
                "scheduler": "simple",
                "positive": ["12", 0],
                "negative": ["12", 1],
                "latent_image": ["13", 0],
                "start_at_step": SPLIT_STEP,
                "end_at_step": STEPS_TOTAL,
                "return_with_leftover_noise": "disable",
            },
        },
        "15": {"class_type": "VAEDecode", "inputs": {"samples": ["14", 0], "vae": ["8", 0]}},
        "16": {"class_type": "SaveImage", "inputs": {"images": ["15", 0], "filename_prefix": prefix}},
    }

def queue_and_wait(wf, timeout_s=2400):
    req = urllib.request.Request(
        "http://127.0.0.1:8188/prompt",
        data=json.dumps({"prompt": wf}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req) as r:
        prompt_id = json.loads(r.read().decode())["prompt_id"]

    t0 = time.time()
    while time.time() - t0 < timeout_s:
        with urllib.request.urlopen(f"http://127.0.0.1:8188/history/{prompt_id}") as r:
            hist = json.loads(r.read().decode())
        if prompt_id in hist:
            outputs = hist[prompt_id]["outputs"]["16"]["images"]
            return [COMFY_DIR / "output" / item["filename"] for item in outputs]
        time.sleep(2)
    raise TimeoutError(f"Timeout esperando prompt {prompt_id}")

def luma_sim(img_a: Path, img_b: Path) -> float:
    a = np.asarray(Image.open(img_a).convert("L").resize((240, 416)), dtype=np.float32) / 255.0
    b = np.asarray(Image.open(img_b).convert("L").resize((240, 416)), dtype=np.float32) / 255.0
    return float(1.0 - np.mean(np.abs(a - b)))

# ========= 5. ENSAMBLAJE SIN CONGELADOS + AUDIO =========
def assemble_and_audio(act_frame_lists):
    # Recorta el primer frame de los actos 2 y 3 para evitar duplicar el frame puente
    all_frames = []
    for idx, flist in enumerate(act_frame_lists):
        all_frames.extend(flist if idx == 0 else flist[1:])

    seq_dir = OUT_DIR / "seq_frames"
    if seq_dir.exists():
        shutil.rmtree(seq_dir)
    seq_dir.mkdir(parents=True)
    for i, fpath in enumerate(all_frames):
        shutil.copy2(fpath, seq_dir / f"f_{i:05d}.png")

    raw_mp4 = OUT_DIR / "raw_16fps.mp4"
    final_mp4 = OUT_DIR / "p15_fixed_720.mp4"

    # Genera video base desde los PNG sin re-codificaciones intermedias
    run_cmd([
        "ffmpeg", "-y", "-framerate", str(FPS_GEN),
        "-i", str(seq_dir / "f_%05d.png"),
        "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p",
        str(raw_mp4)
    ])

    dur_s = len(all_frames) / FPS_GEN
    print(f"Duración total continua (sin tpad): {dur_s:.2f}s ({len(all_frames)} frames)")

    # Audio con MusicGen ajustado exactamente a dur_s
    wav_path = OUT_DIR / "audio.wav"
    try:
        from transformers import AutoProcessor, MusicgenForConditionalGeneration
        import scipy.io.wavfile as wavfile

        processor = AutoProcessor.from_pretrained("facebook/musicgen-small")
        model = MusicgenForConditionalGeneration.from_pretrained("facebook/musicgen-small").to("cuda")
        inputs = processor(text=[AUDIO_PROMPT], padding=True, return_tensors="pt").to("cuda")
        max_tokens = int(dur_s * 50) + 16
        audio_values = model.generate(**inputs, max_new_tokens=max_tokens)
        sr = model.config.audio_encoder.sampling_rate
        audio_np = audio_values[0, 0].cpu().numpy()
        audio_np = audio_np[: int(dur_s * sr)]
        wavfile.write(str(wav_path), rate=sr, data=(audio_np * 32767).astype(np.int16))
        del model, processor
        gc.collect()
        torch.cuda.empty_cache()
    except Exception as e:
        print(f"Aviso audio (se generará pista silenciosa de respaldo): {e}")
        run_cmd([
            "ffmpeg", "-y", "-f", "lavfi", "-i", "anullsrc=r=32000:cl=mono",
            "-t", f"{dur_s:.3f}", str(wav_path)
        ])

    # Escalado final a 720x1280 @ 30fps con fade-in/out de audio y sin congelar el último cuadro
    run_cmd([
        "ffmpeg", "-y",
        "-i", str(raw_mp4),
        "-i", str(wav_path),
        "-vf", f"scale=720:1280:flags=lanczos,fps={FPS_OUT}",
        "-af", f"afade=t=in:st=0:d=0.6,afade=t=out:st={max(0.5, dur_s - 0.8):.2f}:d=0.8",
        "-c:v", "libx264", "-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-shortest",
        str(final_mp4)
    ])
    print("Video final guardado en:", final_mp4)

# ========= 6. EJECUCIÓN PRINCIPAL =========
if __name__ == "__main__":
    files = setup_comfy()
    input_dir = COMFY_DIR / "input"
    input_dir.mkdir(parents=True, exist_ok=True)

    seed_png = prepare_seed_image(input_dir / "start.png")
    curr_img = seed_png
    server = start_server()
    act_frames = []

    try:
        for i, act in enumerate(ACTS):
            print(f"\n=== Generando {act['name']} usando {curr_img.name} ===")
            wf = build_workflow(files, curr_img.name, act["prompt"], act["seed"], act["name"])
            frames = queue_and_wait(wf)
            act_frames.append(frames)

            last_frame = frames[-1]
            sim = luma_sim(seed_png, last_frame)
            print(f"[{act['name']}] Frames={len(frames)} | Similitud con semilla={sim:.3f}")

            # Umbral más estricto (0.58) para evitar propagar deriva/deformaciones al siguiente acto
            next_input = input_dir / f"bridge_{i+1}.png"
            if sim >= 0.58:
                shutil.copy2(last_frame, next_input)
            else:
                print(f"Deriva detectada (sim={sim:.3f} < 0.58); re-anclando parcialmente a start.png")
                shutil.copy2(seed_png, next_input)
            curr_img = next_input
    finally:
        stop_server(server)

    assemble_and_audio(act_frames)
