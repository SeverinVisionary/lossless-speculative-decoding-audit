#!/usr/bin/env python3
"""q38a C5 / row 2 (../../CONFIRM_PLAN.md job C5; "Common rules" binding): SJD-PAC recycled siblings on Lumina-mGPT
7B, Colab L4. AI-prepared 2026-11-24, before any run of this job. Not launched.

Engine, pins, prompts, shim and settings are those of ../../w8/sjdpac_w8.py (copied, not imported): KangJialiang/
SJD-PAC@4fbc099f (19 files sha256-checked), Lumina-mGPT@a28a38f data files (6, sha256-checked), HF
Alpha-VLLM/Lumina-mGPT-7B-768@755e7e4, bf16, 768^2, window 64, tree_width 3, tree_depth 3, image_top_k 2000,
CFG 3.0, temperature 1.0, transformers 4.47.1. The authors' generate / _sample / sampler / processors run verbatim;
the three read-only wrappers of W8 are kept (sampler-input clone, processed-logits reference, round reader).
Difference from W8: whole images (no 20-round cut), one torch seed per image (stored), arms below.

Arms (interleaved in a random order per prompt):
  shipped  SJD-PAC as released (W3, D3).
  ar       the authors' own AR baseline (max_num_new_tokens = 1 in the same _sample, same processors and CFG).
  d2       OPTIONAL (C5S_ARMS=shipped,d2,ar): the same sampler with tree_depth = 2 (one tree layer), which makes the
           longest-path defect of row 0a inert, as case B of sjdpac2 did. There is no no-recycling flag in the code.

RECYCLED POSITION (prespecified): the first committed token of every commit round r >= 2 of an SJD-PAC image
(window column 1). Every sibling at that column is a draft produced by the previous round's sampler (sibling 0 the
kept old draft or a residual draw, siblings >= 1 residual draws without replacement) and verified against the
recorded vector p[first_sibling] (sampler L216-220 / outer loop L922), which is the row-2 defect. The position is
fixed by the previous round (before this round's randomness), so for an exact sampler its token has the target law
given the history; conditioning on WHICH sibling was accepted would not have that null and is not used. The source
of each such token (accepted sibling index at column 1, or the round's residual/bonus token) is logged.
PRIMARY: deterministic O-E at recycled positions, vs the method's own law at that position (softmax of the processed
CFG logits of the verification forward; at column 1 this equals the AR law given the committed history), top-50
cells: cell r = r-th most probable token at that position (ties by id); O_r = # emitted, E_r = sum p_r,
Var_r = sum p_r (1 - p_r); z_r = (O - E) / sqrt(Var); statistic max_r |z_r|; cells with E_r < 5 (from the laws
only) are pooled into one cell, as in c5_gls.py (prespecified here, before any data).
CONTROL: ar arm, the same O-E of every AR token vs its own law (next_token_scores, the tensor it samples from).
LABELS: VOID if ar > 3; else CONFIRMED if shipped >= 4, NOT CONFIRMED otherwise. In the shipped configuration
(tree_depth 3) the row-0a longest-path selection also acts on column-1 tokens, so a shipped CONFIRMED does not
separate row 2 from row 0a; the d2 arm (if run) is reported with the same statistic for that purpose.
SECONDARY: A5 PIT of W8 over all committed tokens (rounds groups); the recycled-position statistic split by source
(reported, not gated: conditioning on the source selects on the verification uniforms).

N: C5S_N images per arm (default 16, the most that fits the ~4 CU cap of this row; the prereg's 1,000 images
would cost ~130 CU at W8's measured rates, see README.md). No interim statistics: progress lines and periodic
files carry counts and elapsed time only; z is computed once, at the end (or offline: --analyse file).

Run: see README.md. Env C5S_*. CPU smoke: C5_SMOKE=1 (needs C5S_LOCAL_REPO, C5S_LOCAL_UPSTREAM, C5S_SMOKE_HFDIR).
Local: --mark-done.
"""
# BEGIN RUN_STATUS
RUN_STATUS_JSON = r'''{"done": false}'''
# END RUN_STATUS

import datetime
import gzip
import hashlib
import inspect
import json
import math
import os
import pathlib
import shutil
import subprocess
import sys
import threading
import time
import traceback
import zlib

# ----------------------------------------------------------------------------------------------------------------
# configuration
# ----------------------------------------------------------------------------------------------------------------
ENV = os.environ
SMOKE = ENV.get("C5_SMOKE", "0") == "1"
CFG = {
    "n_per_arm": int(ENV.get("C5S_N", "2" if SMOKE else "16")),
    "arms": ENV.get("C5S_ARMS", "shipped,ar").split(","),
    "work_hours": float(ENV.get("C5S_HOURS", "0.05" if SMOKE else "1.3")),        # safety stop only
    "total_hours": float(ENV.get("C5S_TOTAL_HOURS", "0.5" if SMOKE else "2.4")),  # watchdog
    "smoke_rounds": int(ENV.get("C5S_SMOKE_ROUNDS", "12")),                     # smoke only: cut images
    "out": ENV.get("C5S_OUT", "/tmp/q38a_c5s_smoke" if SMOKE else "<runtime>/q38a_c5s"),
    "work": ENV.get("C5S_WORK", "/tmp/q38a_c5s_smoke_work" if SMOKE else "<runtime>/q38a_c5s_work"),
    "wait_min": float(ENV.get("C5S_WAIT_MIN", "0.05" if SMOKE else "45")),
    "partial_min": float(ENV.get("C5S_PARTIAL_MIN", "0.02" if SMOKE else "15")),
    "seed": int(ENV.get("C5S_SEED", "20261124")),
    "progress_sec": 180.0,
    "n_prompts": 48,
    "top_cells": 50,
    "min_cell_E": 5.0,     # cells with expected count < 5 (from the laws only) are pooled into one cell
    "gpu": "L4",
    "torch": ENV.get("C5S_TORCH", "colab"),
    "smoke": SMOKE,
}
if not SMOKE and CFG["wait_min"] < 45:
    raise SystemExit("C5S_WAIT_MIN < 45 is not allowed on a real run")
assert set(CFG["arms"]) <= {"shipped", "d2", "ar"} and "ar" in CFG["arms"] and "shipped" in CFG["arms"]
TAG = "c5s"
SESSION = "q38a-c5s"
HF_TOKEN_FILE = "<runtime>/hf_token_upload"   # uploaded by the operator; read in place, never printed or moved

# authors' default sampling config, exactly as test_lumina_mgpt.py@4fbc099 (L33-56, L97-109, L135-143)
AUTHORS = {
    "precision": "bf16",
    "target_size": 768,
    "max_num_new_tokens": 64,
    "tree_width": 3,
    "tree_depth": 3,
    "image_top_k": 2000,
    "text_top_k": 10,
    "guidance_scale": 3.0,
    "temperature": 1.0,
    "max_gen_len": 8192,
    "jacobi_loop_interval_l": 3,
    "jacobi_loop_interval_r": (768 // 16) ** 2 + 768 // 16 - 10,
    "do_cfg": True,
    "seed": None,  # test script: seeds = [None]; model.seed = None -> no reseeding inside; we seed per image
    "template": "Generate an image of 768x768 according to the following prompt:\n",
}

# ----------------------------------------------------------------------------------------------------------------
# pins
# ----------------------------------------------------------------------------------------------------------------
SJDPAC_REPO = "https://github.com/KangJialiang/SJD-PAC.git"
SJDPAC_SHA = "4fbc099f7f765b6b363a767da317c0fb8ad4a980"
SJDPAC_FILES = {
    "test_lumina_mgpt.py": "ad817843cc6d1bc4a453b7bb75d1eb39e1ac38f04c211cbca5318836778dcfd4",
    "model_wrappers/model_loader.py": "5388c7de2c3d1d4428d519e32dfa1ee67e1e9f38e0685f031ef13d42f5477d58",
    "lumina_mgpt/inference_solver.py": "53153343e0de546e80999e43d26602115d9e03db12833dba41332e3de4c14b82",
    "scheduler/sjd_pac_iteration_lumina_mgpt.py": "aefde379e207fdfa89dcca96786ebc5ab24da214f1664ded1fb846f02d7b4441",
    "scheduler/logit_processor_3dim.py": "1cb02cd525178aa6f78dcf31077a666c1d6a6571107d7b855e2a38849dc540ab",
    "lumina_mgpt/model/__init__.py": "b5c5dddcb4f5eb4927282981f88492039e7a9286d78eb70573762937b39689ce",
    "lumina_mgpt/model/configuration_xllmx_chameleon.py": "6b2919222a72dbf1bad2f79d5c81834d30d573994c9848d84d76294010f1ef7d",
    "lumina_mgpt/model/modeling_xllmx_chameleon.py": "4537310a2ebbf9457cdd3ab42d85566203074bc2297e641d3d1a7d77597cff75",
    "lumina_mgpt/model/chameleon/__init__.py": "802c39d1a0953125f36ed976cb236f46a22771d447016b58e31b0d91295b3500",
    "lumina_mgpt/model/chameleon/configuration_chameleon.py": "e8f1a37f240d66c2152090634a70fc904fa9a579d23abad16482d2943d6b41a3",
    "lumina_mgpt/model/chameleon/modeling_chameleon.py": "61ee28f154531033846855665690d6571bcb0e9a1b201d058acb0f79e2a91922",
    "lumina_mgpt/model/chameleon_vae_ori/__init__.py": "5d5e0c63d573e4321e77e2b69e1f0a6d1208624bdac84adb6fe6799e4821051f",
    "lumina_mgpt/model/chameleon_vae_ori/vocab.py": "ec5e61bf26aea55b73cb8d928f88be10e20460fea045b2cd7c409e9f0410453e",
    "lumina_mgpt/model/chameleon_vae_ori/image_tokenizer.py": "eac17d76ae31e8ece10a9917aa74def4e8fe29791aaf59ec6c51c00b7213d45e",
    "lumina_mgpt/model/chameleon_vae_ori/vqgan.py": "fa34707780fb45b8296d475bd445d233de1261a306b1b5e72375da7e955f102c",
    "xllmx/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "xllmx/model/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "xllmx/model/tokenizer.py": "4853b0f41d565a3e2af1b93ce1ecd9b819c7eea5348b44a0e27c4c1ebc8ba7b2",
    "LICENSE": "43070e2d4e532684de521b885f385d0841030efa2b1a20bafb76133a5e1379c1",
}
# SJD-PAC .gitignores `data`, so lumina_mgpt/data/ and xllmx/data/ are absent at the pin although
# inference_solver.py L16 imports data.item_processor. They come from upstream Lumina-mGPT at a pinned commit.
LUMINA_SHA = "a28a38fb6de20f7067a03f5879813e3b6d811d18"
LUMINA_RAW = "https://raw.githubusercontent.com/Alpha-VLLM/Lumina-mGPT/" + LUMINA_SHA + "/"
LUMINA_FILES = {
    "lumina_mgpt/data/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "lumina_mgpt/data/convertsation.py": "2c87f7b0ef9d2606871de2774d1f79a1f0a7325405662a3281ef3b34e015ce2c",
    "lumina_mgpt/data/item_processor.py": "6f001da19abc3d2f966fc8ad63f088c0f734d449e520de184aa73840c398059c",
    "xllmx/data/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "xllmx/data/item_processor.py": "606e96973b44999a84485f8fe0deb5cd0c75d0f798f2bb7966e16c4435f32701",
    "xllmx/data/data_reader.py": "8405ce6d2e1a9472ee59342411ebf9b52f16001fc2cf2187a035eb68a9849528",
}
HF_MODEL = "Alpha-VLLM/Lumina-mGPT-7B-768"
HF_REV = "755e7e40530a8edf4eea6078cbc484d2bfda091f"  # not gated; 2 safetensors shards, 14.03 GB
HF_TOKENIZER_SHA = "b7b56bbd14f47aeab7561966629ed22d5d027441c99b05240a6120f97ee8dab3"

# 29 prompts shipped in test_lumina_mgpt.py L58-88 (verbatim, typos kept), then 19 written here (PartiPrompts,
# the authors' benchmark, is not shipped: `data` is gitignored).
PROMPTS = [
    "A typical zebra standing majestically in the grassland, with its upper body fully visible and unobscured by grass. The zebra features two distinct ears and a clear, intricate striped pattern. This is a professionally captured, high-quality 8K photograph, showcasing impeccable clarity, sharp focus, and exquisite details in every texture.",
    "A strikingly beautiful girl with deep red eyes, short white hair, and a sly smile, dressed in elegant purple attire with a hood. The image features perfect eye-symmetry and facial-symmetry, captured in stunning 8K resolution for unparalleled high quality and realism.",
    "One lynx in the forest is illuminated by a gloomy strong light, the most Professional high-quality 8K photograph",
    "Atlantis, the most Fantasy high-quality photos",
    "a giant golden flying saucer firing lasers from the bottom, scorching the ground, the most Fantasy high-quality photos",
    "a cool man with a beautiful face wearing a yellow suit stands in the Mountain, the most Professional high-quality 8K photograph",
    "gel wax candle above the sea at night, analog photo,photoart_style,realistic,film grain,4k,volumetric natural light, epic atmosphere,perfect composition, highly detail, enchanted,deep rich vivid colors, perfect symmetry,  great composition, complimentary colors, beautiful elegant stylish, intricate detail",
    "IA huge black bear who converted to Buddhism, looking strong but furry and a little fierce, wearing a red cassock, before a blazing fire, Exquisite detail, 30-megapixel, 4k, 85-mm-lens, sharp-focus, f:8,  ISO 100, shutter-speed 1:125, diffuse-back-lighting, award-winning photograph, small-catchlight, High-sharpness, facial-symmetry, 8k.",
    "Portrait of a fairy wearing a pink top and apricot flowers in her bun, Exquisite detail, 30-megapixel, 4k, 85-mm-lens, sharp-focus, f:8,  ISO 100, shutter-speed 1:125, diffuse-back-lighting, award-winning photograph, small-catchlight, High-sharpness, facial-symmetry, 8k.",
    "An old elephant wearing Chinese armor, Exquisite detail, 30-megapixel, 4k, 85-mm-lens, sharp-focus, f:8,  ISO 100, shutter-speed 1:125, diffuse-back-lighting, award-winning photograph, small-catchlight, High-sharpness, facial-symmetry, 8k.",
    "A huge moon cake on a clean table, great composition, Exquisite detail, 30-megapixel, 4k, 85-mm-lens, sharp-focus, f:8,  ISO 100, shutter-speed 1:125, diffuse-back-lighting, award-winning photograph, small-catchlight, High-sharpness, 8k.",
    "Miss Mexico portrait of the most beautiful mexican woman, Exquisite detail, 30-megapixel, 4k, 85-mm-lens, sharp-focus, f:8,  ISO 100, shutter-speed 1:125, diffuse-back-lighting, award-winning photograph, small-catchlight, High-sharpness, facial-symmetry, 8k",
    "portrait of the most beautiful aisan woman, Wearing a dress and headdress decorated with peacock feathers, Exquisite detail, 30-megapixel, 4k, 85-mm-lens, sharp-focus, f:8,  ISO 100, shutter-speed 1:125, diffuse-back-lighting, award-winning photograph, small-catchlight, High-sharpness, facial-symmetry, 8k",
    "A golden-winged large fabulous bird with sunset, Exquisite detail, 30-megapixel, 4k, 85-mm-lens, sharp-focus, f:8,  ISO 100, shutter-speed 1:125, diffuse-back-lighting, award-winning photograph, small-catchlight, High-sharpness, 8k.",
    "A giant golden-haired lion with an indigo face roars at the gate of heaven, Exquisite detail, 30-megapixel, 4k, 85-mm-lens, sharp-focus, f:8,  ISO 100, shutter-speed 1:125, diffuse-back-lighting, award-winning photograph, small-catchlight, High-sharpness, facial-symmetry, 8k",
    "Portrait of an ancient Chinese boy with big eyes, muscular body, head lowered arrogantly, can use fire magic, with red sky in the background, Exquisite detail, 30-megapixel, 4k, 85-mm-lens, sharp-focus, f:8,  ISO 100, shutter-speed 1:125, diffuse-back-lighting, award-winning photograph, small-catchlight, High-sharpness, 8k.",
    "The Imaginary Pure Land of Asia",
    "Professional photograph of Water Curtain Cave at flower-fruit mountain, Exquisite detail, 30-megapixel, 4k, 85-mm-lens, sharp-focus, f:8,  ISO 100, shutter-speed 1:125, diffuse-back-lighting, award-winning photograph, small-catchlight, High-sharpness, 8k.",
    "Portrait of a strong, muscular Asian hero with short red curly beard, bald head, wearing green and purple clothes, with yellow quicksand in the background, Exquisite detail, 30-megapixel, 4k, 85-mm-lens, sharp-focus, f:8,  ISO 100, shutter-speed 1:125, diffuse-back-lighting, award-winning photograph, small-catchlight, High-sharpness, 8k.",
    "2D logo of a pure white box in a pure black background",
    "The most fantastic fully-body portrait of a panda sits by the mirror-like shallow water with a layer of mist above the water surface at sunset. high-quality, 8K, facial-symmetry, Exquisite details",
    "A Corgi dog in 2D logo style, simple texture, clean background, facial- and eye-symmetry",
    "most beautiful anime artwork, a most cute anime girl, double exposure, iridescent nebula galaxy, black background, ethereal glow, bloom, hdr, high-quality, 8K",
    "Macro photography of a transparent water drop in the shape of a cat.",
    "A hawk-man with a red head",
    "A cool furry black monkey meditates on the clean wet ground, in the dusk, the golden sunset is shining on the ground on one side and the other side, high-quality, 8K, facial-symmetry",
    "A masterpiece of oil painting about the starry sky",
    "An oil painting of a lady",
    "a cat on a mat",
    # written for W8 (fixed before any data)
    "A red bicycle leaning against a white brick wall in the morning sun",
    "A bowl of ramen with a soft-boiled egg and green onions, top view",
    "A lighthouse on a rocky cliff during a storm, waves crashing below",
    "A watercolor painting of a fox sleeping under a maple tree in autumn",
    "An astronaut riding a horse on the surface of the moon, photograph",
    "A wooden sailboat on a calm lake at dawn with mountains in the background",
    "A close-up photograph of a hummingbird drinking from a purple flower",
    "A cozy library with tall bookshelves, a fireplace and a leather armchair",
    "A street market in Marrakech with colorful spices piled in baskets",
    "A snowy village at night with warm lights in the windows",
    "A glass of orange juice on a breakfast table next to a croissant",
    "A steam locomotive crossing a stone bridge in a green valley",
    "A koi pond with lily pads seen from above",
    "A pencil sketch of an old man with a beard and a hat",
    "A futuristic city skyline at sunset with flying cars",
    "A golden retriever puppy playing in fallen leaves",
    "A desert landscape with a single cactus under a starry night sky",
    "A bouquet of sunflowers in a blue ceramic vase on a windowsill",
    "A medieval castle surrounded by fog on a hill, oil painting",
]
assert len(PROMPTS) == 48

ROUND_GROUPS = [(1, 1), (2, 2), (3, 5), (6, 10), (11, 20)]   # W8 groups; the last one also holds rounds > 20
N_BINS = 10
HERE = pathlib.Path(__file__).resolve().parent if "__file__" in globals() else pathlib.Path.cwd()


def round_group(r):
    for g, (lo, hi) in enumerate(ROUND_GROUPS):
        if lo <= r <= hi:
            return g
    return len(ROUND_GROUPS) - 1


def now():
    return time.time()


def stamp():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg):
    line = f"[{TAG} {stamp()}] {msg}"
    print(line, flush=True)
    try:
        with open(os.path.join(CFG["out"], f"{TAG}.log"), "a") as f:
            f.write(line + "\n")
    except Exception:
        pass


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_json(path, obj):
    tmp = str(path) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=str)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def importlib_util_find(name):
    try:
        import importlib.util
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


def release_runtime(why):
    """Release the Colab runtime (retrying), as colab_run_once._RELEASE_FN does. No-op outside Colab."""
    if SMOKE or not importlib_util_find("google.colab"):
        log(f"release skipped outside Colab ({why})")
        return
    for attempt in range(4):
        try:
            log(f"run-once: {why}; releasing the runtime")
            from google.colab import runtime
            runtime.unassign()
            return
        except Exception as e:
            log(f"run-once: release attempt {attempt + 1} failed: {e!r}")
            time.sleep(15 * (attempt + 1))
    log(f"run-once: COULD NOT RELEASE THE RUNTIME. Run `colab stop -s {SESSION}` now.")


# ----------------------------------------------------------------------------------------------------------------
# run-once guard (run-once rule), mark-done helper (rule 3)
# ----------------------------------------------------------------------------------------------------------------
def guard():
    st = json.loads(RUN_STATUS_JSON)
    if not st.get("done"):
        print("run-once guard: OK to run (RUN_STATUS done=false)", flush=True)
        return
    msg = (f"Already completed {st.get('date', '?')}; results: {st.get('results', '?')}. Not re-running. "
           "To re-run on purpose, set done=false in confirm/c5/RUN_STATUS_c5_sjdpac.json and in this script's "
           "RUN_STATUS block.")
    print(msg, flush=True)
    if SMOKE and ENV.get("RUN_ONCE_SMOKE") == "1":
        print("run-once guard: DONE, but RUN_ONCE_SMOKE=1 in a CPU smoke: continuing", flush=True)
        return
    release_runtime("run already complete")
    raise SystemExit(msg)


def mark_done_local(results, note):
    """Local only: flip this script's RUN_STATUS block to DONE and write confirm/c5/RUN_STATUS_c5_sjdpac.json."""
    me = pathlib.Path(__file__).resolve()
    status = {"done": True, "date": datetime.date.today().isoformat(), "results": results, "note": note}
    src = me.read_text()
    a, b = src.index("# BEGIN RUN_STATUS\n"), src.index("# END RUN_STATUS\n")
    me.write_text(src[:a] + "# BEGIN RUN_STATUS\nRUN_STATUS_JSON = r'''" + json.dumps(status) + "'''\n" + src[b:])
    (me.parent / "RUN_STATUS_c5_sjdpac.json").write_text(json.dumps(status, indent=1) + "\n")
    print("marked DONE:", me, me.parent / "RUN_STATUS_c5_sjdpac.json")


def hf_token():
    """Token text from the operator's upload, read in place (not moved, not printed). The model is public."""
    try:
        with open(HF_TOKEN_FILE) as f:
            t = f.read().strip()
        return t or None
    except Exception:
        return None


# ----------------------------------------------------------------------------------------------------------------
# environment setup
# ----------------------------------------------------------------------------------------------------------------
def sh(cmd, **kw):
    log("$ " + " ".join(cmd))
    subprocess.run(cmd, check=True, **kw)


def assert_gpu():
    out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                         capture_output=True, text=True)
    name = out.stdout.strip()
    log(f"GPU: {name!r}")
    if CFG["gpu"] not in name:
        raise SystemExit(f"GPU assert failed: want {CFG['gpu']}, got {name!r}")
    return name


def install_deps():
    if "transformers" in sys.modules:
        import transformers
        if transformers.__version__ != "4.47.1":
            raise SystemExit("transformers already imported in this kernel at " + transformers.__version__ +
                             f"; run `colab restart-kernel -s {SESSION}` and exec again")
    pkgs = ["transformers==4.47.1", "accelerate==1.2.1", "absl-py", "sentencepiece", "einops", "PyYAML",
            "huggingface_hub<1.0", "hf_transfer"]
    if CFG["torch"] == "authors":
        sh([sys.executable, "-m", "pip", "install", "-q", "torch==2.5.1", "torchvision==0.20.1",
            "--index-url", "https://download.pytorch.org/whl/cu124"])
    sh([sys.executable, "-m", "pip", "install", "-q"] + pkgs)


def verify(root, files):
    bad = []
    for rel, want in files.items():
        got = sha256_file(os.path.join(root, rel))
        if got != want:
            bad.append((rel, got))
    if bad:
        raise SystemExit(f"sha256 mismatch under {root}: {bad}")
    log(f"sha256 OK: {len(files)} files under {root}")


SHIM = '''"""q38a W8/C5 shim (not from either repo). SJD-PAC's inference_solver.py calls
FlexARItemProcessor(tokenizer=..., with_decoder=True, target_size=..., device=...), a signature its authors did not
ship (`data` is gitignored). This wraps upstream Lumina-mGPT's FlexARItemProcessor (verbatim, pinned) and accepts
those keywords. Prompt tokenisation (MMConvItemProcessor + Conversation) is upstream's, unchanged. The Meta VQGAN
image decoder is NOT loaded (W8 never decodes images; its weights are not distributed with the HF model), so
decode_image returns None."""
import json

import model.chameleon_vae_ori as chameleon_vae_ori
from data.convertsation import Conversation
from data._upstream_item_processor import FlexARItemProcessor as _Upstream
from data._upstream_item_processor import generate_crop_size_list
from xllmx.data.item_processor import MMConvItemProcessor


class FlexARItemProcessor(_Upstream):
    def __init__(self, tokenizer="Alpha-VLLM/Lumina-mGPT-7B-768", conv_template=Conversation, target_size=512,
                 with_decoder=True, device="cuda"):
        MMConvItemProcessor.__init__(self, {"<|image|>": self.process_image}, ["<|image|>"], tokenizer,
                                     conv_template)
        self.patch_size = 32
        self.crop_size_list = generate_crop_size_list((target_size // self.patch_size) ** 2, self.patch_size)
        self.chameleon_ori_vocab = chameleon_vae_ori.VocabInfo(
            json.load(open("./ckpts/chameleon/tokenizer/text_tokenizer.json", encoding="utf8"))["model"]["vocab"]
        )
        self.chameleon_ori_translation = chameleon_vae_ori.VocabTranslation(self.chameleon_ori_vocab,
                                                                           device=device)
        self.chameleon_ori_image_tokenizer = None
        self.w8_with_decoder_requested = with_decoder

    def decode_image(self, tokens):
        return None
'''


def fetch(url, dest):
    import urllib.request
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with urllib.request.urlopen(url, timeout=60) as r, open(dest, "wb") as f:
        shutil.copyfileobj(r, f)


def setup_repo():
    work = CFG["work"]
    os.makedirs(work, exist_ok=True)
    repo = os.path.join(work, "SJD-PAC")
    if SMOKE:
        src = ENV["C5S_LOCAL_REPO"]
        if os.path.exists(repo):
            shutil.rmtree(repo)
        shutil.copytree(src, repo)
    else:
        if not os.path.exists(os.path.join(repo, ".git")):
            sh(["git", "clone", "-q", SJDPAC_REPO, repo])
        sh(["git", "-C", repo, "-c", "advice.detachedHead=false", "checkout", "-q", SJDPAC_SHA])
        head = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        if head != SJDPAC_SHA:
            raise SystemExit(f"SJD-PAC HEAD {head} != pin {SJDPAC_SHA}")
    verify(repo, SJDPAC_FILES)
    for rel in LUMINA_FILES:
        dest = os.path.join(repo, rel)
        if SMOKE:
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            shutil.copyfile(os.path.join(ENV["C5S_LOCAL_UPSTREAM"], rel), dest)
        else:
            fetch(LUMINA_RAW + rel, dest)
    verify(repo, LUMINA_FILES)
    d = os.path.join(repo, "lumina_mgpt", "data")
    os.replace(os.path.join(d, "item_processor.py"), os.path.join(d, "_upstream_item_processor.py"))
    with open(os.path.join(d, "item_processor.py"), "w") as f:
        f.write(SHIM)
    return repo


def setup_model(repo):
    """Returns the local model dir. Real run: pinned HF snapshot (14.03 GB). Smoke: tiny random Chameleon."""
    if SMOKE:
        model_dir = build_tiny_model(os.path.join(CFG["work"], "tiny_model"), ENV["C5S_SMOKE_HFDIR"])
        cache_dir = None
    else:
        os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
        from huggingface_hub import snapshot_download
        cache_dir = os.path.join(CFG["work"], "hf_cache")
        t0 = now()
        tokn = hf_token()
        model_dir = snapshot_download(HF_MODEL, revision=HF_REV, cache_dir=cache_dir, token=tokn,
                                      allow_patterns=["*.json", "*.safetensors"])
        del tokn
        log(f"model snapshot at {model_dir} in {now() - t0:.0f}s")
    tok = os.path.join(model_dir, "tokenizer.json")
    if sha256_file(tok) != HF_TOKENIZER_SHA:
        raise SystemExit("tokenizer.json sha256 mismatch")
    # SJD-PAC L582 and the item processor read Meta's ckpts/chameleon/tokenizer/text_tokenizer.json, of which only
    # ["model"]["vocab"] is used; the HF model's tokenizer.json carries the same BPE vocab (65536 entries, IMGIMG
    # tokens = ids 4..8195, checked below).
    dest = os.path.join(repo, "ckpts", "chameleon", "tokenizer", "text_tokenizer.json")
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    shutil.copyfile(tok, dest)
    vocab = json.load(open(dest))["model"]["vocab"]
    img = sorted(v for k, v in vocab.items() if k.startswith("IMGIMG"))
    assert img == list(range(4, 8196)), "image vocab is not ids 4..8195"
    return model_dir, cache_dir


def build_tiny_model(out_dir, hf_dir):
    """CPU smoke only: the HF config.json of the pinned model with tiny sizes, random weights."""
    import torch
    from model.chameleon import ChameleonForConditionalGeneration
    from model.chameleon.configuration_chameleon import ChameleonConfig
    d = json.load(open(os.path.join(hf_dir, "config.json")))
    d.update(hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
             num_key_value_heads=4)
    d["vq_config"] = {"base_channels": 32, "channel_multiplier": [1, 1], "num_res_blocks": 1, "embed_dim": 32,
                      "latent_channels": 32, "num_embeddings": 8192}  # GroupNorm(32) needs channels % 32 == 0
    torch.manual_seed(0)
    cfg = ChameleonConfig(**{k: v for k, v in d.items() if k not in ("architectures", "model_type")})
    m = ChameleonForConditionalGeneration(cfg).to(torch.bfloat16)
    m.save_pretrained(out_dir)
    for f in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        shutil.copyfile(os.path.join(hf_dir, f), os.path.join(out_dir, f))
    return out_dir


# ----------------------------------------------------------------------------------------------------------------
# instrumentation (read-only) and the A5 statistic
# ----------------------------------------------------------------------------------------------------------------
class _StopTrajectory(Exception):
    pass


SJD_ARMS = ("shipped", "d2")


def top_law(torch, row, ncell):
    """Top-ncell tokens of one law row, ties by token id, probabilities normalised by the row sum."""
    S = float(row.sum())
    v, i = torch.topk(row, min(ncell + 14, row.shape[0]))
    pairs = sorted(zip(v.tolist(), i.tolist()), key=lambda t: (-t[0], t[1]))[:ncell]
    return [t[1] for t in pairs], [float(f"{t[0] / S:.10g}") for t in pairs]


class Recorder:
    """W8's recorder (A5 PIT over every committed token), plus the C5 recycled-position records."""

    def __init__(self, device):
        import torch
        self.torch = torch
        self.device = device
        self.gen = torch.Generator(device=device).manual_seed(CFG["seed"] + 1)  # PIT U only
        self.active = False
        self.last_logits = None
        self.sjd_law = None
        self.proc_classes = None
        self.checks = {"law_maxdiff_sjd": 0.0, "zero_px": {}, "unverified_bonus_rounds": 0, "sampler_calls": 0,
                       "rounds": {}, "tokens": {}, "recycled_positions": {}, "ar_acc_len_not_1": 0,
                       "law_rows_short": 0, "cut_smoke": 0}

    def begin(self, arm, rounds=None, n_tokens=None, groups=None, tree_width=3, tree_depth=3):
        self.arm, self.max_rounds, self.target_tokens, self.pair_groups = arm, rounds, n_tokens, groups or []
        self.W, self.D = tree_width, tree_depth
        self.round = 0
        self.rec = {"tok": [], "round": [], "k": [], "F": [], "px": [], "U": [], "group": [], "acc_len": [],
                    "acc_row": [], "rp": [], "lp": []}
        self.sjd_law = None
        self.last_logits = None
        self.active = True
        for d in ("zero_px", "rounds", "tokens", "recycled_positions"):
            self.checks[d].setdefault(arm, 0)

    def end(self):
        self.active = False
        self.sjd_law = None
        self.last_logits = None
        return self.rec

    def on_logits(self, lp_list, out):
        if self.active:
            self.last_logits = out
            if self.proc_classes is None:
                self.proc_classes = [type(p).__name__ for p in lp_list]

    def on_sampler(self, advanced_prob):
        if self.active:
            self.sjd_law = advanced_prob.detach().clone()
            self.checks["sampler_calls"] += 1

    def on_round(self, collected, verified, acc_len, acc_row):
        if not self.active:
            return
        torch = self.torch
        acc_len, acc_row = int(acc_len), int(acc_row)
        committed = verified[0, collected.shape[1]:]
        assert committed.numel() == acc_len, (committed.numel(), acc_len)
        self.round += 1
        r = self.round
        arm = self.arm
        sjd = arm in SJD_ARMS
        if sjd:
            law = self.sjd_law
            d = (self.last_logits.softmax(dim=-1) - law).abs().max().item()
            self.checks["law_maxdiff_sjd"] = max(self.checks["law_maxdiff_sjd"], d)
        else:
            law = self.last_logits.softmax(dim=-1)  # the same expression as _sample L898, on the same tensor
            if acc_len != 1:
                self.checks["ar_acc_len_not_1"] += 1
        if law.shape[1] < acc_len:
            self.checks["law_rows_short"] += 1
            raise RuntimeError(f"law has {law.shape[1]} columns < acc_len {acc_len}")
        P = law[acc_row, :acc_len].double()                    # [acc_len, V]: law of committed token k at column k
        x = committed.long()
        px = P.gather(1, x[:, None])[:, 0]
        idx = torch.arange(P.shape[1], device=P.device)
        above = (P > px[:, None]) | ((P == px[:, None]) & (idx[None, :] < x[:, None]))
        F = (P * above).sum(1)
        S = P.sum(1)
        U = torch.rand(acc_len, generator=self.gen, device=P.device, dtype=torch.float64)
        Fl, pxl, Ul, xl = (F / S).tolist(), (px / S).tolist(), U.tolist(), x.tolist()
        self.checks["zero_px"][arm] += int((px == 0).sum().item())
        self.checks["rounds"][arm] += 1
        if sjd and acc_len == law.shape[1]:
            self.checks["unverified_bonus_rounds"] += 1
        n0 = len(self.rec["tok"])
        nc = CFG["top_cells"]
        if sjd and r >= 2:
            # recycled position: committed token k = 0 of this round (window column 1)
            ids, pr = top_law(torch, P[0], nc)
            stride0 = self.W ** (self.D - 2) if self.D >= 2 else 1
            src = f"sib{(acc_row // stride0) % self.W}" if acc_len >= 2 else "bonus"
            self.rec["rp"].append({"i": n0, "r": r, "src": src, "x": xl[0], "ids": ids, "p": pr})
            self.checks["recycled_positions"][arm] += 1
        if not sjd:
            ids, pr = top_law(torch, P[0], nc)
            self.rec["lp"].append({"i": n0, "x": xl[0], "ids": ids, "p": pr})
        for k in range(acc_len):
            n_before = len(self.rec["tok"])
            if sjd:
                g = round_group(r)
            else:
                g = self.pair_groups[n_before] if n_before < len(self.pair_groups) else len(ROUND_GROUPS) - 1
            self.rec["tok"].append(xl[k]); self.rec["round"].append(r); self.rec["k"].append(k)
            self.rec["F"].append(float(f"{Fl[k]:.12g}")); self.rec["px"].append(float(f"{pxl[k]:.12g}"))
            self.rec["U"].append(float(f"{Ul[k]:.12g}")); self.rec["group"].append(g)
        self.rec["acc_len"].append(acc_len); self.rec["acc_row"].append(acc_row)
        self.checks["tokens"][arm] += acc_len
        self.sjd_law = None
        if SMOKE and sjd and self.max_rounds and r >= self.max_rounds:
            self.checks["cut_smoke"] += 1
            raise _StopTrajectory()
        if SMOKE and not sjd and self.target_tokens and len(self.rec["tok"]) >= self.target_tokens:
            self.checks["cut_smoke"] += 1
            raise _StopTrajectory()


def install_instrumentation(mod, R):
    """mod = scheduler.sjd_pac_iteration_lumina_mgpt (already imported by renew_pipeline_sampler)."""
    from transformers.generation.logits_process import LogitsProcessorList

    orig_lp = LogitsProcessorList.__call__

    def lp_call(self, input_ids, scores, **kwargs):
        out = orig_lp(self, input_ids, scores, **kwargs)
        R.on_logits(self, out)
        return out

    LogitsProcessorList.__call__ = lp_call

    orig_sampler = mod.SJDPACSpeculativeSampler.__call__

    def sampler_call(self, draft_tokens, draft_prob, advanced_prob):
        R.on_sampler(advanced_prob)  # clone BEFORE the original mutates advanced_prob in place (L163-165)
        return orig_sampler(self, draft_tokens=draft_tokens, draft_prob=draft_prob, advanced_prob=advanced_prob)

    mod.SJDPACSpeculativeSampler.__call__ = sampler_call

    orig_push = mod.push_forward_model_kwargs_and_inputs
    sig = inspect.signature(orig_push)

    def push(*args, **kwargs):
        out = orig_push(*args, **kwargs)
        b = sig.bind(*args, **kwargs).arguments
        R.on_round(b["collected_input_ids"], out[1], b["acc_len"], b["acc_row"])
        return out

    mod.push_forward_model_kwargs_and_inputs = push


# ----------------------------------------------------------------------------------------------------------------
# statistics (once, at the end, or offline)
# ----------------------------------------------------------------------------------------------------------------
def zstats(cells):
    zs, mx = [], 0.0
    for row in cells:
        n = sum(row)
        zr = []
        for c in row:
            z = (c - n / N_BINS) / math.sqrt(n * (1 / N_BINS) * (1 - 1 / N_BINS)) if n > 0 else 0.0
            zr.append(round(z, 3))
            mx = max(mx, abs(z))
        zs.append(zr)
    return zs, round(mx, 3)


def oe_cells(items, ncell, min_e=None):
    """items: (ids, probs, x), ids already in rank order (ties by id). Cells whose expected count is below min_e
    (computed from the laws only, never from O) are pooled into one cell with per-item probability = the sum over
    the pooled ranks, so Var = sum P (1 - P)."""
    min_e = CFG["min_cell_E"] if min_e is None else min_e
    E = [0.0] * ncell
    for ids, pr, x in items:
        for r, p in enumerate(pr[:ncell]):
            E[r] += p
    pset = {r for r in range(ncell) if E[r] < min_e}
    O, Vr = [0.0] * ncell, [0.0] * ncell
    Op = Ep = Vp = 0.0
    for ids, pr, x in items:
        Pp, hit = 0.0, 0
        for r, (t, p) in enumerate(zip(ids[:ncell], pr[:ncell])):
            if r in pset:
                Pp += p
                hit |= int(t == x)
            else:
                Vr[r] += p * (1 - p)
                O[r] += int(t == x)
        Op += hit; Ep += Pp; Vp += Pp * (1 - Pp)
    z = {r + 1: (O[r] - E[r]) / math.sqrt(Vr[r]) if Vr[r] > 0 else 0.0 for r in range(ncell) if r not in pset}
    if pset:
        z["pooled"] = (Op - Ep) / math.sqrt(Vp) if Vp > 0 else 0.0
    mx = max((abs(v) for v in z.values()), default=0.0)
    return {"O": O, "E": [round(e, 3) for e in E], "z": {str(k): round(v, 3) for k, v in z.items()},
            "pooled_ranks": sorted(r + 1 for r in pset), "pooled": {"O": Op, "E": round(Ep, 3)},
            "max_abs_z": round(mx, 3), "argmax_cell": (max(z, key=lambda k: abs(z[k])) if z else None),
            "n": len(items)}


def analyse(records):
    nc = CFG["top_cells"]
    arms = sorted({r["arm"] for r in records})
    res = {"n_images": {a: sum(1 for r in records if r["arm"] == a) for a in arms}}
    prim, by_src, a5 = {}, {}, {}
    for a in arms:
        cells = [[0] * N_BINS for _ in ROUND_GROUPS]
        items, src = [], {}
        for rec in records:
            if rec["arm"] != a:
                continue
            for F, px, U, g in zip(rec["F"], rec["px"], rec["U"], rec["group"]):
                u = min(max(F + U * px, 0.0), 1 - 1e-15)
                cells[g][min(int(u * N_BINS), N_BINS - 1)] += 1
            for e in (rec["rp"] if a in SJD_ARMS else rec["lp"]):
                it = (e["ids"], e["p"], e["x"])
                items.append(it)
                if a in SJD_ARMS:
                    src.setdefault(e["src"], []).append(it)
        prim[a] = oe_cells(items, nc)
        if a in SJD_ARMS:
            by_src[a] = {k: oe_cells(v, nc) for k, v in sorted(src.items())}
        a5[a] = {"cells": cells, "max_abs_z": zstats(cells)[1]}
    sh_, ar = prim["shipped"]["max_abs_z"], prim["ar"]["max_abs_z"]
    label = "VOID" if ar > 3 else ("CONFIRMED" if sh_ >= 4 else "NOT CONFIRMED")
    res.update(primary=prim, label=label,
               secondary={"recycled_by_source_not_gated": by_src, "A5": a5,
                          "d2_same_statistic": prim.get("d2")})
    return res


# ----------------------------------------------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------------------------------------------
STATE = {"status": "starting", "t_start": now()}


def progress(R, extra):
    s = {"schema": "q38a-c5s-progress-v1", "written": stamp(), "status": STATE["status"],
         "elapsed_h": round((now() - STATE["t_start"]) / 3600, 4), "config": CFG, "authors_config": AUTHORS,
         "pins": {"sjdpac": SJDPAC_SHA, "lumina_mgpt": LUMINA_SHA, "hf_model": HF_MODEL, "hf_rev": HF_REV}}
    s.update(extra)
    if R is not None:
        s["checks"] = R.checks                                 # counts only, no statistics
    atomic_write_json(os.path.join(CFG["out"], "progress.json"), s)


def dump_partial():
    out = CFG["out"]
    pdir = os.path.join(out, "partial")
    os.makedirs(pdir, exist_ok=True)
    tj = os.path.join(out, "trajectories.jsonl")
    if os.path.exists(tj):
        tmp = os.path.join(pdir, "trajectories.jsonl.gz.tmp")
        with open(tj, "rb") as fi, gzip.open(tmp, "wb") as fo:
            shutil.copyfileobj(fi, fo)
        os.replace(tmp, os.path.join(pdir, "trajectories.jsonl.gz"))
    for f in ("progress.json", f"{TAG}.log", "errors.log"):
        p = os.path.join(out, f)
        if os.path.exists(p):
            shutil.copyfile(p, os.path.join(pdir, f + ".tmp"))
            os.replace(os.path.join(pdir, f + ".tmp"), os.path.join(pdir, f))
    log("partial dump written")


def watchdog():
    cap = CFG["total_hours"] * 3600
    while True:
        time.sleep(30)
        if now() - STATE["t_start"] > cap:
            log(f"WATCHDOG: total cap {CFG['total_hours']} h reached; releasing")
            STATE["status"] = "watchdog_release"
            try:
                progress(STATE.get("R"), STATE.get("extra", {}))
                dump_partial()
            except Exception:
                pass
            release_runtime("total wall-clock cap reached")
            os._exit(3)


def run():
    out = CFG["out"]
    os.makedirs(out, exist_ok=True)
    guard()
    threading.Thread(target=watchdog, daemon=True).start()
    extra = {"stages": {}}
    STATE["extra"] = extra
    extra["gpu"] = "cpu-smoke" if SMOKE else assert_gpu()
    progress(None, extra)
    t = now()
    if not SMOKE:
        install_deps()
    extra["stages"]["install_s"] = round(now() - t)
    t = now()
    repo = setup_repo()
    os.chdir(repo)
    for p in ("./lumina_mgpt/", "./"):  # as test_lumina_mgpt.py L3-4
        if os.path.abspath(p) not in sys.path:
            sys.path.append(os.path.abspath(p))
    extra["stages"]["repo_s"] = round(now() - t)
    t = now()
    model_dir, cache_dir = setup_model(repo)
    STATE["cache_dir"] = cache_dir
    extra["stages"]["download_s"] = round(now() - t)

    import torch
    import transformers
    extra["versions"] = {"python": sys.version.split()[0], "torch": torch.__version__,
                         "transformers": transformers.__version__, "cuda": torch.version.cuda}
    log(f"versions {extra['versions']}")
    if transformers.__version__ != "4.47.1":
        raise SystemExit(f"transformers {transformers.__version__} != 4.47.1 (authors' pin)")
    device = "cpu" if SMOKE else "cuda:0"
    if SMOKE:  # _sample hard-codes torch.cuda.Event / synchronize timing (L812-817); CPU smoke only
        class _Ev:
            def __init__(self, *a, **k): pass
            def record(self): pass
            def elapsed_time(self, o): return 0.0
        torch.cuda.Event = _Ev
        torch.cuda.synchronize = lambda *a, **k: None

    t = now()
    from lumina_mgpt.inference_solver import FlexARInferenceSolver
    solver = FlexARInferenceSolver(model_path=model_dir, precision=AUTHORS["precision"],
                                   target_size=AUTHORS["target_size"], cache_dir=cache_dir, device=device,
                                   tokenizer=model_dir)
    from scheduler.sjd_pac_iteration_lumina_mgpt import renew_pipeline_sampler
    solver = renew_pipeline_sampler(
        solver,
        jacobi_loop_interval_l=AUTHORS["jacobi_loop_interval_l"],
        jacobi_loop_interval_r=AUTHORS["jacobi_loop_interval_r"],
        max_num_new_tokens=AUTHORS["max_num_new_tokens"],
        guidance_scale=AUTHORS["guidance_scale"],
        seed=AUTHORS["seed"],
        do_cfg=AUTHORS["do_cfg"],
        image_top_k=AUTHORS["image_top_k"],
        text_top_k=AUTHORS["text_top_k"],
        tree_width=AUTHORS["tree_width"],
        tree_depth=AUTHORS["tree_depth"],
    )
    solver.model.seed = AUTHORS["seed"]
    mod = sys.modules["scheduler.sjd_pac_iteration_lumina_mgpt"]
    R = Recorder(device)
    STATE["R"] = R
    install_instrumentation(mod, R)
    extra["stages"]["load_s"] = round(now() - t)
    if torch.cuda.is_available():
        extra["gpu_mem_after_load_gb"] = round(torch.cuda.memory_allocated() / 1e9, 2)
    log(f"model loaded; stages {extra['stages']}")
    # As W8: one processor list from the authors' create_logits_processor, reused (it resets its own state).
    LP = solver.create_logits_processor(cfg=AUTHORS["guidance_scale"], image_top_k=AUTHORS["image_top_k"])

    def gen(prompt, arm, seed):
        model = solver.model
        model.max_num_new_tokens = AUTHORS["max_num_new_tokens"] if arm in SJD_ARMS else 1  # L753 switch
        model.max_jacobi_iter_num = min(200, model.max_num_new_tokens + 1)
        model.tree_depth = 2 if arm == "d2" else AUTHORS["tree_depth"]
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        try:
            solver.generate(
                images=[],
                qas=[[AUTHORS["template"] + prompt, None]],
                max_gen_len=AUTHORS["max_gen_len"],
                temperature=AUTHORS["temperature"],
                logits_processor=LP,
            )
            return "ended"
        except _StopTrajectory:
            return "cut"
        finally:
            model.tree_depth = AUTHORS["tree_depth"]

    tokens_path = os.path.join(out, "trajectories.jsonl")
    fout = open(tokens_path, "a")
    import numpy as np
    rng = np.random.default_rng(CFG["seed"] + 2)
    N, arms = CFG["n_per_arm"], CFG["arms"]
    done = {a: 0 for a in arms}
    work_box = CFG["work_hours"] * 3600
    t_work = now()
    STATE["status"] = "running"
    last_prog, last_part = now(), now()
    rep, consecutive_err, img_s = 0, 0, []
    extra["errors"] = 0
    stop_reason = None
    while stop_reason is None:
        for pi, prompt in enumerate(PROMPTS[:CFG["n_prompts"]]):
            if min(done.values()) >= N:
                stop_reason = "n_reached"
                break
            if now() - t_work > work_box:
                stop_reason = "time_box"
                break
            # SJD arm(s) first in a random order, then AR (AR's A5 round groups are paired with this prompt's shipped
            # image, as in W8; in the smoke, AR is also cut to that image's token count)
            order = [arms[j] for j in rng.permutation(len(arms))]
            order = [a for a in order if a != "ar"] + ["ar"]
            groups = None
            for arm in order:
                if done[arm] >= N:
                    continue
                seed = int(zlib.crc32(f"{CFG['seed']}|{arm}|{pi}|{rep}".encode()))
                t0 = now()
                try:
                    if arm in SJD_ARMS:
                        R.begin(arm, rounds=CFG["smoke_rounds"] if SMOKE else None, tree_width=AUTHORS["tree_width"],
                                tree_depth=2 if arm == "d2" else AUTHORS["tree_depth"])
                    else:
                        R.begin("ar", n_tokens=(len(groups) if (SMOKE and groups) else None), groups=groups)
                    how = gen(prompt, arm, seed)
                    rec = R.end()
                    if arm == "shipped":
                        groups = rec["group"]
                    rec.update(arm=arm, prompt=pi, rep=rep, seed=seed, end=how, sec=round(now() - t0, 3))
                    fout.write(json.dumps(rec) + "\n")
                    fout.flush()
                    os.fsync(fout.fileno())
                    done[arm] += 1
                    img_s.append(now() - t0)
                    consecutive_err = 0
                except Exception as e:
                    R.end()
                    extra["errors"] += 1
                    consecutive_err += 1
                    with open(os.path.join(out, "errors.log"), "a") as f:
                        f.write(f"{stamp()} arm {arm} prompt {pi} rep {rep}: {traceback.format_exc()}\n")
                    log(f"image error ({type(e).__name__}: {e}); consecutive {consecutive_err}")
                    if "out of memory" in str(e).lower() and torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    if consecutive_err >= 5:
                        stop_reason = "errors"
                        break
            if stop_reason:
                break
            extra["images_done"] = dict(done)
            extra["mean_image_s"] = round(sum(img_s) / len(img_s), 2) if img_s else None
            extra["work_elapsed_h"] = round((now() - t_work) / 3600, 4)
            if torch.cuda.is_available():
                extra["gpu_mem_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
            if now() - last_prog > CFG["progress_sec"]:
                progress(R, extra)
                last_prog = now()
                log(f"images {done} mean_image {extra['mean_image_s']}s tokens {R.checks['tokens']} "
                    f"recycled positions {R.checks['recycled_positions']} errors {extra['errors']}")
            if now() - last_part > CFG["partial_min"] * 60:
                progress(R, extra)
                dump_partial()
                last_part = now()
        rep += 1
    fout.close()
    extra["stop_reason"] = stop_reason
    extra["images_done"] = dict(done)
    STATE["status"] = "analysing"
    progress(R, extra)
    dump_partial()
    log(f"loop stopped: {stop_reason}; images {done}")
    recs = [json.loads(l) for l in open(tokens_path)]
    analysis = analyse(recs)
    analysis["n_target_reached"] = all(v >= N for v in done.values())
    STATE["status"] = "finished"
    atomic_write_json(os.path.join(out, "summary.json"),
                      {"schema": "q38a-c5s-summary-v1", "written": stamp(), "config": CFG, "authors_config": AUTHORS,
                       "extra": extra, "checks": R.checks, "logits_processor_classes": R.proc_classes,
                       "analysis": analysis})
    log(f"ANALYSIS (once, after the last image): label {analysis['label']}; primary max|z| "
        + ", ".join(f"{a} {v['max_abs_z']} (n {v['n']})" for a, v in analysis["primary"].items()))
    return R, extra, cache_dir


def finalize(cache_dir):
    out = CFG["out"]
    tar = os.path.join(out, f"{TAG}_results.tar.gz")
    files = [f for f in ("summary.json", "progress.json", "trajectories.jsonl", f"{TAG}.log", "errors.log")
             if os.path.exists(os.path.join(out, f))]
    subprocess.run(["tar", "-czf", tar, "-C", out] + files, check=True)
    digest = sha256_file(tar)
    with open(tar + ".sha256", "w") as f:
        f.write(f"{digest}  {TAG}_results.tar.gz\n")
    pdir = os.path.join(out, "partial")
    os.makedirs(pdir, exist_ok=True)
    for f in (tar, tar + ".sha256", os.path.join(out, "summary.json")):
        if os.path.exists(f):
            shutil.copyfile(f, os.path.join(pdir, os.path.basename(f)))
    log(f"results tarball {tar} sha256 {digest} (copied to {pdir})")
    if cache_dir and os.path.isdir(cache_dir) and not SMOKE:
        shutil.rmtree(cache_dir, ignore_errors=True)
        log(f"deleted HF cache {cache_dir}")
    open(os.path.join(out, "FINISHED"), "w").write(stamp() + "\n")


def wait_for_download(minutes=None):
    out = CFG["out"]
    m = CFG["wait_min"] if minutes is None else min(minutes, CFG["wait_min"])
    until = now() + m * 60
    hhmm = datetime.datetime.fromtimestamp(until, datetime.timezone.utc).strftime("%H:%M")
    log(f"WAITING FOR DOWNLOAD until {hhmm}Z: pull {out}/partial/ ({TAG}_results.tar.gz + .sha256, summary.json), "
        f"then `colab stop -s {SESSION}`")
    while now() < until:
        time.sleep(20 if not SMOKE else 1)
        print(f"[{TAG}] waiting for download, {int((until - now()) / 60)} min left", flush=True)


def main():
    if "--mark-done" in sys.argv and "ipykernel" not in sys.modules:
        import argparse
        ap = argparse.ArgumentParser(allow_abbrev=False)
        ap.add_argument("--mark-done", action="store_true")
        ap.add_argument("--results", required=True)
        ap.add_argument("--note", default="")
        a = ap.parse_args()
        return mark_done_local(a.results, a.note)
    if "--analyse" in sys.argv and "ipykernel" not in sys.modules:
        p = sys.argv[sys.argv.index("--analyse") + 1]
        op = gzip.open if p.endswith(".gz") else open
        with op(p, "rt") as f:
            print(json.dumps(analyse([json.loads(l) for l in f]), indent=1))
        return
    os.makedirs(CFG["out"], exist_ok=True)
    try:
        _, _, cache_dir = run()
        finalize(cache_dir)
    except KeyboardInterrupt:
        log("KeyboardInterrupt: not releasing (operator is in control)")
        raise
    except SystemExit as e:
        log(f"SystemExit: {e}")
        STATE["status"] = f"exit: {e}"
        try:
            progress(STATE.get("R"), STATE.get("extra", {}))
            dump_partial()
        except Exception:
            pass
        if not str(e).startswith("Already completed"):
            wait_for_download(minutes=3)  # a setup check failed before any image: short window
            release_runtime("setup check failed")
        raise
    except BaseException:
        log("FATAL\n" + traceback.format_exc())
        STATE["status"] = "fatal"
        try:
            progress(STATE.get("R"), STATE.get("extra", {}))
            dump_partial()
            finalize(STATE.get("cache_dir"))
        except Exception:
            log("finalize after fatal failed:\n" + traceback.format_exc())
        R = STATE.get("R")
        had_data = R is not None and sum(R.checks["tokens"].values()) > 0
        wait_for_download(None if had_data else 3)
        release_runtime("fatal error (results kept in partial/ until release)")
        raise
    wait_for_download()
    release_runtime("run complete")


if __name__ == "__main__":
    main()
