"""Qwen3-VL-2B wrapper for GOD EYE: closed-set answers, deterministic, cached.

The model is a second opinion only. It never detects changes, never removes a site
and never changes status = requires_review. Answers are shown on the map as
"AI note (local VLM, not evidence)" (build_web_data.py joins them to the queue by site_id).
`requests` is needed only to call the model server; cached answers and agrees_with_rules work without it.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent       # repository root: outputs/ and data/ live there
CACHE = Path(os.environ.get("VLM_CACHE", ROOT / "outputs" / "vlm_cache.jsonl"))

BASE_URL = os.environ.get("VLM_BASE_URL", "http://localhost:8080")
MODEL_NAME = os.environ.get("VLM_MODEL_NAME", "qwen3-vl-2b")
MODEL = "Qwen3-VL-2B"
QUANT = "8-bit"
# Weights: Qwen3VL-2B-Instruct-Q8_0.gguf + mmproj-Qwen3VL-2B-Instruct-F16.gguf, llama.cpp server-cuda.
MODEL_REV = os.environ.get("VLM_MODEL_REV", "Qwen3VL-2B-Instruct-Q8_0+mmproj-F16/llama.cpp")
SEED = 42
MAX_TOKENS = 64
MIN_SIDE = 448  # one visual token = 32x32 px; GOD EYE chips are 176 px

# ---------------------------------------------------------------- prompts
PROMPTS = {
    "triage_v1": (
        "Two satellite images of the same place. LEFT is BEFORE ({date_a}), RIGHT is AFTER ({date_b}).\n"
        "Each covers about {size_m} m x {size_m} m. The red outline marks the area of interest.\n"
        "What is the main change inside the red outline? Answer with JSON only:\n"
        '{{"change": "building_footprint" | "paved_surface" | "earthworks" | "road" | "agriculture_or_bare_soil"\n'
        '           | "demolition_only" | "vegetation_only" | "no_visible_change" | "unclear",\n'
        ' "visible_after": ["roofed_building", "foundation_or_walls", "machinery", "bare_soil",\n'
        '                   "crops", "trees", "paved_surface"]}}'
    ),
    # triage_v2 (after V1 on the 8 dev points): v1 made the model copy the whole visible_after list
    # from the JSON template and over-use demolition_only. Options are now listed as plain text.
    "triage_v2": (
        "Two satellite images of the same place: BEFORE ({date_a}) and AFTER ({date_b}).\n"
        "Each covers about {size_m} m x {size_m} m. Look only inside the red outline.\n"
        "1. What is the main change inside the red outline between BEFORE and AFTER? Choose one of:\n"
        "building_footprint, paved_surface, earthworks, road, agriculture_or_bare_soil, demolition_only,\n"
        "vegetation_only, no_visible_change, unclear.\n"
        "Use demolition_only only if a building visible BEFORE is gone AFTER.\n"
        "2. Which of these are clearly visible inside the red outline in the AFTER image? Choose zero or more of:\n"
        "roofed_building, foundation_or_walls, machinery, bare_soil, crops, trees, paved_surface.\n"
        'Answer with JSON only, in the form {{"change": "...", "visible_after": [...]}}'
    ),
    "quality_v1": (
        "Is the ground clearly visible in this satellite image? Answer with JSON only:\n"
        '{"quality": "clear" | "cloud" | "haze" | "snow" | "blur" | "dark_shadow"}'
    ),
    "building_v1": (
        "Is there a building with a roof inside the red outline? Answer with one word: yes, no, or unclear."
    ),
    "stage_v1": (
        "What is the construction stage inside the red outline? Answer with JSON only:\n"
        '{"stage": "vacant" | "earthworks" | "foundation_or_walls" | "roofed_building" | "unclear"}'
    ),
    "field_v1": (
        "This is a ground-level photo of a site. Do not describe people or vehicle plates. Answer with JSON only:\n"
        '{"stage": "vacant" | "earthworks" | "foundation_or_walls" | "roofed_building" | "unclear",\n'
        ' "visible": ["machinery", "building_materials", "scaffolding", "fence", "site_information_board"]}'
    ),
}
# Prompts whose text uses str.format placeholders.
FORMATTED = {"triage_v1", "triage_v2"}

CHANGE = ["building_footprint", "paved_surface", "earthworks", "road", "agriculture_or_bare_soil",
          "demolition_only", "vegetation_only", "no_visible_change", "unclear"]
VISIBLE_AFTER = ["roofed_building", "foundation_or_walls", "machinery", "bare_soil", "crops", "trees",
                 "paved_surface"]
QUALITY = ["clear", "cloud", "haze", "snow", "blur", "dark_shadow"]
STAGE = ["vacant", "earthworks", "foundation_or_walls", "roofed_building", "unclear"]
FIELD_VISIBLE = ["machinery", "building_materials", "scaffolding", "fence", "site_information_board"]

# prompt family -> {key: ("one", list) | ("many", list)}
SCHEMA = {
    "triage": {"change": ("one", CHANGE), "visible_after": ("many", VISIBLE_AFTER)},
    "quality": {"quality": ("one", QUALITY)},
    "stage": {"stage": ("one", STAGE)},
    "field": {"stage": ("one", STAGE), "visible": ("many", FIELD_VISIBLE)},
}
WORD = {"building": ["yes", "no", "unclear"]}

RULE_BUILD = {"building_footprint", "paved_surface", "earthworks", "road"}
VLM_DISAGREE = {"agriculture_or_bare_soil", "vegetation_only", "no_visible_change"}


def family(prompt_id: str) -> str:
    return prompt_id.rsplit("_v", 1)[0]


# ---------------------------------------------------------------- images
def prepare(img: Image.Image, side: int = MIN_SIDE) -> Image.Image:
    """Square RGB image with side >= `side` px (Lanczos upscale, no crop)."""
    img = img.convert("RGB")
    if min(img.size) < side:
        k = side / min(img.size)
        img = img.resize((round(img.width * k), round(img.height * k)), Image.LANCZOS)
    return img


def draw_outline(img: Image.Image, poly_px: list[tuple[float, float]], width: int = 3) -> Image.Image:
    """Red outline, no fill. poly_px in pixel coordinates of `img`."""
    img = img.copy()
    d = ImageDraw.Draw(img)
    pts = [tuple(p) for p in poly_px]
    d.line(pts + [pts[0]], fill=(255, 0, 0), width=width, joint="curve")
    return img


def stitch(before: Image.Image, after: Image.Image, gap: int = 8) -> Image.Image:
    """Variant B: one image, BEFORE left and AFTER right, labelled."""
    h = max(before.height, after.height)
    out = Image.new("RGB", (before.width + gap + after.width, h), (255, 255, 255))
    out.paste(before, (0, 0))
    out.paste(after, (before.width + gap, 0))
    d = ImageDraw.Draw(out)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", max(16, h // 18))
    except OSError:
        font = ImageFont.load_default()
    for x, text in ((6, "BEFORE"), (before.width + gap + 6, "AFTER")):
        bb = d.textbbox((x, 6), text, font=font)
        d.rectangle((bb[0] - 4, bb[1] - 3, bb[2] + 4, bb[3] + 3), fill=(0, 0, 0))
        d.text((x, 6), text, fill=(255, 255, 255), font=font)
    return out


def to_jpeg(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=92)
    return buf.getvalue()


def _bytes(x) -> bytes:
    if isinstance(x, (bytes, bytearray)):
        return bytes(x)
    if isinstance(x, Image.Image):
        return to_jpeg(x)
    return Path(x).read_bytes()


# ---------------------------------------------------------------- parsing
def parse(prompt_id: str, text: str):
    """Return a validated answer dict, or None."""
    fam = family(prompt_id)
    t = text.strip()
    if fam in WORD:
        w = re.sub(r"[^a-z]", "", t.lower().split()[0]) if t else ""
        return {"answer": w} if w in WORD[fam] else None
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    m = re.search(r"\{.*\}", t, re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None
    out = {}
    for key, (kind, allowed) in SCHEMA[fam].items():
        v = obj.get(key)
        if kind == "one":
            if v not in allowed:
                return None
            out[key] = v
        else:
            if v is None:
                v = []
            if not isinstance(v, list) or any(i not in allowed for i in v):
                return None
            out[key] = [i for i in allowed if i in v]  # dedupe, stable order
    return out


# ---------------------------------------------------------------- cache
def _load_cache() -> dict:
    cache = {}
    if CACHE.exists():
        for line in CACHE.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                cache[rec["key"]] = rec
    return cache


_CACHE: dict | None = None


def cache_key(images: list, prompt_id: str, prompt: str) -> str:
    h = hashlib.sha1()
    for im in images:
        h.update(hashlib.sha1(_bytes(im)).digest())
    h.update(prompt_id.encode())
    h.update(prompt.encode())  # the filled-in fields (dates, size) are part of the question
    h.update(MODEL_REV.encode())
    return h.hexdigest()


# ---------------------------------------------------------------- model call
def _call(images: list[bytes], prompt: str) -> str:
    import requests
    content = [{"type": "image_url",
                "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(b).decode()}}
               for b in images]
    content.append({"type": "text", "text": prompt})
    r = requests.post(f"{BASE_URL}/v1/chat/completions", json={
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": content}],
        "temperature": 0, "seed": SEED, "max_tokens": MAX_TOKENS,
    }, timeout=300)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"] or ""


def ask(images: list, prompt_id: str, *, site_id: str | None = None, frames: list[str] | None = None,
        offline: bool = False, **fields) -> dict:
    """Returns the parsed answer or {"error": "unclear"}. Never raises on a bad model answer.

    images: paths, bytes or PIL images (already prepared). fields fill the prompt (date_a, date_b, size_m).
    offline=True: cache only, no model call (returns {"error": "not_cached"} on a miss).
    """
    global _CACHE
    if _CACHE is None:
        _CACHE = _load_cache()
    prompt = PROMPTS[prompt_id].format(**fields) if prompt_id in FORMATTED else PROMPTS[prompt_id]
    blobs = [_bytes(i) for i in images]
    key = cache_key(blobs, prompt_id, prompt)
    if key in _CACHE:
        return _CACHE[key]["answer"]
    if offline:
        return {"error": "not_cached"}
    import requests

    t0 = time.time()
    answer, raw, valid = None, [], False
    for attempt in range(2):
        p = prompt if attempt == 0 else prompt + "\nReply with the JSON object only, no other text."
        if family(prompt_id) in WORD and attempt:
            p = prompt + "\nReply with exactly one word."
        try:
            text = _call(blobs, p)
        except requests.RequestException as e:
            raw.append(f"<request error: {e}>")
            continue
        raw.append(text)
        answer = parse(prompt_id, text)
        if answer is not None:
            valid = attempt == 0
            break
    if answer is None:
        answer = {"error": "unclear"}
    rec = {"key": key, "site_id": site_id, "prompt_id": prompt_id, "model": MODEL, "quant": QUANT,
           "model_rev": MODEL_REV, "frames": frames or [], "answer": answer, "valid_json": valid,
           "attempts": len(raw), "seconds": round(time.time() - t0, 2), "raw": raw}
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with CACHE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    _CACHE[key] = rec
    return answer


# ---------------------------------------------------------------- site fields
def agrees_with_rules(rule_type: str | None, vlm_change: str | None):
    """True / False / None. 'unclear' (or an error) is neither agreement nor disagreement."""
    if not vlm_change or vlm_change == "unclear" or rule_type not in RULE_BUILD:
        return None
    return vlm_change not in VLM_DISAGREE


def site_fields(rule_type: str | None, triage: dict, quality: dict | None, prompt_version: str,
                affect_confidence: bool = False) -> dict:
    """affect_confidence stays False while V2 is worse than the Sentinel-2 rule on the dev points
    (brief, section 7 rule 3): then the answer is only an "AI note" and never touches confidence or priority."""
    change = triage.get("change") if "error" not in triage else "unclear"
    agree = agrees_with_rules(rule_type, change)
    out = {
        "vlm.change": change,
        "vlm.visible": triage.get("visible_after", []),
        "vlm.quality": (quality or {}).get("quality", "unclear"),
        "vlm.agrees_with_rules": agree,
        "vlm.model": f"{MODEL} {QUANT}",
        "vlm.prompt_version": prompt_version,
        "vlm.note": "AI note (local VLM, not evidence)",
    }
    if agree is False and affect_confidence:
        out["confidence"] = "uncertain"  # status and queue membership are never changed
    return out
