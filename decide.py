#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.10"
# dependencies = ["mlx-vlm @ git+https://github.com/ivanfioravanti/mlx-vlm.git@feat/d1-batched-and-chunked-sliding"]
# ///
"""d1-gestures: your webcam in, hand gesture and facial expression out, with d1-2B (Liquid AI) on Apple Silicon.

    uv run decide.py            # then open http://127.0.0.1:8049

GET  /       -> index.html, the webcam page
POST /run    body: a JPEG frame -> {"answers": {...}, "usage": {"input_tokens": n, "output_tokens": 0}, "ms": ..., "backend": ..., "adapter": bool}
             ?backend=mlx (default) | coreai-gpu | coreai-ane: the same model on Core AI, GPU or Neural Engine
             ?adapter=0 (default) | 1: the optional MLX LoRA adapter (DECIDE_ADAPTER), toggled live in 0 ms, MLX only
             ?boost=0 (default, DECIDE_BOOST) | 1: a 2nd pass re-checking choices under 85% sure (MLX only)
             (optional: needs the artefacts and worker built under coreai/, see the README)
GET  /questions -> {"questions": the active set, "default": QUESTIONS, "budget": its Core AI size, "backends": ...}
POST /questions  body {"questions": {...}} -> the same, now asking these (400 with the reason if they are not valid)
GET  /status -> {"model": ..., "ready": true, "backends": {name: {"available": bool, "reason": ...}}, "machine": mactop installed,
                 "adapter_available": bool, "adapter_name": str | None, "adapter_path": str | None, "adapter_live": bool,
                 "can_save_adapter": bool}
POST /train  body {"mode": "new_object" | "improve_choice", "samples": [{"jpeg_b64", "target"}], ...} -> a Vision QLoRA trained
             in place on the top layers in ~30 s (fp32 AdamW, then folded to bf16), switched on with ?adapter=1
POST /train/reset -> drops the live adapter (reloads DECIDE_ADAPTER if there is one) and asks the default questions again
POST /train/save  -> writes the last live-trained adapter (fp32) to generated/d1-adapters/<name>/
GET  /machine -> {"n": sample number, "cpu": %, "gpu": %, "ane": %, "watts": W}: the Mac's CPU, GPU and Neural Engine load and power, from
             mactop (brew install mactop), started by the first request and stopped ~5 s after the last one

One forward pass answers every question with calibrated probabilities and generates no tokens.
Listens on 127.0.0.1 only (DECIDE_PORT, default 8049): frames never leave this Mac.
"""
import base64, http.server, io, json, math, os, random, re, shutil, subprocess, sys, threading, time, urllib.parse
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_map
from mlx_vlm import load
from PIL import Image

MODEL = os.environ.get("DECIDE_MODEL", "LiquidAI/d1-2B-MLX-8bit")
PORT = int(os.environ.get("DECIDE_PORT", 8049))
BOOST_DEFAULT = os.environ.get("DECIDE_BOOST", "0").lower() not in ("0", "false", "no")
BOOST_THRESHOLD = float(os.environ.get("DECIDE_BOOST_THRESHOLD", "0.85"))
MAX_FRAME = 4 * 1024 * 1024
MAX_TRAIN_BODY = 16 * 1024 * 1024
ADAPTER_DIR = os.environ.get("DECIDE_ADAPTER", "/Users/ifioravanti/projects/d1-benchmarks/results/lora_vision_zorbax_gentle/best_adapter")
LIVE_ADAPTERS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "generated", "d1-adapters")
DEFAULT_TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "in_proj", "out_proj", "w1", "w2", "w3")
ADAPTER_ON = {"enabled": False}  # shared by every ToggleableLoRALinear: a 0 ms live toggle
LAST_TRAINED = None  # {"weights": {k: fp32 mx.array}, "config": dict} for POST /train/save
LIVE_Q_KEYS = []  # question keys added by POST /train, so a new entity replaces the last one and reset removes it
PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "index.html")

# The default questions (the page can ask others, POST /questions): a "choice" answers with one key of "criteria", a
# "box" with where it is; also "noul" (yes/no), "score" (levels, lowest first), "number" (a count or an amount in a
# "range", e.g. [0, 20] with "step": 1) and "boxes" (every one, up to "max": where and how many).
QUESTIONS = {
    "hand": {"type": "choice", "instructions": "What gesture is the person making with their hand?",
             "criteria": {"thumbs_up": "A fist with the thumb pointing up",
                          "thumbs_down": "A fist with the thumb pointing down",
                          "ok": "Thumb and index finger touching in a circle, other fingers up",
                          "peace": "Index and middle finger raised in a V: the peace or victory sign",
                          "open_palm": "An open hand with the palm facing the camera, fingers spread",
                          "pointing": "One index finger pointing",
                          "fist": "A closed fist, no finger or thumb extended",
                          "none": "No hand gesture, or no hand visible"}},
    "face": {"type": "choice", "instructions": "What is the person's facial expression?",
             "criteria": {"smile": "Smiling or laughing",
                          "sad": "Sad, frowning, corners of the mouth down",
                          "surprised": "Surprised, mouth open, eyebrows raised",
                          "neutral": "Neutral, relaxed face"}},
    "hand_box": {"type": "box", "instructions": "Where is the hand making the gesture?"},
    "face_box": {"type": "box", "instructions": "Where is the person's face?"},
}

TYPES = ("noul", "choice", "score", "number", "box", "boxes")  # what d1 answers about a picture (text and date read a text state)
MAX_QUESTIONS, MAX_BODY = 12, 16 * 1024
questions = QUESTIONS  # the active set

print("loading %s (the first run downloads 2.2 GB)..." % MODEL, flush=True)
model, _ = load(MODEL)


class ToggleableLoRALinear(nn.Module):
    """LoRA wrapper around a frozen nn.Linear or nn.QuantizedLinear, toggled via ADAPTER_ON.
    Trains in fp32 (with explicit alpha/rank scaling) and folds scale into bfloat16 for fast inference."""

    def __init__(self, linear, rank=8, alpha=16.0, init_random=False):
        super().__init__()
        self.linear = linear
        if isinstance(linear, nn.QuantizedLinear):
            out_dims = linear.weight.shape[0]
            in_dims = linear.scales.shape[1] * linear.group_size
        else:
            out_dims, in_dims = linear.weight.shape
        self.rank = rank
        self.scale = float(alpha) / float(rank)
        self._bf16 = False
        if init_random:
            self.lora_a = mx.random.normal((in_dims, rank), dtype=mx.float32) * (1.0 / math.sqrt(in_dims))
        else:
            self.lora_a = mx.zeros((in_dims, rank), dtype=mx.float32)
        self.lora_b = mx.zeros((rank, out_dims), dtype=mx.float32)

    def finalize_bf16(self):
        """Fold alpha/rank into lora_b and cast both adapter weights to bfloat16 for fast inference."""
        self.lora_a = self.lora_a.astype(mx.bfloat16)
        self.lora_b = (self.lora_b * self.scale).astype(mx.bfloat16)
        self._bf16 = True

    def __call__(self, x):
        if not ADAPTER_ON["enabled"]:
            return self.linear(x)
        y = self.linear(x)
        if self._bf16:
            h = x.astype(self.lora_a.dtype)
            return y + ((h @ self.lora_a) @ self.lora_b).astype(y.dtype)
        z = (x.astype(mx.float32) @ self.lora_a) @ self.lora_b
        return y + (self.scale * z).astype(y.dtype)


def _adapter_name(path):
    p = os.path.normpath(path)
    base = os.path.basename(p)
    parent = os.path.basename(os.path.dirname(p))
    return f"{parent}/{base}" if base in ("best_adapter", "adapter", "final", "latest") and parent else base


def _clear_mlx_cache():
    fn = getattr(mx, "clear_cache", None) or getattr(getattr(mx, "metal", None), "clear_cache", None)
    if fn:
        fn()


def unwrap_lora(model):
    """Restore original base linear/quantized layers across the language backbone."""
    for layer in model.language_model.model.layers:
        for parent_name in ("self_attn", "conv", "feed_forward"):
            parent = getattr(layer, parent_name, None)
            if parent is None:
                continue
            for child_name in DEFAULT_TARGET_MODULES:
                child = getattr(parent, child_name, None)
                if isinstance(child, ToggleableLoRALinear):
                    setattr(parent, child_name, child.linear)


def inject_lora(model, *, rank=8, alpha=16.0, target_modules=DEFAULT_TARGET_MODULES, num_layers=12, init_random=False):
    """Wrap target linear layers in the top `num_layers` of the language backbone."""
    backbone = model.language_model.model
    layers = backbone.layers
    n_total = len(layers)
    start_idx = 0 if (num_layers is None or num_layers <= 0 or num_layers >= n_total) else (n_total - num_layers)
    target_set = set(target_modules)
    wrappers = []
    for layer in layers[start_idx:]:
        for parent_name in ("self_attn", "conv", "feed_forward"):
            parent = getattr(layer, parent_name, None)
            if parent is None:
                continue
            for child_name in list(target_set):
                child = getattr(parent, child_name, None)
                if child is None:
                    continue
                if isinstance(child, (nn.Linear, nn.QuantizedLinear)):
                    wrapper = ToggleableLoRALinear(child, rank=rank, alpha=alpha, init_random=init_random)
                    setattr(parent, child_name, wrapper)
                    wrappers.append(wrapper)
    return wrappers


def load_lora_adapter(model, adapter_dir):
    """Inject ToggleableLoRALinear into the language backbone and load saved weights once."""
    if not adapter_dir or adapter_dir.lower() in ("0", "false", "none"):
        return None
    adapter_dir = os.path.expanduser(adapter_dir)
    cfg_path = os.path.join(adapter_dir, "adapter_config.json")
    weights_path = os.path.join(adapter_dir, "adapters.safetensors")
    if not (os.path.isdir(adapter_dir) and os.path.isfile(cfg_path) and os.path.isfile(weights_path)):
        return None
    with open(cfg_path) as f:
        cfg = json.load(f)
    rank = int(cfg["rank"])
    alpha = float(cfg["alpha"])
    num_layers = cfg.get("num_layers")
    unwrap_lora(model)
    wrappers = inject_lora(model, rank=rank, alpha=alpha, target_modules=cfg["target_modules"], num_layers=num_layers, init_random=False)
    if not wrappers:
        return None
    model.load_weights(weights_path, strict=False)
    for wrapper in wrappers:
        wrapper.finalize_bf16()
    mx.eval([w.lora_a for w in wrappers], [w.lora_b for w in wrappers])
    model.eval()
    return {"path": adapter_dir, "name": _adapter_name(adapter_dir), "rank": rank, "alpha": alpha, "replaced_modules": len(wrappers), "live": False}


try:
    ADAPTER_INFO = load_lora_adapter(model, ADAPTER_DIR)
except Exception as e:
    ADAPTER_INFO = None
    print("d1 LoRA adapter not loaded from %s: %s" % (ADAPTER_DIR, e), file=sys.stderr, flush=True)
if ADAPTER_INFO:
    print("LoRA adapter %(name)s: %(replaced_modules)d layers (off until ?adapter=1)" % ADAPTER_INFO, flush=True)


def _boost_choices(img, out, threshold=BOOST_THRESHOLD, top_k=4, blend=0.5, temp=1.5):
    """Gated top-K Yes/No (noul) verification in 1 packed pass for uncertain choice answers."""
    answers = out["answers"]
    verify_qs, verify_map = {}, {}
    for q_name, q_spec in questions.items():
        if q_spec.get("type") != "choice" or q_spec.get("multiple"):
            continue
        ans = answers.get(q_name)
        if not ans or float(ans.get("confidence", 1.0)) >= threshold:
            continue
        probs = ans["probabilities"]
        top_keys = [k for k, _ in sorted(probs.items(), key=lambda kv: kv[1], reverse=True)[: min(top_k, len(probs))]]
        criteria, instr = q_spec["criteria"], q_spec["instructions"]
        verify_map[q_name] = []
        for i, opt in enumerate(top_keys):
            desc = criteria[opt]
            label = f"{opt} ({desc})" if desc and desc.strip() != opt.strip() else opt
            vq = f"v__{q_name}__{i}"
            verify_qs[vq] = {"type": "noul", "instructions": f"For the question '{instr}', is '{label}' the best answer?"}
            verify_map[q_name].append((opt, vq))
    if not verify_qs:
        return out, False
    v_out = model.system_one(None, verify_qs, media=[img])
    eps = 1e-6
    for q_name, pairs in verify_map.items():
        p_cur = answers[q_name]["probabilities"]
        logits_n = {
            opt: math.log(min(max(float(v_out["answers"][vq]["noul"]), eps), 1.0 - eps) /
                          (1.0 - min(max(float(v_out["answers"][vq]["noul"]), eps), 1.0 - eps))) / temp
            for opt, vq in pairs
        }
        m = max(logits_n.values())
        exps = {k: math.exp(v - m) for k, v in logits_n.items()}
        tot = sum(exps.values()) or 1.0
        noul_dist = {k: v / tot for k, v in exps.items()}
        sub_sum = sum(float(p_cur[opt]) for opt, _ in pairs) or 1.0
        fused_logits = {
            opt: (1.0 - blend) * math.log(max(float(p_cur[opt]) / sub_sum, eps)) + blend * math.log(max(noul_dist[opt], eps))
            for opt, _ in pairs
        }
        mf = max(fused_logits.values())
        ef = {k: math.exp(v - mf) for k, v in fused_logits.items()}
        tf = sum(ef.values()) or 1.0
        fused_top = {k: v / tf for k, v in ef.items()}
        full = {k: (fused_top[k] * sub_sum if k in fused_top else float(v)) for k, v in p_cur.items()}
        norm = sum(full.values()) or 1.0
        full = {k: v / norm for k, v in full.items()}
        best = max(full.items(), key=lambda kv: kv[1])[0]
        answers[q_name] = {**answers[q_name], "choice": best, "confidence": full[best], "probabilities": full}
    return out, True


def decide(img, boost=BOOST_DEFAULT, adapter=False):
    ADAPTER_ON["enabled"] = bool(adapter and ADAPTER_INFO)
    try:
        t = time.perf_counter()
        out = model.system_one(None, questions, media=[img])
        boosted = False
        if boost:
            out, boosted = _boost_choices(img, out)
        out["ms"] = round((time.perf_counter() - t) * 1000, 1)
        out["boosted"], out["adapter"] = boosted, ADAPTER_ON["enabled"]
    finally:
        ADAPTER_ON["enabled"] = False
    return out


# Core AI backends (optional): any problem loading them leaves MLX working and says why at /status and /run
try:
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "coreai"))
    from coreai_backend import CoreAI, Unavailable
    from d1_common import IMAGE_LEN, S_MAX, T_MAX, U_MAX
    coreai = CoreAI(model, QUESTIONS)
except Exception as e:
    coreai, CoreAI, Unavailable = None, None, RuntimeError
    coreai_error = "Core AI backends not loaded: %s" % e


def check(q):
    """Raises ValueError, saying why, unless q is a set of questions d1 can answer about a picture."""
    if not isinstance(q, dict) or not 0 < len(q) <= MAX_QUESTIONS:
        raise ValueError("questions are {name: question}, 1 to %d of them" % MAX_QUESTIONS)
    for k, v in q.items():
        if not isinstance(v, dict) or v.get("type") not in TYPES:
            raise ValueError("question %r: \"type\" is one of %s" % (k, ", ".join(TYPES)))
        c, filled = v.get("criteria"), lambda *xs: all(isinstance(x, str) and x.strip() for x in xs)
        if not filled(k, v.get("instructions")):
            raise ValueError("question %r: needs a name and the question itself" % k)
        if v["type"] == "choice" and not (isinstance(c, dict) and len(c) >= 2 and filled(*c, *c.values())):
            raise ValueError("question %r: a choice needs at least 2 options, each with a key and what it looks like" % k)
        if v["type"] == "number" and "range" not in v:  # without a range, a number is read out of a text state
            raise ValueError('question %r: a number needs its "range": {"type": "number", "range": [0, 20], "step": 1}' % k)
        if v["type"] == "score" and not (isinstance(c, list) and filled(*c)):
            raise ValueError("question %r: a score needs its levels, lowest first, none empty" % k)
    model.engine.named(q)  # mlx-vlm's own check, which explains the schema


def set_questions(q):
    global questions, coreai
    check(q)
    new = CoreAI(model, q) if CoreAI else None  # the prompt for q, and whether it fits the Core AI export
    if coreai:
        coreai.close()  # its workers hold the old prompt; the next Core AI frame starts one with the new
    questions, coreai = q, new
    decide(Image.new("RGB", (640, 480), "gray"))  # warm-up for the new prompt


def budget():
    """The active questions against the Core AI export's sizes (text tokens without the image, answer slots, readout
    tokens), or None without Core AI."""
    if not coreai:
        return None
    m = coreai.meta
    return {"tokens": len(m["ids"]) - IMAGE_LEN, "slots": len(m["slots"]), "readout": len(m["union"]),
            "limits": {"tokens": T_MAX - IMAGE_LEN, "slots": S_MAX, "readout": U_MAX}, "problem": coreai.problem}


def asking():
    return {"questions": questions, "default": QUESTIONS, "budget": budget(), "backends": backends()}


def backends():
    out = {"mlx": {"available": True}}
    names = ("coreai-gpu", "coreai-ane")
    why = coreai.available() if coreai else dict.fromkeys(names, coreai_error)
    out.update({n: {"available": not why[n], **({"reason": why[n]} if why[n] else {})} for n in names})
    return out


def run(img, backend, boost=BOOST_DEFAULT, adapter=False):
    """One decision on a backend. "ms" is the whole decision for every backend (preprocessing, model, readout);
    starting a Core AI worker the first time is not part of it and comes back as "startup_s"."""
    if backend == "mlx":
        return decide(img, boost=boost, adapter=adapter)
    if backend not in ("coreai-gpu", "coreai-ane"):
        raise ValueError("backend is one of mlx, coreai-gpu, coreai-ane, not %r" % backend)
    if coreai is None:
        raise Unavailable(coreai_error)
    startup = coreai.start(backend)
    t = time.perf_counter()
    out = coreai.decide(backend, img)
    out["ms"] = round((time.perf_counter() - t) * 1000, 1)
    out["adapter"] = False
    if startup:
        out["startup_s"] = round(startup, 1)
    return out


def _slug(text, fallback="custom"):
    s = re.sub(r"[^a-z0-9]+", "_", str(text or "").strip().lower()).strip("_")
    return (s[:32] or fallback)


def gaussian_grid_target(value, grid_values, sigma_frac=0.01):
    """Normalized Gaussian soft distribution over d1's 1000-bin THOUSANDTHS box edge grid."""
    vals = np.asarray(grid_values, dtype=np.float64)
    n = len(vals)
    clamped = float(np.clip(value, vals[0], vals[-1]))
    if n == 1:
        return np.array([1.0], dtype=np.float32)
    span = float(vals[-1] - vals[0])
    step = span / float(n - 1) if span > 0 else 1.0
    center = (clamped - float(vals[0])) / step
    sigma_bins = max(0.75, float(sigma_frac) * float(n - 1))
    idx = np.arange(n, dtype=np.float64)
    logits = -0.5 * ((idx - center) / sigma_bins) ** 2
    logits -= logits.max()
    probs = np.exp(logits)
    probs /= probs.sum()
    return probs.astype(np.float32)


def _valid_box(b):
    if not isinstance(b, dict):
        return None
    if not all(k in b for k in ("top", "bottom", "left", "right")):
        return None
    try:
        out = {k: float(b[k]) for k in ("top", "bottom", "left", "right")}
    except (TypeError, ValueError):
        return None
    if out["right"] <= out["left"] or out["bottom"] <= out["top"]:
        return None
    return out


def train_live_lora(payload):
    """Live Vision QLoRA training in-place on top-N LM layers (fp32 AdamW -> pre-scaled bf16).
    Supports new_object (noul + optional auto-boxed Gaussian box) and improve_choice."""
    global ADAPTER_INFO, LAST_TRAINED, LIVE_Q_KEYS
    from mlx_vlm.models.d1_lfm3_vl.box import EDGES
    from mlx_vlm.models.d1_lfm3_vl.d1 import pack_set
    from mlx_vlm.models.d1_lfm3_vl.media import media_list
    from mlx_vlm.models.d1_lfm3_vl.prompt import (
        prefix_text,
        question_header,
        question_slots,
        readout_table,
        suffix_layout,
        typed,
    )

    if not isinstance(payload, dict):
        raise ValueError("send a JSON object with mode and samples")
    mode = str(payload.get("mode") or "new_object").strip()
    if mode not in ("new_object", "improve_choice"):
        raise ValueError("mode must be 'new_object' or 'improve_choice'")
    samples = payload.get("samples")
    if not isinstance(samples, list) or not 4 <= len(samples) <= 60:
        raise ValueError("send between 4 and 60 samples (at least 2 positive and 2 negative)")

    epochs = max(1, min(10, int(payload.get("epochs", 5))))
    rank = max(4, min(16, int(payload.get("rank", 8))))
    alpha = float(payload.get("alpha", rank * 2.0))
    num_layers = max(4, min(24, int(payload.get("num_layers", 12))))
    lr = float(payload.get("lr", 2e-4))
    grad_accum = max(1, min(8, int(payload.get("grad_accum", 4))))
    include_box = bool(payload.get("include_box", True)) if mode == "new_object" else False
    box_key = None
    box_spec = None
    obj_name = ""

    if mode == "new_object":
        obj_name = str(payload.get("object_name") or "").strip()
        if not obj_name:
            raise ValueError("object_name is required for mode='new_object'")
        q_key = _slug(payload.get("question_key") or obj_name, "entity")
        instr = str(payload.get("instructions") or f"Is there a {obj_name} visible in the image?").strip()
        q_spec = {"type": "noul", "instructions": instr}
        if include_box:
            box_key = f"{q_key}_box"
            box_spec = {"type": "box", "instructions": f"Where is the {obj_name}?"}
        target_choice = None
        criteria_keys = None
        adapter_label = f"live:{q_key}"
    else:
        q_key = str(payload.get("question_key") or "hand").strip()
        q_spec = questions.get(q_key)
        if not isinstance(q_spec, dict) or q_spec.get("type") != "choice" or q_spec.get("multiple"):
            raise ValueError(f"question {q_key!r} is not an active single-choice question")
        criteria_keys = list(q_spec["criteria"].keys())
        target_choice = str(payload.get("target_choice") or "").strip()
        if target_choice not in criteria_keys:
            raise ValueError(f"target_choice {target_choice!r} is not in {q_key!r}: {criteria_keys}")
        adapter_label = f"live:{q_key}_{_slug(target_choice)}"

    # Build the exact active question set that POST /run will evaluate so causal conv / sliding-window
    # layers see the exact same packed prompt context during training and live inference.
    if mode == "new_object" and payload.get("add_question", True):
        active_qs = {k: v for k, v in questions.items() if k not in LIVE_Q_KEYS}
        need = 2 if include_box else 1
        while len(active_qs) + need > MAX_QUESTIONS:
            active_qs.pop(next(reversed(active_qs)))
        active_qs[q_key] = q_spec
        if include_box:
            active_qs[box_key] = box_spec
    elif mode == "new_object":
        active_qs = {q_key: q_spec, **({box_key: box_spec} if include_box else {})}
    else:
        active_qs = dict(questions)

    # Pre-encode every uploaded JPEG once through the frozen vision tower (+ auto-box positives with base d1)
    t_prep = time.perf_counter()
    engine = model.engine
    tokenizer = engine.tokenizer
    cal = engine.calibration
    embed = model.language_model.model.embed_tokens
    named_qs = engine.named(active_qs)
    q_names = list(named_qs.keys())
    qs_list = list(named_qs.values())
    q_idx = q_names.index(q_key)
    q_obj = qs_list[q_idx]
    layouts = [suffix_layout(tokenizer, q, engine.lead) for q in qs_list]
    suffixes = [text for text, _ in layouts]
    offsets = [offs for _, offs in layouts]
    header = question_header(tokenizer, None)

    def _slot_table(sub_q, slot_temp):
        toks, forms, _ = readout_table(tokenizer, sub_q)
        w = embed(mx.array(list(toks), dtype=mx.int32))
        f_mx = mx.array(forms, dtype=mx.int32)
        mx.eval(w, f_mx)
        return w, f_mx, float(slot_temp)

    slots_meta = question_slots(q_obj, tokenizer)
    use_cal = (cal is not None) and (not typed(q_obj))
    main_temp = float(cal.temperature(q_obj)) if use_cal else 1.0
    main_table = _slot_table(slots_meta[0], main_temp)  # (w_tok, forms_mx, temp)

    box_q_idx = None
    box_pres_table = None
    box_edge_tables = []  # [(edge_name, grid_vals, (w_tok, forms_mx, 1.0))]
    if include_box:
        box_q_idx = q_names.index(box_key)
        box_slots = question_slots(qs_list[box_q_idx], tokenizer)
        # Box is typed (typed(q) == True), so temperature MUST be 1.0 (untempered) on all 5 slots
        box_pres_table = _slot_table(box_slots[0], 1.0)
        for edge_name, sub_q in zip(EDGES, box_slots[1:5]):
            grid_vals = np.asarray(sub_q.grid.values, dtype=np.float32)
            box_edge_tables.append((edge_name, grid_vals, _slot_table(sub_q, 1.0)))

    auto_box_qs = (
        {
            "held": {"type": "box", "instructions": "Where is the object the person is holding up in front of the camera?"},
            "named": {"type": "box", "instructions": f"Where is the {obj_name}?"},
        }
        if include_box
        else None
    )

    packed = []
    n_pos = n_neg = boxed_positives = 0
    target_idx = criteria_keys.index(target_choice) if criteria_keys else 0
    other_idx_mx = (
        mx.array([i for i in range(len(criteria_keys)) if i != target_idx], dtype=mx.int32)
        if criteria_keys
        else None
    )
    box_edge_weight = 0.5
    ADAPTER_ON["enabled"] = False  # auto-boxing uses pure base d1-2B

    for i, s in enumerate(samples):
        if not isinstance(s, dict) or not s.get("jpeg_b64"):
            raise ValueError(f"sample {i} is missing jpeg_b64")
        raw_b64 = str(s["jpeg_b64"])
        if "," in raw_b64[:64]:
            raw_b64 = raw_b64.split(",", 1)[1]
        img = Image.open(io.BytesIO(base64.b64decode(raw_b64))).convert("RGB")
        med = media_list([img])
        markup, parts = engine.media.encode(med)
        state_media = tuple(model.d1_features(p) for p in parts)
        if state_media:
            mx.eval(state_media)
        prefix = prefix_text(tokenizer, None, engine.bos, engine.state_style, engine.system, markup)
        first_ids = tokenizer.encode(prefix + suffixes[0], add_special_tokens=False)
        ids, state_len, question_grp, ends = pack_set(tokenizer, prefix, suffixes, header, offsets, first_ids)
        slot_pos = int(ends[q_idx][0])

        tgt = s.get("target")
        is_pos = False
        if mode == "new_object":
            is_pos = bool(tgt) if isinstance(tgt, bool) else str(tgt).lower() in ("1", "true", "yes", "pos")
            gold_idx = 0 if is_pos else 1
            use_not_target = False
            n_pos += int(is_pos)
            n_neg += int(not is_pos)
        else:
            if tgt is True or tgt == target_choice:
                gold_idx = target_idx
                use_not_target = False
                is_pos = True
                n_pos += 1
            elif tgt is False or tgt in ("__not__", "neg", "false", "0"):
                gold_idx = -1
                use_not_target = True
                n_neg += 1
            elif str(tgt) in criteria_keys:
                gold_idx = criteria_keys.index(str(tgt))
                use_not_target = False
                if gold_idx == target_idx:
                    is_pos = True
                    n_pos += 1
                else:
                    n_neg += 1
            else:
                raise ValueError(f"sample {i}: invalid target {tgt!r} for {q_key}")

        # Each slot target: (slot_pos, table, gold_idx, soft_probs_mx, use_not_target, weight)
        row_targets = [(slot_pos, main_table, gold_idx, None, use_not_target, 1.0)]

        if include_box:
            box_ends = ends[box_q_idx]
            box_dict = None
            if is_pos:
                box_dict = _valid_box(s.get("box"))
                if box_dict is None:
                    auto_out = model.system_one(None, auto_box_qs, media=[img])["answers"]
                    for cand_k in ("held", "named"):
                        cand = auto_out.get(cand_k) or {}
                        if float(cand.get("found", 0.0)) >= 0.45 and _valid_box(cand.get("box")):
                            box_dict = _valid_box(cand["box"])
                            break
                if box_dict is not None:
                    boxed_positives += 1
            # Box presence slot 0: "yes" (0) on positive frames, "no" (1) on negative frames
            row_targets.append((int(box_ends[0]), box_pres_table, 0 if is_pos else 1, None, False, 1.0))
            if is_pos and box_dict is not None:
                for (edge_name, grid_vals, edge_table), pos in zip(box_edge_tables, box_ends[1:5]):
                    soft_p = mx.array(gaussian_grid_target(box_dict[edge_name], grid_vals, sigma_frac=0.01))
                    row_targets.append((int(pos), edge_table, 0, soft_p, False, box_edge_weight))

        packed.append((ids, state_len, question_grp, state_media, row_targets))

    if n_pos < 2 or n_neg < 2:
        raise ValueError(f"need at least 2 positive and 2 negative frames (got {n_pos} positive, {n_neg} negative)")
    prep_s = time.perf_counter() - t_prep

    # Inject fresh fp32 LoRA on top-N layers (base model stays frozen in 8-bit)
    mx.random.seed(42)
    rng = random.Random(42)
    unwrap_lora(model)
    wrappers = inject_lora(
        model,
        rank=rank,
        alpha=alpha,
        target_modules=DEFAULT_TARGET_MODULES,
        num_layers=num_layers,
        init_random=True,
    )
    model.freeze()
    for w in wrappers:
        w.freeze(keys=["linear"], recurse=True)
        w.unfreeze(keys=["lora_a", "lora_b"], recurse=False)
    mx.eval(model.trainable_parameters())

    def slot_loss(m, row):
        ids, state_len, question_grp, state_media, row_targets = row
        hidden = m.d1_hidden(ids, state_len, question_grp, state_media)
        weighted_losses = []
        total_w = 0.0
        for s_pos, (w_tok, forms_mx, s_temp), g_idx, soft_p, use_not, w_loss in row_targets:
            h_slot = hidden[s_pos]
            raw_logits = (h_slot @ w_tok.T).astype(mx.float32)
            opt_scores = raw_logits[forms_mx].max(axis=-1) / s_temp
            log_probs = opt_scores - mx.logsumexp(opt_scores)
            if soft_p is not None:
                loss_q = -mx.sum(soft_p * log_probs)
            elif use_not:
                loss_q = -mx.logsumexp(log_probs[other_idx_mx])
            else:
                loss_q = -log_probs[g_idx]
            weighted_losses.append(loss_q * w_loss)
            total_w += w_loss
        return mx.sum(mx.stack(weighted_losses)) / max(1e-6, total_w)

    steps_per_epoch = max(1, math.ceil(len(packed) / grad_accum))
    total_steps = steps_per_epoch * epochs
    warmup_steps = max(1, int(0.1 * total_steps))
    schedule = optim.join_schedules(
        [
            optim.linear_schedule(1e-6, lr, warmup_steps),
            optim.cosine_decay(lr, max(1, total_steps - warmup_steps), lr * 0.05),
        ],
        [warmup_steps],
    )
    optimizer = optim.AdamW(learning_rate=schedule, weight_decay=0.01)
    loss_and_grad = nn.value_and_grad(model, slot_loss)

    t_train = time.perf_counter()
    final_loss = 0.0
    try:
        ADAPTER_ON["enabled"] = True
        model.train()
        for _ep in range(epochs):
            order = list(packed)
            rng.shuffle(order)
            accum_grads = None
            accum_count = 0
            ep_loss = 0.0
            for idx, row in enumerate(order, start=1):
                loss, grads = loss_and_grad(model, row)
                accum_grads = grads if accum_grads is None else tree_map(lambda a, b: a + b, accum_grads, grads)
                mx.eval(loss, accum_grads)
                ep_loss += float(loss.item())
                accum_count += 1
                if accum_count == grad_accum or idx == len(order):
                    inv = 1.0 / accum_count
                    mean_grads = tree_map(lambda g: g * inv, accum_grads)
                    mean_grads, grad_norm = optim.clip_grad_norm(mean_grads, max_norm=1.0)
                    optimizer.update(model, mean_grads)
                    mx.eval(model.trainable_parameters(), optimizer.state, grad_norm)
                    accum_grads = None
                    accum_count = 0
            final_loss = ep_loss / len(order)

        # Quick train-set accuracy check on the primary question slot before folding to bf16
        model.eval()
        correct = 0
        for ids, state_len, question_grp, state_media, row_targets in packed:
            s_pos, (w_tok, forms_mx, s_temp), g_idx, _soft_p, use_not, _w = row_targets[0]
            hidden = model.d1_hidden(ids, state_len, question_grp, state_media)
            raw_logits = (hidden[s_pos] @ w_tok.T).astype(mx.float32)
            opt_scores = raw_logits[forms_mx].max(axis=-1) / s_temp
            pred = int(mx.argmax(opt_scores).item())
            if (pred != target_idx) if use_not else (pred == g_idx):
                correct += 1
        train_acc = correct / len(packed)

        # Snapshot fp32 weights for optional Save to disk, then fold scale into bf16 for fast live inference
        fp32_weights = {k: mx.array(v) for k, v in tree_flatten(model.trainable_parameters())}
        mx.eval(fp32_weights)
        trainable_params = sum(v.size for v in fp32_weights.values())
        LAST_TRAINED = {
            "weights": fp32_weights,
            "config": {
                "replaced_modules": len(wrappers),
                "trainable_params": int(trainable_params),
                "rank": rank,
                "alpha": alpha,
                "dropout": 0.0,
                "target_modules": list(DEFAULT_TARGET_MODULES),
                "num_layers": num_layers,
                "epochs_trained": epochs,
                "lr": lr,
                "grad_accum": grad_accum,
                "soft_weight": 0.0,
                "mode": mode,
                "question_key": q_key,
                "include_box": include_box,
                "boxed_positives": boxed_positives,
                "final_loss": round(final_loss, 4),
                "train_acc": round(train_acc, 4),
            },
            "name": _slug(adapter_label.replace("live:", ""), "live_adapter"),
        }
        for w in wrappers:
            w.finalize_bf16()
        mx.eval([w.lora_a for w in wrappers], [w.lora_b for w in wrappers])
    finally:
        ADAPTER_ON["enabled"] = False
        model.eval()
        _clear_mlx_cache()

    train_s = time.perf_counter() - t_train
    ADAPTER_INFO = {
        "path": "live",
        "name": adapter_label,
        "rank": rank,
        "alpha": alpha,
        "replaced_modules": len(wrappers),
        "live": True,
    }

    if mode == "new_object" and payload.get("add_question", True):
        LIVE_Q_KEYS = [q_key] + ([box_key] if include_box else [])
        set_questions(active_qs)

    box_note = f", boxed={boxed_positives}/{n_pos}" if include_box else ""
    print(
        "d1 live LoRA trained (%s): %d samples (%d+/%d-%s), %d epochs, top-%dL r=%d, prep=%.2fs train=%.2fs loss=%.4f acc=%.0f%%"
        % (adapter_label, len(packed), n_pos, n_neg, box_note, epochs, num_layers, rank, prep_s, train_s, final_loss, train_acc * 100),
        flush=True,
    )
    return {
        "ok": True,
        "mode": mode,
        "adapter_name": adapter_label,
        "adapter_available": True,
        "adapter_live": True,
        "can_save_adapter": True,
        "question_key": q_key,
        "box_key": box_key,
        "include_box": include_box,
        "boxed_positives": boxed_positives,
        "samples": len(packed),
        "pos": n_pos,
        "neg": n_neg,
        "epochs": epochs,
        "num_layers": num_layers,
        "rank": rank,
        "prep_s": round(prep_s, 2),
        "train_s": round(train_s, 2),
        "total_s": round(prep_s + train_s, 2),
        "final_loss": round(final_loss, 4),
        "train_acc": round(train_acc, 4),
        "asking": asking(),
    }


def reset_live_lora(reset_questions=True):
    """Unload any live-trained adapter, reload startup DECIDE_ADAPTER if present, and optionally restore QUESTIONS."""
    global ADAPTER_INFO, LAST_TRAINED, LIVE_Q_KEYS
    ADAPTER_ON["enabled"] = False
    unwrap_lora(model)
    LAST_TRAINED = None
    try:
        ADAPTER_INFO = load_lora_adapter(model, ADAPTER_DIR)
    except Exception as e:
        ADAPTER_INFO = None
        print("d1 LoRA reload failed: %s" % e, file=sys.stderr, flush=True)
    _clear_mlx_cache()
    if reset_questions:
        LIVE_Q_KEYS.clear()
        if questions != QUESTIONS:
            set_questions(QUESTIONS)
    return {
        "ok": True,
        "adapter_available": ADAPTER_INFO is not None,
        "adapter_name": ADAPTER_INFO["name"] if ADAPTER_INFO else None,
        "adapter_path": ADAPTER_INFO["path"] if ADAPTER_INFO else None,
        "adapter_live": False,
        "can_save_adapter": False,
        "asking": asking(),
    }


def save_live_lora(name=None):
    """Persist the last live-trained fp32 adapter under generated/d1-adapters/<slug>/."""
    if not LAST_TRAINED:
        raise ValueError("no live-trained adapter to save")
    slug = _slug(name or LAST_TRAINED["name"], "live_adapter")
    out_dir = os.path.join(LIVE_ADAPTERS_DIR, slug)
    os.makedirs(out_dir, exist_ok=True)
    mx.save_safetensors(os.path.join(out_dir, "adapters.safetensors"), LAST_TRAINED["weights"])
    with open(os.path.join(out_dir, "adapter_config.json"), "w") as f:
        json.dump(LAST_TRAINED["config"], f, indent=2)
        f.write("\n")
    return {"ok": True, "name": slug, "path": out_dir}


MACHINE = {}  # the latest mactop sample: CPU / GPU / Neural Engine busy %, whole-Mac watts, and its number "n"
WATCH = {"proc": None, "asked": 0.0}


def machine():
    """The latest sample. The first call starts mactop; it stops ~5 s after the page stops asking (its metrics switch)."""
    WATCH["asked"] = time.time()
    if WATCH["proc"] is None and shutil.which("mactop"):
        WATCH["proc"] = subprocess.Popen(["mactop", "--headless", "--count", "0", "-i", "500"], stdout=subprocess.PIPE,
                                         stderr=subprocess.DEVNULL, text=True)
        threading.Thread(target=watch_machine, args=(WATCH["proc"],), daemon=True).start()
    return dict(MACHINE)


def watch_machine(p):
    for line in p.stdout:  # one JSON object a sample, ~1/s
        if time.time() - WATCH["asked"] > 5:
            break
        try:
            j = json.loads(line)
            s = j["soc_metrics"]
            MACHINE.update(n=MACHINE.get("n", 0) + 1, cpu=round(j["cpu_usage"]), gpu=round(s["gpu_active"]), ane=round(s["ane_active"]),
                           watts=round(s["total_power"], 1))
        except (ValueError, KeyError, TypeError):
            pass
    p.kill()
    MACHINE.clear()
    WATCH["proc"] = None

decide(Image.new("RGB", (640, 480), "gray"))  # warm-up: the first pass costs ~1.5 s
if ADAPTER_INFO:
    decide(Image.new("RGB", (640, 480), "gray"), boost=False, adapter=True)  # and the LoRA matmuls once


class Handler(http.server.BaseHTTPRequestHandler):  # single-threaded on purpose: one frame at a time on the GPU
    def _send(self, code, body, ctype, headers=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code, obj):
        self._send(code, json.dumps(obj, default=float).encode(), "application/json")

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            return self._send(200, open(PAGE, "rb").read(), "text/html; charset=utf-8", {"Cache-Control": "no-store"})
        if self.path == "/machine":
            return self._json(200, machine())
        if self.path == "/questions":
            return self._json(200, asking())
        if self.path == "/status":
            return self._json(200, {"model": MODEL, "ready": True, "backends": backends(), "machine": shutil.which("mactop") is not None,
                                    "adapter_available": ADAPTER_INFO is not None, "adapter_name": ADAPTER_INFO and ADAPTER_INFO["name"],
                                    "adapter_path": ADAPTER_INFO and ADAPTER_INFO["path"],
                                    "adapter_live": bool(ADAPTER_INFO and ADAPTER_INFO.get("live")),
                                    "can_save_adapter": LAST_TRAINED is not None})
        self._json(404, {"error": "unknown path"})

    def do_POST(self):
        url = urllib.parse.urlsplit(self.path)
        if url.path == "/questions":
            n = int(self.headers.get("Content-Length") or 0)
            if not 0 < n <= MAX_BODY:
                return self._json(413, {"error": "send {\"questions\": {...}}, up to %d KB" % (MAX_BODY // 1024)})
            try:
                body = json.loads(self.rfile.read(n))
                if not isinstance(body, dict) or "questions" not in body:
                    raise ValueError('send {"questions": {name: question}}')
                set_questions(body["questions"])
            except (ValueError, TypeError) as e:  # json.JSONDecodeError is a ValueError
                return self._json(400, {"error": str(e)})
            except Exception as e:
                return self._json(500, {"error": "could not set the questions: %s" % e})
            return self._json(200, asking())
        if url.path in ("/train", "/train/reset", "/train/save"):
            n = int(self.headers.get("Content-Length") or 0)
            if not 0 <= n <= MAX_TRAIN_BODY:
                return self._json(413, {"error": "send the frames as JSON, up to %d MB" % (MAX_TRAIN_BODY // (1024 * 1024))})
            try:
                body = json.loads(self.rfile.read(n)) if n else {}
                if url.path == "/train":
                    res = train_live_lora(body)
                elif url.path == "/train/reset":
                    res = reset_live_lora(reset_questions=bool(body.get("reset_questions", True)))
                else:
                    res = save_live_lora(body.get("name"))
            except (ValueError, TypeError) as e:
                return self._json(400, {"error": str(e)})
            except Exception as e:
                return self._json(500, {"error": "%s failed: %s" % (url.path[1:], e)})
            return self._json(200, res)
        if url.path != "/run":
            return self._json(404, {"error": "unknown path"})
        qs_params = urllib.parse.parse_qs(url.query)
        backend = qs_params.get("backend", ["mlx"])[0]
        boost_q = qs_params.get("boost", [None])[0]
        boost = BOOST_DEFAULT if boost_q is None else boost_q.lower() not in ("0", "false", "no")
        adapter = qs_params.get("adapter", ["0"])[0].lower() not in ("0", "false", "no", "")
        n = int(self.headers.get("Content-Length") or 0)
        if not 0 < n <= MAX_FRAME:
            return self._json(413, {"error": "send one JPEG frame, up to 4 MB"})
        body = self.rfile.read(n)
        try:
            img = Image.open(io.BytesIO(body)).convert("RGB")
        except Exception as e:
            return self._json(400, {"error": "not a picture: %s" % e, "backend": backend})
        try:
            self._json(200, {**run(img, backend, boost=boost, adapter=adapter), "backend": backend})
        except Unavailable as e:  # never a silent fallback to MLX
            self._json(503, {"error": "%s is not available: %s" % (backend, e), "backend": backend})
        except ValueError as e:
            self._json(400, {"error": str(e), "backend": backend})
        except Exception as e:
            self._json(500, {"error": "%s failed: %s" % (backend, e), "backend": backend})

    def log_message(self, *a):
        pass


print("d1 ready: open http://127.0.0.1:%d" % PORT, flush=True)
http.server.HTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
