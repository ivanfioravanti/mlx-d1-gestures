"""Everything the iPhone / iPad app (ios/) needs besides the .aimodel, for QUESTIONS: the prompt inputs
(ios/D1Kit/Sources/D1Kit/prompt/*.f16, d1_common.prompt_inputs), the readout layout (d1.json), and the Swift tests'
fixtures (MLX's logits, pixels and answers on the parity frames) under ios/D1Kit/Tests/D1KitTests/Fixtures.
The same for the set Teach d1 trains on (questions.teach(name)): one per name length K = 1...8, with a placeholder name
of K tokens (prompt_teach<K>/, d1_teach<K>.json, whose name_spans say where in text the app puts the name's embeddings;
the readout head is the same for every K, in prompt_teach/), the tokenizer the app splits the name with
(tokenizer.bin), and MLX's answers on the teach frames. Edit QUESTIONS, run this, rebuild the app: the models stay the
same.

    .venv/bin/python export_app.py

d1.json is the prompt.json of the export in the order Swift reads it: per answer slot, its question, the token forms each
option scores as its best (indexes into the logits' columns) and its temperature; per box, the calibration tables.
"""
import json, os
import numpy as np
from PIL import Image, ImageOps
from mlx_vlm import load
from mlx_vlm.models.d1_lfm3_vl import prompt as P
from mlx_vlm.models.d1_lfm3_vl.box import edge_grid
from d1_common import IMAGE_LEN, S_MAX, U_MAX, build_meta, embeddings, frame, mlx_logits, pixels, prompt_inputs, readout
from questions import QUESTIONS, teach

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "ios", "D1Kit")
SRC = os.path.join(KIT, "Sources", "D1Kit")
FIX = os.path.join(KIT, "Tests", "D1KitTests", "Fixtures")
MAX_NAME = 8  # tokens in a Teach name: 612 of the export's 640 prompt tokens

model, _ = load("LiquidAI/d1-2B-MLX-8bit")
eng = model.engine
cal, tok = eng.calibration, eng.tokenizer
grid, scale = edge_grid(tok)
assert scale == 1000 and getattr(tok, "d1_box_edges", "median") == "median", "the Swift readout reads thousandths at the median"


def export(QUESTIONS, suffix="", write=True, extra={}, skip=()):
    """prompt<suffix>/*.f16 (but `skip`) and d1<suffix>.json (with `extra`) for one question set; its meta, prompt
    inputs and layout."""
    meta = build_meta(eng, QUESTIONS, write=False)

    questions, k = [], 0
    for name, q in eng.named(QUESTIONS).items():
        rs = P.question_slots(q, tok)
        entry = {"name": name, "type": q.type, "slots": list(range(k, k + len(rs)))}
        if q.type == "choice":
            assert not q.multiple
            entry["keys"] = list(q.criteria)
        if q.type == "noul":
            entry["keys"] = ["yes", "no"]  # its slot's options, P(yes) first (mlx-vlm's answer)
        questions.append(entry)
        for r in rs:
            s = meta["slots"][k]
            s["temperature"] = cal.temperature(r) if s["tempered"] else 1.0
            k += 1
    assert k == len(meta["slots"])

    prompt = prompt_inputs(meta, embeddings())
    layout = {
        "input_tokens": len(meta["ids"]), "rows": S_MAX, "columns": U_MAX, "width": 640, "height": 352,
        "prompt": {k: list(v.shape) for k, v in prompt.items()},
        "questions": questions,
        "slots": [{"forms": s["forms"], "temperature": s["temperature"], "pos": s["pos"]} for s in meta["slots"]],
        "edge_grid": {"low": grid.low, "high": grid.high, "size": grid.size},
        "tables": {n: cal.tables.get(n, []) for n in ("found:box", "box")},
    } | extra
    if write:
        os.makedirs(os.path.join(SRC, "prompt" + suffix), exist_ok=True)
        for k, v in prompt.items():
            if k not in skip:
                v.tofile(os.path.join(SRC, "prompt" + suffix, k + ".f16"))
        with open(os.path.join(SRC, "d1" + suffix + ".json"), "w") as f:
            json.dump(layout, f, separators=(",", ":"))
    return meta, prompt, layout


meta = export(QUESTIONS)[0]


# Teach: per name length K, the set with a placeholder of K tokens (" x" each). Where the name sits: the tokens that
# change with another placeholder; as indexes into `text` (the ids without the image's).
def placeholder(K, c="x"):
    return " ".join([c] * K)


def name_spans(K):
    a, b = (build_meta(eng, teach(placeholder(K, c)), write=False) for c in "xy")
    x = tok.encode(" x", add_special_tokens=False)
    assert len(x) == 1 and len(a["ids"]) == len(b["ids"]), "the placeholder is not one token per x"
    at = [i for i, (p, q) in enumerate(zip(a["ids"], b["ids"])) if p != q]
    starts = at[::K]
    assert len(at) == 2 * K and all(at[j * K: (j + 1) * K] == list(range(s, s + K)) for j, s in enumerate(starts)), at
    assert all(a["ids"][i] == x[0] for i in at) and all(s > a["image_start"] for s in starts)
    return a, [s - a["image_len"] for s in starts]


teach_meta, head = {}, None
for K in range(1, MAX_NAME + 1):
    _, spans = name_spans(K)
    m, prompt, layout = export(teach(placeholder(K)), "_teach%d" % K, extra={"name_spans": spans}, skip=("head",))
    teach_meta[K] = (m, spans, prompt)
    if head is None:  # the same question types, the same readout tokens: one head for every K, in prompt_teach/
        head = prompt["head"]
        os.makedirs(os.path.join(SRC, "prompt_teach"), exist_ok=True)
        head.tofile(os.path.join(SRC, "prompt_teach", "head.f16"))
        slots0 = layout["slots"]
    assert np.array_equal(prompt["head"], head) and m["union"] == teach_meta[1][0]["union"]
    assert [(s["forms"], s["temperature"]) for s in layout["slots"]] == [(s["forms"], s["temperature"]) for s in slots0]
    print("teach K=%d: %d tokens, name at %s" % (K, len(m["ids"]), spans), flush=True)

# The splice is exact: a real name's whole prompt is its K-variant's with the placeholder's tokens replaced by the
# name's own (" " + name, as the app tokenizes it), and its prompt inputs that variant's with those embeddings.
emb = embeddings()
spliced = {}
for name in ("robot", "red mug", "phone", "3d printer", "Ivan's coffee mug", "caffè", "t-shirt", "pizza 🍕 box", "R2-D2"):
    ids = tok.encode(" " + name, add_special_tokens=False)
    m, spans, prompt = teach_meta[len(ids)]
    real, p, layout = export(teach(name), write=False)
    want = list(m["ids"])
    for s in spans:
        i = s + m["image_len"]
        want[i:i + len(ids)] = ids
    assert real["ids"] == want, name
    assert all(real[k] == m[k] for k in ("state_len", "question", "union", "image_start", "image_len")), name
    assert [s["pos"] for s in real["slots"]] == [s["pos"] for s in m["slots"]], name
    text = prompt["text"].copy()
    for s in spans:
        text[s:s + len(ids)] = emb[ids]
    assert np.array_equal(text, p["text"]) and all(np.array_equal(prompt[k], p[k]) for k in ("attend", "slots", "head")), name
    spliced[name] = (ids, p, layout)
print("splice exact for", list(spliced))

# The tokenizer the app splits a name with (Tokenizer.swift): byte-level BPE, as raw bytes. uint32 n, then per id its
# bytes (uint8 length, bytes); uint32 m, then the merges in rank order as id pairs (uint32 a, uint32 b).
tj = json.loads(tok.backend_tokenizer.to_str())
bm = tj["model"]
assert bm["type"] == "BPE" and bm["ignore_merges"] and tj["normalizer"] is None
assert [p["type"] for p in tj["pre_tokenizer"]["pretokenizers"]] == ["Split", "ByteLevel"]
bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))  # GPT-2's bytes_to_unicode
cs = bs + [256 + n for n in range(256 - len(bs))]
bs += [b for b in range(256) if b not in bs]
raw = {chr(c): b for b, c in zip(bs, cs)}
vocab = sorted(bm["vocab"].items(), key=lambda kv: kv[1])
assert [i for _, i in vocab] == list(range(len(vocab)))
with open(os.path.join(SRC, "tokenizer.bin"), "wb") as f:
    f.write(np.uint32(len(vocab)).tobytes())
    for t, _ in vocab:
        b = bytes(raw[c] for c in t)
        f.write(bytes([len(b)]) + b)
    pairs = np.array([[bm["vocab"][a], bm["vocab"][b]] for a, b in (p if isinstance(p, list) else p.split(" ") for p in bm["merges"])], np.uint32)
    f.write(np.uint32(len(pairs)).tobytes() + pairs.tobytes())

# Swift test fixtures: names and their ids (" " + name), and two real names' own prompt inputs and layout
os.makedirs(FIX, exist_ok=True)
names = ["robot", "red mug", "phone", "my badge", "a mug", "logo", "Reachy Mini", "3d printer", "R2-D2", "caffè", "Caffè Latte",
         "t-shirt", "ivan's mug", "Ivan's coffee mug", "don't touch", "pizza 🍕 box", "🍕 slice", "👍", "naïve café", "Ünïcödé",
         "東京タワー", "кружка", "MacBook Pro 16", "iPhone 17", "100 euro note", "2024 calendar", "a 12345678 b",
         "USB-C cable", "e-mail", "rock & roll", "C++ book", "50% off sign", "my cat's toy", "WD-40", "x", "x x x",
         "Stanley cup", "rubber duck", "    padded   name", "yellow-green ball"]
with open(os.path.join(FIX, "names.json"), "w") as f:
    json.dump([{"name": n, "ids": tok.encode(" " + n, add_special_tokens=False)} for n in names], f, ensure_ascii=False)
named = []
for name in ("red mug", "robot"):
    ids, p, layout = spliced[name]
    stem = "named_" + name.replace(" ", "_")
    for k in ("text", "attend", "slots"):
        p[k].tofile(os.path.join(FIX, stem + "_" + k + ".f16"))
    named.append({"name": name, "file": stem, "ids": ids, "input_tokens": layout["input_tokens"],
                  "pos": [s["pos"] for s in layout["slots"]]})
with open(os.path.join(FIX, "named.json"), "w") as f:
    json.dump(named, f)

# fixtures: the parity frames, each as the 640x360 16:9 frame Swift reads, MLX's logits and both answers
S = Image.open(os.path.join(HERE, "..", "screenshot.png")).convert("RGB")
w, h = S.size
frames = {"screenshot": S, "screenshot_flip": ImageOps.mirror(S),
          "screenshot_center60": S.crop((int(w * .2), int(h * .2), int(w * .8), int(h * .8))),
          "blank_gray": Image.new("RGB", (640, 360), "gray")}
ivan = "/Users/ifioravanti/projects/local-ai-demos/ivan.jpg"
if os.path.exists(ivan):
    frames["ivan"] = Image.open(ivan).convert("RGB")
out = []
for name, img in frames.items():
    f = frame(img)
    f.save(os.path.join(FIX, name + ".png"))
    pixels(eng, f).astype(np.float32).tofile(os.path.join(FIX, name + ".f32"))  # the processor's own input tensor
    logits = mlx_logits(eng, f, meta)
    padded = np.zeros((S_MAX, U_MAX), np.float32)  # as the exported function gives them
    padded[:logits.shape[0], :logits.shape[1]] = logits
    out.append({"name": name, "logits": padded.astype(float).tolist(),
                "readout": readout(eng, QUESTIONS, logits, meta),  # the same logits through mlx-vlm: Swift must match exactly
                "mlx": model.system_one(None, QUESTIONS, media=[f])["answers"]})  # MLX end to end: what the app should say
    print(name, out[-1]["mlx"]["hand"]["choice"], out[-1]["mlx"]["face"]["choice"], flush=True)
with open(os.path.join(FIX, "fixtures.json"), "w") as fh:
    json.dump(out, fh, default=float)
print("wrote d1.json (%d slots) and %d fixtures" % (len(meta["slots"]), len(out)))

# Teach fixtures: frames with a robot (reachy), a person holding up a phone (yournal) and others, and MLX's own answers to
# the set named for each of those things on every frame (the app's Neural Engine + MLX path with the LoRA off must match
# these). The pictures are from the deck's repo, if it is here.
DECK = "/Users/ifioravanti/projects/local-ai-demos/"
teach_frames = {n: Image.open(DECK + n + ".jpg").convert("RGB") for n in ("reachy", "ivan", "lux", "yournal", "mlx-learn")
                if os.path.exists(DECK + n + ".jpg")}
out = []
for name, img in teach_frames.items():
    f = frame(img)
    f.save(os.path.join(FIX, "teach_" + name + ".png"))
    for thing in ("robot", "phone"):
        out.append({"name": "teach_" + name, "thing": thing, "mlx": model.system_one(None, teach(thing), media=[f])["answers"]})
        print(out[-1]["name"], thing, {k: round(v.get("noul", v.get("found", 0)), 3) for k, v in out[-1]["mlx"].items() if k.startswith("thing")}, flush=True)
with open(os.path.join(FIX, "teach_named.json"), "w") as fh:
    json.dump(out, fh, default=float)
print("wrote d1_teach1...%d.json, tokenizer.bin and %d teach fixtures" % (MAX_NAME, len(out)))
