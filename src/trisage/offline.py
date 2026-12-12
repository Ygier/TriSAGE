"""Offline dual-view generation, BGE encoding and CLIP patch grounding."""

import json
from pathlib import Path
import re

import numpy as np
import torch

from .evidence import patch_evidence

VIEW_SYSTEM_PROMPT = """Produce two complementary item descriptions from the supplied metadata.
Output exactly <GEN>...</GEN><INT>...</INT>, with no other output.
GEN: preserve item identity, category and factual content.
INT: describe preference-relevant themes, appeal, mood or use context; minimize overlap with GEN.
Keep each view to two concise sentences. Omit uncertain facts. Do not invent
audiences, creators, performance claims or item attributes. Internally check
faithfulness and complementarity; do not print intermediate reasoning.
""".strip()


def build_view_messages(item):
    """Only item metadata reaches the LLM; interaction outcomes are never read."""
    metadata = {key: item[key] for key in ("title", "description", "genres", "category") if key in item}
    if not metadata.get("title"):
        raise ValueError("Every catalog item needs a title.")
    return [{"role": "system", "content": VIEW_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(metadata, ensure_ascii=False)}]


def parse_views(text):
    result = {}
    for key in ("GEN", "INT"):
        matches = re.findall(rf"<{key}>\s*(.*?)\s*</{key}>", text, flags=re.S | re.I)
        if len(matches) != 1 or not matches[0].strip():
            raise ValueError(f"Expected one nonempty <{key}> description; inspect the generation.")
        result[key] = matches[0].strip()
    return result


def read_catalog(path):
    path = Path(path)
    items = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(items) < 2:
        raise ValueError("At least two catalog items are needed.")
    ids = [str(item["item_id"]) for item in items]
    if len(set(ids)) != len(ids) or any(not item_id for item_id in ids):
        raise ValueError("Catalog item IDs must be unique and nonempty.")
    for item in items:
        item["item_id"] = str(item["item_id"])
        build_view_messages(item)
        if item.get("image_path"):
            image = Path(item["image_path"])
            item["image_path"] = str(image if image.is_absolute() else path.parent / image)
    return items


def _release_cuda():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@torch.no_grad()
def generate_views(items, model_path, device="cpu", seed=22):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    dtype = torch.float16 if str(device).startswith("cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=dtype, local_files_only=True).to(device).eval()
    result = []
    for item in items:
        prompt = tokenizer.apply_chat_template(build_view_messages(item), tokenize=False, add_generation_prompt=True)
        tokens = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
        generated = model.generate(**tokens, do_sample=True, temperature=0.3, top_p=0.9,
                                   max_new_tokens=256, pad_token_id=tokenizer.eos_token_id)
        text = tokenizer.decode(generated[0, tokens.input_ids.shape[1]:], skip_special_tokens=True)
        result.append({"item_id": item["item_id"], **parse_views(text)})
    del model
    _release_cuda()
    return result


@torch.no_grad()
def encode_views(views, model_path, device="cpu", batch_size=16):
    from transformers import AutoModel, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModel.from_pretrained(model_path, local_files_only=True).to(device).eval()
    encoded = []
    for field in ("GEN", "INT"):
        parts = []
        for start in range(0, len(views), batch_size):
            tokens = tokenizer([row[field] for row in views[start:start + batch_size]], padding=True,
                               truncation=True, max_length=512, return_tensors="pt").to(device)
            hidden = model(**tokens).last_hidden_state[:, 0]
            parts.append(torch.nn.functional.normalize(hidden, dim=-1).cpu())
        encoded.append(torch.cat(parts))
    del model
    _release_cuda()
    return encoded


@torch.no_grad()
def encode_grounding(items, views, model_path, device="cpu", batch_size=16, topk=5, coverage_threshold=0.2):
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor
    model = CLIPModel.from_pretrained(model_path, local_files_only=True).to(device).eval()
    processor = CLIPProcessor.from_pretrained(model_path, local_files_only=True)
    evidence = torch.zeros(len(items), 9)
    valid = torch.zeros(len(items), dtype=torch.bool)
    indices = [i for i, item in enumerate(items) if item.get("image_path")]
    for start in range(0, len(indices), batch_size):
        selected = indices[start:start + batch_size]
        images = []
        for index in selected:
            with Image.open(items[index]["image_path"]) as image:
                images.append(image.convert("RGB"))
        pixels = processor(images=images, return_tensors="pt")["pixel_values"].to(device)
        tokens = model.vision_model(pixel_values=pixels).last_hidden_state[:, 1:]
        patches = model.visual_projection(model.vision_model.post_layernorm(tokens))
        text_vectors = []
        for field in ("GEN", "INT"):
            text = processor(text=[views[index][field] for index in selected], padding=True,
                             truncation=True, return_tensors="pt").to(device)
            text_vectors.append(model.get_text_features(**text))
        evidence[selected] = patch_evidence(patches, *text_vectors, topk, coverage_threshold).cpu()
        valid[selected] = True
    del model
    _release_cuda()
    return evidence, valid


def prepare_features(items_path, output_dir, llm_path, text_encoder_path, clip_path, device="cpu", seed=22):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.iterdir()):
        raise ValueError("Use an empty output directory; existing features are preserved.")
    items = read_catalog(items_path)
    views = generate_views(items, llm_path, device, seed)
    (output_dir / "views.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in views), encoding="utf-8")
    gen, intent = encode_views(views, text_encoder_path, device)
    evidence, valid = encode_grounding(items, views, clip_path, device)
    np.savez_compressed(output_dir / "features.npz", item_ids=np.array([row["item_id"] for row in items]),
                        gen=gen.numpy(), intent=intent.numpy(), evidence=evidence.numpy(), evidence_valid=valid.numpy())
    return output_dir / "features.npz"
