"""
Strokes to Meaning: zero-shot recognition of the 40 stimuli by CLIP models.

Run in Google Colab (free GPU) or locally.
Install:  pip install torch transformers pillow
Put the 40 PNGs in stimuli/ named Object_L1.png ... Object_L5.png
(for example Cat_L1.png, IceCream_L5.png).

The task matches the human task: an 8-way forced choice among the same 8 labels.

Analysis plan (decide this BEFORE running):
- Main analysis: prompt "primary", variant "original".
- The other prompts and the "thickened" variant are sensitivity checks.
  Report all of them, even if they disagree. Do not pick the best-looking one.
"""
import csv
import glob
import os
from collections import defaultdict

import torch
from PIL import Image, ImageFilter
from transformers import CLIPModel, CLIPProcessor

STIM_DIR = "stimuli"
OUT_CSV = "data/model_results.csv"

LABELS = ["cat", "fish", "tree", "shoe", "strawberry", "ice cream cone", "key", "umbrella"]
OBJECT_TO_LABEL = {
    "Cat": "cat",
    "Fish": "fish",
    "Tree": "tree",
    "Shoe": "shoe",
    "Strawberry": "strawberry",
    "IceCream": "ice cream cone",
    "Key": "key",
    "Umbrella": "umbrella",
}
MODELS = ["openai/clip-vit-base-patch32", "openai/clip-vit-large-patch14"]
PROMPTS = {
    "primary": "a line drawing of {noun}",
    "drawing": "a drawing of {noun}",
    "plain": "{label}",
}
SHOWN_SIZE = 800  # same size the human game will use


def with_article(label):
    return ("an " if label[0] in "aeiou" else "a ") + label


def load_variants(path):
    """Return the image as drawn, plus a version with thicker lines (robustness check)."""
    img = Image.open(path).convert("RGB")
    thick = img.filter(ImageFilter.MinFilter(7))
    size = (SHOWN_SIZE, SHOWN_SIZE)
    return {
        "original": img.resize(size, Image.LANCZOS),
        "thickened": thick.resize(size, Image.LANCZOS),
    }


def main():
    files = sorted(glob.glob(os.path.join(STIM_DIR, "*_L[1-5].png")))
    if len(files) != 40:
        raise SystemExit(
            f"Expected 40 images in {STIM_DIR}/, found {len(files)}. "
            "Check that every file is named Object_L#.png."
        )

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("torch", torch.__version__, "| device:", device)
    rows = []

    for model_name in MODELS:
        print("Loading", model_name)
        model = CLIPModel.from_pretrained(model_name).to(device).eval()
        processor = CLIPProcessor.from_pretrained(model_name)

        for prompt_name, template in PROMPTS.items():
            prompts = [template.format(noun=with_article(l), label=l) for l in LABELS]

            for path in files:
                stem = os.path.splitext(os.path.basename(path))[0]
                obj, level = stem.rsplit("_L", 1)
                true_label = OBJECT_TO_LABEL[obj]

                for variant, img in load_variants(path).items():
                    inputs = processor(
                        text=prompts, images=img, return_tensors="pt", padding=True
                    ).to(device)
                    with torch.no_grad():
                        logits = model(**inputs).logits_per_image[0]
                    probs = logits.softmax(dim=-1).cpu().tolist()

                    best = max(range(len(LABELS)), key=lambda i: probs[i])
                    row = {
                        "model": model_name,
                        "prompt": prompt_name,
                        "variant": variant,
                        "object": obj,
                        "level": int(level),
                        "true_label": true_label,
                        "prediction": LABELS[best],
                        "correct": int(LABELS[best] == true_label),
                        "p_true": round(probs[LABELS.index(true_label)], 4),
                    }
                    for label, p in zip(LABELS, probs):
                        row["p_" + label.replace(" ", "_")] = round(p, 4)
                    rows.append(row)

    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("Saved", OUT_CSV)

    acc = defaultdict(list)
    for r in rows:
        acc[(r["model"], r["prompt"], r["variant"], r["level"])].append(r["correct"])
    print("\nAccuracy by level (8 objects per level, chance = 12.5%)")
    for (model_name, prompt_name, variant, level), vals in sorted(acc.items()):
        print(
            f"{model_name:30s} {prompt_name:8s} {variant:10s} "
            f"L{level}: {100 * sum(vals) / len(vals):.0f}%"
        )


if __name__ == "__main__":
    main()
