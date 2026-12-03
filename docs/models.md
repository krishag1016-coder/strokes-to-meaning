# Models and analysis plan

Written [12/2], before running any model.

## Models
- CLIP ViT-B/32 (openai/clip-vit-base-patch32)
- CLIP ViT-L/14 (openai/clip-vit-large-patch14)
- SigLIP: added only if time allows. If added, it will be recorded here with the date.

## Task
8-way forced choice among: cat, fish, tree, shoe, strawberry, ice cream cone, key, umbrella.

## Main analysis
Prompt "a line drawing of a {label}", original images.

## Sensitivity checks (all will be reported)
- Prompts "a drawing of a {label}" and "{label}"
- Thickened-line versions of the images
