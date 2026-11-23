# Strokes to Meaning

How many strokes does it take for a drawing to become recognizable, and do humans and vision models reach that point at the same level?

I drew 8 objects stroke by stroke, with 5 levels of completeness each (40 images). I will compare how accurately people and vision models (CLIP plus one more) recognize them at each level.

Status: stimuli finished, model testing next. Human data collection starts only after approval.

## Folders
- `docs/`: hypothesis, objects, stroke rules, predicted thresholds
- `stimuli/`: the 40 images (`Object_L#.png`) and `levels.csv`
- `code/`: analysis and model scripts
- `data/`: results (not tracked in git)
