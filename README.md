# Dataset goes here

This project expects images organized into class folders.

## Option A (recommended): put your collected images in `data/raw/`

Create folders for each class (letters A–E, and optionally digits 0–9):

```
data/raw/A/...
data/raw/B/...
data/raw/C/...
data/raw/D/...
data/raw/E/...
```

Optional extra credit:

```
data/raw/0/...
data/raw/1/...
...
data/raw/9/...
```

Then run the splitter to create `data/splits/default/train` and `data/splits/default/val`:

```bash
python prepare_dataset.py --raw_dir data/raw --out_dir data/splits/default --val_ratio 0.2 --seed 42
```

## Option B: already-split dataset

If you already have `train/` and `val/` folders (each containing class subfolders), you can point `train.py` directly at them:

```
some_dataset/train/A/...
some_dataset/val/A/...
```

