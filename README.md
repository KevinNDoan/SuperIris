## SuperIris: Early Supernova Detection on ZTF Alerts (PyTorch)

This project gathers ZTF alert cutout triplets (science, reference/template, difference) and trains a CNN to classify "real supernova" vs "artifact/other".

Data source: ALeRCE APIs for ZTF stamps and detections. Optional labels from TNS if you set your credentials.

### Quickstart

1. Create env and install deps

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Build a dataset (downloads cutouts into `data/ztf_stamps/` and writes a CSV manifest)

```
python scripts/alerce_build_dataset.py \
  --output-dir data/ztf_stamps \
  --samples-pos 500 --samples-neg 500 \
  --min-prob 0.9
```

3. Train the CNN

```
python src/superiris/train.py \
  --manifest data/ztf_stamps/dataset.csv \
  --epochs 20 --batch-size 64 --lr 3e-4 \
  --outdir runs/baseline_cnn
```

Artifacts: best model checkpoint, metrics, and logs saved under `runs/`.

### Optional: TNS labels

If you have TNS API access, set the following environment variables (copy `.env.example` to `.env` and edit):

```
export TNS_API_KEY=your_api_key
export TNS_BOT_NAME=your_bot_name
export TNS_BOT_ID=your_bot_id
```

Then run:

```
python scripts/tns_fetch_sne.py --start-date 2024-01-01 --end-date 2024-12-31 --out data/tns_sne.csv
```

You can later crossmatch those coordinates to ZTF OIDs using ALeRCE queries (stub provided in the script).

### Repository layout

- `scripts/`
  - `alerce_build_dataset.py`: query ALeRCE for positive/negative objects, fetch detections, download cutouts, write `dataset.csv`.
  - `download_stamps.py`: helper to download science/template/difference stamps.
  - `tns_fetch_sne.py`: optional TNS client stub to fetch confirmed SNe metadata.
- `src/superiris/`
  - `data.py`: PyTorch `Dataset` for stamp triplets and simple transforms.
  - `model.py`: CNN for triplet images (stacked as 3 channels).
  - `train.py`: training loop with AUC/PR-AUC metrics and early stopping.

### Notes

- Stamps are fetched from ALeRCE avro/stamp service as PNGs and are typically 63×63. We center-crop/pad to 64×64.
- Triplets are stacked as channels (science, template, difference).
- Negative class is built from non-SN objects via ALeRCE stamp classifier; adjust filters in `alerce_build_dataset.py` as needed.
