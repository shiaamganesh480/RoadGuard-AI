# Dataset Preparation (planned for Phase 2)

Do not download datasets automatically. Acquire only after reviewing each source's current license, terms, attribution, size and intended use. Store data outside version control under `data/` and retain source metadata.

Supported-source candidates from the project brief: RDD2022 (including India-specific subset), Pothole-600, RoadAnomaly21, BDD100K and KITTI. They have different tasks, annotations and label taxonomies; none is assumed to contain every requested hazard class. In particular, waterlogging and road-debris labels need explicit verification.

## Implemented converter

`ai/preprocessing/prepare_dataset.py` currently supports COCO detection JSON. It validates file paths, verifies image integrity and annotation dimensions, skips and reports missing/corrupt files, checks boxes, applies an explicit source-name-to-canonical-class map, and writes YOLO detection labels. Unsupported categories are counted and reported, not guessed. The example mapping in `ai/configs/prepare.example.yaml` is illustrative and must be reviewed against each dataset's actual label definitions.

Images are assigned by a stable seeded group split. Set `image_group_key` to a sequence/capture group field when present; standard COCO `video_id` is used if that field is absent, otherwise each image is treated as its own group. For datasets with related frames or location duplicates, supply a real group field before conversion to prevent leakage. Segmentation, KITTI, BDD100K and RDD-specific formats need source adapters and are not silently interpreted as COCO.

After installing `ai/requirements.txt` in Python 3.11 and reviewing the YAML paths/mapping, run:

```powershell
python ai\preprocessing\prepare_dataset.py --config ai\configs\prepare.example.yaml
```

The command writes `data.yaml` and `preparation_report.json` alongside YOLO `images/{train,val,test}` and `labels/{train,val,test}` folders. It does not download data. Always review the report, label mapping and resulting split before training.

## Training and evaluation

The training starter uses Ultralytics transfer learning and writes the selected `best.pt`, validation metrics, plots and confusion matrix to a run directory. Its weights identifier may cause Ultralytics to fetch pretrained model weights when first run; the dataset converter itself never downloads data.

```powershell
python -m pip install -r ai\requirements.txt
python ai\training\train_yolo.py --config ai\configs\train.example.yaml
python ai\evaluation\evaluate_yolo.py --weights ai\runs\road-hazard\yolo11n-baseline\weights\best.pt --data data\processed\road-hazards\data.yaml --split test
python ai\export\export_onnx.py --weights ai\runs\road-hazard\yolo11n-baseline\weights\best.pt --data data\processed\road-hazards\data.yaml --images data\processed\road-hazards\images\val --split val
```

The export command saves the ONNX model and a JSON comparison with model sizes, accuracy metrics and latency. It measures validation performance by default; use `--split test` for a final held-out comparison after all tuning is complete. Peak device memory needs a target-device profiler and is explicitly not claimed by this script. Adjust the model, paths and batch size for available hardware. No scores are reported until a real run writes them.
