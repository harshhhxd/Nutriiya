# Indian Meal Analyzer (Nutriiya Practical Assignment)

Takes a photo of an Indian meal, detects the food items, estimates each item's weight, and returns calories, protein, carbs and fat per item and for the whole meal. Served through a FastAPI endpoint: `POST /analyze-meal`.

> **Honest status summary**
> - Detection works well on single dishes (validation mAP@0.5 = 0.83) but is **weak on full multi-dish plates** (thalis). See "Tested images" and "Known limitations".
> - Portion and nutrition numbers are **rough estimates**, not measurements.
> - The model was trained on a partial dataset (30%) with mosaic augmentation off. A better retraining is planned (see "Next steps").

---

## 1. What I implemented vs. what I reused

| Component | Source |
|---|---|
| YOLOv8s architecture + starting weights | Reused: Ultralytics `yolov8s.pt` (COCO-pretrained) |
| Fine-tuning on 77 Indian food classes | **Mine** (30 epochs, 30% of the train split, Tesla T4) |
| Dataset | Reused: Roboflow Universe, workspace `projects-wmgl2`, project `object_detection-mm6ae`, version 2 (YOLOv8 export) |
| Dataset audit (class balance, leakage check, sanity checks) | **Mine** (in the notebook) |
| Model evaluation | **Mine** (mAP, precision, recall, per-class) |
| Portion estimation | **Mine** (geometric method, see section 6) |
| Nutrition table | **Mine**, compiled from typical IFCT 2017 / USDA values; **approximate and not fully verified** |
| REST API | **Mine** (FastAPI) |
| LLM or multimodal API for recognition | **None used.** No paid APIs, no proprietary Nutriiya data |

**Dataset licence:** `<TODO: copy the licence shown on the Roboflow Universe page of the dataset>`

---

## 2. Repository contents

```
app.py                  FastAPI app (POST /analyze-meal, GET /health)
meal_pipeline.py        detection -> portion -> nutrition logic, drawing helper
nutrition_db.csv        per-100 g nutrition for all 77 classes + serving sizes
best.pt                 fine-tuned model weights (about 23 MB)
requirements.txt        Python dependencies
predict_local.py        run detection + nutrition on image files from the command line
test_api.py             send an image to the running API and print the response
nutriiya_food_analysis.ipynb   full notebook: dataset audit, evaluation, pipeline, API test
sample_images/          the 5 test images used below
outputs/                annotated predictions, sample_response.json, per_class_metrics.csv
README.md               this file
```

---

## 3. Setup

Requires Python 3.9+ (tested with 3.12 locally and 3.13 on Kaggle).

```bash
git clone <your-repo-url>
cd <repo-folder>

python -m venv venv
# Windows:  venv\Scripts\activate
# Linux/Mac: source venv/bin/activate

pip install -r requirements.txt
```

`best.pt` must sit in the same folder as `app.py` (or set `MODEL_PATH`, see below). Note: `best.pt` is a single file. Do not unzip it; a PyTorch `.pt` file is itself a zip archive internally.

### Quick check that the model loads

```bash
python -c "from ultralytics import YOLO; m=YOLO('best.pt'); print(len(m.names))"
```

Expected output: `77`. The first run may print a one-time Ultralytics settings message; ignore it.

---

## 4. Run on images from the command line

```bash
python predict_local.py sample_images/images.jpg
python predict_local.py sample_images/*.jpg
```

For each image it prints the JSON result and saves an annotated image to `outputs/`.

---

## 5. Run the API

```bash
# Linux/Mac
MODEL_PATH=best.pt uvicorn app:app --host 0.0.0.0 --port 8000

# Windows (PowerShell)
$env:MODEL_PATH="best.pt"; uvicorn app:app --host 0.0.0.0 --port 8000
```

Interactive docs: http://localhost:8000/docs

### Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Service check, returns number of classes |
| POST | `/analyze-meal` | Multipart upload, field name `image` (JPEG / PNG / WebP, max 10 MB) |

### Sample request

```bash
curl -X POST http://localhost:8000/analyze-meal -F "image=@sample_images/images.jpg"
```

or with Python:

```bash
python test_api.py sample_images/images.jpg
```

### Sample response (shape; values are from a mocked run, real values depend on the image)

```json
{
  "success": true,
  "meal_items": [
    {
      "food_name": "Rice",
      "class_id": "rice",
      "confidence": 0.9,
      "detections": 1,
      "estimated_quantity_g": 108,
      "portion_method": "box area x assumed depth/density",
      "nutrition": {"calories": 140.1, "protein": 2.9, "carbs": 30.2, "fat": 0.3},
      "boxes": [[100, 300, 400, 560]],
      "possible_confusions": ["Biryani", "Jeera Rice"]
    }
  ],
  "unrecognized_items": [
    {"confidence": 0.3, "best_guess": "Idli", "box": [500, 50, 600, 150],
     "note": "low confidence - excluded from totals"}
  ],
  "total_nutrition": {"calories": 140.1, "protein": 2.9, "carbs": 30.2, "fat": 0.3},
  "assumptions": {"plate_cm": 24.0, "unknown_conf_threshold": 0.4},
  "message": null,
  "disclaimer": "Portions are estimated from a single RGB image ..."
}
```

`possible_confusions` appears only when confidence is below 0.65 and the class has visually similar siblings.

### Error handling

| Case | HTTP | Body |
|---|---|---|
| Not JPEG/PNG/WebP | 415 | `{"success": false, "error": "Unsupported file type ..."}` |
| Empty file or undecodable image | 400 | `{"success": false, "error": ...}` |
| File over 10 MB | 413 | `{"success": false, "error": "Image larger than 10 MB."}` |
| Unexpected inference failure | 500 | `{"success": false, "error": "Inference failed: <type>"}` |
| No confident food detected | 200 | `success: true`, empty `meal_items`, explanatory `message` |

> **API test status:** `<TODO: update before submitting. Options: "Tested end to end locally with uvicorn + curl on <date>" or "Tested in-process with FastAPI TestClient in the notebook; live HTTP test pending">`

---

## 6. Method

### 6.1 Task 1: food detection and classification
- YOLOv8s fine-tuned on 77 classes (mostly Andhra / Telugu home-style dishes, plus fruits and nuts).
- Inference settings: confidence 0.25, IoU 0.5, class-agnostic NMS, image size 640.
- Detections with confidence below **0.40** are not counted as food; they are returned under `unrecognized_items` (safe fallback) and excluded from totals.

### 6.2 Task 2: portion estimation
A single RGB image has no depth or scale, so this is a reasoned estimate, not a measurement.

1. **Scale:** assume the extent of all detected items is about one 24 cm plate. With one detection, assume it spans 80% of the shorter image side. This gives cm per pixel.
2. **Footprint:** box area x 0.785 (food roughly fills an ellipse inside its box).
3. **Weight:** footprint x grams per cm^2 for the item's category (rice, curry, dry sabzi, chutney, flatbread, crepe). The constants fold in assumed depth, density and fill level.
4. **Countable items** (idli, samosa, egg, fruit, sweets): detections x typical piece weight.
5. **Fixed items** (nuts, milk, some fruit): typical serving.
6. **Safety clip:** estimate is kept within 0.5x to 2x of the class's typical serving.
7. Several boxes of the same class are merged into one item.

**Assumptions and limits:** no depth, so food height and bowl fill are guessed; the plate-size assumption breaks on close-ups or when few items are detected; the constants are my own assumptions and have not been validated against weighed plates; occluded or hidden food is underestimated. I expect roughly 30-50% error per item.

### 6.3 Task 3: nutrition calculation
`nutrient = per_100g_value x estimated_grams / 100`, summed over items. Values come from `nutrition_db.csv` (calories, protein, carbs, fat per 100 g plus a serving size).

> **Verification status:** values are compiled from typical IFCT 2017 / USDA FoodData Central figures and common recipes. `<TODO: state what you actually cross-checked, e.g. "spot-checked 15 items against IFCT 2017", or "not verified">`. Mixed dishes (curries, pulihora, biryani) vary a lot by recipe.

---

## 7. Dataset and preparation

- **Source:** Roboflow Universe, workspace `projects-wmgl2`, project `object_detection-mm6ae`, version 2, exported in YOLOv8 format.
- **Size:** 41,100 train images and 3,522 validation images (3,521 used; 1 skipped because its label file mixes polygon and box rows). No test split is provided.
- **Preparation:** wrote a corrected `data_fixed.yaml` (absolute paths, train/valid only). No images were removed.
- **Audit:** class balance, multi-item image counts, near-duplicate leakage check between train and valid, and a heuristic check for mosaic/collage images are in the notebook.

### Getting the dataset yourself (free Roboflow API key)

1. Create a free account at https://roboflow.com.
2. Open your workspace **Settings**, find **API Keys** (menu names may vary slightly), and copy your **Private API Key**. Never commit it to GitHub.
3. Download the dataset:

```bash
pip install roboflow
export ROBOFLOW_API_KEY="your_key_here"     # Windows PowerShell: $env:ROBOFLOW_API_KEY="your_key_here"
python - <<'EOF'
import os
from roboflow import Roboflow
rf = Roboflow(api_key=os.environ["ROBOFLOW_API_KEY"])
rf.workspace("projects-wmgl2").project("object_detection-mm6ae").version(2).download("yolov8", location="ifn30")
EOF
```

**On Kaggle:** open the notebook, go to **Add-ons > Secrets**, add a secret named `api_key` with your Roboflow key, and turn it on for the notebook. The notebook reads it automatically.

You only need the dataset to retrain or re-evaluate. The API and local prediction only need `best.pt`.

---

## 8. Training (as run)

| Setting | Value |
|---|---|
| Start weights | `yolov8s.pt` (COCO-pretrained) |
| Epochs | 30 (patience 10) |
| Train data used | 30% of the train split (`fraction=0.3`), about 12,300 images |
| Image size / batch | 640 / 32 |
| Mosaic | Off (`mosaic=0.0`); other Ultralytics defaults |
| Hardware | Tesla T4, about 2.5 minutes per epoch |

To retrain (needs the dataset and a GPU):

```python
from ultralytics import YOLO
model = YOLO("yolov8s.pt")
model.train(data="ifn30/data_fixed.yaml", epochs=30, fraction=0.3, imgsz=640,
            batch=32, device=0, mosaic=0.0, workers=2, patience=10,
            project="runs", name="ifn77")
```

---

## 9. Evaluation

Validation split (3,521 images, 5,124 boxes), standard detection metrics at conf 0.001:

| Metric | Value |
|---|---|
| Precision | 0.811 |
| Recall | 0.766 |
| mAP@0.5 | 0.830 |
| mAP@0.5:0.95 | 0.548 |
| Inference speed (T4 GPU) | 11.2 ms/image (+0.9 ms preprocess, +0.8 ms postprocess) |

`<TODO: after running the notebook, add measured end-to-end latency on GPU and CPU from section 9.3 of the notebook>`

Per-class results are in `outputs/per_class_metrics.csv`.

**Weakest classes** (low recall, from validation): `chegodilu` (R 0.05), `laddoo` (R 0.25), `thota_kura` (R 0.33), `allam_pachadi` (R 0.42), `poori` (R 0.47), `banana` (R 0.47), `fish_fry` (R 0.46), `carrot_fry` (R 0.44).

**Caveats on these numbers:**
- Classes with 1-6 validation boxes (e.g. `dosakai`, `gongura_pachadi`, `cabbage_fry`) can show AP50 near 1.0. This is not meaningful.
- The validation set was also used to pick the best epoch, so it is not fully independent.
- The dataset contains many pre-augmented copies of images. Near-duplicates between train and valid may inflate the scores. `<TODO: add the overlap number from notebook section 2.2>`.

---

## 10. Tested images (not used in training)

I tested the model on **5 photos downloaded from the web**, which are not part of the training data. They are in `sample_images/`, with annotated outputs in `outputs/`. Settings: conf 0.25, class-agnostic NMS, image size 640, run directly with Ultralytics (`predict`).

| Image | What the plate contains | Model output | Verdict |
|---|---|---|---|
| 1 | steel plate: rice, sambar, white curry, cabbage fry | rice 0.49 (correct), rice 0.41 (a large box over the whole plate, wrong) | Missed sambar, curry and cabbage fry |
| 2 | south-Indian tiffin tray: idli, vada, upma, chutneys, sambar | idli 0.32 on a bowl that looks like curd rice / chutney | Mostly wrong; missed the idli, vada and upma |
| 3 | banana-leaf meal: rice, lemon rice, curries, tomato slices | nothing detected | Total miss |
| 4 | round thali: rice, raita, paneer dishes, curries, roti | rice 0.94 (correct), rice 0.85 (this is raita, wrong) | Missed roti, paneer, curries |
| 5 | round steel thali: rice, potato curry, dal, sambar, papad, vada | rice 0.90, potato_curry 0.86, sambar 0.66, palakura_pappu 0.52 | Best result; plausible on the main items, but papad, vada, curd and several bowls missed |

**Summary:** the model recognises isolated, well-framed dishes reasonably but misses or mislabels many items on crowded multi-dish plates. This matches the training data, which is mostly single-dish photos. Five images is a small sample and only an informal test; I did not compute metrics on them. The annotated images and JSON outputs can be regenerated with `predict_local.py`.

---

## 11. Bonus items

| Bonus | Status |
|---|---|
| Visually similar foods | Partly done: low-confidence detections list `possible_confusions` from hand-defined groups (paneer variants, pappu dals, rice varieties, chapati/poori, dosa/pesarattu/uthappam, ...). Not yet derived from the actual confusion matrix. |
| Unknown / unsupported items | Partly done: threshold-based fallback (below 0.40 confidence). This is **not** true open-set detection; a confident wrong guess on an unsupported dish will still be labelled as the nearest known class. |
| Latency | Notebook benchmarks GPU and CPU end to end. `<TODO: paste the numbers>` |
| Images not used in training | The 5 web images above (informal, qualitative). |
| Extension to regional cuisines | See section 13. |

---

## 12. Known limitations

1. **Multi-dish plates are weak** (see section 10). This is the main limitation and the main thing to improve.
2. Validation metrics are probably optimistic (possible train/valid near-duplicates; valid used for checkpoint selection; no separate test split).
3. Trained on 30% of the data for 30 epochs with mosaic off.
4. The 77 classes are Andhra-centric. There is no salad class, no generic dal or roti class, no raita or kadhi. `chapati` and the `pappu` classes stand in for roti and dal.
5. Portion estimates rely on assumed plate size and assumed depth/density constants that have not been validated against weighed food.
6. Nutrition values are approximate table values; mixed dishes vary widely by recipe.
7. The unknown-item fallback is a confidence threshold only.
8. A single image cannot give exact food weight or nutrition. All numbers returned are estimates and should not be treated as guaranteed facts.

---

## 13. Extending to regional Indian cuisines

- **Data:** a repeatable loop of collect photos per region, auto-label with the current model, review by hand, retrain. Prioritise multi-dish thali photos.
- **Labels:** use two levels (e.g. "rice dish" -> "bagara rice") so unseen regional variants still get a sensible coarse class and nutrition fallback.
- **Nutrition:** key the table by dish and recipe variant; use IFCT regional entries; allow recipe overrides.
- **Portions:** learn per-class portion priors from regional serving norms (katori sizes, regional plate types).
- **Feedback:** log low-confidence detections and user corrections through the API for continued training.

---

## 14. Next steps (planned)

1. Retrain on 100% of the data with mosaic on, starting from the current `best.pt`, and report before/after results on the same 5 images.
2. Label 80-150 photos of real multi-dish plates and add them to training; hold out part as a true test set.
3. Rebuild the validation split to remove near-duplicates of training images.
4. Add classes for common missing items (raita, roti, salad, papad, vada).
5. Validate portion constants against a few weighed plates.
6. Verify every nutrition value against IFCT 2017 and cite.

---

## 15. Credits

- Ultralytics YOLOv8 (AGPL-3.0): https://github.com/ultralytics/ultralytics
- Dataset: Roboflow Universe `projects-wmgl2/object_detection-mm6ae` v2. Licence: `<TODO>`
- Nutrition reference ranges: IFCT 2017 and USDA FoodData Central (used as guidance; see verification status in section 6.3)
- Test images: downloaded from the web for informal testing. `<TODO: list the source sites, or replace with your own photos>`
