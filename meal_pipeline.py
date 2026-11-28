"""Meal analysis pipeline: detect -> estimate portion -> look up nutrition.

Detection: fine-tuned YOLOv8s (COCO-pretrained start) on an Indian food dataset.
Portion:   geometric estimate from box area + assumed plate size, clipped to a
           plausible range around a typical serving (see README for limits).
Nutrition: per-100 g table in nutrition_db.csv (approximate values).
"""
from pathlib import Path
import time
import cv2
import numpy as np
import pandas as pd

HERE = Path(__file__).parent

PLATE_CM = 24.0          # assumed diameter of the plate / meal area
ELLIPSE_FACTOR = 0.785   # food fills roughly an ellipse inside its box (pi/4)
CONF_THRES = 0.25        # detector threshold
UNKNOWN_CONF = 0.40      # below this a box is reported as unrecognised
CONFUSION_CONF = 0.65    # below this, list visually similar alternatives

# grams per cm^2 of top-down footprint = thickness (cm) x density (g/cm^3) x fill
GRAMS_PER_CM2 = {
    "rice": 1.1, "curry": 1.05, "dry": 0.65, "chutney": 0.7,
    "flatbread": 0.25, "crepe": 0.13,
}
CLIP_LO, CLIP_HI = 0.5, 2.0   # estimate kept within 0.5x-2x of typical serving

SIMILAR_GROUPS = [
    {"paneer", "paneer_curry", "palak_paneer"},
    {"palakura_pappu", "tomato_pappu", "thota_kura_pappu"},
    {"rice", "bagara_rice", "jeera_rice", "biryani", "nimmakaya_pulihora",
     "chintapandu_pulihora", "curd_rice_perugu_annam"},
    {"chapati", "poori"},
    {"dosa_minapattu", "pesarattu", "uthappam"},
    {"chicken_curry", "kodi_pulusu", "mutton_curry"},
    {"idli", "sambar_idli"},
    {"upma", "natu_ravva_upma", "poha"},
    {"potato_curry", "tomato_curry", "vankaya_curry"},
]

DISCLAIMER = ("Portions are estimated from a single RGB image and nutrition values "
              "come from approximate per-100 g tables; treat all numbers as rough estimates.")


def load_nutrition(path=None):
    return pd.read_csv(path or HERE / "nutrition_db.csv").set_index("class_name")


def pretty(name):
    return name.replace("_", " ").title()


def scale_cm_per_px(boxes, w, h):
    """Pixel->cm scale. Assumes the extent of all detections ~ one plate."""
    if len(boxes) >= 2:
        x1 = min(b[0] for b in boxes); y1 = min(b[1] for b in boxes)
        x2 = max(b[2] for b in boxes); y2 = max(b[3] for b in boxes)
        extent = max(x2 - x1, y2 - y1)
    else:
        extent = 0.8 * min(w, h)
    return PLATE_CM / max(extent, 1.0)


def estimate_grams(row, box, cm_per_px):
    """Return (grams, method) for ONE detection."""
    serving = float(row["serving_g"])
    if row["category"] in ("piece", "fixed"):
        return serving, "typical piece/serving weight"
    area_cm2 = (box[2] - box[0]) * (box[3] - box[1]) * cm_per_px ** 2 * ELLIPSE_FACTOR
    grams = area_cm2 * GRAMS_PER_CM2[row["category"]]
    return float(np.clip(grams, CLIP_LO * serving, CLIP_HI * serving)), "box area x assumed depth/density"


def nutrition_for(row, grams):
    f = grams / 100.0
    return {"calories": row["kcal"] * f, "protein": row["protein"] * f,
            "carbs": row["carbs"] * f, "fat": row["fat"] * f}


class MealAnalyzer:
    def __init__(self, model_path, device=None, nutrition_path=None):
        from ultralytics import YOLO   # lazy import keeps helpers testable
        self.model = YOLO(str(model_path))
        self.device = device
        self.nutrition = load_nutrition(nutrition_path)
        self.names = self.model.names
        missing = [n for n in self.names.values() if n not in self.nutrition.index]
        if missing:
            raise ValueError(f"Classes missing from nutrition table: {missing}")

    def detect(self, img_bgr):
        r = self.model.predict(img_bgr, conf=CONF_THRES, iou=0.5, imgsz=640,
                               agnostic_nms=True, device=self.device, verbose=False)[0]
        dets = []
        for b, c, k in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(),
                           r.boxes.cls.cpu().numpy().astype(int)):
            dets.append({"cls": self.names[int(k)], "conf": float(c), "box": [float(v) for v in b]})
        return dets

    def analyze(self, img_bgr):
        h, w = img_bgr.shape[:2]
        dets = self.detect(img_bgr)
        known = [d for d in dets if d["conf"] >= UNKNOWN_CONF]
        unknown = [d for d in dets if d["conf"] < UNKNOWN_CONF]
        scale = scale_cm_per_px([d["box"] for d in known], w, h)

        groups = {}
        for d in known:
            row = self.nutrition.loc[d["cls"]]
            g, method = estimate_grams(row, d["box"], scale)
            e = groups.setdefault(d["cls"], {"grams": 0.0, "conf": 0.0, "boxes": [], "method": method})
            e["grams"] += g; e["conf"] = max(e["conf"], d["conf"]); e["boxes"].append(d["box"])

        items, total = [], dict(calories=0.0, protein=0.0, carbs=0.0, fat=0.0)
        for cls, e in sorted(groups.items(), key=lambda kv: -kv[1]["conf"]):
            nut = nutrition_for(self.nutrition.loc[cls], e["grams"])
            for k in total: total[k] += nut[k]
            item = {
                "food_name": pretty(cls), "class_id": cls,
                "confidence": round(e["conf"], 2), "detections": len(e["boxes"]),
                "estimated_quantity_g": round(e["grams"]),
                "portion_method": e["method"],
                "nutrition": {k: round(v, 1) for k, v in nut.items()},
                "boxes": [[round(v) for v in b] for b in e["boxes"]],
            }
            if e["conf"] < CONFUSION_CONF:
                for grp in SIMILAR_GROUPS:
                    if cls in grp:
                        item["possible_confusions"] = sorted(pretty(x) for x in grp if x != cls)
            items.append(item)

        return {
            "success": True,
            "meal_items": items,
            "unrecognized_items": [{"confidence": round(d["conf"], 2),
                                    "best_guess": pretty(d["cls"]),
                                    "box": [round(v) for v in d["box"]],
                                    "note": "low confidence - excluded from totals"} for d in unknown],
            "total_nutrition": {k: round(v, 1) for k, v in total.items()},
            "assumptions": {"plate_cm": PLATE_CM, "unknown_conf_threshold": UNKNOWN_CONF},
            "message": None if items else "No supported food items detected with enough confidence.",
            "disclaimer": DISCLAIMER,
        }


def annotate(img_bgr, result):
    out = img_bgr.copy()
    for it in result["meal_items"]:
        for (x1, y1, x2, y2) in it["boxes"]:
            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 200, 0), 3)
            label = f'{it["food_name"]} {it["confidence"]:.2f} ~{it["estimated_quantity_g"]}g'
            cv2.putText(out, label, (x1, max(y1 - 8, 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
            cv2.putText(out, label, (x1, max(y1 - 8, 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    for u in result["unrecognized_items"]:
        x1, y1, x2, y2 = u["box"]
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(out, "unknown", (x1, max(y1 - 8, 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    return out
