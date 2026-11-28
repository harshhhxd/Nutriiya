"""Run the full pipeline (detect -> portion -> nutrition) on image files.

Usage:  python predict_local.py sample_images/images.jpg [more images...]
Saves annotated images and JSON to outputs/.
"""
import glob, json, os, sys
import cv2
from meal_pipeline import MealAnalyzer, annotate

MODEL_PATH = os.getenv("MODEL_PATH", "best.pt")


def main(paths):
    files = []
    for p in paths:
        files.extend(glob.glob(p))
    if not files:
        sys.exit("No images found. Usage: python predict_local.py <image> [...]")
    os.makedirs("outputs", exist_ok=True)
    analyzer = MealAnalyzer(MODEL_PATH)
    for f in files:
        img = cv2.imread(f)
        if img is None:
            print(f"Skipping {f}: cannot read image")
            continue
        result = analyzer.analyze(img)
        base = os.path.splitext(os.path.basename(f))[0]
        cv2.imwrite(f"outputs/pred_{base}.jpg", annotate(img, result))
        json.dump(result, open(f"outputs/{base}.json", "w"), indent=2)
        print(f"\n=== {f} ===")
        print(json.dumps({k: result[k] for k in ("meal_items", "unrecognized_items", "total_nutrition", "message")}, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
