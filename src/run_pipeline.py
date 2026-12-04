
    import argparse
import json
from pathlib import Path
import cv2
from .pipeline import run_pipeline

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", help="Path to an RGB or grayscale image")
    parser.add_argument("--pipeline", choices=["A", "B", "C"], default="C")
    parser.add_argument("--config", default="configs/final_config.json")
    parser.add_argument("--output", default="prediction.png")
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    image = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(args.image)
    pred, stages, measurement = run_pipeline(image, args.pipeline, cfg)
    cv2.imwrite(args.output, pred * 255)
    print({"output": args.output, **measurement})
if __name__ == "__main__":
    main()
