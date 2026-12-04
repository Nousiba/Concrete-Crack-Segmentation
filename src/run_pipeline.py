import argparse
import cv2
from src.pipeline import run_pipeline


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image",
        required=True,
        help="Path to input image"
    )

    parser.add_argument(
        "--pipeline",
        choices=["A", "B", "C"],
        default="A"
    )

    parser.add_argument(
        "--output",
        default="crack_mask.png"
    )

    args = parser.parse_args()

    image = cv2.imread(args.image)

    if image is None:
        raise FileNotFoundError(args.image)

    image = cv2.cvtColor(
        image, cv2.COLOR_BGR2RGB
    )

    mask = run_pipeline(
        image, args.pipeline
    )

    cv2.imwrite(args.output, mask)

    print("Pipeline:", args.pipeline)
    print("Saved result:", args.output)


if __name__ == "__main__":
    main()
