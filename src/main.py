#!/usr/bin/env python3
"""
Main entry point for DecodeLabs Project 2:
Automated Quality Inspection (Computer Vision)

Modes:
  1. Generate synthetic dataset + run batch inspection (default)
  2. Run on a custom image folder
  3. Run on a single image
  4. Run live webcam inspection

Usage:
  python main.py                          # Full demo with generated dataset
  python main.py --folder path/to/images  # Custom folder
  python main.py --image path/to/img.jpg  # Single image
  python main.py --live                   # Webcam live feed
  python main.py --live --source 0        # Webcam index
"""

import argparse
import os
import sys
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from inspection_pipeline import GearInspector, LiveInspector
from generate_dataset import generate_dataset


def show_pipeline_stages(image_path, inspector):
    """
    Shows all 5 pipeline stages side-by-side in one window.
    Useful for viva demonstration.
    """
    image = cv2.imread(image_path)
    if image is None:
        return

    # Run pipeline
    thresh, blurred, gray = inspector.preprocess(image)
    contour = inspector.find_main_contour(thresh)

    h, w = image.shape[:2]
    target_w, target_h = 250, 250

    def resize(img):
        return cv2.resize(img, (target_w, target_h))

    def to_bgr(img):
        if len(img.shape) == 2:
            return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        return img

    # Stage images
    stage1 = resize(to_bgr(gray))
    stage2 = resize(to_bgr(blurred))
    stage3 = resize(to_bgr(thresh))

    # Stage 4: Contours drawn
    contour_img = image.copy()
    if contour is not None:
        hull_idx, hull_pts = inspector.compute_convex_hull(contour)
        cv2.drawContours(contour_img, [contour],   -1, (0, 255, 0), 2)
        cv2.drawContours(contour_img, [hull_pts],  -1, (255, 100, 0), 2)
    stage4 = resize(contour_img)

    # Stage 5: Full annotated result
    if contour is not None:
        defects = inspector.detect_defects(contour, hull_idx)
        verdict, severe = inspector.evaluate_tolerance_gate(defects)
        annotated = inspector.visualize(
            image, contour, hull_pts, severe, verdict,
            filename=os.path.basename(image_path)
        )
    else:
        annotated = image.copy()
    stage5 = resize(annotated)

    # Add labels
    labels = ['1. Grayscale', '2. Gaussian Blur',
              '3. Threshold', '4. Contours+Hull', '5. Result']
    stages = [stage1, stage2, stage3, stage4, stage5]
    labeled = []
    for img, lbl in zip(stages, labels):
        labeled_img = img.copy()
        cv2.rectangle(labeled_img, (0, 0), (target_w, 22), (20, 20, 20), -1)
        cv2.putText(labeled_img, lbl, (4, 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 200), 1)
        labeled.append(labeled_img)

    # Concatenate all stages horizontally
    pipeline_display = cv2.hconcat(labeled)
    cv2.imshow('IPO Pipeline Stages', pipeline_display)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(
        description='DecodeLabs Project 2: Automated Quality Inspection'
    )
    parser.add_argument('--folder',    type=str, help='Folder of images to inspect')
    parser.add_argument('--image',     type=str, help='Single image to inspect')
    parser.add_argument('--live',      action='store_true', help='Live webcam mode')
    parser.add_argument('--source',    type=int, default=0, help='Webcam index (default: 0)')
    parser.add_argument('--threshold', type=float, default=15.0,
                        help='Defect depth threshold in pixels (default: 15.0)')
    parser.add_argument('--pipeline',  action='store_true',
                        help='Show pipeline stages for first image')
    args = parser.parse_args()

    inspector = GearInspector(
        defect_threshold=args.threshold,
        save_output=True,
        output_dir='output'
    )

    # ---- LIVE MODE ----
    if args.live:
        print(f"Starting live inspection on source: {args.source}")
        live = LiveInspector(source=args.source, defect_threshold=args.threshold)
        live.run()
        return

    # ---- SINGLE IMAGE ----
    if args.image:
        if not os.path.exists(args.image):
            print(f"Image not found: {args.image}")
            return
        if args.pipeline:
            show_pipeline_stages(args.image, inspector)
        result = inspector.inspect(args.image)
        print(f"\nResult: {result['verdict']}")
        print(f"Defects found: {result['defect_count']}")
        if result.get('annotated_path'):
            print(f"Annotated image saved: {result['annotated_path']}")
            img = cv2.imread(result['annotated_path'])
            if img is not None:
                cv2.imshow('Inspection Result', img)
                cv2.waitKey(0)
                cv2.destroyAllWindows()
        return

    # ---- BATCH FOLDER ----
    if args.folder:
        if not os.path.exists(args.folder):
            print(f"Folder not found: {args.folder}")
            return
        if args.pipeline:
            images = [f for f in os.listdir(args.folder)
                      if f.lower().endswith(('.jpg','.jpeg','.png'))]
            if images:
                show_pipeline_stages(
                    os.path.join(args.folder, images[0]), inspector
                )
        inspector.inspect_batch(args.folder)
        return

    # ---- DEFAULT: Generate dataset + run full demo ----
    print("\nDecodeLabs Project 2 — Automated Quality Inspection")
    print("="*55)
    print("No arguments given. Running full demo:")
    print("  1. Generating synthetic gear dataset (20 images)")
    print("  2. Running inspection on GOOD parts")
    print("  3. Running inspection on DEFECTIVE parts")
    print("  4. Showing pipeline stages for one image")
    print("="*55)

    # Generate synthetic dataset
    dataset_dir = 'dataset'
    if not os.path.exists(os.path.join(dataset_dir, 'good')):
        generate_dataset(dataset_dir)
    else:
        print("Dataset already exists. Skipping generation.")

    # Inspect good parts
    print("\n--- Inspecting GOOD parts ---")
    good_inspector = GearInspector(
        defect_threshold=args.threshold, save_output=True, output_dir='output/good'
    )
    good_inspector.inspect_batch(os.path.join(dataset_dir, 'good'))

    # Inspect defective parts
    print("\n--- Inspecting DEFECTIVE parts ---")
    bad_inspector = GearInspector(
        defect_threshold=args.threshold, save_output=True, output_dir='output/defective'
    )
    bad_inspector.inspect_batch(os.path.join(dataset_dir, 'defective'))

    # Show pipeline stages on one defective image
    defective_images = [
        f for f in os.listdir(os.path.join(dataset_dir, 'defective'))
        if f.lower().endswith(('.jpg','.jpeg','.png'))
    ]
    if defective_images:
        sample_path = os.path.join(
            dataset_dir, 'defective', defective_images[0]
        )
        print(f"\nShowing pipeline stages for: {defective_images[0]}")
        print("Press any key to close the pipeline window...")
        show_pipeline_stages(sample_path, inspector)

    print("\nAll done! Check the 'output/' folder for annotated results.")
    print("Check 'output/good/inspection_report.json' and")
    print("      'output/defective/inspection_report.json' for full reports.")


if __name__ == '__main__':
    main()
