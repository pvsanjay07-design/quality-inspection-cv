#!/usr/bin/env python3
"""
Synthetic Dataset Generator - DecodeLabs Project 2
10 GOOD + 10 DEFECTIVE gear images.
Defects use inward notches and missing teeth — both produce 
convexityDefects depth > 25px threshold (verified working).
"""
import cv2, numpy as np, os, math


def draw_gear_with_teeth(canvas, cx, cy, outer_r, inner_r,
                          num_teeth, tooth_h, color, missing_teeth=None):
    points = []
    step = (2*math.pi) / (num_teeth*2)
    for i in range(num_teeth*2):
        angle = i * step
        tooth_idx = i // 2
        if i % 2 == 0:
            r = outer_r + tooth_h
            if missing_teeth and tooth_idx in missing_teeth:
                r = outer_r - tooth_h * 2.5
        else:
            r = outer_r
        points.append([int(cx + r*math.cos(angle)),
                       int(cy + r*math.sin(angle))])
    cv2.fillPoly(canvas, [np.array(points, dtype=np.int32)], color)
    cv2.circle(canvas, (cx, cy), inner_r, (45, 45, 45), -1)


def cut_inward_notch(canvas, cx, cy, angle_deg, outer_r, notch_depth,
                     half_angle_rad=0.13, bg=(55,55,55)):
    """Cuts a triangular notch INTO the gear boundary — creates detectable convexity defect."""
    a = math.radians(angle_deg)
    p1 = [int(cx + (outer_r+5)*math.cos(a-half_angle_rad)),
          int(cy + (outer_r+5)*math.sin(a-half_angle_rad))]
    p2 = [int(cx + (outer_r+5)*math.cos(a+half_angle_rad)),
          int(cy + (outer_r+5)*math.sin(a+half_angle_rad))]
    p3 = [int(cx + (outer_r-notch_depth)*math.cos(a)),
          int(cy + (outer_r-notch_depth)*math.sin(a))]
    cv2.fillPoly(canvas, [np.array([p1,p2,p3], dtype=np.int32)], bg)


def generate_dataset(output_dir='dataset'):
    good_dir = os.path.join(output_dir, 'good')
    bad_dir  = os.path.join(output_dir, 'defective')
    os.makedirs(good_dir, exist_ok=True)
    os.makedirs(bad_dir,  exist_ok=True)
    size = 400; cx, cy = 200, 200

    # ---- 10 GOOD GEARS (no defects) ----
    for i in range(10):
        canvas = np.full((size,size,3), 55, dtype=np.uint8)
        noise  = np.random.randint(-6, 6, canvas.shape, dtype=np.int16)
        r = 135 + i%4
        draw_gear_with_teeth(canvas, cx, cy, outer_r=r, inner_r=38,
                             num_teeth=20, tooth_h=18,
                             color=(193+i%12, 193+i%10, 200+i%8))
        canvas = np.clip(canvas.astype(np.int16)+noise, 0, 255).astype(np.uint8)
        cv2.imwrite(os.path.join(good_dir, f'good_gear_{i+1:02d}.jpg'), canvas)
        print(f"Created: good_gear_{i+1:02d}.jpg")

    # ---- 10 DEFECTIVE GEARS ----
    defects_config = [
        # Missing teeth only
        {'missing_teeth': [3],        'notches': []},
        {'missing_teeth': [7, 8],     'notches': []},
        {'missing_teeth': [1],        'notches': []},
        {'missing_teeth': [5, 6],     'notches': []},
        {'missing_teeth': [10, 11],   'notches': []},
        # Inward notch defects (surface crack simulation)
        {'missing_teeth': None,       'notches': [(45,  32), (135, 30)]},
        {'missing_teeth': None,       'notches': [(90,  35)]},
        {'missing_teeth': None,       'notches': [(200, 28), (270, 31)]},
        # Combined
        {'missing_teeth': [2],        'notches': [(60, 28)]},
        {'missing_teeth': [9,10,11],  'notches': []},
    ]

    for i, cfg in enumerate(defects_config):
        canvas = np.full((size,size,3), 55, dtype=np.uint8)
        noise  = np.random.randint(-6, 6, canvas.shape, dtype=np.int16)
        r = 135 + i%4
        draw_gear_with_teeth(canvas, cx, cy, outer_r=r, inner_r=38,
                             num_teeth=20, tooth_h=18,
                             color=(190+i%10, 190+i%8, 196+i%6),
                             missing_teeth=cfg['missing_teeth'])
        # Cut inward notches AFTER drawing gear
        for (angle_deg, depth) in cfg['notches']:
            cut_inward_notch(canvas, cx, cy, angle_deg, r, depth)
        canvas = np.clip(canvas.astype(np.int16)+noise, 0, 255).astype(np.uint8)
        cv2.imwrite(os.path.join(bad_dir, f'defective_gear_{i+1:02d}.jpg'), canvas)
        print(f"Created: defective_gear_{i+1:02d}.jpg")

    print(f"\nDataset: 10 good + 10 defective in '{output_dir}/'")

if __name__ == '__main__':
    generate_dataset()
