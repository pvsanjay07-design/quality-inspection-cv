#!/usr/bin/env python3
"""
Automated Quality Inspection System - DecodeLabs Project 2
IPO Architecture: Input(preprocess) -> Process(contours) -> Output(PASS/FAIL)
Key insight: Good gear tooth valleys = ~16px depth. Missing teeth = 43-53px depth.
Threshold of 25px cleanly separates PASS from FAIL.
"""
import cv2, numpy as np, os, json, datetime

GAUSSIAN_KERNEL   = (5, 5)
THRESHOLD_VALUE   = 80
MIN_CONTOUR_AREA  = 1000
DEFECT_THRESHOLD  = 25.0   # px — normal teeth ~16px, defects ~43-53px


class NpEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer): return int(obj)
        if isinstance(obj, np.floating): return float(obj)
        if isinstance(obj, np.ndarray): return obj.tolist()
        return super().default(obj)


class GearInspector:
    def __init__(self, defect_threshold=DEFECT_THRESHOLD,
                 save_output=True, output_dir='output'):
        self.defect_threshold = defect_threshold
        self.save_output = save_output
        self.output_dir  = output_dir
        self.results     = []
        os.makedirs(output_dir, exist_ok=True)

    # PHASE 1 — INPUT: Isolate signal from noise (PDF page 7)
    def preprocess(self, image):
        gray    = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)            # Flatten
        blurred = cv2.GaussianBlur(gray, GAUSSIAN_KERNEL, 0)         # Smooth
        _, thresh = cv2.threshold(blurred, THRESHOLD_VALUE,          # Binarize
                                  255, cv2.THRESH_BINARY)
        return thresh, blurred, gray

    # PHASE 2 — PROCESS: Topological analysis (PDF pages 9-13)
    def find_main_contour(self, thresh):
        contours, _ = cv2.findContours(thresh,
                                       cv2.RETR_EXTERNAL,            # outermost only
                                       cv2.CHAIN_APPROX_SIMPLE)
        valid = [c for c in contours if cv2.contourArea(c) > MIN_CONTOUR_AREA]
        return max(valid, key=cv2.contourArea) if valid else None

    def compute_convex_hull(self, contour):
        hull_idx = cv2.convexHull(contour, returnPoints=False)        # for defects
        hull_pts = cv2.convexHull(contour, returnPoints=True)         # for drawing
        return hull_idx, hull_pts

    def compute_solidity(self, contour, hull_pts):
        a = cv2.contourArea(contour)
        h = cv2.contourArea(hull_pts)
        return a / h if h > 0 else 1.0

    def detect_defects(self, contour, hull_idx):
        if len(contour) < 4:
            return []
        try:
            raw = cv2.convexityDefects(contour, hull_idx)
        except cv2.error:
            return []
        if raw is None:
            return []
        result = []
        for d in raw:
            s, e, f, d_raw = d[0]
            depth = float(d_raw) / 256.0  # CRITICAL: divide by 256 (PDF page 13)
            result.append({
                'start_point':    tuple(int(x) for x in contour[s][0]),
                'end_point':      tuple(int(x) for x in contour[e][0]),
                'farthest_point': tuple(int(x) for x in contour[f][0]),
                'depth_px':       depth
            })
        return result

    # PHASE 3 — OUTPUT: Tolerance gate (PDF page 14)
    def evaluate_tolerance_gate(self, defects):
        severe = [d for d in defects if d['depth_px'] > self.defect_threshold]
        verdict = 'FAIL' if severe else 'PASS'
        return verdict, severe

    def visualize(self, image, contour, hull_pts, severe, verdict, solidity, filename=''):
        out = image.copy()
        h, w = out.shape[:2]
        if contour is not None:
            cv2.drawContours(out, [contour],  -1, (0, 255, 0), 2)
        if hull_pts is not None:
            cv2.drawContours(out, [hull_pts], -1, (255, 100, 0), 1)
        for d in severe:
            fx, fy = d['farthest_point']
            depth  = d['depth_px']
            cv2.circle(out, (fx, fy), 7, (0, 0, 255), -1)
            box = max(22, int(depth * 1.8))
            tl  = (max(0,fx-box), max(0,fy-box))
            br  = (min(w,fx+box), min(h,fy+box))
            cv2.rectangle(out, tl, br, (0, 0, 255), 2)
            cv2.putText(out, f"{depth:.1f}px", (tl[0], tl[1]-6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,0,255), 1)
        color = (0,0,255) if verdict=='FAIL' else (0,200,0)
        text  = (f"[ FAIL: STRUCTURAL DEFECT ] defects:{len(severe)} sol:{solidity:.3f}"
                 if verdict=='FAIL' else f"[ PASS: PART OK ] sol:{solidity:.3f}")
        cv2.rectangle(out, (0,0),(w,40),(20,20,20),-1)
        cv2.putText(out, text, (8,27), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
        pid = os.path.splitext(os.path.basename(filename))[0]
        cv2.putText(out, pid, (w-170,27), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200,200,200), 1)
        return out

    def inspect(self, image_path):
        image = cv2.imread(image_path)
        if image is None:
            return {'error': f'Cannot read: {image_path}', 'verdict': 'ERROR'}
        fname = os.path.basename(image_path)
        thresh, blurred, gray = self.preprocess(image)
        contour = self.find_main_contour(thresh)
        if contour is None:
            return {'filename': fname, 'verdict': 'ERROR', 'defect_count': 0, 'defects': []}
        hull_idx, hull_pts = self.compute_convex_hull(contour)
        solidity = self.compute_solidity(contour, hull_pts)
        defects  = self.detect_defects(contour, hull_idx)
        verdict, severe = self.evaluate_tolerance_gate(defects)
        annotated = self.visualize(image, contour, hull_pts, severe, verdict, solidity, fname)
        out_path = None
        if self.save_output:
            out_path = os.path.join(self.output_dir,
                                    f"result_{os.path.splitext(fname)[0]}.jpg")
            cv2.imwrite(out_path, annotated)
        result = {
            'filename': fname, 'verdict': verdict,
            'solidity': round(solidity, 4),
            'defect_count': len(severe),
            'defects': [{'farthest_point': list(d['farthest_point']),
                          'depth_px': round(d['depth_px'], 2)} for d in severe],
            'contour_area': round(float(cv2.contourArea(contour)), 1),
            'annotated_path': out_path
        }
        self.results.append(result)
        return result

    def inspect_batch(self, folder_path):
        exts  = ('.jpg','.jpeg','.png','.bmp','.tiff')
        files = [f for f in sorted(os.listdir(folder_path)) if f.lower().endswith(exts)]
        if not files:
            print(f"No images in: {folder_path}"); return []
        print(f"\n{'='*62}")
        print(f"  DECODELABS QUALITY INSPECTION — {len(files)} images")
        print(f"  Folder: {folder_path}")
        print(f"{'='*62}")
        print(f"  {'File':<32} {'Verdict':<8} {'Solidity':<10} {'Defects'}")
        print(f"  {'-'*55}")
        results = []
        for fname in files:
            r = self.inspect(os.path.join(folder_path, fname))
            results.append(r)
            v = r.get('verdict','?'); s = r.get('solidity',0); n = r.get('defect_count',0)
            m = '✓' if v=='PASS' else '✗'
            print(f"  {m} {fname:<30} {v:<8} {s:<10.4f} {n}")
        total  = len(results)
        passed = sum(1 for r in results if r['verdict']=='PASS')
        failed = total - passed
        acc    = passed/total*100 if total else 0
        print(f"\n{'='*62}")
        print(f"  SUMMARY  Total:{total}  PASS:{passed}  FAIL:{failed}  Accuracy:{acc:.1f}%")
        print(f"{'='*62}\n")
        report = {'timestamp': datetime.datetime.now().isoformat(),
                  'total': total, 'passed': passed, 'failed': failed,
                  'accuracy': round(acc,2), 'threshold': self.defect_threshold,
                  'results': results}
        rp = os.path.join(self.output_dir, 'inspection_report.json')
        with open(rp,'w') as f:
            json.dump(report, f, indent=2, cls=NpEncoder)
        print(f"  Report saved: {rp}")
        return results


class LiveInspector:
    def __init__(self, source=0, defect_threshold=DEFECT_THRESHOLD):
        self.inspector = GearInspector(defect_threshold=defect_threshold, save_output=False)
        self.source = source

    def run(self):
        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            print(f"Cannot open: {self.source}"); return
        print("Live inspection. Q=quit, S=save")
        fc=pc=fc2=0
        while True:
            ret, frame = cap.read()
            if not ret: break
            fc += 1
            thresh,_,_ = self.inspector.preprocess(frame)
            c = self.inspector.find_main_contour(thresh)
            if c is not None:
                hi,hp = self.inspector.compute_convex_hull(c)
                sol   = self.inspector.compute_solidity(c, hp)
                defs  = self.inspector.detect_defects(c, hi)
                v, sv = self.inspector.evaluate_tolerance_gate(defs)
                ann   = self.inspector.visualize(frame,c,hp,sv,v,sol,f"f{fc}")
            else:
                ann = frame.copy(); v='NO PART'
                cv2.putText(ann,"NO PART",(10,30),cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,165,255),2)
            if v=='PASS': pc+=1
            elif v=='FAIL': fc2+=1
            cv2.putText(ann,f"Frames:{fc} PASS:{pc} FAIL:{fc2}",
                        (10,ann.shape[0]-10),cv2.FONT_HERSHEY_SIMPLEX,0.45,(200,200,200),1)
            cv2.imshow('DecodeLabs Quality Inspection',ann)
            k=cv2.waitKey(1)&0xFF
            if k==ord('q'): break
            elif k==ord('s'):
                n=f"saved_{fc}.jpg"; cv2.imwrite(n,ann); print(f"Saved:{n}")
        cap.release(); cv2.destroyAllWindows()
