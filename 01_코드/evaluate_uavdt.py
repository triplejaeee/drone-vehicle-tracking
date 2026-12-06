"""UAVDT pooled-vehicle diagnostic evaluation, NOT official UAVDT benchmark scoring.
GT protocol: valid positive-ID boxes in *_gt_whole.txt, categories 1/2/3.
No occlusion filtering or ignore-region suppression. Report this protocol explicitly.
"""
from pathlib import Path
import argparse
import csv
import json
import time
import configparser
import numpy as np
from project_paths import PROJECT_ROOT as PJ, RUNS_DIR, OUTPUTS_DIR, UAVDT_IMAGES_DIR, UAVDT_GT_DIR
WEIGHTS = {
    'M1': RUNS_DIR/'compare/m1_visdrone/weights/best.pt',
    'M1_UAV': RUNS_DIR/'detect/m1_uav_combined/weights/best.pt',
    'M1_UAV_SONGDO': RUNS_DIR/'finetune/m1_uav_songdo/weights/best.pt',
}


def iou_matrix(a, b):
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.maximum(rb-lt, 0).prod(axis=2)
    aa = np.maximum(a[:, 2:]-a[:, :2], 0).prod(axis=1)
    ba = np.maximum(b[:, 2:]-b[:, :2], 0).prod(axis=1)
    return inter / np.maximum(aa[:, None]+ba[None, :]-inter, 1e-12)


def match_frame(gt, boxes, scores):
    order = np.argsort(-np.asarray(scores), kind='stable')
    boxes = np.asarray(boxes).reshape(-1, 4)[order]
    scores = np.asarray(scores)[order]
    overlaps = iou_matrix(gt, boxes)
    taken = np.zeros(len(gt), dtype=bool)
    tp = np.zeros(len(boxes), dtype=int)
    for j in range(len(boxes)):
        if not len(gt):
            break
        candidate = np.where(taken, -1, overlaps[:, j])
        k = int(candidate.argmax())
        if candidate[k] >= 0.5:
            taken[k] = True
            tp[j] = 1
    return scores, tp


def detection_metrics(scores, tp, n_gt, conf):
    scores = np.asarray(scores, dtype=float)
    tp = np.asarray(tp, dtype=int)
    order = np.argsort(-scores, kind='stable')
    scores, tp = scores[order], tp[order]
    ap = 0.0
    if n_gt and len(tp):
        recall = np.cumsum(tp)/n_gt
        precision = np.cumsum(tp)/np.arange(1, len(tp)+1)
        envelope = np.maximum.accumulate(precision[::-1])[::-1]
        indices = np.searchsorted(recall, np.linspace(0, 1, 101), side='left')
        valid = indices < len(envelope)
        samples = np.zeros(101)
        samples[valid] = envelope[indices[valid]]
        ap = float(samples.mean())
    keep = scores >= conf
    true = int(tp[keep].sum())
    false = int(keep.sum())-true
    return {'AP50_vehicle': ap if n_gt else None,
            'Recall_IoU50': true/n_gt if n_gt else None,
            'Precision_IoU50': true/(true+false) if true+false else 0.0,
            'TP': true, 'FP': false, 'FN': n_gt-true, 'GT_boxes': n_gt}


def read_gt(path):
    result = {}
    with path.open(encoding='utf-8-sig', newline='') as stream:
        for line, row in enumerate(csv.reader(stream), 1):
            if not row:
                continue
            if len(row) != 9:
                raise ValueError(f'{path}:{line}: expected 9 UAVDT fields, got {len(row)}')
            v = [float(x) for x in row]
            frame, identity = int(v[0]), int(v[1])
            x, y, w, h = v[2:6]
            category = int(v[8])
            if category not in (1, 2, 3):
                raise ValueError(f'Unexpected UAVDT category {category} at {path}:{line}')
            if identity <= 0 or w <= 0 or h <= 0:
                continue
            if any(old[0] == identity for old in result.get(frame, [])):
                raise ValueError(f'Duplicate frame/ID at {path}:{line}')
            result.setdefault(frame, []).append((identity, (x, y, x+w, y+h)))
    if not result:
        raise ValueError('No valid GT: '+str(path))
    return result


def save_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def export_gt(root, seq, images, gt, shape, fps):
    dest = root/'gt'/'UAVDT-val'/seq
    (dest/'gt').mkdir(parents=True, exist_ok=True)
    with (dest/'gt/gt.txt').open('w') as stream:
        for frame in range(1, len(images)+1):
            for identity, (x1, y1, x2, y2) in gt.get(frame, []):
                # MOTChallenge class 1 is an adapter slot, not a vehicle taxonomy claim.
                stream.write(f'{frame},{identity},{x1},{y1},{x2-x1},{y2-y1},1,1,1\n')
    cfg = configparser.ConfigParser()
    cfg['Sequence'] = {'name': seq, 'imDir': str(images[0].parent.resolve()),
        'frameRate': str(fps), 'seqLength': str(len(images)),
        'imWidth': str(shape[1]), 'imHeight': str(shape[0]), 'imExt': '.jpg'}
    with (dest/'seqinfo.ini').open('w') as stream:
        cfg.write(stream)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images', type=Path, default=UAVDT_IMAGES_DIR)
    parser.add_argument('--gt', type=Path, default=UAVDT_GT_DIR)
    parser.add_argument('--sequences', nargs='+', default=['M1306'])
    parser.add_argument('--models', nargs='+', choices=list(WEIGHTS), default=['M1_UAV'])
    parser.add_argument('--weight', type=Path, help='Override weight path; requires exactly one model')
    parser.add_argument('--out', type=Path, default=OUTPUTS_DIR/'uavdt_smoke_M1306')
    parser.add_argument('--imgsz', type=int, default=736, help='Effective multiple-of-32 size; training requested 720')
    parser.add_argument('--conf', type=float, default=0.10, help='Recall/ByteTrack operating threshold')
    parser.add_argument('--device', default='0', help='0 or cpu')
    parser.add_argument('--fps', type=int, default=30, help='seqinfo metadata only, not measured FPS')
    args = parser.parse_args()
    if args.weight and len(args.models) != 1:
        parser.error('--weight requires a single --models entry')
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError('Output is not empty. Choose a NEW --out directory: '+str(args.out))
    if not 0.001 <= args.conf <= 1:
        parser.error('--conf must be between 0.001 and 1')
    import cv2
    import torch
    from ultralytics import YOLO
    weights = {m: args.weight or WEIGHTS[m] for m in args.models}
    for name, path in weights.items():
        if not path.is_file():
            raise FileNotFoundError(f'{name} weight not found: {path}. Use --weight for single-model testing.')
    sequence_data = {}
    for seq in args.sequences:
        if seq == 'M0606':
            raise ValueError('M0606 is excluded due to training-source overlap risk.')
        folder = args.images/seq
        images = sorted(folder.glob('img*.jpg'))
        if not images:
            raise FileNotFoundError('No images: '+str(folder))
        for i, path in enumerate(images, 1):
            if path.stem != f'img{i:06d}':
                raise ValueError('Missing/noncontinuous frame: '+str(path))
        gt = read_gt(args.gt/(seq+'_gt_whole.txt'))
        if max(gt) > len(images) or min(gt) < 1:
            raise ValueError('GT/image frame range mismatch: '+seq)
        sequence_data[seq] = (images, gt)
    args.out.mkdir(parents=True)
    (args.out/'seqmap.txt').write_text('name\n'+'\n'.join(args.sequences)+'\n')
    tracker = args.out/'bytetrack.yaml'
    tracker.write_text('tracker_type: bytetrack\ntrack_high_thresh: 0.3\ntrack_low_thresh: 0.05\nnew_track_thresh: 0.4\ntrack_buffer: 90\nmatch_thresh: 0.8\nfuse_score: True\n')
    metadata = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    metadata.update({'weights': {m: str(p) for m,p in weights.items()},
        'protocol': __doc__, 'split_audit': 'UNVERIFIED - diagnostic only',
        'pred_conf_ap': 0.001, 'nms_iou': 0.6, 'max_det': 1000,
        'ultralytics': __import__('ultralytics').__version__, 'torch': torch.__version__})
    (args.out/'protocol.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    rows = []
    for name, weight in weights.items():
        all_scores, all_tp, total_gt = [], [], 0
        track_dest = args.out/'trackers/UAVDT-val'/name/'data'
        track_dest.mkdir(parents=True)
        for seq, (images, gt) in sequence_data.items():
            print(f'\n{name} / {seq}: {len(images)} frames', flush=True)
            # Separate detector and tracker instances. No tracker-filtered detections in AP.
            detector = YOLO(str(weight))
            if len(detector.names) != 1:
                raise ValueError(f'{name}: expected single vehicle class, got {detector.names}')
            scores_seq, tp_seq = [], []
            first = cv2.imread(str(images[0]))
            if first is None:
                raise RuntimeError('Unreadable image: '+str(images[0]))
            export_gt(args.out, seq, images, gt, first.shape, args.fps)
            begin = time.perf_counter()
            for frame, image_path in enumerate(images, 1):
                image = cv2.imread(str(image_path))
                if image is None:
                    raise RuntimeError('Unreadable image: '+str(image_path))
                result = detector.predict(image, imgsz=args.imgsz, conf=0.001, iou=0.6,
                    max_det=1000, device=args.device, verbose=False)[0]
                boxes = result.boxes.xyxy.cpu().numpy()
                scores = result.boxes.conf.cpu().numpy()
                gt_boxes = [box for _, box in gt.get(frame, [])]
                s, t = match_frame(gt_boxes, boxes, scores)
                scores_seq.extend(s.tolist()); tp_seq.extend(t.tolist())
                if frame % 200 == 0:
                    print(f'  detect {frame}/{len(images)}', flush=True)
            del detector
            model = YOLO(str(weight))
            with (track_dest/(seq+'.txt')).open('w') as stream:
                for frame, image_path in enumerate(images, 1):
                    image = cv2.imread(str(image_path))
                    if image is None:
                        raise RuntimeError('Unreadable image: '+str(image_path))
                    result = model.track(image, persist=True, tracker=str(tracker.resolve()),
                        imgsz=args.imgsz, conf=args.conf, iou=0.6, max_det=1000,
                        device=args.device, verbose=False)[0]
                    boxes = result.boxes
                    if boxes.id is not None:
                        for box, identity, score in zip(boxes.xyxy.cpu().numpy(), boxes.id.cpu().numpy(), boxes.conf.cpu().numpy()):
                            x1,y1,x2,y2 = map(float,box)
                            stream.write(f'{frame},{int(identity)},{x1},{y1},{x2-x1},{y2-y1},{float(score)},-1,-1,-1\n')
                    if frame % 200 == 0:
                        print(f'  track {frame}/{len(images)}', flush=True)
            del model
            n_gt = sum(len(v) for v in gt.values())
            rows.append({'model': name, 'sequence': seq,
                         **detection_metrics(scores_seq, tp_seq, n_gt, args.conf)})
            all_scores.extend(scores_seq); all_tp.extend(tp_seq); total_gt += n_gt
            print(f'  completed in {time.perf_counter()-begin:.1f}s (NOT a FPS benchmark)', flush=True)
            save_csv(args.out/'detection_summary.csv', rows)
        rows.append({'model': name, 'sequence': 'ALL_SEQUENCES',
                     **detection_metrics(all_scores, all_tp, total_gt, args.conf)})
        save_csv(args.out/'detection_summary.csv', rows)
    print('\nDONE:', args.out.resolve())
    print('AP/Recall: detection_summary.csv (0-1 scale). HOTA/IDF1/IDSW: run evaluate_uavdt_trackeval.py next.')
    print('Single-class AP50 is mAP50 only over the single merged vehicle class.')


if __name__ == '__main__':
    main()
