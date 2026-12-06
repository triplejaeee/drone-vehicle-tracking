"""Inspect UAVDT image/GT alignment only. Does not certify train/test independence."""
import argparse
from pathlib import Path
import csv
import cv2
from project_paths import UAVDT_IMAGES_DIR, UAVDT_GT_DIR, OUTPUTS_DIR


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images', type=Path, default=UAVDT_IMAGES_DIR)
    parser.add_argument('--gt', type=Path, default=UAVDT_GT_DIR)
    parser.add_argument('--sequence', default='M1306')
    parser.add_argument('--out', type=Path, default=OUTPUTS_DIR/'uavdt_gt_check')
    args = parser.parse_args()
    gt_file = args.gt / (args.sequence + '_gt_whole.txt')
    if not gt_file.is_file():
        raise FileNotFoundError('GT missing: ' + str(gt_file))
    records = {}
    ids = set()
    count = 0
    with gt_file.open(encoding='utf-8-sig', newline='') as stream:
        for line_number, row in enumerate(csv.reader(stream), 1):
            if not row:
                continue
            if len(row) < 6:
                raise ValueError('Invalid GT row: ' + str(line_number))
            values = [float(v) for v in row[:6]]
            frame, identity = int(values[0]), int(values[1])
            x, y, w, h = values[2:]
            if w <= 0 or h <= 0:
                raise ValueError('Non-positive box at row: ' + str(line_number))
            records.setdefault(frame, []).append((identity, x, y, w, h))
            ids.add(identity)
            count += 1
    if not records:
        raise ValueError('GT is empty')
    frames = sorted(records)
    chosen = sorted(set([frames[0], frames[len(frames)//2], frames[-1]]))
    image_dir = args.images / args.sequence
    if not image_dir.is_dir():
        raise FileNotFoundError('Image directory missing: ' + str(image_dir))
    args.out.mkdir(parents=True, exist_ok=True)
    for frame in chosen:
        path = image_dir / ('img%06d.jpg' % frame)
        image = cv2.imread(str(path))
        if image is None:
            raise RuntimeError('Cannot read image: ' + str(path))
        for identity, x, y, w, h in records[frame]:
            p1 = (int(round(x)), int(round(y)))
            p2 = (int(round(x+w)), int(round(y+h)))
            cv2.rectangle(image, p1, p2, (0, 255, 0), 2)
            cv2.putText(image, 'ID %d' % identity, (p1[0], max(14, p1[1]-4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
        cv2.putText(image, '%s frame=%d ALL GT (unfiltered)' % (args.sequence, frame), (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        output = args.out / ('%s_%06d.jpg' % (args.sequence, frame))
        if not cv2.imwrite(str(output), image):
            raise RuntimeError('Cannot write image: ' + str(output))
        print('Saved:', output.resolve())
    print('GT rows:', count, 'Unique IDs:', len(ids), 'Annotated frame range:', frames[0], frames[-1])
    print('This check draws all boxes using columns 1-6 only. It is not a metric evaluation or a split-overlap audit.')


if __name__ == '__main__':
    main()
