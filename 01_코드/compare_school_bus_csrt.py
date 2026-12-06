"""Local school-bus CSRT ablation. No GT accuracy claims. Import target_lockon_multimodel.py unchanged."""
import argparse
import csv
import json
import time
from pathlib import Path
from collections import Counter
from project_paths import INPUT_DIR, OUTPUTS_DIR


def release_count(states):
    return sum(s == 'LOST' and (i == 0 or states[i-1] != 'LOST') for i,s in enumerate(states))


def write_csv(path, rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video',type=Path,default=INPUT_DIR/'DV'/'1 (1).mp4')
    p.add_argument('--target',type=Path,default=INPUT_DIR/'ref'/'1 (1)_target.jpg')
    p.add_argument('--weight',type=Path)
    p.add_argument('--out',type=Path,default=OUTPUTS_DIR/'school_csrt_compare')
    p.add_argument('--device',default='0')
    args=p.parse_args()
    import cv2
    import torch
    from ultralytics import YOLO
    import target_lockon_multimodel as lk
    weight=args.weight or Path(lk.MODELS['M1_UAV'])
    for file in [args.video,args.target,weight]:
        if not file.is_file():raise FileNotFoundError(str(file))
    if args.out.exists() and any(args.out.iterdir()):raise FileExistsError('Choose a new --out folder; existing results will not be overwritten.')
    cap=cv2.VideoCapture(str(args.video))
    if not cap.isOpened():raise RuntimeError('Cannot open video')
    fps=cap.get(cv2.CAP_PROP_FPS)
    if fps<=0:raise ValueError('Video FPS unavailable')
    n_expected=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ref=cv2.imread(str(args.target))
    if ref is None:raise RuntimeError('Cannot read target')
    # Check CSRT availability before creating output.
    if str(lk.VISUAL_TRACKER).upper()!='CSRT':raise ValueError('m1_test.VISUAL_TRACKER must be CSRT')
    lk.create_visual_tracker()
    args.out.mkdir(parents=True)
    tracker=args.out/'bytetrack.yaml'
    tracker.write_text('tracker_type: bytetrack\ntrack_high_thresh: 0.3\ntrack_low_thresh: 0.05\nnew_track_thresh: 0.4\ntrack_buffer: 90\nmatch_thresh: 0.8\nfuse_score: True\n')
    class WithoutCSRT(lk.TargetTracker):
        def _init_visual_tracker(self,frame,box):
            self.visual_tracker=None
            return False
    embedder=lk.Embedder(device='cpu' if args.device=='cpu' else 'cuda:'+args.device)
    trackers={'off':WithoutCSRT(embedder,ref,fps),'on':lk.TargetTracker(embedder,ref,fps)}
    def sync():
        if args.device!='cpu':torch.cuda.synchronize(int(args.device))
    # Separate warmup model; measured model starts with fresh ByteTrack state.
    ok,first=cap.read()
    if not ok:raise RuntimeError('Empty video')
    warm=YOLO(str(weight))
    for _ in range(10):warm.predict(first.copy(),imgsz=lk.IMGSZ,conf=lk.CONF,device=args.device,verbose=False)
    # Warm embedder kernels without altering either target tracker.
    for _ in range(5):embedder.reference_embedding(ref)
    sync();del warm
    model=YOLO(str(weight))
    records=[];writers={};frame=first;index=0
    try:
        while True:
            index+=1
            sync();t=time.perf_counter()
            result=model.track(frame,persist=True,tracker=str(tracker.resolve()),imgsz=lk.IMGSZ,conf=lk.CONF,device=args.device,verbose=False)[0]
            sync();shared=time.perf_counter()-t
            # Rotate update order to reduce systematic order effects.
            order=['off','on'] if index%2 else ['on','off']
            outputs={};times={}
            for mode in order:
                sync();t=time.perf_counter()
                outputs[mode]=trackers[mode].update(result,frame,index)
                sync();times[mode]=time.perf_counter()-t
            for mode,tt in trackers.items():
                target=outputs[mode]
                box=target.get('box') if target is not None else None
                coords=list(map(float,box)) if box is not None else [None]*4
                records.append({'frame':index,'mode':mode,'state':tt.state,'internal_locked':bool(tt.locked),
                    'has_output_box':box is not None,'tracker_id':tt.target_id,
                    'x1':coords[0],'y1':coords[1],'x2':coords[2],'y2':coords[3],
                    'shared_yolo_bytetrack_s':shared,'lock_update_s':times[mode]})
                canvas=frame.copy()
                if box is not None:
                    x1,y1,x2,y2=map(lambda x:int(round(x)),box)
                    cv2.rectangle(canvas,(x1,y1),(x2,y2),(0,255,0),2)
                cv2.putText(canvas,f'CSRT {mode.upper()} frame {index} {tt.state}',(16,30),cv2.FONT_HERSHEY_SIMPLEX,.7,(0,0,255),2)
                if mode not in writers:
                    writer=cv2.VideoWriter(str(args.out/(mode+'.mp4')),cv2.VideoWriter_fourcc(*'mp4v'),fps,(canvas.shape[1],canvas.shape[0]))
                    if not writer.isOpened():raise RuntimeError('Cannot create output MP4')
                    writers[mode]=writer
                writers[mode].write(canvas)
            if index%100==0:print(f'{index}/{n_expected}',flush=True)
            ok,frame=cap.read()
            if not ok:break
    finally:
        cap.release()
        for writer in writers.values():writer.release()
        if records:write_csv(args.out/'frames.csv',records)
    summaries=[]
    for mode in ['off','on']:
        rows=[r for r in records if r['mode']==mode]
        states=[r['state'] for r in rows];counts=Counter(states)
        # Initialization frames excluded from diagnostic timing only, not state metrics.
        timed=rows[10:]
        if not timed:raise ValueError('At least 11 frames required for timing')
        seconds=sum(r['shared_yolo_bytetrack_s']+r['lock_update_s'] for r in timed)
        summaries.append({'mode':mode,'frames':len(rows),'first_internal_lock_frame':next((r['frame'] for r in rows if r['internal_locked']),None),
            'LOCKED_frames':counts['LOCKED'],'VISUAL_TRACKING_frames':counts['VISUAL_TRACKING'],
            'PREDICTED_frames':counts['PREDICTED'],'internal_lost_events':release_count(states),
            'output_box_frames':sum(r['has_output_box'] for r in rows),
            'diagnostic_processing_FPS':len(timed)/seconds,'timed_frames':len(timed),
            'FPS_change_pct_vs_off':0.0,'GT_accuracy_available':False})
    summaries[1]['FPS_change_pct_vs_off']=(summaries[1]['diagnostic_processing_FPS']/summaries[0]['diagnostic_processing_FPS']-1)*100
    write_csv(args.out/'summary.csv',summaries)
    config={'video':str(args.video),'target':str(args.target),'weight':str(weight),'fps_video':fps,
        'expected_frames':n_expected,'processed_frames':index,'requested_imgsz':lk.IMGSZ,'conf':lk.CONF,
        'timing':'Single paired pass: shared YOLO+ByteTrack time plus mode-specific update; excludes read/draw/write; first 10 frames excluded. Not standalone repeated deployment FPS.',
        'GT':'No GT. Internal states are NOT correct-target retention; tracker ID changes are NOT standard ID switches.',
        'match_thresh':lk.MATCH_THRESH,'match_margin':lk.MATCH_MARGIN,'confirm_frames':lk.CONFIRM_FRAMES,
        'reid_thresh':lk.REID_THRESH,'reid_margin':lk.REID_MARGIN,'max_lost_seconds':lk.MAX_LOST_SECONDS}
    (args.out/'protocol.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    for row in summaries:print(row)
    if n_expected and index!=n_expected:print('WARNING: processed frame count differs from video metadata; check video completeness.')
    print('DONE:',args.out.resolve(),'Send summary.csv and frames.csv. Do not report internal locked states as GT accuracy.')


if __name__=='__main__':main()
