"""Package an annotated slow-motion review and original-rate, dual-camera MP4s."""
import csv
import json
from pathlib import Path
from subprocess import Popen, PIPE, run

import imageio_ffmpeg as ff
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RAW = ROOT / 'outputs/first_exit_8700_20261226'
FILM = RAW / 'film'
VID = ROOT / json.loads((RAW/'run.json').read_text())['checkpoint']
DEST = VID.parent / 'videos/model_8700_8s'
DEST.mkdir(parents=True,exist_ok=True)
FF = ff.get_ffmpeg_exe()
ENC = ['-c:v','libx264','-pix_fmt','yuv420p','-preset','veryfast','-crf','15',
       '-threads','5','-movflags','+faststart','-an']
CMD = [FF,'-hide_banner','-nostdin','-loglevel','error','-y','-filter_threads','2']
TITLES = {
 'T0044':'왼쪽으로 캔을 옮기고 주변 배치를 보존',
 'T0005':'컵을 앞쪽으로 당긴 뒤 오른쪽으로 이동',
 'T0168':'캔을 들어 올려 오른쪽으로 이동',
 'T0620':'오른쪽 길이 열려 있어도 상자를 왼쪽으로 이동',
 'T0215':'주변 물체를 밀며 머그를 왼쪽으로 이동',
 'T0224':'손이 선반 아래로 내려가며 접촉 실패',
}
ROUTES = {'both':'양쪽', 'left':'왼쪽', 'right':'오른쪽'}
DIFF = {'easy':'쉬움','medium':'중간','hard':'어려움'}
with (HERE/'results_8700/per_scene.csv').open() as f:
    data = {r['scene_id']: r for r in csv.DictReader(f)}
with np.load(RAW/'round1/batch_0000.npz') as raw:
    ids = list(raw['scene_id'])
    pads = raw['pads']
    positions = raw['centers']
    initial = raw['initial']
    active = raw['active']
    done = raw['done']

def font(px,style='Medium'):
    return ImageFont.truetype(f'/usr/share/fonts/opentype/noto/NotoSansCJK-{style}.ttc',px,index=1)

bold=font(38,'Bold')
normal=font(26)
small=font(23)
mono=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf',28)
pale='#bacbda'
white='#f6fafc'
teal='#64e2c2'
gold='#ffd387'
bg='#101f30'

def encode(path, count, dest):
    run(CMD+['-framerate','50','-start_number','1','-i',str(path/'%03d.jpg'),
            '-frames:v',str(count),*ENC,str(dest)],check=True)
    assert ff.count_frames_and_secs(str(dest))[0]==count

def review():
    records=[]
    full=DEST/'00_review.mp4'
    proc=Popen(CMD+['-f','rawvideo','-pix_fmt','rgb24','-s','1920x744','-framerate','25','-i','pipe:0',
                    *ENC,str(full)],stdin=PIPE)
    count=0
    for order,key in enumerate((FILM/'selection.txt').read_text().split(),1):
        row=data[key]
        folder=FILM/('wide' if key=='T0224' else 'views')/key
        meta=json.loads((folder/'match.json').read_text())
        n=meta['cutoff']
        end=meta['frames']
        assert n<=end and meta['cutoff_error_mm']<.35
        j=ids.index(key)
        assert not done[:n-1,j].any()
        good=bool(meta['success'])
        seq=range(1,(end if key=='T0620' else n)+1) if good else range(2,n+1,2)
        xy=positions[:end,j,2:,:2]-initial[None,j,2:,:2]
        peak=np.maximum.accumulate(np.linalg.norm(xy[:,active[j,2:]],axis=-1).max(1)*1000)
        if good:
            assert abs(float(row['neighbor_max_peak_mm'])-peak[n-1])<.001
        base=Image.new('RGB',(1920,744),bg)
        d=ImageDraw.Draw(base)
        d.text((35,49),f'{order:02} / 06',font=mono,fill=teal,anchor='lm')
        d.text((202,47),TITLES[key],font=bold,fill=white,anchor='lm')
        d.text((1880,48),f"{key}     {DIFF[row['difficulty']]}    ·    물체 {row['object_count']}개    ·    초기 경로 {ROUTES[row['available_exits']]}",
                font=normal,fill=pale,anchor='rm')
        d.text((36,692), '0.25×' if good else '1.00×',font=mono,fill=teal,anchor='lm')
        d.text((402,692),'접촉 패드',font=small,fill=pale,anchor='lm')
        d.text((686,692),'주변 물체 최대 변위',font=small,fill=pale,anchor='lm')
        dest=DEST/f'{order:02}_{key}.mp4'
        record=dict(scene=key,video=dest.name,review_start_s=count/25,description=TITLES[key],
                    original_fps=50,first_exit_s=row['first_exit_s'],success=int(good),
                    cutoff_error_mm=meta['cutoff_error_mm'],extended_error_mm=meta['max_error_mm'],
                    compared_s=n/50,original_s=end/50,termination=meta['last_term'],
                    neighbor_max_mm_at_cutoff=float(peak[n-1]),pads_at_cutoff=int(pads[n-1,j]))
        records.append(record)
        for k in seq:
            im=base.copy()
            with Image.open(folder/f'{k:03d}.jpg') as pair:
                im.paste(pair,(0,96))
            d=ImageDraw.Draw(im)
            d.line((959,96,959,635),fill=bg,width=2)
            d.rectangle((0,636,1919,639),fill='#344a60')
            d.rectangle((0,636,int(1919*k/seq[-1]),639),fill=teal)
            d.text((206,692),f'{k/50:.2f} s',font=mono,fill=white,anchor='lm')
            d.text((555,692),str(pads[k-1,j]),font=mono,fill=white,anchor='lm')
            d.text((950,692),f'{peak[k-1]:.1f} mm',font=mono,fill=white,anchor='lm')
            note='최초 완전 이탈' if good and k==n else '8초 종료  ·  미이탈' if k==n else ''
            if k>n:
                note='이탈 후 0.08초  ·  낙하 또는 기울기 초과' if k==end else '이탈 직후'
            d.text((1882,690),note,font=normal,fill=teal if k==n and good else gold,anchor='rm')
            repeat=(2 if good else 1)+(14 if k==seq[0] else 0)+(23 if k==n or k==seq[-1] else 0)
            buf=im.tobytes()
            for _ in range(repeat):
                proc.stdin.write(buf)
            count+=repeat
        print('Review',record,flush=True)
    proc.stdin.close()
    assert proc.wait()==0 and ff.count_frames_and_secs(str(full))[0]==count
    print('Review ready',count,count/25,flush=True)
    for r in records:
        key=r['scene']
        folder=FILM/('wide' if key=='T0224' else 'views')/key
        encode(folder,round(r['original_s']*50),DEST/r['video'])
        print('Verified',r['video'],flush=True)
    with (DEST/'clips.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=records[0])
        w.writeheader()
        w.writerows(records)

if __name__=="__main__":
    review()
