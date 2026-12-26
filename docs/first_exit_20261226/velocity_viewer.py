"""Build an offline inspection page for measured UR5e velocities in individual successful attempts."""
import base64
import json
from pathlib import Path

import numpy as np


def write_viewer(path, scenes):
    records = []
    for scene in scenes:
        a = np.ascontiguousarray(scene['samples'], dtype='<f4')
        if a.ndim != 2 or a.shape[1] != 12 or not len(a) or not np.isfinite(a).all():
            raise ValueError(f"Invalid velocity data in {scene['sid']}")
        c = scene['contact']
        if c is not None and not 0 <= int(c) < len(a):
            raise ValueError(f"Invalid contact frame in {scene['sid']}")
        records.append(dict(sid=str(scene['sid']), blocker=str(scene['blocker']), side=str(scene['side']),
                            difficulty=str(scene['difficulty']), start=int(scene['start_step']),
                            contact=None if c is None else int(c),
                            data=base64.b64encode(a.tobytes()).decode('ascii')))
    if not records:
        raise ValueError("No trajectories")
    payload = json.dumps(records, ensure_ascii=False, separators=(',', ':')).replace('<', r'\u003c')
    Path(path).write_text(PAGE.replace('__RECORDS__', payload), encoding='utf-8')


PAGE = r"""<!doctype html>
<html lang="ko">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>UR5e 관절과 손목 속도 · Base 8,700</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#f6f8fa;color:#163248;font:14px/1.45 Pretendard,"Noto Sans CJK KR",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1410px;margin:auto;padding:22px 3.3%}
header,.row,nav,.legend,.trace{display:flex;flex-wrap:wrap;align-items:center;gap:9px}
header,.row{justify-content:space-between}
header{padding-bottom:14px;border-bottom:1px solid #cbd7df}
h1,h2,p{margin:0}h1{font-size:23px;letter-spacing:-.6px}h2{font-size:16px}
small,.muted,footer{color:#536b7c;font-size:13px}
button,select{font:inherit;color:inherit;background:white;border:1px solid #b6c6d0;border-radius:6px;padding:6px 10px;cursor:pointer}
button:enabled:hover,select:hover{background:#e7f3fa}
button:disabled{opacity:.45;cursor:default}
#info{padding:13px 0}
#grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}
section{background:white;border:1px solid #dbe3e8;border-radius:10px;padding:12px 15px 7px}
.legend{gap:5px 16px;font-size:13px;min-height:32px}
.trace{gap:5px}.trace b{display:inline-block;min-width:45px;text-align:right}
.trace i{display:inline-block;width:15px;border-bottom:3px solid}
svg{display:block;width:100%;overflow:visible;cursor:crosshair;touch-action:pan-y}
svg text{font:12px sans-serif;fill:#536b7c}
.track{padding:12px 0;display:flex;align-items:center;flex-wrap:wrap;gap:10px}
input[type=range]{min-width:120px;flex:1;accent-color:#1e536f;cursor:pointer}
#stamp{font-weight:700;color:#1e536f;min-width:65px;text-align:right}
#touch{color:#006451;border-color:#9acfc4}#exit{color:#973d18;border-color:#edc6ae}
#details{font-weight:600}
footer{line-height:1.7;word-break:keep-all}
@media(max-width:900px){#grid{grid-template-columns:1fr}main{padding:15px 3%}section{padding:10px}h1{font-size:20px}}
</style>
<main>
<header>
<div><small>BASE 8,700 &nbsp; / &nbsp; 단일 8초 재생 &nbsp; / &nbsp; 50 Hz</small>
<h1>UR5e 관절과 손목 속도</h1></div>
<nav aria-label="배치 선택"><span id="count" class="muted"></span>
<button id="prev">이전</button><select id="scene" aria-label="배치 ID"></select><button id="next">다음</button></nav>
</header>
<div class="row" id="info"><span id="details"></span><span id="period" class="muted"></span></div>
<div id="grid"></div>
<div class="track">
<button id="first">첫 표본</button><button id="touch"></button><button id="exit"></button>
<input type="range" id="time" min="0" step="1" aria-label="동작 시간">
<output for="time" id="stamp"></output>
</div>
<footer>가로축은 최초 완전 이탈로 이어진 동작을 시작한 뒤의 시간(s)이다. 첫 표본은 시작 20 ms 뒤다. 녹색 점선은 Blocker에 처음 닿은 촉각 패드가 검출된 시점이고, 주황색 선은 Blocker의 평면 투영과 Access region의 겹침 면적이 처음 0이 된 시점이다.<br>
손목 속도는 로봇 베이스 좌표계에서 본 wrist_3_link 원점의 값이다. 크기는 세 축의 유클리드 노름이다. 회색 세로선과 범례 수치는 네 그래프에서 같은 시각을 가리킨다.</footer>
</main>
<script>
const rows=__RECORDS__;
const $=id=>document.getElementById(id), pick=$("scene"), slider=$("time");
const names=[["Pan","Lift","Elbow"],["Wrist 1","Wrist 2","Wrist 3"],["X","Y","Z","크기"],["X","Y","Z","크기"]];
const colors=["#1766be","#b35219","#7e45b1","#132e42"];
const sections=["숄더 · 엘보 관절 속도","손목 관절 속도","손목 선속도","손목 각속도"];
const sec=i=>((i+1)/50).toFixed(2);
const side={left:"왼쪽",right:"오른쪽",front:"앞쪽",corner:"모서리"};
const difficulty={easy:"쉬움",medium:"보통",hard:"어려움"};
let row,values,n,panels=[];
pick.innerHTML=rows.map((r,i)=>'<option value="'+i+'">'+r.sid+'</option>').join('');
$("grid").innerHTML=sections.map((name,k)=>'<section><div class="row"><h2>'+name+'</h2><span class="muted">'+(k===2?'m/s':'rad/s')+'</span></div><div class="legend">'+names[k].map((label,j)=>'<span class="trace"><i style="border-color:'+colors[j]+'"></i>'+label+' <b id="v'+k+j+'"></b></span>').join('')+'</div><svg id="g'+k+'" role="img" aria-label="'+name+'"></svg></section>').join('');
function draw(){
 panels=names.map((labels,k)=>{
  const svg=$("g"+k),w=svg.clientWidth,h=Math.round(Math.min(240,Math.max(176,w*.32))),left=42,right=w-17,top=12,bottom=h-28;
  svg.setAttribute("height",h);
  const tracks=values[k],max=Math.max(...tracks.flat().map(Math.abs)),base=[3.14,6.28,0,0][k];
  const limit=base&&max<=base*1.05?base:Math.max(.5,Math.ceil(max*2)/2);
  const x=i=>left+(right-left)*(i+1)/n,y=a=>(top+bottom)/2-a*(bottom-top)/2/(limit*1.08);
  const line=(x1,y1,x2,y2,color,d='')=>'<line x1="'+x1+'" y1="'+y1+'" x2="'+x2+'" y2="'+y2+'" stroke="'+color+'" '+d+'/>';
  const text=(a,b,s,anchor)=>'<text x="'+a+'" y="'+b+'" text-anchor="'+anchor+'">'+s+'</text>';
  let s='';
  if(row.contact!==null)s+='<rect x="'+x(row.contact)+'" y="'+top+'" width="'+(right-x(row.contact))+'" height="'+(bottom-top)+'" fill="#f0f8f6"/>';
  for(const f of [-1,-.5,0,.5,1]){
   const a=limit*f;
   s+=line(left,y(a),right,y(a),a===0?'#afbec6':'#dfe7eb')+text(left-6,y(a)+4,+a.toFixed(2),'end');
  }
  const steps=w>430?5:3;
  for(let t=0;t<=steps;t++)s+=text(left+(right-left)*t/steps,bottom+19,(n*t/50/steps).toFixed(2),'middle');
  if(row.contact!==null)s+=line(x(row.contact),top,x(row.contact),bottom,'#007865','stroke-width="1.6" stroke-dasharray="5 3"');
  s+=line(right,top,right,bottom,'#ba511e','stroke-width="1.7"');
  tracks.forEach((track,j)=>{
   s+='<polyline fill="none" stroke="'+colors[j]+'" stroke-width="'+(j===3?2.3:1.7)+'" stroke-linejoin="round" points="'+track.map((a,i)=>x(i)+','+y(a)).join(' ')+'"/>';
  });
  svg.innerHTML=s+line(0,top,0,bottom,'#5b7180','class="cursor" stroke-dasharray="2 2"')+tracks.map((_,j)=>'<circle r="3.3" fill="'+colors[j]+'" stroke="white"/>').join('');
  svg.onpointermove=svg.onpointerdown=e=>{
   if(e.pointerType==='touch'&&!e.buttons)return;
   inspect(Math.round((e.clientX-svg.getBoundingClientRect().left-left)*n/(right-left))-1);
  };
  return {x,y,cursor:svg.querySelector('.cursor'),dots:svg.querySelectorAll('circle')};
 });
 inspect(+slider.value);
}
function inspect(i){
 i=Math.max(0,Math.min(i,n-1));slider.value=i;$("stamp").textContent=sec(i)+' s';
 panels.forEach((p,k)=>{
  p.cursor.setAttribute("transform","translate("+p.x(i)+" 0)");
  p.dots.forEach((dot,j)=>{
   const a=values[k][j][i];dot.setAttribute('cx',p.x(i));dot.setAttribute('cy',p.y(a));
   $("v"+k+j).textContent=a.toFixed(2);
  });
 });
}
function load(i){
 i=Math.max(0,Math.min(i,rows.length-1));
 row=rows[i];pick.value=i;$("prev").disabled=i===0;$("next").disabled=i===rows.length-1;
 $("count").textContent=(i+1).toLocaleString()+' / '+rows.length.toLocaleString();
 const a=new Float32Array(Uint8Array.from(atob(row.data),c=>c.charCodeAt(0)).buffer);
 n=a.length/12;
 values=names.map((labels,k)=>labels.map((_,j)=>Array.from({length:n},(_,t)=>{
   const b=t*12+k*3;return j===3?Math.hypot(a[b],a[b+1],a[b+2]):a[b+j];
 })));
 $("details").textContent=[row.sid,row.blocker,difficulty[row.difficulty]||row.difficulty,(side[row.side]||row.side)+' 이탈'].join('   ·   ');
 $("period").textContent='8초 내 동작 구간  '+sec(row.start-2)+' – '+sec(row.start+n-2)+' s';
 $("touch").textContent=row.contact===null?'접촉 미검출':'첫 접촉  '+sec(row.contact)+' s';
 $("touch").disabled=row.contact===null;$("exit").textContent='완전 이탈  '+sec(n-1)+' s';
 slider.max=n-1;slider.value=row.contact??n-1;draw();
}
$("prev").onclick=()=>load(+pick.value-1);$("next").onclick=()=>load(+pick.value+1);
$("first").onclick=()=>inspect(0);$("touch").onclick=()=>inspect(row.contact);$("exit").onclick=()=>inspect(n-1);
slider.oninput=()=>inspect(+slider.value);pick.onchange=()=>load(+pick.value);
window.addEventListener("resize",draw);load(0);
</script></html>
"""
