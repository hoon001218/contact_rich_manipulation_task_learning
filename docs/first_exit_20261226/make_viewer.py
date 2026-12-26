"""Build a self-contained viewer of first-exit results using only per_scene.csv."""
import argparse
import csv
import json
import math
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
DIFFICULTY = ("easy", "medium", "hard")
ROUTES = ("left", "right", "both")
EXITS = ("left", "right", "front", "rear", "corner")


def pack(path, reference=None):
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    blockers = sorted({r["blocker"] for r in rows})
    n_rounds = max((int(r["rounds_observed"]) for r in rows), default=0)
    if len({r["scene_id"] for r in rows}) != len(rows) or n_rounds < 1:
        raise ValueError("Expected unique scenes and at least one 8-second window")
    if reference:
        with reference.open(newline="", encoding="utf-8") as f:
            initial = [item for item in csv.DictReader(f) if item["round"] == "1"]
        comparison = {r["scene_id"]: r for r in initial}
        if n_rounds != 1 or len(initial) != len(comparison) or comparison.keys() != {r["scene_id"] for r in rows}:
            raise ValueError("A comparison needs one matching 8-second window per scene")
    data = []
    for r in rows:
        hit = int(r["hit_round"] or 0)
        center = math.ceil(float(r["first_center_exit_s"] or 0) / 8)
        if (r["success"] not in ("0", "1") or bool(int(r["success"])) != bool(hit)
                or hit < 0 or center < 0
                or int(r["rounds_observed"]) != (hit or n_rounds)
                or bool(center) != bool(int(r["center_exited"])) or center > (hit or n_rounds)):
            raise ValueError(f"Incomplete or inconsistent scene {r['scene_id']}")
        data.append([DIFFICULTY.index(r["difficulty"]), blockers.index(r["blocker"]),
                     ROUTES.index(r["available_exits"]), int(r["object_count"]), hit, center,
                     EXITS.index(r["exit_side"]) if hit else -1, int(r["center_reentries"])])
        if reference:
            base = comparison[r["scene_id"]]
            if any(r[key]!=base[key] for key in ("blocker","target","difficulty","available_exits","near_side","object_count")):
                raise ValueError(f"Different layouts for {r['scene_id']}")
            data[-1].extend([int(base["success"]), int(base["center_exited"])])
    labels = [re.sub(r"^ycb_\d+_", "", b).replace("_", " ").title() for b in blockers]
    return json.dumps([n_rounds, labels, data], separators=(",", ":")).replace("<", r"\u003c")


HTML = r"""<!doctype html>
<html lang="ko">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Blocker 최초 완전 이탈 평가 · Base __ITER__회</title>
<style>
:root{--ink:#18334a;--muted:#516579;--teal:#007569;--pale:#bdcedd;--rule:#dae3ea}
*{box-sizing:border-box}
body{margin:0;background:#f3f6f8;color:var(--ink);font:15px/1.55 system-ui,"Noto Sans CJK KR","Malgun Gothic",sans-serif;
     font-variant-numeric:tabular-nums;word-break:keep-all}
main{max-width:1140px;margin:auto;padding:28px 24px}
h1,h2,p{margin:0}
h1{font-size:28px;letter-spacing:-1px}
h2{font-size:18px;letter-spacing:-.5px}
p,small,th,label{font-size:13px;font-weight:500;color:var(--muted)}
label{min-width:0}
strong{color:var(--teal)}
section,form{border:1px solid var(--rule);border-radius:13px;background:white;padding:18px 22px;margin:15px 0}
form{display:grid;grid-template-columns:1fr 1.4fr 1fr 1fr auto;gap:14px;align-items:end}
button,select{border:1px solid #bbcbd6;border-radius:6px;background:white;font:14px system-ui;color:var(--ink);padding:7px;
  cursor:pointer;width:100%;margin-top:4px;height:38px}
button{color:var(--teal);font-weight:600;padding:7px 12px}
select:focus-visible,button:hover,button:focus-visible{outline:2px solid var(--teal)}
.summary,.pair{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
.summary b{display:block;font-size:26px;letter-spacing:-.6px}
.extra{margin:13px -22px -18px;padding:12px 22px;background:#e5f4ef;border-radius:0 0 13px 13px}
.extra h2{font-size:16px}
.extra p{color:var(--ink);font-size:14px;margin-top:3px}
.legend{display:flex;align-items:center;gap:7px}
.legend:before{content:"";width:16px;height:10px;border-radius:2px;background:var(--teal)}
.legend.center:before{background:var(--pale)}
.trend .legend:before{width:22px;height:0;border-top:3px solid var(--teal);background:none}
.trend .legend.center:before{border-top:3px dashed #405ea2}
.trend svg{display:block;width:100%;margin:12px 0;font-size:12px;fill:var(--muted)}
.plot{display:grid;grid-template-columns:auto 1fr auto;gap:12px 15px;align-items:center;margin:18px 0}
.band{background:#edf1f5;border-radius:3px;height:11px}
.band+.band{margin-top:4px}
.band div{height:100%;background:var(--teal);border-radius:3px}
.band+.band div{background:var(--pale)}
.plot span{text-align:right;font-size:13px}
.plot span>*{display:block}
.scroll{overflow:auto}
#grouping{margin:6px 0 0}
#grouping select{width:auto;margin:0 0 0 6px}
#grouping:not([hidden])+.scroll{max-height:480px}
#grouping:not([hidden])+.scroll th{position:sticky;top:0;background:white;box-shadow:0 1px var(--rule)}
table{border-collapse:collapse;font-size:14px;width:100%;margin:8px 0 12px;text-align:right;white-space:nowrap}
td,th{padding:8px 10px;border-bottom:1px solid var(--rule)}
td:first-child,th:first-child{text-align:left;padding-left:0}
th:last-child,td:last-child{padding-right:0}
tr:last-child td{border:0}
tr.extension td{border-top:2px solid var(--teal)}
td strong{font-size:15px}
footer p+p{margin-top:6px}
@media(max-width:750px){
main{padding:14px 12px}section,form{padding:14px}form{grid-template-columns:1fr 1fr;gap:7px}
.extra{margin:12px -14px -14px;padding:10px 14px}
h1{font-size:24px}.summary>div{width:46%}.summary b{font-size:21px}.plot{gap:10px}
}
</style>
<main>
<header>
<p>Base · __CHECKPOINT__ · 균형 배치 v1</p>
<h1>방해 물체의 최초 완전 이탈</h1>
<p>Blocker의 3D 경계 상자(OBB)를 XY 평면에 투영해 Access region과 겹치는 면적이 처음 0이 되는 순간을 성공으로 집계했습니다.</p>
</header>
<form id="filters">
<label>난이도<select></select></label>
<label>방해 물체<select></select></label>
<label>초기 경로<select></select></label>
<label>전체 물체 수<select></select></label>
<button type="button" id="clear">필터 초기화</button>
</form>
<noscript>브라우저에서 JavaScript를 켜면 결과를 볼 수 있습니다.</noscript>
<div id="overview" aria-live="polite"></div>
<div id="details">
<section id="trend">
<div class="pair"><h2>시간에 따른 누적 이탈률</h2><div class="pair"><small class="legend">완전 이탈</small><small class="legend center">중심 이탈</small></div></div>
<div id="plot" class="plot"></div>
<div id="grouping" hidden><label>표 집계 단위<select id="interval"></select></label></div>
<div class="scroll"><table>
<thead><tr><th id="window-label">누적 시간</th><th>이번 대상</th><th>추가 성공</th><th>조건부 성공률</th><th>누적 성공 (비율)</th><th>누적 중심 이탈 (비율)</th><th>남은 실패</th></tr></thead>
<tbody id="budget"></tbody></table></div>
<p>조건부 성공률은 해당 구간을 시작한 장면 중 구간 내에 성공한 비율입니다. 누적 비율의 분모는 필터로 선택한 전체 장면 수입니다.</p>
</section>
<section>
<h2>끝까지 완전히 빠져나오지 못한 장면</h2>
<div id="misses" class="summary" style="margin:12px 0"></div>
<p>중심이 나간 뒤 같은 조작에서 다시 안으로 들어왔을 때만 복귀로 셌습니다. 리셋으로 초기 위치에 돌아온 경우는 제외했습니다.</p>
</section>
<section>
<h2>최초 완전 이탈 방향</h2>
<div class="scroll"><table>
<thead><tr><th>초기 경로</th><th>대상</th><th>성공</th><th>성공률</th><th>왼쪽</th><th>오른쪽</th><th>앞</th><th>뒤</th><th>모서리</th></tr></thead>
<tbody id="sides"></tbody></table></div>
<p>초기 경로는 배치 생성 시 계산한 이동 가능 방향입니다. 실제 이탈 방향은 처음 겹침이 사라진 시점의 위치로 분류했습니다. 모서리는 한쪽 경계를 완전히 넘기 전에 모서리에서 겹침이 사라진 경우입니다.</p>
</section>
</div>
<footer>
<p>각 장면에 8초를 주고 조기 종료 시 같은 배치에서 남은 시간에 재시도했습니다. <span id="retry"></span></p>
<p>중심 이탈은 물체 중심이 경계에 닿거나 바깥으로 나간 경우입니다. 성공 이후의 재진입이나 선반 위 정착 여부는 판정에 반영하지 않았습니다.</p>
</footer>
</main>
<script>
// Each row stores difficulty, blocker, initial route, object count, hit and center windows, exit side, returns.
const [rounds, blockers, rows] = __DATA__;
const baseline = __BASELINE__;
const compare = rows[0].length === 10;
const extended = rounds > baseline;
const fromTime = extended ? (baseline*8)+"초" : "첫 8초";
const get = id => document.getElementById(id);
if(compare){
  const trend = get("trend");
  trend.querySelector("h2").textContent="같은 배치에서 첫 8초 비교";
  trend.querySelector("thead tr").innerHTML="<th>정책</th><th>완전 이탈</th><th>중심 이탈</th><th>실패</th>";
  trend.querySelector("p").textContent="두 정책 모두 첫 8초만 집계했습니다. 8,700회 정책은 팔 관성을 추가하고 팔 과속 종료를 해제했습니다. 이 아래는 8,700회 정책의 결과입니다.";
}
if(rounds>1){
  const limits=extended ? fromTime+" 이후의 추가 기회는 8초씩 최대 "+(rounds-baseline)+"회입니다."
                        : "추가 기회는 8초씩 최대 "+(rounds-1)+"회입니다.";
  get("retry").textContent="각 8초가 끝날 때까지 실패한 장면만 같은 물체 배치와 마찰을 복원하고 로봇 시작 자세를 새로 뽑았습니다. "+limits;
}
const routes = ["왼쪽만","오른쪽만","양쪽"];
const selects = [...document.querySelectorAll("#filters select")];
const labels = [["쉬움","중간","어려움"], blockers, routes, Array.from({length:9},(_,i)=>(i+7)+"개")];
selects.forEach((select,i) => {
  select.add(new Option("전체",""));
  labels[i].forEach((name,j) => select.add(new Option(name,j+(i===3?7:0))));
  select.onchange = update;
});
get("clear").onclick = () => { get("filters").reset(); update(); };
const num = n => n.toLocaleString("ko-KR");
const pct = (n,d) => d ? (100*n/d).toFixed(2)+"%" : "—";

// Across many windows, keep the axis and endpoint labels legible at any width.
const lineMode = rounds>12;
const plotBox = get("plot");
const interval = get("interval");
if(rounds>25){
  get("grouping").hidden=false;
  for(const size of [1,5,10,20,50]){
    if(size<=rounds/2) interval.add(new Option(size===1?"회차별":size+"회씩",size));
  }
  interval.value=rounds>160?"20":rounds>120?"10":"5";
  interval.onchange=update;
}
if(lineMode){
  get("trend").className="trend";
  get("window-label").textContent="회차 · 누적 시간";
  plotBox.className="";
}
function trendChart(points,n){
  const width=Math.max(270,plotBox.clientWidth||900);
  const left=43, right=width-66, top=32, bottom=234;
  const step=(right-left)/(rounds-1);
  const x=i=>left+i*step, y=count=>bottom-count/n*(bottom-top);
  const last=points[rounds-1];
  const desc="선택한 "+num(n)+"개 장면 중 "+rounds*8+"초까지 완전 이탈 "+pct(last[0],n)+
    ", 중심 이탈 "+pct(last[1],n)+". 회차별 값은 아래 표에서 확인할 수 있습니다.";
  let svg=`<svg viewBox="0 0 ${width} 268" role="img" aria-labelledby="trend-title trend-desc">
    <title id="trend-title">누적 시간에 따른 완전 이탈률과 중심 이탈률</title>
    <desc id="trend-desc">${desc}</desc>`;
  if(extended){
    const bx=x(baseline-1);
    svg+=`<rect x="${bx}" y="${top}" width="${right-bx}" height="${bottom-top}" fill="#eff9f7"/>
      <line x1="${bx}" x2="${bx}" y1="22" y2="${bottom}" stroke="#677680" stroke-dasharray="4 4"/>
      <text x="${bx}" y="14" text-anchor="middle" font-weight="bold">기준 ${fromTime}</text>`;
  }
  for(let p=0;p<=100;p+=25){
    const py=y(n*p/100);
    svg+=`<line x1="${left}" x2="${right}" y1="${py}" y2="${py}" stroke="#dae3ea"/>
      <text x="${left-8}" y="${py+4}" text-anchor="end">${p}%</text>`;
  }
  const gap=20+8*String(rounds*8).length;
  const minStride=Math.ceil(gap/step);
  const stride=minStride<5 ? minStride : Math.ceil(minStride/5)*5;
  const marks=[0];
  for(let i=stride; i<rounds-1 && right-x(i)>=gap; i+=stride) marks.push(i);
  marks.push(rounds-1);
  for(const i of marks){
    svg+=`<text x="${x(i)}" y="258" text-anchor="middle">${(i+1)*8}초</text>`;
  }
  // Retain every observation in the polyline even if adjacent markers would overlap.
  const dots=step>=12 ? points.keys() : new Set([...marks,baseline-1]);
  const indices=Array.from(dots).filter(i=>i<rounds);
  // Larger hollow markers and dashes distinguish coinciding curves in small subsets.
  const centerY=Math.max(top-5,Math.min(y(last[1]),y(last[0])-18));
  const fullY=Math.max(y(last[0]),centerY+18);
  for(const [col,name,color,labelY] of [[1,"중심 이탈","#405ea2",centerY],[0,"완전 이탈","#007569",fullY]]){
    const coords=points.map((p,i)=>x(i)+","+y(p[col])).join(" ");
    svg+=`<polyline points="${coords}" stroke="${color}" stroke-width="2.6" fill="none"
      stroke-linejoin="round" stroke-dasharray="${col?"7 4":"none"}"/>`;
    for(const i of indices){
      const p=points[i];
      const radius=(col?3.7:2.5)+(i===baseline-1 || i===rounds-1?1:0);
      svg+=`<circle cx="${x(i)}" cy="${y(p[col])}" r="${radius}" stroke="${color}" stroke-width="1.6"
        fill="${col?"white":color}"><title>${i+1}회 · ${(i+1)*8}초 · ${name} ${num(p[col])}개 (${pct(p[col],n)})</title></circle>`;
    }
    svg+=`<text x="${right+9}" y="${labelY+4}" font-weight="bold" fill="${color}">${pct(last[col],n)}</text>`;
  }
  return svg+"</svg>";
}
let redraw = ()=>{};
if(lineMode && typeof ResizeObserver!=="undefined"){
  let previousWidth=0;
  new ResizeObserver(()=>{
    if(plotBox.clientWidth && previousWidth!==plotBox.clientWidth){
      previousWidth=plotBox.clientWidth;
      redraw();
    }
  }).observe(plotBox);
}
function update(){
  const selected = rows.filter(r => selects.every((el,i)=>el.value==="" || r[i]===Number(el.value)));
  const n = selected.length;
  get("details").hidden = !n;
  if(!n){
    get("overview").innerHTML="<section>조건에 맞는 장면이 없습니다. 필터를 조정해 주세요.</section>";
    return;
  }
  const cumulative = column => {
    const counts = Array(rounds+1).fill(0);
    for(const r of selected) if(r[column]) counts[r[column]]++;
    for(let i=1;i<=rounds;i++) counts[i]+=counts[i-1];
    return counts;
  };
  const hits=cumulative(4), centers=cumulative(5);
  const hit = hits[rounds];
  const before = hits[extended ? baseline : 1];
  const added = hit-before;
  const centerOnly=selected.filter(r=>!r[4] && r[5]);
  const missCards=[["전체 실패",n-hit],["중심 미이탈",n-hit-centerOnly.length],
                   ["중심 이탈 후 복귀 미관측",centerOnly.filter(r=>!r[7]).length],
                   ["중심 이탈 후 복귀 관측",centerOnly.filter(r=>r[7]).length]];
  get("misses").innerHTML=missCards.map(([k,v])=>'<div><small>'+k+'</small><b>'+num(v)+'개</b></div>').join("");
  const cards = [["선택한 장면",num(n)+"개"],[8*rounds+"초 내 완전 이탈",num(hit)+"개"],
    ["누적 성공률","<strong>"+pct(hit,n)+"</strong>"],[fromTime+" 이후 추가 성공","+"+num(added)+"개"]];
  if(rounds===1){
    cards[2][0]="성공률";
    cards[3]=["중심 이탈률",pct(centers[1],n)];
  }
  let extra="";
  if(compare){
    const both=selected.filter(r=>r[4] && r[8]).length;
    const previous=selected.filter(r=>r[8]).length;
    const change=100*(hit-previous)/n;
    cards[3]=["17,600회 대비",(change>0?"+":"")+change.toFixed(2)+"%p"];
    extra='<div class="extra"><p>두 정책 모두 성공 '+num(both)+'개　·　8,700회만 성공 '+num(hit-both)+
      '개　·　17,600회만 성공 '+num(previous-both)+'개　·　두 정책 모두 실패 '+num(n-hit-previous+both)+'개</p></div>';
  }
  if(extended){
    const eligible=n-before;
    const detail=eligible
      ? fromTime+"까지 실패한 "+num(eligible)+"개 중 <strong>"+num(added)+"개 ("+pct(added,eligible)+")</strong>가 추가로 성공했습니다."
      : fromTime+" 안에 모두 성공해 추가 평가 대상이 없습니다.";
    extra='<div class="extra"><h2>'+fromTime+" → "+rounds*8+"초　"+pct(before,n)+" → "+pct(hit,n)+
      " <strong>(+"+(100*added/n).toFixed(2)+"%p)</strong></h2><p>"+detail+"</p></div>";
  }
  get("overview").innerHTML='<section><div class="summary">'+cards.map(([k,v])=>'<div><small>'+k+'</small><b>'+v+'</b></div>').join("")+"</div>"+extra+"</section>";
  let plot="", budget="", sides="";
  const points=[];
  const bar = count => '<div class="band"><div style="width:'+pct(count,n)+'"></div></div>';
  const tr = (values,extension=false) => (extension?'<tr class="extension">':"<tr>")+values.map(value=>"<td>"+value+"</td>").join("")+"</tr>";
  const countRate = count => num(count)+" ("+pct(count,n)+")";
  // Align grouped intervals to the baseline so the first extra trial starts a new row.
  const size=Number(interval.value)||1;
  const anchor=extended ? baseline : 1;
  let start=1;
  for(let k=1;k<=rounds;k++){
    const success=hits[k], center=centers[k];
    if(lineMode) points.push([success,center]);
    else plot+="<b>"+k*8+"초</b><div>"+bar(success)+bar(center)+"</div><span><strong>"+pct(success,n)+"</strong><small>"+pct(center,n)+"</small></span>";
    if(k<rounds && (k-anchor)%size!==0) continue;
    const prev=hits[start-1];
    const range=start===k?k:start+"–"+k;
    const timeLabel=(lineMode?range+"회 · ":"")+k*8+"초";
    budget+=tr([timeLabel,num(n-prev),num(success-prev),pct(success-prev,n-prev),
                "<strong>"+countRate(success)+"</strong>",countRate(center),num(n-success)],start===baseline+1);
    start=k+1;
  }
  if(compare){
    plot=budget="";
    for(const [label,s,c] of [["8,700회",4,5],["17,600회",8,9]]){
      const full=selected.filter(r=>r[s]).length, center=selected.filter(r=>r[c]).length;
      plot+="<b>"+label+"</b><div>"+bar(full)+bar(center)+"</div><span><strong>"+pct(full,n)+"</strong><small>"+pct(center,n)+"</small></span>";
      budget+=tr([label,"<strong>"+countRate(full)+"</strong>",countRate(center),num(n-full)]);
    }
  }
  [...routes,"전체"].forEach((name,i)=>{
    const subset=selected.filter(r=>i===3 || r[2]===i);
    if(!subset.length) return;
    const ok=subset.filter(r=>r[4]);
    sides+=tr([name,num(subset.length),num(ok.length),"<strong>"+pct(ok.length,subset.length)+"</strong>",
      ...Array.from({length:5},(_,j)=>num(ok.filter(r=>r[6]===j).length))]);
  });
  redraw=()=>{ plotBox.innerHTML=lineMode ? trendChart(points,n) : plot; };
  redraw();
  get("budget").innerHTML=budget;
  get("sides").innerHTML=sides;
}
update();
</script>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE / "results")
    parser.add_argument("--output", type=Path, default=HERE / "results.html")
    parser.add_argument("--baseline-rounds", type=int, default=3,
                        help="Compare later results with this many 8-second windows (default 3)")
    args = parser.parse_args()
    if args.baseline_rounds < 1:
        parser.error("--baseline-rounds must be positive")
    meta = args.input / "run.json"
    name = Path(json.loads(meta.read_text(encoding="utf-8"))["checkpoint"]).name if meta.is_file() else "model_17600.pt"
    iteration = int(re.fullmatch(r"model_(\d+)\.pt", name).group(1))
    reference = None
    if iteration == 8700:
        with (args.input / "round_summary.csv").open(newline="") as f:
            if len(list(csv.DictReader(f))) == 1:
                reference = HERE / "results/per_round_scene.csv"
    data = pack(args.input / "per_scene.csv", reference)
    page = HTML.replace("__BASELINE__", str(args.baseline_rounds)).replace("__DATA__", data)
    page = page.replace("__CHECKPOINT__", name).replace("__ITER__", f"{iteration:,}")
    args.output.write_text(page, encoding="utf-8")


if __name__ == "__main__":
    main()
