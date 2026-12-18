"""atlas.json -> one self-contained atlas.html (no server, no downloads: open it in a browser)."""
import json

HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Computational path atlas</title>
<style>
:root{--bg:#f7f6f2;--card:#fff;--ink:#1d1d1b;--mute:#6b6a64;--line:#e2e0d8;--hi:#1f6f8b;--c1:#1f6f8b;--c2:#c0582b;
--c3:#5b8a3a;--c4:#8a4fa0;--c5:#b38a1e;--c6:#3a6fd0;--c7:#9a9a92;--heat0:#f1efe8;--heat1:#1f6f8b}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#151615;--card:#1e1f1d;--ink:#ecebe6;
--mute:#a09f98;--line:#33342f;--heat0:#262724;--heat1:#4fb3d6;--c1:#4fb3d6;--c2:#e58a5c;--c3:#8fc46a;--c4:#c48ad8;--c5:#e0bb4f;--c6:#7aa6f2}}
body{background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif;margin:0}
main{max-width:1100px;margin:0 auto;padding:24px 16px 64px}
h1{font-size:26px;margin:0 0 4px}h2{font-size:18px;margin:32px 0 6px}p.note{color:var(--mute);margin:4px 0 12px;max-width:820px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px;margin:10px 0;overflow-x:auto}
.tabs button{font:inherit;background:none;border:1px solid var(--line);color:var(--ink);border-radius:6px;padding:3px 10px;margin:0 6px 8px 0;cursor:pointer}
.tabs button.on{background:var(--hi);border-color:var(--hi);color:#fff}
table{border-collapse:collapse;font-variant-numeric:tabular-nums}td,th{padding:3px 7px;text-align:right;border-bottom:1px solid var(--line);white-space:nowrap}
th{color:var(--mute);font-weight:500}td:first-child,th:first-child{text-align:left}
.heat td.c{width:34px;height:26px;text-align:center;font-size:11px;border:1px solid var(--bg)}
.legend span{display:inline-block;margin-right:14px;font-size:13px;color:var(--mute)}.legend i{display:inline-block;width:14px;height:3px;margin-right:5px;vertical-align:middle}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(320px,1fr));gap:10px}
svg text{fill:var(--mute);font-size:11px}
</style></head><body><main>
<h1>Computational path atlas</h1>
<p class="note" id="sub"></p>

<h2>1. Where each operation can be done</h2>
<p class="note">Held-out families: the right answer is the top token after adding something to the bare frame's state
at that block. <b>mean</b>: one fixed vector per operation. <b>learned</b>: a low-rank map from the state. <b>oracle</b>:
the word's own journey (the ceiling for one position at one block). Outlined: the block chosen on validation families.</p>
<div class="card"><div class="tabs" id="geoTabs"></div><table class="heat" id="geo"></table></div>
<p class="note">How the operation's direction behaves: <b>alignment</b> (do different words' changes agree), <b>turn</b>
(how much the mean direction rotates into the next block).</p>
<div class="card"><div class="tabs" id="geomTabs"></div><div id="geom"></div><div class="legend" id="geomLeg"></div></div>

<h2>2. Can an operation be carried to a later block?</h2>
<p class="note">The best block's mean operation, carried by a linear map fitted on ordinary text (<b>carried</b>), against
the later block's own mean (<b>native</b>), the same vector not carried (<b>raw</b>) and the oracle.</p>
<div class="grid" id="trans"></div>

<h2>3. Handing a result to the next step</h2>
<p class="note">next applied k times. Each step's result goes to the next step's slot as text, as the top token's slot
state (<b>snap</b>), as a probability mix of the top-k tokens' slot states (<b>soft k</b>) or input embeddings
(<b>soft emb k</b>), or through the learned map (<b>ridge</b>). The same tasks and examples for every mode.</p>
<div class="grid" id="reent"></div>
<div class="card"><table id="comp"></table></div>

<h2>4. Can the next step's failure be seen coming?</h2>
<p class="note">Area under the ROC curve for predicting that step s+1 is right from a signal at step s (0.5: no
information). <b>p1</b> is plain confidence; the question is whether margin, entropy or drift add to it.</p>
<div class="card"><table id="diff"></table></div>
</main>
<script id="data" type="application/json">__DATA__</script>
<script>
const R=JSON.parse(document.getElementById('data').textContent);
const css=n=>getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const COL=['--c1','--c2','--c3','--c4','--c5','--c6','--c7'];
const f2=v=>v==null?'–':(+v).toFixed(2);
document.getElementById('sub').textContent=`${R.settings.model||'model'} · ${R.n_blocks} blocks · slot writes after block ${R.read_block} · ${R.minutes??'?'} min`;
function mix(a,b,t){const p=h=>[1,3,5].map(i=>parseInt(h.slice(i,i+2),16));const A=p(a),B=p(b);return `rgb(${A.map((x,i)=>Math.round(x+(B[i]-x)*t)).join(',')})`}
function tabs(el,names,cb){el.innerHTML='';names.forEach((n,i)=>{const b=document.createElement('button');b.textContent=n;b.onclick=()=>{[...el.children].forEach(c=>c.classList.remove('on'));b.classList.add('on');cb(n)};el.appendChild(b);if(i==0){b.classList.add('on');cb(n)}})}
function lines(series,xs,{ymin=0,ymax=1,w=320,h=170,label=''}={}){
  const pl=32,pr=8,pt=8,pb=22,W=w-pl-pr,H=h-pt-pb,X=i=>pl+W*i/Math.max(xs.length-1,1),Y=v=>pt+H*(1-(v-ymin)/(ymax-ymin));
  let s=`<svg viewBox="0 0 ${w} ${h}" width="100%"><line x1="${pl}" x2="${w-pr}" y1="${Y(ymin)}" y2="${Y(ymin)}" stroke="${css('--line')}"/>`;
  [ymin,(ymin+ymax)/2,ymax].forEach(v=>s+=`<text x="2" y="${Y(v)+4}">${f2(v)}</text>`);
  xs.forEach((x,i)=>{if(xs.length<12||i%2==0)s+=`<text x="${X(i)-4}" y="${h-6}">${x}</text>`});
  series.forEach(([n,vals,c])=>{const pts=vals.map((v,i)=>v==null?null:`${X(i)},${Y(v)}`).filter(Boolean).join(' ');
    s+=`<polyline fill="none" stroke="${c}" stroke-width="2" points="${pts}"/>`});
  return s+(label?`<text x="${pl}" y="12">${label}</text>`:'')+'</svg>'}
// 1. geography
const ops=Object.keys(R.geography||{}), blocks=R.blocks;
tabs(document.getElementById('geoTabs'),['learned','mean','oracle'],arm=>{
  const lo=css('--heat0'),hi=css('--heat1');let t='<tr><th></th>'+blocks.map(b=>`<th>${b}</th>`).join('')+'</tr>';
  ops.forEach(o=>{t+=`<tr><td>${o} '${R.ops[o].cue}'</td>`+blocks.map(b=>{const v=R.geography[o][b][arm];
    const best=R.best_block[o]==b?`outline:2px solid ${css('--c2')};`:'';
    return `<td class="c" title="${o} block ${b}: ${f2(v)}" style="background:${mix(lo,hi,v)};color:${v>.55?'#fff':css('--ink')};${best}">${Math.round(v*100)}</td>`}).join('')+'</tr>'});
  document.getElementById('geo').innerHTML=t});
tabs(document.getElementById('geomTabs'),['alignment','turn','size'],k=>{
  const ser=ops.map((o,i)=>[o,blocks.map(b=>R.geography[o][b][k]??null),css(COL[i%7])]);
  const all=ser.flatMap(s=>s[1]).filter(v=>v!=null);
  document.getElementById('geom').innerHTML=lines(ser,blocks,{ymin:Math.min(0,...all),ymax:Math.max(...all,1e-6),w:900,h:220});
  document.getElementById('geomLeg').innerHTML=ser.map(s=>`<span><i style="background:${s[2]}"></i>${s[0]}</span>`).join('')});
// 2. transport
const tr=document.getElementById('trans');
Object.entries(R.transport||{}).forEach(([o,v])=>{const ms=Object.keys(v.targets);const names=['native','transported','untransported','oracle'];
  const lab={native:'native',transported:'carried',untransported:'raw',oracle:'oracle'};
  const ser=names.map((n,i)=>[n,ms.map(m=>v.targets[m][n]),css(COL[i])]);
  const d=document.createElement('div');d.className='card';
  d.innerHTML=`<b>${o}</b> from block ${v.source}`+lines(ser,ms)+'<div class="legend">'+ser.map(s=>`<span><i style="background:${s[2]}"></i>${lab[s[0]]}</span>`).join('')+'</div>';
  tr.appendChild(d)});
// 3. re-entry
const re=R.reentry||{};const rg=document.getElementById('reent');
['fit sequences','held-out sequences'].forEach(sp=>{if(!re[sp])return;const modes=Object.keys(re[sp]).filter(k=>k!='tasks');
  const ks=Object.keys(re[sp][modes[0]].right_by_step);const ser=modes.map((m,i)=>[m,ks.map(k=>re[sp][m].right_by_step[k]),css(COL[i%7])]);
  const d=document.createElement('div');d.className='card';
  d.innerHTML=`<b>${sp}</b> (${re[sp].tasks} tasks): right at step k`+lines(ser,ks)+'<div class="legend">'+ser.map(s=>`<span><i style="background:${s[2]}"></i>${s[0]}</span>`).join('')+'</div>'
   +'<table><tr><th>repeats the previous answer</th>'+Object.keys(re[sp][modes[0]].repeats_previous).map(k=>`<th>step ${k}</th>`).join('')+'</tr>'
   +modes.map(m=>`<tr><td>${m}</td>`+Object.values(re[sp][m].repeats_previous).map(f2).map(x=>`<td>${x}</td>`).join('')+'</tr>').join('')+'</table>';
  rg.appendChild(d)});
const cp=re.compositions||{};const cm=Object.keys(cp);if(cm.length){const modes=Object.keys(cp[cm[0]]);
  document.getElementById('comp').innerHTML='<tr><th>composition (right at the end)</th>'+modes.map(m=>`<th>${m}</th>`).join('')+'</tr>'
   +cm.map(c=>`<tr><td>${c}</td>`+modes.map(m=>`<td>${f2(cp[c][m])}</td>`).join('')+'</tr>').join('')}
// 4. difficulty
const df=R.difficulty||{};let t='<tr><th></th><th>mode</th><th>p1</th><th>margin</th><th>−entropy</th><th>drift</th><th>pairs</th></tr>';
Object.entries(df).forEach(([sp,d])=>Object.entries(d).forEach(([m,v])=>{t+=`<tr><td>${sp}</td><td>${m}</td>`+['p1','margin','entropy','drift'].map(k=>{
  const x=v[k];const c=x==null?'':`background:${mix(css('--heat0'),css('--heat1'),Math.max(0,Math.min(1,(x-.5)*2)))}`;return `<td style="${c}">${f2(x)}</td>`}).join('')+`<td>${v.pairs}</td></tr>`}));
document.getElementById('diff').innerHTML=t;
</script></body></html>"""


def write(res, path):
    data = json.dumps(res, ensure_ascii=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    with open(path, "w", encoding="utf-8") as f:
        f.write(HTML.replace("__DATA__", data.replace("</", "<\\/")))


if __name__ == "__main__":
    import sys
    with open(sys.argv[1], encoding="utf-8") as f:
        write(json.load(f), sys.argv[2] if len(sys.argv) > 2 else sys.argv[1].replace(".json", ".html"))
