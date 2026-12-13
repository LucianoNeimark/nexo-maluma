// Synthetic MLX benchmark. The third run in each batch was predicted from two earlier runs.
const sets=[
  {
    "mae": 0.166,
    "ref": 0.12,
    "priors": [
      [
        13,
        18,
        29,
        35,
        35,
        36,
        35,
        32,
        37
      ],
      [
        13,
        18,
        29,
        35,
        35,
        36,
        35,
        32,
        37
      ]
    ],
    "scores": [
      13,
      18,
      29,
      35,
      35,
      36,
      35,
      32,
      37
    ],
    "steps": [
      {
        "pred": 29.0,
        "sec": 2.046,
        "pace": 3.02218,
        "actual": 2.750609,
        "range": [
          1.56,
          2.533
        ]
      },
      {
        "pred": 35.0,
        "sec": 2.543,
        "pace": 2.75061,
        "actual": 2.585406,
        "range": [
          2.283,
          2.802
        ]
      },
      {
        "pred": 35.0,
        "sec": 2.685,
        "pace": 2.66801,
        "actual": 2.725187,
        "range": [
          2.66,
          2.711
        ]
      },
      {
        "pred": 36.0,
        "sec": 2.856,
        "pace": 2.72519,
        "actual": 2.863656,
        "range": [
          2.655,
          3.058
        ]
      },
      {
        "pred": 35.0,
        "sec": 2.758,
        "pace": 2.72519,
        "actual": 2.645448,
        "range": [
          2.652,
          2.865
        ]
      },
      {
        "pred": 32.0,
        "sec": 2.683,
        "pace": 2.72519,
        "actual": 2.851545,
        "range": [
          2.567,
          2.799
        ]
      },
      {
        "pred": 37.0,
        "sec": 2.939,
        "pace": 2.85155,
        "actual": 2.855562,
        "range": [
          2.93,
          2.949
        ]
      }
    ]
  },
  {
    "mae": 0.23,
    "ref": 0.436,
    "priors": [
      [
        13,
        18,
        29,
        35,
        35,
        36,
        35,
        32,
        37
      ],
      [
        13,
        18,
        29,
        35,
        35,
        36,
        35,
        32,
        37
      ]
    ],
    "scores": [
      13,
      18,
      29,
      35,
      35,
      36,
      35,
      32,
      37
    ],
    "steps": [
      {
        "pred": 29.0,
        "sec": 3.896,
        "pace": 5.14805,
        "actual": 3.22125,
        "range": [
          2.796,
          4.995
        ]
      },
      {
        "pred": 35.0,
        "sec": 3.115,
        "pace": 3.22125,
        "actual": 2.632153,
        "range": [
          3.066,
          3.164
        ]
      },
      {
        "pred": 35.0,
        "sec": 2.903,
        "pace": 2.9267,
        "actual": 2.71993,
        "range": [
          2.893,
          2.913
        ]
      },
      {
        "pred": 36.0,
        "sec": 2.725,
        "pace": 2.71993,
        "actual": 2.724449,
        "range": [
          2.716,
          2.734
        ]
      },
      {
        "pred": 35.0,
        "sec": 2.697,
        "pace": 2.71993,
        "actual": 2.671074,
        "range": [
          2.672,
          2.723
        ]
      },
      {
        "pred": 32.0,
        "sec": 2.703,
        "pace": 2.71993,
        "actual": 2.768305,
        "range": [
          2.692,
          2.713
        ]
      },
      {
        "pred": 37.0,
        "sec": 2.774,
        "pace": 2.72445,
        "actual": 2.953971,
        "range": [
          2.72,
          2.828
        ]
      }
    ]
  }
], $=sel=>document.querySelector(sel)
let test=0,r=7,shown=false
function readLink() {
  const match = /^#([ab])([2-8])(-real)?$/.exec(location.hash)
  test = match?.[1] === 'b' ? 1 : 0
  r = match ? Number(match[2]) : 7
  shown = Boolean(match?.[3])
}
function saveLink() {
  const tag = '#'+(test ? 'b' : 'a')+r+(shown ? '-real' : '')
  history.replaceState(null,'',location.pathname+tag)
  return location.origin+location.pathname+tag
}
let noticeTimer
function resetLink() {
  clearTimeout(noticeTimer)
  $('#manual').hidden = true
  $('#copy').classList.remove('copied')
  $('#copy span').textContent = 'Copiar enlace'
}
$('#copy').onclick = async()=>{
  resetLink()
  const url = saveLink()
  try {
    await navigator.clipboard.writeText(url)
    $('#copy span').textContent = 'Enlace copiado'
    $('#copy').classList.add('copied')
    noticeTimer = setTimeout(resetLink,2000)
  } catch {
    $('#manual').hidden = false
    $('#address').value = url
    $('#address').focus()
    $('#address').select()
  }
}
window.addEventListener('hashchange',()=>{readLink();render(false)})
readLink()
const fmt=(n,d=3)=>Number(n).toFixed(d).replace('.',',')
const arrow=right=>'<svg viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-linecap="round" stroke-width="1.8"><path d="'+(right?'M7 4L13 10L7 16':'M13 4L7 10L13 16')+'"/></svg>'
function chart(){
 const svg=$('.graph'),w=svg.clientWidth,h=svg.clientHeight,sm=w<460,
 data=sets[test],pt=data.steps[r-2],scores=data.scores, start=sm?23:39,end=w-(sm?14:23),
 x=i=>start+i*(end-start)/8,y=v=>16+(40-v)*(h-52)/30
 const label=(a,b,c,cls='',anchor='middle')=>'<text x="'+a+'" y="'+b+'" class="'+cls+'" text-anchor="'+anchor+'">'+c+'</text>'
 const path=(d,color,width,attrs='')=>'<path d="'+d+'" fill="none" stroke="'+color+'" stroke-width="'+width+'" '+attrs+'/>'
 const dark='#1d2532',green='#007e5a',blue='#005bd6',target=shown?green:blue
 let html='<defs><pattern id="stripe" patternUnits="userSpaceOnUse" width="7" height="7"><path d="M0 7L7 0" stroke="#e2e7ef" stroke-width="1"/></pattern></defs>'
 if(r<8){const cut=(x(r)+x(r+1))/2;html+='<rect x="'+cut+'" y="16" width="'+(w-cut)+'" height="'+(h-52)+'" fill="url(#stripe)"/>'}
 for(const v of [10,20,30,40]){
   html+=path('M'+start+' '+y(v)+' H'+w,'#e0e5ec',1)+label(start-(sm?7:11),y(v)+4,v,'','end')
 }
 for(let j=0;j<=8;j++)html+=label(x(j),h-9,j===0?'Base':'R'+j)
 html+=path('M'+x(r)+' '+y(40)+' V'+(h-36),'#b1c8eb',1.3,'stroke-dasharray="4 4"')
 const line=scores.slice(0,r).map((v,i)=>(i?'L':'M')+x(i)+' '+y(v)).join(' ')
 html+=path(line,dark,2.5,'stroke-linejoin="round"')
 const i=r-1, predicted='M'+x(i)+' '+y(scores[i])+'L'+x(r)+' '+y(pt.pred)
 html+=path(predicted,blue,2.7,'stroke-dasharray="5 4"')
 for(let j=0;j<r;j++){
   html+='<circle cx="'+x(j)+'" cy="'+y(scores[j])+'" r="'+(j===i?5:3.6)+'" fill="'+dark+'" stroke="#fff" stroke-width="1.3"/>'
   html+=label(x(j),y(scores[j])-12,scores[j],'score')
 }
 const cy=y(shown?scores[r]:pt.pred),cx=x(r),radius=sm?12:15
 html+='<circle cx="'+cx+'" cy="'+cy+'" r="'+(radius+4)+'" fill="'+target+'" opacity=".1"/><circle cx="'+cx+'" cy="'+cy+'" r="'+radius+'" fill="'+target+'"/>'+label(cx,cy+(sm?4:5),shown?scores[r]:pt.pred,'target')
 svg.innerHTML=html
 svg.setAttribute('aria-label','Aciertos desde el modelo base hasta la ronda '+i+': '+scores.slice(0,r).join(', ')+'. Pronóstico de ronda '+r+': '+pt.pred+(shown?'. Real: '+scores[r]:''))
}
function render(update=true){
 resetLink()
 if(update) saveLink()
 const b=sets[test],f=b.steps[r-2],old=b.scores[r-1],gain=f.pred-old,sign=gain<0?'−':'+'
 $('.tabs').querySelectorAll('button').forEach((e,i)=>e.setAttribute('aria-pressed',String(i===test)))
 $('.arrows').querySelectorAll('button').forEach((e,i)=>{if(i===0||i===8)e.disabled=i===0?r===2:r===8;else e.setAttribute('aria-pressed',String(i+1===r))})
 $('#step').textContent='R'+(r-1)+' → R'+r
 $('.learn').innerHTML=b.priors.map((row,i)=>'<div><span>Corrida '+(i+1)+'</span><b>'+row[r-1]+' <span>→</span> '+row[r]+'</b><em>'+sign+Math.abs(row[r]-row[r-1])+'</em></div>').join('')
 $('#math').textContent=old+' '+sign+' '+Math.abs(gain)+' = '+f.pred
 $('#hits').textContent=f.pred
 $('#sec').textContent=fmt(f.sec)
 $('#seen').hidden=!shown
 $('#actual').className=shown?'':'empty'
 $('#actual').textContent=shown?'Real · '+b.scores[r]+'/40 en '+fmt(f.actual)+' s  ·  '+fmt(Math.abs(f.actual-f.sec))+' s de error':'Nexo toma los cambios que observó en esta misma ronda y calcula la mediana.'
 const btn=$('#reveal')
 btn.setAttribute('aria-pressed',String(shown));btn.innerHTML=shown?'Ocultar resultado':'Ver resultado de la ronda '+r+arrow(true)
 $('#how').textContent=(r===2?'La primera ronda incluye la evaluación inicial.':'Nexo toma la mediana de hasta tres intervalos recientes y excluye la primera ronda.')+' En esta corrida el ritmo es de '+fmt(f.pace)+' s. Nexo lo multiplica por el cambio de ritmo de cada antecedente. La mediana de esas dos estimaciones ('+f.range.map(x=>fmt(x)+' s').join(' y ')+') da '+fmt(f.sec)+' s, con redondeo al final.'
 chart()
}
const buttons=$('.arrows')
for(let i=0;i<=8;i++){
 let button=document.createElement('button')
 button.innerHTML=i===0?arrow(false):i===8?arrow(true):i+1
 button.setAttribute('aria-label',i===0?'Ronda anterior':i===8?'Ronda siguiente':'Ronda '+(i+1))
 button.onclick=()=>{r=i===0?r-1:i===8?r+1:i+1;shown=false;render()}
 buttons.append(button)
}
$('.tabs').querySelectorAll('button').forEach((btn,i)=>btn.onclick=()=>{test=i;shown=false;render()})
$('#reveal').onclick=()=>{shown=!shown;render()}
sets.forEach((s,i)=>{
 const win=s.mae<s.ref
 const bar=(label,x,cls)=>'<div class="bar '+cls+'">'+label+'<span><i style="width:'+(x*200)+'%"></i></span><b>'+fmt(x)+' s</b></div>'
 $(i?'#b':'#a').innerHTML='<div class="split"><h3>Ensayo '+(i?'B':'A')+'</h3><span class="status '+(win?'ok':'')+'">'+(win?'Ganó Nexo':'Ganó el control')+'</span></div>'+bar('Nexo',s.mae,'nexo')+bar('Control',s.ref,'')
})
new ResizeObserver(chart).observe($('.graph'))
render(false)
