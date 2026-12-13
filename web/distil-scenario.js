// Maqueta de una sola clase de 16 ejemplos. No hay trabajadores ni red.
// Los perfiles, tiempos y potencias son ficticios. Cada fila describe un trío.
(() => {
  'use strict';
  const regions = [
    {city:'Buenos Aires', rtt:18, members:[[15,44],[7,19],[13,37]]},
    {city:'Madrid',       rtt:27, members:[[10,30],[14,44],[11,32]]},
    {city:'Singapur',     rtt:34, members:[[18,50],[6,16],[11,33]]},
  ];
  // Aproximación de solo los pesos de Qwen2.5 14B en GiB. El presupuesto
  // de cada perfil ya descuenta el SO y las reservas del participante.
  const block = 550537216 / 2**30, end = 1557135360 / 2**30;
  const sizes = [3, 12, 48], total = 16;
  const tiers = {light:[4,16], normal:[8,28]};
  function plan(region, tier = null) {
    const members = regions[region].members.slice();
    if (tier) members.splice(2,0,tiers[tier]);
    const cap = members.map(([memory],i) =>
      Math.floor((memory - (i===0 || i===members.length-1 ? end : 0))/block));
    const count = cap.map(()=>0);
    // Reparto didáctico de 48 fichas. Mayor margen y menor potencia
    // por capa favorecen a un equipo, sin sobrepasar el tope reservado.
    for (let n=0;n<48;n++) {
      const scores=cap.map((c,i)=>count[i]>=c ? -1 : c/((count[i]+1)*Math.sqrt(members[i][1])));
      if (Math.max(...scores)<0) throw new Error('Falta memoria para la clase.');
      count[scores.indexOf(Math.max(...scores))]++;
    }
    let first=0;
    return members.map(([memory,watts],i)=>{
      const start=first;
      first+=count[i];
      const mine=Boolean(tier && i===2);
      return {start,end:first-1,layers:count[i],memory,watts,mine,
        weights:count[i]*block+(i===0||i===members.length-1 ? end : 0)+(i===members.length-1 ? 10240/2**30 : 0)};
    });
  }
  function scene(size=12) {
    if (!sizes.includes(size)) throw new RangeError('Escenario no disponible.');
    return {size,done:0,rounds:0,active:false,down:null,tier:null,
      elapsed:0,energy:0,personal:0,clock:0,byCity:[0,0,0],lost:0};
  }
  const area = n => ((n%3)+3)%3;
  function view(s) {
    // Las regiones se alternan en una lista fija. En cada trío se ubica
    // una copia de las 48 capas, no una cadena mundial de máquinas.
    const groups = Array.from({length:s.size/3},(_,i)=>area(i));
    const online = regions.map((_,r)=>groups.filter(x=>x===r).length*3
      -(s.down===r ? 1:0)+(s.tier && r===0 ? 1:0));
    const available=groups.filter((r,i)=>s.down===null || i!==s.down);
    const ready=regions.map((_,r)=>available.filter(x=>x===r).length);
    const jobs=available.slice(0,total-s.done);
    const cityJobs=regions.map((_,r)=>jobs.filter(x=>x===r).length);
    const duration=jobs.length ? Math.max(...jobs.map(r=>5000+2*regions[r].rtt)) : 0;
    return {online,ready,jobs,cityJobs,duration,groups:available.length,
      outstanding:total-s.done,roundsLeft:jobs.length?Math.ceil((total-s.done)/available.length):0};
  }
  function toggle(s) {
    if(s.done===total || !view(s).groups)return;
    s.active=!s.active;
  }
  function invalidate(s) {
    // Si la composición cambia, se conserva el costo incurrido pero no
    // se acredita ningún caso de la ronda interrumpida.
    if(s.clock>0)s.lost++;
    s.clock=0;
    if(!view(s).groups)s.active=false;
  }
  function outage(s,r) {
    if(s.done===total || !Number.isInteger(r) || !regions[r] || r>=s.size/3)return;
    if(s.down===null)s.down=r;
    else if(s.down===r)s.down=null;
    else return;
    invalidate(s);
  }
  function join(s,tier) {
    if(s.done===total || ![null,'light','normal'].includes(tier) || tier===s.tier)return;
    s.tier=tier;
    invalidate(s);
  }
  function advance(s,ms) {
    if(!s.active || !Number.isFinite(ms) || ms<=0)return;
    const snap=view(s);
    if(!snap.duration){s.active=false;return;}
    const dt=Math.min(snap.duration-s.clock,ms);
    // Escenario de costo activo en Wh. El primer grupo de Argentina
    // incluye al voluntario solo si está disponible en esta ronda.
    let watts=0;
    snap.jobs.forEach(r=>{
      const countryWatts=regions[r].members.reduce((sum,item)=>sum+item[1],0);
      watts+=countryWatts;
    });
    if(s.tier && s.down!==0 && snap.jobs.includes(0)){
      watts+=tiers[s.tier][1];
      s.personal+=tiers[s.tier][1]*dt/3600000;
    }
    s.clock+=dt;
    s.elapsed+=dt;
    s.energy+=watts*dt/3600000;
    if(s.clock>=snap.duration){
      s.clock=0;
      s.rounds++;
      s.done+=snap.jobs.length;
      snap.cityJobs.forEach((n,r)=>{s.byCity[r]+=n;});
      if(s.done===total){s.active=false;s.tier=null;}
    }
  }
  globalThis.NexoScenario = Object.freeze({scene,view,plan,join,outage,advance,toggle,regions,total});
})();
