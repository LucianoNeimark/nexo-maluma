const centers = [176,520,864]

function circuit() {
  let traces = ""
  // Route a bus of parallel traces between the three sockets.
  for (let side = 0; side < 2; side++) {
    const x = centers[side]
    for(let line=-3;line<=3;line++) {
      const y = 159 + line*8
      const offset = Math.abs(line)*8
      const path = `M${x},159 l64,${line * 8} h${51+offset} l22,${line * 5} h${70-2*offset} l22,${-line*5} H${x+280} L${x+344},159`
      traces += `<path class="bus" d="${path}" />
        <circle cx="${x+115+offset}" cy="${y}" r="2" fill="#b5c9ef"/>`
      if(Math.abs(line)===1) traces+=`<path class="signal" d="${path}" pathLength="100" style="--delay:${line===1 ? -1.6 : 0}s" />`
    }
  }
  return traces
}

function chip(index) {
  let pins = ""
  for(let i=-6;i<=6;i++) {
    const x = i*8
    pins+=`<path d="M${x-52},${27+x/2}l-7,3 M${x+52},${27-x/2}l7,3" />`
  }
  return `<g transform="translate(${centers[index]} 159)" class="socket" id="socket-${index}">
    <ellipse cy="10" rx="141" ry="66" fill="url(#aura)"/>
    <path d="M-125 0 0-64 125 0 0 64Z" fill="white" fill-opacity=".45" stroke="#aecbff" stroke-dasharray="3 4"/>
    <g stroke="#92b5f1" stroke-width="2.8" stroke-linecap="round">${pins}</g>
    <path d="M-108 -3 0 -55 108 -3V4L0 58 -108 4Z" stroke="#658fdf" stroke-linejoin="round" fill="#afcaff"/>
    <path d="M-108 -4 0 -58 108 -4 0 50Z" stroke="#749fde" stroke-width="1.4" stroke-linejoin="round" fill="url(#porcelain)"/>
    <path d="M-84 -4 0 -46 84 -4 0 38Z" fill="#ccdaeb" stroke="#98adcc"/>
    <g class="tower"></g>
  </g>`
}

function blades(n, host) {
  let layers=""
  for(let i=0;i<n;i++) {
    const y = -10 - i*8.4
    layers+=`<g class="blade" style="--i:${i}" transform="translate(0 ${y})">
      <path d="M-84 0 0-42 84 0V4L0 46 -84 4Z" fill="${host ? "#0037c9" : "#8eb6fc"}"/>
      <path d="M0 42 84 0V4L0 46Z" fill="${host ? "#002ea6" : "#5d96ff"}"/>
      <path d="M-84 0 0 -42 84 0 0 42Z" fill="url(#${host ? "cobalt":"ice"})" stroke="${host ? "#4a9aff":"#437bea"}" stroke-linejoin="round"/>
      <path d="M-83 0 0 41.5 83 0" fill="none" stroke="#fff" stroke-opacity=".78"/>
    </g>`
  }
  if(n) layers+=`<g transform="translate(0 ${-10-(n-1)*8.4})">
    <path d="M-66 0 0 -33 66 0 0 33Z" stroke="${host ? "#b3d9ff":"#6193e9"}" fill="none" stroke-opacity=".62"/>
    <g transform="matrix(1 .5 -1 .5 0 -18)" fill="${host ? "white":"#236df7"}">
      <path d="M2 32V5l7 9v18zM34 4v27l-7-9V4zM5 4h9l17 28h-9zM17 4h7v10z"/>
    </g>
  </g>`
  return layers
}

export function showNetwork(root) {
  root.innerHTML = `
    <div class="hardware">
      <svg aria-hidden="true" viewBox="0 0 1040 230">
        <defs>
          <radialGradient id="aura"><stop stop-color="#5596ff" stop-opacity=".28"/><stop offset="1" stop-color="#5596ff" stop-opacity="0"/></radialGradient>
          <linearGradient id="porcelain" x2=".5" y2="1"><stop stop-color="white"/><stop offset="1" stop-color="#eef5ff"/></linearGradient>
          <linearGradient id="cobalt" x1=".2" x2=".8" y2="1"><stop stop-color="#51a0ff"/><stop offset=".6" stop-color="#1560ff"/><stop offset="1" stop-color="#0641e0"/></linearGradient>
          <linearGradient id="ice" x1="0" x2=".9" y2=".7"><stop stop-color="#accfff"/><stop offset=".6" stop-color="#edf6ff"/><stop offset="1" stop-color="#c9dfff"/></linearGradient>
        </defs>
        ${circuit()}${centers.map((_,i)=>chip(i)).join("")}
      </svg>
      <div class="node-legend">
        <div><strong>Tu computadora</strong><span>Aporta cómputo</span></div>
        <div><strong>Coordinador</strong><span>Asigna el trabajo</span></div>
        <div><strong>Otros nodos</strong><span>Procesan su parte</span></div>
      </div>
    </div>`
  // Decorative illustration. These stacked dies are independent of model depth.
  centers.forEach((_,i)=>{
    root.querySelector(`#socket-${i} .tower`).innerHTML=blades(i===1 ? 11 : 7,i===1)
  })
}
