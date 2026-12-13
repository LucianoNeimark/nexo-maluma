/* Three fictional regions. The land samples are public-domain Natural Earth
 * data (earth-LICENSE.txt). No lookup, browser location or network activity. */
(() => {
  'use strict';
  const cities = [
    ['Buenos Aires', 'Bs. As.', 298, 320, 'west'],
    ['Madrid', 'Madrid', 422, 120, 'north'],
    ['Singapur', 'Singapur', 672, 224, 'south']
  ];
  const paths = [
    'M298 320 Q237 168 422 120',
    'M422 120 Q611 37 672 224',
    'M672 224 C533 226 474 380 298 320'
  ];
  const styles = `
    .nxm-globe{position:relative;width:100%;aspect-ratio:2.15;isolation:isolate;container-type:inline-size;color:#d4e3f1}
    .nxm-globe .nxm-land,.nxm-globe .nxm-arcs{
      display:block;position:absolute;inset:0;width:100%;height:100%;pointer-events:none
    }
    .nxm-globe .nxm-line{fill:none;stroke:#abd7cd;stroke-width:1.65;opacity:.7}
    .nxm-globe .nxm-light{fill:none;stroke:#b6ffe0;stroke-width:4;stroke-linecap:round;
      stroke-dasharray:.8 99.2;visibility:hidden}
    @media (prefers-reduced-motion:no-preference){
      .nxm-globe[data-run="true"] .nxm-light{visibility:visible;animation:nxm-travel 3.8s linear infinite}
      .nxm-globe[data-run="true"] .nxm-light:nth-child(2){animation-delay:-1.25s}
      .nxm-globe[data-run="true"] .nxm-light:nth-child(3){animation-delay:-2.5s}
      @keyframes nxm-travel{to{stroke-dashoffset:-100}}
    }
    .nxm-globe .nxm-place{
      --pin:#d4e3f1;--x:50%;--y:50%;display:grid;place-items:center;position:absolute;
      width:max-content;max-width:none;height:auto;min-height:44px;box-sizing:border-box;
      border:0;margin:0;background:transparent;box-shadow:none;border-radius:7px;
      padding:0;cursor:pointer;color:var(--pin);font:550 11px/1.25 Geist,system-ui,sans-serif;
      font-size:clamp(11px,2.65cqi,14px);text-transform:none;letter-spacing:0;
      touch-action:manipulation;white-space:nowrap
    }
    .nxm-globe .nxm-place[aria-pressed="true"]{--pin:#91f3c9;z-index:1}
    .nxm-globe .nxm-west{--x:calc(100% - 14px);transform:translate(calc(-100% + 14px),-50%);padding:0 28px 0 0}
    .nxm-globe .nxm-north{--y:calc(100% - 14px);transform:translate(-50%,calc(-100% + 14px));padding:0 0 28px}
    .nxm-globe .nxm-south{--y:14px;transform:translate(-50%,-14px);padding:28px 0 0}
    .nxm-globe .nxm-place::before{
      content:"";position:absolute;left:var(--x);top:var(--y);transform:translate(-50%,-50%);
      background:var(--pin);width:8px;height:8px;border-radius:50%;
      box-shadow:0 0 0 2px #102e31,0 0 0 3px #d4e3f178,0 0 0 7px #d4e3f121
    }
    .nxm-globe .nxm-place[aria-pressed="true"]::before{
      width:10px;height:10px;box-shadow:0 0 0 2px #102e31,0 0 0 3px var(--pin),0 0 0 8px #91f3c93b,0 0 16px 4px #91f3c972
    }
    .nxm-globe .nxm-label{
      display:flex;align-items:center;gap:6px;padding:4px 7px;border-radius:6px;
      background:#0d282be8;border:1px solid #76959475;color:#f3f9fc
    }
    .nxm-globe .nxm-place[aria-pressed="true"] .nxm-label{background:#123f39;border-color:var(--pin)}
    .nxm-globe .nxm-place:hover .nxm-label{border-color:var(--pin)}
    .nxm-globe .nxm-place:focus-visible{outline:2px solid #fff;outline-offset:0}
    .nxm-globe .nxm-count{font-weight:730;color:var(--pin);font-variant-numeric:tabular-nums}
    .nxm-globe .nxm-full{display:none}
    @container(min-width:425px){
      .nxm-globe .nxm-full{display:inline}.nxm-globe .nxm-short{display:none}
    }
  `;

  function mount(element, onSelect) {
    const root = document.createElement('div');
    root.className = 'nxm-globe';
    root.setAttribute('role','group');
    root.setAttribute('aria-label','Regiones simuladas · elegir una región');
    const arcs = cls => paths.map(d => '<path class="'+cls+'" pathLength="100" d="'+d+'"/>').join('');
    root.innerHTML = `<style>${styles}</style>
      <img class="nxm-land" src='distil-world.svg' alt="" draggable="false">
      <svg class="nxm-arcs" viewBox="0 0 860 400" aria-hidden="true">${arcs('nxm-line')}<g>${arcs('nxm-light')}</g></svg>`;
    const buttons = cities.map(([name, short, x, y, side], i) => {
      const button = document.createElement('button');
      button.className = 'nxm-place nxm-'+side;
      button.type = 'button';
      button.style.left = x/860*100 + '%';
      button.style.top = y/400*100 + '%';
      button.innerHTML = `<span class="nxm-label"><span class="nxm-full">${name}</span><span class="nxm-short">${short}</span><span class="nxm-count"></span></span>`;
      button.addEventListener('click', () => onSelect(i));
      root.append(button);
      return {name,button,counter:button.querySelector('.nxm-count')};
    });
    element.replaceChildren(root);

    function update(selectedIndex, counts, running) {
      const animate = String(Boolean(running));
      if (root.dataset.run !== animate) root.dataset.run = animate;
      buttons.forEach(({name,button,counter}, i) => {
        const count = Number.isSafeInteger(counts[i]) && counts[i] >= 0 ? counts[i] : 0;
        if (counter.textContent !== String(count)) {
          counter.textContent = String(count);
          button.setAttribute('aria-label', name + ', ' + count + (count === 1 ? ' equipo' : ' equipos'));
        }
        const selected = String(i === selectedIndex);
        if (button.getAttribute('aria-pressed') !== selected) button.setAttribute('aria-pressed',selected);
      });
    }
    update(0, [0,0,0], false);
    return update;
  }

  globalThis.NexoMap = Object.freeze({ mount });
})();
