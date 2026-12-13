// Demostración local, sin trabajos externos. Un clic solo cambia esta simulación.
(() => {
  'use strict';
  const engine = globalThis.NexoScenario;
  const student = globalThis.NexoStudent;
  const $ = id => document.getElementById(id);
  const show = (id, text) => { $(id).textContent = text; };
  const fixed = (n, digits = 1) => n.toFixed(digits).replace('.', ',');
  const percent = n => fixed(n * 100) + ' %';
  const sum = values => values.reduce((a, b) => a + b, 0);
  const colors = ['#067858', '#7265b8', '#c98232', '#377caa'];
  const examples = student.examples;
  const sizes = Array.from($('sizes').querySelectorAll('button'));
  const segments = examples.map(() => $('segments').appendChild(document.createElement('i')));
  let state = engine.scene(12), region = 0, example = 11;
  let model = student.measure(0), timer = null;

  const updateMap = globalThis.NexoMap.mount($('world'), index => {
    region = index;
    render();
  });

  function lesson() {
    if (model.done !== state.done) model = student.measure(state.done);
    const row = model.rows[example], sample = examples[example];
    show('position', sample.id + ' / ' + examples.length);
    show('question', sample.question);
    show('stem', sample.stem + ' ____.');
    show('probability', 'Preferencia por «' + sample.correct + '» frente a «' + sample.alternative + '»');
    for (const role of ['teacher','student']) {
      show(role, percent(row[role]));
      $(role + '-fill').style.width = (100 * row[role]) + '%';
    }
    const seen = sample.id <= state.done;
    const agreement = state.done ? model.agreement + ' de ' + state.done + ' preferencias imitadas.' : 'El alumno empieza sin ejemplos.';
    show('agreement', (seen ? 'Caso visto. ' : 'Caso pendiente. ') + agreement);
  }

  function allocation(snapshot, finished) {
    const city = engine.regions[region];
    const exists = region < state.size / 3;
    const failed = state.down === region;
    const plan = engine.plan(region, region === 0 ? state.tier : null);
    show('city', city.city);
    show('latency', city.rtt + ' ms de ida y vuelta');
    show('city-status', snapshot.ready[region] + ' grupos listos · ' + state.byCity[region] +
      ' casos confirmados' + (exists ? ' · ' + (failed ? 'Grupo 1 en pausa' : 'Grupo 1 · 48 capas') : ''));
    $('group').hidden = !exists;
    $('empty').hidden = exists;
    $('rail').innerHTML = plan.map((member,i) =>
      '<i style="background:' + colors[i] + ';flex:' + member.layers + '"></i>').join('');
    $('assignment').innerHTML = plan.map((member, i) => {
      const name = member.mine ? 'Tu aporte' : String.fromCharCode(65 + i);
      const offline = failed && i === 0;
      return '<tr' + (offline ? ' class="off"' : '') + '><th scope="row">' +
        '<i style="background:' + colors[i] + '"></i>' + name + '</th><td>' +
        member.start + '–' + member.end + '</td><td>' + member.memory +
        ' GiB</td><td>' + member.watts + ' W</td></tr>';
    }).join('');
    const outage = state.down !== null;
    $('outage').disabled = finished || (!exists && !outage);
    $('outage').dataset.fault = String(outage);
    show('outage', outage ? 'Reconectar en ' + engine.regions[state.down].city : 'Simular desconexión');
    show('checkpoint', finished ? '16 casos confirmados.' :
      !snapshot.groups ? 'Sin grupos disponibles. Reconectá para continuar.' :
      outage ? 'Se conservan ' + state.done + ' casos. Otro grupo toma el trabajo pendiente.' :
      'Cada tanda terminada se conserva durante esta sesión.');
    const volunteer = state.tier && engine.plan(0, state.tier).find(m => m.mine);
    $('profile').disabled = Boolean(volunteer) || finished;
    $('join').disabled = finished || (!volunteer && state.down === 0);
    $('join').setAttribute('aria-pressed', String(Boolean(volunteer)));
    show('join', volunteer ? 'Retirar aporte' : 'Sumar equipo');
    show('my-layers', volunteer ? 'Tu aporte · ' + volunteer.layers + ' capas' +
      (state.down === 0 ? ' en pausa' : '') : finished ? 'Sesión terminada' : 'Sin aporte activo');
  }

  function clocks(snapshot) {
    const progress = snapshot.duration ? state.clock / snapshot.duration : 0;
    $('segments').style.setProperty('--progress', String(progress));
    show('timer', fixed(state.elapsed / 1000) + ' s simulados');
    show('energy', fixed(state.energy, 3) + ' Wh');
    show('my-energy', fixed(state.personal, 3) + ' Wh');
  }

  function tick() {
    const before = state.done;
    engine.advance(state, 100);
    if (before !== state.done || !state.active) render();
    else clocks(engine.view(state));
  }

  function render() {
    const snapshot = engine.view(state);
    const finished = state.done === engine.total;
    const started = state.elapsed > 0;
    show('play', finished ? 'Repetir simulación' : state.active ? 'Pausar' : started ? 'Continuar' : 'Iniciar simulación');
    $('play').disabled = !finished && !snapshot.groups;
    for (const button of sizes) {
      button.disabled = state.active || (started && !finished);
      button.setAttribute('aria-pressed', String(Number(button.dataset.size) === state.size));
    }
    show('phase', finished ? 'Completada' : !snapshot.groups ? 'En espera' :
      state.active ? 'En curso' : started ? 'En pausa' : 'Lista');
    show('online', sum(snapshot.online));
    show('groups', snapshot.groups);
    show('parallel', snapshot.jobs.length);
    show('confirmed', state.done);
    show('round', state.rounds + ' tandas guardadas');
    $('segments').setAttribute('aria-valuenow', String(state.done));
    segments.forEach((segment, i) => {
      segment.className = i < state.done ? 'ready' :
        i < state.done + snapshot.jobs.length ? 'pending' : '';
    });
    clocks(snapshot);
    updateMap(region, snapshot.online, state.active);
    lesson();
    allocation(snapshot, finished);
    if (finished) show('notice', 'La práctica terminó y se liberaron los aportes simulados.');
    if (state.active && timer === null) timer = setInterval(tick, 100);
    if (!state.active && timer !== null) {clearInterval(timer); timer = null;}
  }

  function reset(size) {
    state = engine.scene(size);
    region = 0;
    example = 11;
    show('notice', '');
    render();
  }

  $('play').onclick = () => {
    if (state.done === engine.total) reset(state.size);
    engine.toggle(state);
    render();
  };
  $('reset').onclick = () => reset(state.size);
  sizes.forEach(button => {
    button.onclick = () => {
      const tier = state.tier;
      reset(Number(button.dataset.size));
      if (tier) {engine.join(state, tier); render();}
    };
  });
  $('previous').onclick = () => {example = (example + examples.length - 1) % examples.length; lesson();};
  $('next').onclick = () => {example = (example + 1) % examples.length; lesson();};
  $('outage').onclick = () => {
    const recovering = state.down !== null;
    const pausedByOutage = !engine.view(state).groups;
    region = state.down ?? region;
    const interrupted = state.clock > 0;
    engine.outage(state, region);
    show('notice', (recovering ? 'Equipo recuperado. ' : 'Equipo A desconectado. ') +
      (pausedByOutage ? 'Pulsá Continuar para reanudar.' :
      interrupted ? 'Se repite la tanda pendiente. Se conserva la energía ya usada.' : 'Los casos confirmados siguen guardados.'));
    render();
  };
  $('join').onclick = () => {
    region = 0;
    const interrupted = state.clock > 0;
    engine.join(state, state.tier ? null : $('profile').value);
    show('notice', (state.tier ? 'Aporte simulado en Buenos Aires. ' : 'Aporte retirado. ') +
      (interrupted ? 'La tanda pendiente vuelve a empezar.' : 'Repartimos de nuevo las 48 capas.'));
    render();
  };
  render();
})();
