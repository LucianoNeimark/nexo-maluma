const $ = id => document.getElementById(id);
const modes = {
  private: {title: 'Red privada', names: ['Equipo 1', 'Equipo 2', 'Equipo 3']},
  federated: {title: 'Federada', names: ['Tienda Sur', 'Casa Río', 'Punto Norte']},
  community: {title: 'Comunidad', names: ['Nodo 1', 'Nodo 2', 'Nodo 3']},
};
const statuses = {idle:'Todo listo', running:'Entrenando', completed:'Finalizado', failed:'Falló', stopped:'Detenido'};
const labels = {envios:'Envíos', pagos:'Pagos', devoluciones:'Devoluciones', cuenta:'Cuenta'};
const pct = new Intl.NumberFormat('es-AR', {style:'percent', maximumFractionDigits:1});
const seconds = new Intl.NumberFormat('es-AR', {minimumFractionDigits:1, maximumFractionDigits:1});
const write = (id, value) => {
  if ($(id).textContent !== String(value)) $(id).textContent = value;
};
const message = (id, value) => {
  write(id, value || '');
  $(id).hidden = !value;
};

for (const tag of document.querySelectorAll('[data-icon]')) {
  const ns = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(ns, 'svg');
  svg.classList.add('icon');
  svg.setAttribute('aria-hidden', 'true');
  const icon = document.createElementNS(ns, 'use');
  icon.setAttribute('href', './icons.svg#' + tag.dataset.icon);
  svg.append(icon);
  tag.replaceWith(svg);
}
for (const button of document.querySelectorAll('[data-dialog]')) {
  button.addEventListener('click', () => $(button.dataset.dialog).showModal());
}
for (let i = 0; i < 3; i++) {
  $('nodes').append($('machine').content.cloneNode(true));
}

let state = null;
let selection = null;
let selectedMode = 'community';
let sponsor = 'project';
const accountNames = {project:'Proyecto', node1:'Nodo 1', node2:'Nodo 2', node3:'Nodo 3'};
let pending = false;
let pendingTest = false;
let online = false;
let actionError = '';
let generation = 0;
let timer;
const modeInputs = [...document.querySelectorAll('input[name=mode]')];
const defaultScope = $('scope').textContent;
const defaultGuide = $('guide-mode').textContent;

async function request(path, data) {
  const options = {cache:'no-store', signal:AbortSignal.timeout(20000)};
  if (data !== undefined) {
    options.method = 'POST';
    options.headers = {'Content-Type':'application/json', 'X-Nexo':'1'};
    options.body = JSON.stringify(data);
  }
  let res;
  try {
    res = await fetch('./api/' + path, options);
  } catch {
    throw new Error('Nexo no respondió. Revisá que el servidor local esté abierto.');
  }
  const result = await res.json().catch(() => null);
  if (!res.ok || !result) {
    throw new Error(typeof result?.detail === 'string' ? result.detail : 'No se pudo completar la operación. Volvé a probar.');
  }
  return result;
}

function displayRepo(repo) {
  write('repo-name', repo.name);
  write('project', repo.name);
  write('location', repo.file + ':' + repo.line);
  write('source', repo.file + ':' + repo.line);
  write('provider', repo.provider.toLowerCase() === 'openai' ? 'OpenAI' : repo.provider);
  write('model', repo.model);
  write('revision', repo.revision);
  $('repo').disabled = false;
}

const runList = () => {
  if (!state) return [];
  const {active, vpn_mode} = state;
  const runs = state.runs.filter(r => !vpn_mode || r.mode === vpn_mode);
  return active ? [active, ...runs.filter(r => r.id !== active.id)] : runs;
};
function displaySession(vpn) {
  for (const input of modeInputs) input.disabled = !!vpn && input.value !== vpn;
  write('config-title', vpn ? 'Modalidad de la VPN' : 'Cómo querés entrenar');
  write('scope', vpn
    ? 'Piloto por VPN. El coordinador ve los ajustes individuales. Los créditos son de prueba.'
    : defaultScope);
  write('guide-mode', vpn
    ? 'La modalidad se fija al abrir el coordinador. Los tres nodos se conectan por VPN para aportar sus ajustes en cada ronda.'
    : defaultGuide);
}
function select(run) {
  if (run?.id !== selection) {
    $('predictions').hidden = true;
    message('test-error', '');
    actionError = '';
  }
  if (run) selectedMode = run.mode;
  sponsor = !state?.vpn_mode && run?.mode === 'community' ? run.sponsor || 'project' : 'project';
  selection = run?.id || null;
  modeInputs.forEach(input => input.checked = input.value === selectedMode);
}

function update(next, forceLatest = false) {
  const initial = !state || state.vpn_mode !== next.vpn_mode;
  state = next;
  online = true;
  $('offline').hidden = true;
  displayRepo(next.repo);
  if (initial) {
    selectedMode = next.vpn_mode || 'community';
    displaySession(next.vpn_mode);
  }
  const profiles = next.accounts || [];
  const signature = profiles.map(a => a.id + ':' + a.balance).join(',');
  if ($('sponsor').dataset.history !== signature) {
    $('sponsor').dataset.history = signature;
    $('sponsor').replaceChildren(...profiles.map(a => new Option(accountNames[a.id] + ' · ' + a.balance, a.id)));
    $('accounts').replaceChildren();
    for (const a of profiles) {
      const k = document.createElement('dt'), v = document.createElement('dd');
      k.textContent = accountNames[a.id];
      v.textContent = a.balance + ' créditos';
      $('accounts').append(k, v);
    }
  }
  const runs = runList();
  if (next.active || initial || forceLatest) {
    const latest = next.active || (initial ? runs[0] : runs.find(r => r.mode === selectedMode));
    select(latest);
    if (latest) $('rounds').value = latest.rounds;
  } else if (selection && !runs.some(r => r.id === selection)) {
    select(runs.find(r => r.mode === selectedMode));
  }
  render();
}

function renderNetwork(run, rounds) {
  const status = run?.status || 'idle';
  const vpn = run?.transport ? run.transport === 'vpn' : !!state?.vpn_mode;
  const track = vpn && state?.vpn_mode && (!run || status === 'running');
  const localData = vpn && selectedMode === 'federated' &&
    (run ? run.data_source === 'local_files' : state?.require_local_data);
  write('network-kind', vpn ? '3 puestos por VPN' : '3 nodos en una Mac');
  write('data-kind', localData ? '3 lotes propios' : '160 ejemplos sintéticos');
  const simulated = modes[selectedMode].names.map((name,i) => ({
    name:selectedMode === 'community' && 'node'+(i+1) === sponsor ? accountNames.project : name
  }));
  const visibleNodes = run?.nodes?.length === 3 ? run.nodes : simulated;
  $('map').dataset.state = status;
  $('status').dataset.state = status;
  write('status', !online ? 'Sin conexión' : statuses[status]);
  visibleNodes.forEach((node, i) => {
    const row = $('nodes').children[i];
    row.querySelector('b').textContent = selectedMode === 'community' && node.account ? accountNames[node.account] : node.name;
    row.querySelector('span').textContent = node.samples && !(localData && !node.round)
      ? node.samples + (node.samples === 1 ? ' ejemplo' : ' ejemplos')
      : {private:'Equipo interno', federated:'Datos locales', community:'Comunidad'}[selectedMode];
    const detail = row.querySelector('small');
    if (track && !node.round) {
      detail.textContent = state.online?.[i] ? 'En línea' : 'Esperando';
    } else if (status === 'running') {
      detail.textContent = node.round ? 'Ronda ' + node.round : 'Preparando';
    } else if (selectedMode === 'community') {
      const estimate = !run;
      const credits = estimate ? rounds : node.credits;
      detail.textContent = credits + (credits === 1 ? ' crédito' : ' créditos') + (estimate ? (credits === 1 ? ' previsto' : ' previstos') : '');
    } else {
      detail.textContent = '';
    }
  });
  const count = run?.rounds || rounds;
  const current = run?.round || 0;
  const history = run?.history || [];
  const recorded = history.at(-1)?.round || 0;
  write('round', 'Ronda ' + current + ' de ' + count);
  write('seconds', run ? seconds.format(run.seconds) + ' s' : 'Sin iniciar');
  const progress = $('progress');
  if (progress.childElementCount !== count) {
    progress.replaceChildren(...Array.from({length:count}, () => document.createElement('b')));
  }
  [...progress.children].forEach((part, index) => {
    part.className = index < recorded ? 'done' : (index === recorded && status === 'running' ? 'working' : '');
  });
  const base = history.find(point => point.round === 0);
  const last = recorded ? history.at(-1) : null;
  const score = point => point ? point.correct + ' / ' + point.total : '—';
  write('before', score(base));
  write('after', score(last));
  const delta = base && last ? last.correct - base.correct : null;
  write('delta', delta === null ? '—' : (delta > 0 ? '+' : '') + delta);
  $('delta').classList.toggle('positive', delta > 0);
  let caption = last
    ? 'Aciertos en las mismas ' + last.total + ' consultas de prueba. Última evaluación en la ronda ' + recorded + '.'
    : 'La evaluación usa otras 40 consultas ficticias.';
  if (track) {
    const count = state.online?.filter(Boolean).length ?? 0;
    caption = count + ' de 3 en línea. El coordinador espera hasta 120 s por ronda.';
  }
  write('caption', caption);
}

function renderReport(run, runs) {
  $('reports').hidden = !runs.length;
  if (!runs.length) return;
  const menu = $('history');
  const signature = runs.map(r => r.id + r.status).join(',');
  if (menu.dataset.signature !== signature) {
    menu.dataset.signature = signature;
    menu.replaceChildren(new Option('Elegí un entrenamiento', ''));
    menu.options[0].disabled = true;
    runs.forEach(r => {
      const hint = r.status === 'completed' ? r.rounds + (r.rounds === 1 ? ' ronda' : ' rondas') : statuses[r.status];
      menu.add(new Option(modes[r.mode].title + ' · ' + hint + ' · ' + r.id.slice(0, 6), r.id));
    });
  }
  menu.value = selection || '';
  menu.disabled = pending || !!state.active;
  const complete = run?.status === 'completed';
  $('results').hidden = !complete;
  $('test-action').disabled = !complete || !online || pendingTest || pending;
  write('result-title', complete ? 'Modelo entrenado' : 'Entrenamientos');
  if (complete) {
    for (const file of ['patch', 'report', 'adapter']) {
      $(file).href = './api/runs/' + encodeURIComponent(run.id) + '/' + file;
    }
    const summary = [];
    const last = run.history.at(-1);
    if (Number.isInteger(last?.over_threshold) && Number.isInteger(last?.wrong_over_threshold)) {
      summary.push('Con un umbral del 90 %, el modelo atendería ' + last.over_threshold + ' de ' + last.total +
        ' consultas ficticias en local y se equivocaría en ' + last.wrong_over_threshold + '.');
    }
    if (run.mode === 'community') summary.push('Se descontaron ' + run.credits + ' créditos de prueba.');
    message('stage-note', summary.join(' '));
  } else {
    const notes = {
      running:'Cuando termine el entrenamiento, vas a poder comparar predicciones y descargar el parche.',
      failed:'No se completó el entrenamiento. Podés volver a intentarlo o revisar una versión anterior.',
      stopped:'El entrenamiento se detuvo. Podés empezar otro o elegir uno anterior.',
    };
    message('stage-note', notes[run?.status] || 'Elegí un entrenamiento del historial para consultar los resultados.');
  }
}

function getRounds() {
  const value = $('rounds').valueAsNumber;
  return Number.isInteger(value) && value >= 1 && value <= 12 ? value : null;
}
function render() {
  const runs = runList();
  const run = runs.find(r => r.id === selection);
  const active = !!state?.active;
  const locked = pending || active || !online;
  const rounds = getRounds();
  const cost = selectedMode === 'community' ? 3 * rounds : 0;
  const balance = state?.accounts?.find(a => a.id === sponsor)?.balance ?? state?.balance;
  write('balance', balance ?? '—');
  $('sponsor-row').hidden = selectedMode !== 'community' || !!state?.vpn_mode || !state?.accounts;
  $('sponsor').value = sponsor;
  $('sponsor').disabled = locked;
  const insufficient = state && cost > balance;
  $('modes').disabled = locked;
  $('rounds').disabled = locked;
  $('minus').disabled = locked || !rounds || rounds === 1;
  $('plus').disabled = locked || !rounds || rounds === 12;
  $('start').hidden = active;
  $('start').disabled = locked || insufficient || !rounds;
  $('stop').hidden = !active;
  $('stop').disabled = pending || !online;
  write('price-label', active ? 'Costo al terminar' : 'Costo estimado');
  write('price', rounds ? cost + ' créditos' : '—');
  const reason = !rounds ? 'Elegí entre 1 y 12 rondas.' : insufficient
    ? 'El saldo de prueba no alcanza. Reducí las rondas o elegí otra modalidad.' : '';
  message('warning', actionError || reason || run?.error);
  renderNetwork(run, rounds || 0);
  renderReport(run, runs);
}

function schedule(delay) {
  clearTimeout(timer);
  timer = setTimeout(refresh, delay ?? (state?.active ? 650 : 4500));
}
async function refresh() {
  const ticket = ++generation;
  try {
    const next = await request('state');
    if (ticket === generation) update(next);
  } catch {
    if (ticket === generation) {
      online = false;
      $('offline').hidden = false;
      render();
    }
  } finally {
    if (ticket === generation) schedule();
  }
}
async function action(path, data) {
  if (pending) return;
  pending = true;
  clearTimeout(timer);
  ++generation;
  actionError = '';
  render();
  try {
    update(await request(path, data), true);
  } catch (error) {
    actionError = error.message;
  } finally {
    pending = false;
    render();
    schedule(500);
  }
}

$('modes').addEventListener('change', event => {
  selectedMode = event.target.value;
  actionError = '';
  select(runList().find(r => r.mode === selectedMode));
  render();
});
$('sponsor').addEventListener('change', () => {
  const id = $('sponsor').value;
  const limit = Math.floor(state.accounts.find(a => a.id === id).balance / 3);
  select(null);
  sponsor = id;
  if (limit > 0) $('rounds').value = Math.min(limit, getRounds() || 8, 12);
  render();
});
$('history').addEventListener('change', event => {
  const run = runList().find(r => r.id === event.target.value);
  if (!run) return;
  select(run);
  $('rounds').value = run.rounds;
  render();
});
function adjust() {
  actionError = '';
  render();
}
$('minus').addEventListener('click', () => { $('rounds').stepDown(); adjust(); });
$('plus').addEventListener('click', () => { $('rounds').stepUp(); adjust(); });
$('rounds').addEventListener('input', adjust);
$('start').addEventListener('click', () => {
  const rounds = getRounds();
  if (rounds) action('start', {mode:selectedMode, sponsor, rounds, budget:selectedMode === 'community' ? rounds * 3 : 0});
});
$('stop').addEventListener('click', () => action('stop', {}));

$('sample').addEventListener('input', () => {
  $('predictions').hidden = true;
  message('test-error', '');
  $('sample').setCustomValidity('');
});
$('test').addEventListener('submit', async event => {
  event.preventDefault();
  const text = $('sample').value.trim();
  if (!text) {
    $('sample').setCustomValidity('Escribí un mensaje de prueba.');
    $('sample').reportValidity();
    return;
  }
  const id = selection;
  if (pendingTest || !id) return;
  pendingTest = true;
  $('test-action').disabled = true;
  $('test-action').querySelector('span').textContent = 'Comparando…';
  $('predictions').hidden = true;
  message('test-error', '');
  try {
    const result = await request('predict', {id, text});
    if (selection !== id || text !== $('sample').value.trim()) return;
    write('base-label', labels[result.base_label]);
    write('tuned-label', labels[result.label]);
    write('base-confidence', 'Puntaje ' + pct.format(result.base_confidence));
    write('tuned-confidence', 'Puntaje ' + pct.format(result.confidence));
    $('predictions').hidden = false;
  } catch (error) {
    if (selection === id) message('test-error', error.message);
  } finally {
    pendingTest = false;
    $('test-action').querySelector('span').textContent = 'Comparar predicciones';
    render();
  }
});

refresh();
