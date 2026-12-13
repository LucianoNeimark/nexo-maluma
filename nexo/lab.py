"""Local, two-process proof of split fine-tuning. No network listeners."""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import tempfile
from time import perf_counter

from .placement import Link, Node, choose_pair
from .versions import commit, latest
from .weights import REVISION, ROOT, WEIGHTS, ready

CUT = 16
INTERRUPTED = 86
# Measured FP16 payload of this specific 160 + 40 example corpus.
EXPECTED_TRANSFER = 27_432_550


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def experiment():
    # Invalidate both the features and the adapter sequence when inputs change.
    files = [ROOT / 'data' / f'{part}.jsonl' for part in ('train', 'eval')]
    assets = ('config.json', 'tokenizer.json', 'tokenizer_config.json', 'added_tokens.json',
              'special_tokens_map.json', 'merges.txt', 'vocab.json')
    files += [WEIGHTS / f for f in assets if (WEIGHTS / f).is_file()]
    files += [Path(__file__).with_name(f) for f in ('model.py', 'stages.py')]
    return hashlib.sha256((REVISION + ''.join(map(digest, files))).encode()).hexdigest()


def inventory():
    # Read only the safetensors header. Budgets cover resident weights, not peak RAM.
    with (WEIGHTS / 'model.safetensors').open('rb') as f:
        size = int.from_bytes(f.read(8), 'little')
        if not 0 < size < 1_000_000:
            raise ValueError('Cabecera de pesos inválida.')
        tensors = json.loads(f.read(size))
    stages = [0, 0]
    for k, v in tensors.items():
        if k == '__metadata__':
            continue
        if k.startswith('model.layers.'):
            owner = int(k.split('.')[2]) >= CUT
        elif k.startswith(('model.embed_tokens.', 'model.norm.')):
            owner = k.startswith('model.norm.')
        else:
            raise ValueError(f'Peso sin asignar: {k}')
        start, end = v['data_offsets']
        stages[owner] += end - start
    return stages


def plan(path, sizes):
    # A real fleet should supply measurements. Defaults are local process budgets.
    if path:
        topology = json.loads(path.read_text())
        nodes = [Node(**n) for n in topology['nodes']]
        links = {(e['src'], e['dst']): Link(e['rtt_ms'], e['mbps']) for e in topology['links']}
    else:
        nodes = [Node('A', sizes[0], 1), Node('B', sizes[1], 1)]
        links = {('A', 'B'): Link(0, 1000)}
    return [n.name for n in choose_pair(nodes, links, *sizes, EXPECTED_TRANSFER)]


def atomic_json(path, data):
    pending = path.with_suffix('.tmp')
    pending.write_text(json.dumps(data, indent=2, allow_nan=False, ensure_ascii=False))
    pending.replace(path)


def compute(role, root, key, rounds, drop, scratch):
    # Each child imports MLX independently. The parent never creates a model.
    from .stages import Model, Prefix, Tail, prepare
    import mlx.core as mx
    import numpy as np

    start = perf_counter()
    features = root / 'features.safetensors'
    if role == 'prefix':
        model = Prefix()
        pending = root / 'partial.safetensors'
        model.export(pending)
        pending.replace(features)
        atomic_json(root / 'prefix.json', dict(experiment=key, sha256=digest(features),
                    bytes=features.stat().st_size, weights=model.net.base_bytes,
                    tensors=model.net.base_tensors, seconds=perf_counter() - start,
                    pid=os.getpid(), peak=mx.get_peak_memory()))
        return

    versions = root / 'versions'
    if role == 'tail':
        model = Tail(features)
        train, evaluation = model.train_data, model.eval_data
        completed, saved = latest(versions, key)
        if completed > rounds:
            raise ValueError("Este directorio ya tiene más rondas. Elegí otro.")
    else:
        model = Model()
        train, evaluation = prepare(model)
        completed, saved = 0, None

    weights = model.initial
    if saved is not None:
        scratch.write_bytes(saved)
        weights = model.load(scratch)
    base = model.evaluate_batches(model.initial, evaluation)
    elapsed = []
    for step in range(completed + 1, rounds + 1):
        t0 = perf_counter()
        weights, loss = model.train_batches(weights, train, step)
        if not np.isfinite(loss) or not np.isfinite(weights).all():
            raise ValueError("Actualización no finita.")
        elapsed.append(perf_counter() - t0)
        if role == 'tail':
            if step == drop:
                # Terminate this worker after compute but before publishing its update.
                os._exit(INTERRUPTED)
            model.save(weights, scratch)
            commit(versions, key, step, scratch.read_bytes())
    result = model.evaluate_batches(weights, evaluation)
    info = dict(pid=os.getpid(), experiment=key, resumed_from=completed, rounds=rounds,
                seconds_per_round=elapsed, initial=base['correct'], correct=result['correct'],
                total=result['total'], loss=result['loss'], seconds=perf_counter()-start,
                peak=mx.get_peak_memory())
    if role == 'tail':
        info.update(weights=model.net.base_bytes, tensors=model.net.base_tensors)
    else:
        last, payload = latest(versions, key)
        if last != rounds:
            raise ValueError("Falta el adaptador dividido.")
        scratch.write_bytes(payload)
        actual = model.load(scratch)
        info['max_abs_error'] = float(np.max(np.abs(actual - weights)))
        info['parameters'] = int(weights.size)
        np.testing.assert_allclose(actual, weights, rtol=1e-5, atol=1e-6)
    atomic_json(root / f'{role}.json', info)


def child(role, root, key, rounds, drop=None):
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        scratch = Path(tmp) / 'adapter.safetensors'
        job = mp.get_context('spawn').Process(target=compute, args=(role, root, key, rounds, drop, scratch))
        job.start()
        try:
            job.join(300)
            if job.is_alive():
                if role == 'tail':
                    return INTERRUPTED
                raise TimeoutError(f'{role} superó los 300 segundos')
            return job.exitcode
        finally:
            if job.is_alive():
                job.terminate()
                job.join()
            job.close()


def local_profile():
    import subprocess
    profile = dict(architecture=platform.machine(), threads=os.cpu_count())
    if platform.system() == 'Darwin':
        profile['memory'] = int(subprocess.check_output(['/usr/sbin/sysctl', '-n', 'hw.memsize']))
        profile['chip'] = subprocess.check_output(
            ['/usr/sbin/sysctl', '-n', 'machdep.cpu.brand_string'], text=True).strip()
    return profile


def run(root, rounds, drop=None, compare=False, topology=None, stage='both'):
    os.environ['HF_HUB_OFFLINE'] = '1'
    if not ready():
        raise ValueError('Primero ejecutá ./nexo.sh setup.')
    if not 1 <= rounds <= 12:
        raise ValueError('Elegí de 1 a 12 rondas.')
    if stage not in ('prefix', 'tail', 'both') or (stage == 'prefix' and (drop or compare)):
        raise ValueError("El corte y la comparación solo corresponden al ajuste.")
    key = experiment()
    sizes = inventory()
    a, b = plan(topology, sizes)
    root.mkdir(parents=True, exist_ok=True)
    last, _ = latest(root / 'versions', key)
    if last > rounds or (drop is not None and not last < drop <= rounds):
        raise ValueError('La ronda debe estar pendiente.')
    print(f'Ensayo local · {a} capas 0–15 · {b} capas 16–23 · pesos en bytes {sizes}', flush=True)
    t0 = perf_counter()
    cached = (root / 'prefix.json').exists()
    if not cached and stage == 'tail':
        raise ValueError("Traé prefix.json y features.safetensors del primer equipo.")
    if not cached and child('prefix', root, key, rounds):
        raise RuntimeError("Falló el prefijo.")
    prefix = json.loads((root / 'prefix.json').read_text())
    if (prefix['experiment'] != key or prefix['sha256'] != digest(root / 'features.safetensors')
            or prefix['bytes'] != (root / 'features.safetensors').stat().st_size):
        raise ValueError("Caché alterada o incompatible. Elegí un nuevo directorio.")
    print(f"Activaciones · {prefix['bytes']:,} bytes · {'reutilizadas' if cached else 'calculadas'}", flush=True)
    if prefix['weights'] != sizes[0]:
        raise ValueError('Tamaño de prefijo incorrecto.')
    if stage == 'prefix':
        return dict(prefix=prefix, profile=local_profile())
    code = child('tail', root, key, rounds, drop)
    restarted = code == INTERRUPTED or code < 0
    if restarted:
        after, _ = latest(root / 'versions', key)
        print(f'Corte · nuevo proceso desde la versión {after}', flush=True)
        code = child('tail', root, key, rounds)
    if code:
        raise RuntimeError("El proceso de ajuste falló. Se conserva la última versión completa.")
    tail = json.loads((root / 'tail.json').read_text())
    if [prefix['weights'], tail['weights']] != sizes:
        raise ValueError("Los fragmentos cargados no coinciden con el inventario.")
    report = dict(split_seconds=perf_counter()-t0, cached=cached, restarted=restarted,
                  prefix=prefix, tail=tail, profile=local_profile(), planned_pair=[a, b],
                  new_rounds=rounds-last, starting_version=last)
    if compare:
        t0 = perf_counter()
        if child('reference', root, key, rounds):
            raise RuntimeError('No se pudo verificar la equivalencia con el modelo entero.')
        report['reference_seconds'] = perf_counter()-t0
        report['cold_uninterrupted'] = not cached and not restarted and last == 0
        reference = json.loads((root / 'reference.json').read_text())
        if reference['correct'] != tail['correct'] or abs(reference['loss'] - tail['loss']) > 1e-5:
            raise ValueError('La evaluación difiere de la referencia.')
        report['reference'] = reference
    atomic_json(root / 'metrics.json', report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=ROOT / 'runs' / 'lab')
    p.add_argument('--rounds', type=int, default=2, help='Total acumulado de rondas')
    p.add_argument('--drop', type=int, help='Cortar el proceso antes de guardar esta ronda')
    p.add_argument('--compare', action='store_true', help='Cargar el modelo completo aparte para verificar')
    p.add_argument('--stage', choices=('prefix', 'tail', 'both'), default='both',
                   help='Solo generar, solo consumir la caché o ejecutar ambas etapas en local')
    p.add_argument('--topology', type=Path, help='Perfiles para simular la elección del par local')
    args = p.parse_args()
    try:
        report = run(args.out, args.rounds, args.drop, args.compare, args.topology, args.stage)
    except (ValueError, OSError, RuntimeError) as error:
        p.error(str(error))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
