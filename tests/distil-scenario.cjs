// Pruebas locales de la simulación. No se necesitan navegadores ni servidores.
'use strict';
const {test} = require('node:test');
const assert = require('node:assert/strict');
require('../web/distil-student.js');
require('../web/distil-scenario.js');
const {scene, plan, view, toggle, advance, outage, join, total} = globalThis.NexoScenario;
const {measure, examples} = globalThis.NexoStudent;
const sum = xs => xs.reduce((a, b) => a + b, 0);
const wh = (watts, ms) => watts * ms / 3_600_000;
const near = (actual, expected) => assert.ok(Math.abs(actual - expected) < 1e-10,
  `Se esperaba ${expected} Wh y se obtuvo ${actual} Wh`);

function checkProgress(s) {
  const snapshot = view(s);
  assert.equal(sum(s.byCity), s.done);
  assert.equal(s.done + snapshot.outstanding, total);
  assert.equal(sum(snapshot.cityJobs), snapshot.jobs.length);
  assert.ok(snapshot.jobs.length <= snapshot.outstanding);
  assert.ok(snapshot.cityJobs.every((jobs, r) => jobs <= snapshot.ready[r]));
  const student = measure(s.done);
  assert.equal(student.done, s.done);
  assert.equal(student.total, total);
  assert.equal(student.agreement, student.done);
  assert.deepEqual(student.rows.slice(0, s.done).map(x => x.id),
    examples.slice(0, s.done).map(x => x.id));
}

test('El reparto cubre las capas 0–47 una sola vez y cabe en cada perfil', () => {
  const gib = 2 ** 30;
  const block = 550537216, head = 1557135360, finalNorm = 10240;
  for (const r of [0, 1, 2]) {
    for (const tier of [null, 'light', 'normal']) {
      const parts = plan(r, tier);
      assert.equal(parts.length, tier ? 4 : 3);
      assert.equal(parts.filter(p => p.mine).length, tier ? 1 : 0);
      let next = 0;
      for (const p of parts) {
        assert.equal(p.start, next);
        assert.ok(Number.isInteger(p.layers) && p.layers > 0);
        assert.equal(p.end + 1, p.start + p.layers);
        assert.ok(p.weights <= p.memory && p.watts > 0);
        const extra = p.start === 0 || p.end === 47 ? head : 0;
        const rest = p.weights * gib - p.layers * block - extra;
        // La aproximación puede omitir los 10 KiB de la normalización final.
        assert.ok(rest === 0 || (p.end === 47 && rest === finalNorm),
          `Pesos inesperados en capas ${p.start}–${p.end} de la región ${r}`);
        if (p.mine) assert.deepEqual([p.memory, p.watts], tier === 'light' ? [4, 16] : [8, 28]);
        next = p.end + 1;
      }
      assert.equal(next, 48);
    }
  }
});

for (const [size, ready, rounds, duration, watts] of [
  [3,  [1, 0, 0], 16, 5036, 100],
  [12, [2, 1, 1],  4, 5068, 405],
  [48, [6, 5, 5],  1, 5068, 1625],
]) {
  test(`${size} equipos terminan los 16 ejemplos sin duplicar rondas ni créditos`, () => {
    const s = scene(size);
    assert.equal(total, 16);
    assert.deepEqual(view(s).ready, ready);
    assert.deepEqual(view(s).online, ready.map(n => 3 * n));
    assert.equal(view(s).roundsLeft, rounds);
    assert.equal(view(s).duration, duration);
    checkProgress(s);
    toggle(s);
    for (let i = 0; i < rounds; i++) {
      advance(s, duration - 1);
      assert.equal(s.done, i * sum(ready));
      advance(s, 1);
      assert.deepEqual(s.byCity, ready.map(n => (i + 1) * n));
      assert.equal(view(s).roundsLeft, rounds - i - 1);
      checkProgress(s);
    }
    assert.equal(s.done, total);
    assert.equal(s.rounds, rounds);
    assert.equal(s.elapsed, duration * rounds);
    near(s.energy, wh(watts, s.elapsed));
    assert.equal(s.personal, 0);
    assert.equal(s.active, false);
    const finished = structuredClone(s);
    toggle(s); join(s, 'normal'); advance(s, 50_000); outage(s, 0);
    assert.deepEqual(s, finished);
  });
}

test('En pausa se conserva la fracción de ronda, sin más consumo ni entrenamiento', () => {
  const s = scene();
  toggle(s);
  advance(s, 1500);
  toggle(s);
  const paused = structuredClone(s);
  advance(s, 20_000);
  assert.deepEqual(s, paused);
  toggle(s);
  advance(s, view(s).duration - 1500);
  assert.equal(s.done, 4);
  assert.equal(s.lost, 0);
  near(s.energy, wh(405, 5068));
  checkProgress(s);
});

test('Sin tríos disponibles el corte detiene el ensayo hasta una reanudación explícita', () => {
  const s = scene(3);
  toggle(s);
  advance(s, 5036);
  advance(s, 1000);
  outage(s, 0);
  assert.equal(s.active, false);
  assert.equal(s.lost, 1);
  assert.equal(s.clock, 0);
  assert.equal(s.done, 1);
  assert.deepEqual(view(s).online, [2, 0, 0]);
  assert.equal(view(s).groups, 0);
  toggle(s); advance(s, 9000);
  outage(s, 0); advance(s, 9000);
  assert.equal(s.active, false);
  assert.equal(s.elapsed, 6036);
  toggle(s); advance(s, 5036);
  assert.equal(s.done, 2);
  near(s.energy, wh(100, 5036 * 2 + 1000));
  checkProgress(s);
});

test('Una ronda interrumpida consume energía pero solo se acreditan los casos confirmados', () => {
  const s = scene(12);
  toggle(s);
  advance(s, 5068); advance(s, 2000);
  const checkpoint = measure(s.done);
  outage(s, 1);
  assert.equal(s.clock, 0);
  assert.equal(s.lost, 1);
  assert.equal(s.active, true);
  assert.deepEqual(measure(s.done), checkpoint);
  assert.deepEqual(view(s).ready, [2, 0, 1]);
  advance(s, 5068);
  assert.equal(s.done, 7);
  outage(s, 1);
  assert.equal(s.lost, 1);
  advance(s, 5068); advance(s, 5068);
  assert.deepEqual(view(s).cityJobs, [1, 0, 0]);
  advance(s, 5036);
  assert.deepEqual(s.byCity, [9, 3, 4]);
  assert.equal(s.done, 16);
  assert.equal(s.rounds, 5);
  near(s.energy, wh(405, 5068 * 3 + 2000) + wh(299, 5068) + wh(100, 5036));
  checkProgress(s);
});

test('El voluntario consume solo con consentimiento, una vez por ronda, y puede retirarse', () => {
  const s = scene(12);
  toggle(s);
  advance(s, 5068);
  assert.equal(s.personal, 0);
  join(s, 'light');
  assert.deepEqual(view(s).online, [7, 3, 3]);
  advance(s, 1000); join(s, 'light');
  assert.equal(s.clock, 1000);
  near(s.personal, wh(16, 1000));
  join(s, null);
  assert.equal(s.lost, 1);
  assert.equal(s.done, 4);
  advance(s, 5068);
  near(s.personal, wh(16, 1000));
  assert.deepEqual(view(s).online, [6, 3, 3]);
  join(s, 'normal');
  outage(s, 0);
  // Queda otro trío de la ciudad, pero la réplica del voluntario está caída.
  assert.equal(view(s).cityJobs[0], 1);
  advance(s, 5068);
  near(s.personal, wh(16, 1000));
  outage(s, 0);
  advance(s, 5068);
  advance(s, 5036);
  near(s.personal, wh(16, 1000) + wh(28, 5068 + 5036));
  near(s.energy, wh(405, 5068 * 3 + 1000) + wh(305, 5068) + wh(100, 5036) + s.personal);
  assert.equal(s.tier, null);
  assert.equal(s.done, total);
  checkProgress(s);
});

test('Entradas fuera de la maqueta no alteran los totales', () => {
  for (const bad of [1, 9, 49, '12', null]) assert.throws(() => scene(bad), RangeError);
  const s = scene(3);
  toggle(s);
  const before = structuredClone(s);
  for (const bad of [0, -10, NaN, Infinity, '1']) advance(s, bad);
  for (const r of [1, 2, -1, 0.5, '0']) outage(s, r);
  for (const bad of ['otro', true, false, 1]) join(s, bad);
  assert.deepEqual(s, before);
});
