// Ejecutar desde la raíz del repositorio con node --test tests/distil-student.cjs
'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
require('../web/distil-student.js');
const {examples, measure} = globalThis.NexoStudent;

test('Las 16 consultas ficticias forman ocho pares con respuestas invertidas', () => {
  assert.equal(examples.length, 16);
  assert.equal(new Set(examples.map(e => e.question)).size, 16);
  assert.ok(Object.isFrozen(examples));
  for (let i = 0; i < examples.length; i += 2) {
    const [a, b] = examples.slice(i, i + 2);
    assert.ok(Object.isFrozen(a) && Object.isFrozen(b));
    assert.equal(a.stem, b.stem);
    assert.equal(a.correct, b.alternative);
    assert.equal(a.alternative, b.correct);
    assert.notEqual(a.correct, b.correct);
  }
});

test('La probabilidad del profesor se normaliza entre las dos palabras', () => {
  const {rows} = measure(0);
  // P(referencia) = exp(-NLL referencia) / suma de las dos probabilidades.
  // Caso 12, "video" frente a "audio", medido con el prefijo de referencia.
  const ref = Math.exp(-7.4882804876844915);
  const alt = Math.exp(-8.444348526624921);
  assert.ok(Math.abs(rows[11].teacher - ref / (ref + alt)) < 1e-12);
  assert.equal(examples[11].correct, 'video');
  assert.ok(rows.every(row => row.student === 0.5));
  assert.equal(measure(0).agreement, 0);
});

test('Cada paso ajusta solo los primeros n casos y cuenta preferencias estrictas', () => {
  const initial = measure(0).rows;
  for (let n = 0; n <= 16; n++) {
    const result = measure(n);
    assert.equal(result.done, n);
    assert.equal(result.total, 16);
    assert.equal(result.rows.length, 16);
    let agree = 0;
    result.rows.forEach(({id, teacher, student}, i) => {
      assert.equal(id, i + 1);
      assert.equal(id, examples[i].id);
      assert.equal(teacher, initial[i].teacher);
      assert.ok(teacher > 0 && teacher < 1 && student > 0 && student < 1);
      if (i < n && ((teacher > 0.5 && student > 0.5) || (teacher < 0.5 && student < 0.5))) {
        agree++;
      }
      if (i >= n + (n % 2)) assert.equal(student, 0.5);
    });
    assert.equal(result.agreement, agree);
  }
  // La segunda consulta comparte palabras con la primera. Antes de verla,
  // el modelo se inclina por la palabra del primer ejemplo y se equivoca.
  assert.ok(measure(1).rows[1].student < 0.5);
  assert.ok(measure(2).rows[1].student > 0.5);
});

test('El alumno imita preferencias blandas, sin evaluar generalización', () => {
  const after = measure(16);
  const error = rows => rows.reduce((s, r) => s + (r.teacher - r.student) ** 2, 0);
  assert.ok(error(after.rows) < error(measure(0).rows));
  assert.equal(after.agreement, 16);
  assert.ok(Math.abs(after.rows[11].student - after.rows[11].teacher) < 0.02);
  after.rows[0].student = 0;
  assert.ok(measure(16).rows[0].student > 0.5);
  assert.deepEqual(measure(7), measure(7));
});

test('La única entrada admitida es un entero entre cero y dieciséis', () => {
  for (const v of [-1, 17, 3.1, NaN, Infinity, undefined, null, true, '3', {}, []]) {
    assert.throws(() => measure(v), RangeError);
  }
});
