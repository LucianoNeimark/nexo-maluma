// Experimento cerrado de Nube. Qwen2.5 14B ajustado evaluó dos palabras al
// final de cada prefijo. Solo se conservan las diferencias entre sus logits.
// Se mide imitación sobre lo ya visto, sin generación libre ni validación.
(() => {
  'use strict';

  // Prefijo, opciones en un orden fijo para ambas preguntas, luego cada
  // pregunta con el margen logit(referencia) − logit(alternativa).
  const pairs = [
    ['Abrí la etiqueta y cambiá el', 'color', 'nombre',
      'La etiqueta está roja y la quiero verde. ¿Qué cambio?', 8.901325225830078,
      'Quiero renombrar una etiqueta. ¿Qué cambio?', 10.875680923461914],
    ['Abrí el recordatorio y ajustá la', 'fecha', 'hora',
      '¿Cómo paso el aviso del lunes al martes?', 5.706336975097656,
      '¿Cómo muevo el aviso de 5 a 6 pm?', 6.887113571166992],
    ['Entrá en tu perfil y actualizá el', 'correo', 'teléfono',
      'Cambié de email. ¿Qué actualizo?', 8.22824764251709,
      'Cambié de número para los SMS. ¿Qué actualizo?', 4.784128189086914],
    ['Tocá Crear y elegí una', 'nota', 'lista',
      '¿Cómo guardo un párrafo de ideas?', 5.020030975341797,
      '¿Qué creo para ir tachando las compras una por una?', 3.217805862426758],
    ['Abrí el título y modificá el', 'texto', 'tamaño',
      'El título tiene una palabra mal escrita. ¿Qué modifico?', 4.858884811401367,
      'La letra del título se ve diminuta. ¿Qué modifico?', 5.380500793457031],
    ['Tocá Grabar y elegí', 'audio', 'video',
      'Quiero grabar solo mi voz, sin cámara. ¿Qué elijo?', 6.781907558441162,
      'Quiero grabar cara y voz. ¿Qué elijo?', 0.9560680389404297],
    ['Abrí el documento y elegí la opción de', 'editar', 'compartir',
      '¿Cómo corrijo un párrafo?', 6.6299848556518555,
      '¿Cómo dejo que otra persona lo lea?', 5.164628982543945],
    ['Abrí la tarea y elegí prioridad', 'alta', 'baja',
      'Es lo más urgente. ¿Qué prioridad uso?', 8.177858352661133,
      'Puede quedar para el final. ¿Qué prioridad uso?', 5.442722320556641],
  ];

  const sigmoid = x => 1 / (1 + Math.exp(-x));
  const examples = [];
  const samples = [];
  for (const [stem, left, right, first, m1, second, m2] of pairs) {
    for (const [question, margin, isLeft] of [[first, m1, true], [second, m2, false]]) {
      const id = examples.length + 1;
      examples.push(Object.freeze({
        id, question, stem, correct: isLeft ? left : right, alternative: isLeft ? right : left,
      }));
      // La distribución se normaliza solo entre estas dos opciones.
      const teacher = sigmoid(margin);
      const targetLeft = isLeft ? teacher : 1 - teacher;
      // Una regresión logística por prefijo, con indicadores de palabras.
      // La entrada solo identifica el prefijo dado y las palabras de la pregunta.
      const words = new Set(question.toLowerCase().match(/[\p{L}\p{N}]+/gu));
      const keys = Array.from(words, word => stem + '|' + word);
      samples.push({id, keys, scale: 1 / Math.sqrt(keys.length), targetLeft, teacher, isLeft});
    }
  }

  function measure(n) {
    if (!Number.isInteger(n) || n < 0 || n > samples.length) {
      throw new RangeError('Se requiere una cantidad entera de 0 a 16.');
    }
    // Cada llamada reproduce el ajuste desde cero sobre los primeros n casos.
    // El gradiente de entropía cruzada usa la probabilidad del profesor.
    const weights = new Map();
    const predictLeft = ({keys, scale}) =>
      sigmoid(keys.reduce((sum, key) => sum + (weights.get(key) || 0), 0) * scale);
    for (let epoch = 0; epoch < 160; epoch++) {
      for (let i = 0; i < n; i++) {
        const sample = samples[i];
        const step = (sample.targetLeft - predictLeft(sample)) * sample.scale;
        for (const key of sample.keys) weights.set(key, (weights.get(key) || 0) + step);
      }
    }
    const rows = samples.map(sample => {
      const left = predictLeft(sample);
      const student = sample.isLeft ? left : 1 - left;
      return {id: sample.id, teacher: sample.teacher, student};
    });
    const agreement = rows.slice(0, n).filter(
      ({teacher, student}) => (teacher - 0.5) * (student - 0.5) > 0
    ).length;
    return {done: n, agreement, total: rows.length, rows};
  }

  globalThis.NexoStudent = Object.freeze({measure, examples: Object.freeze(examples)});
})();
