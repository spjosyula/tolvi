import { test } from 'node:test';
import assert from 'node:assert/strict';
import { model, widen, widenTable } from '../tools/onnx.mjs';

const hex = (n) => `0x${n.toString(16).padStart(8, '0')}`;
const isNaN16 = (x) => (x & 0x7c00) === 0x7c00 && (x & 0x3ff) !== 0;

// V8's own reading of an fp16 pattern, widened to float32 and returned as its bits. Only for patterns that are not
// NaN: a NaN read through a Number may lose its payload or signalling bit, but every other fp16 value is exact as a
// Number and as a float32.
function v8Widen(x) {
  const value = new Float16Array(Uint16Array.of(x).buffer)[0];
  return new Uint32Array(Float32Array.of(Math.fround(value)).buffer)[0];
}

test('widen gives V8\'s float32 bits for every fp16 pattern that is not NaN', () => {
  let checked = 0;
  for (let x = 0; x < 65536; x++) {
    if (isNaN16(x)) continue;
    assert.equal(hex(widen(x)), hex(v8Widen(x)), `pattern 0x${x.toString(16)}`);
    checked++;
  }
  assert.equal(checked, 65536 - 2046);
});

test('widen keeps every NaN\'s sign, payload and quiet bit', () => {
  for (let x = 0; x < 65536; x++) {
    if (!isNaN16(x)) continue;
    const want = (((x & 0x8000) << 16) | 0x7f800000 | ((x & 0x3ff) << 13)) >>> 0;
    assert.equal(hex(widen(x)), hex(want), `pattern 0x${x.toString(16)}`);
  }
  assert.equal(hex(widen(0x7c01)), '0x7f802000'); // signalling stays signalling
  assert.equal(hex(widen(0xfe00)), '0xffc00000'); // quiet and negative
});

test('widen keeps the sign of zero and the extremes', () => {
  assert.equal(hex(widen(0x0000)), '0x00000000');
  assert.equal(hex(widen(0x8000)), '0x80000000');
  assert.equal(hex(widen(0x0001)), '0x33800000'); // 2^-24, the smallest subnormal
  assert.equal(hex(widen(0x7bff)), '0x477fe000'); // 65504, the largest finite
  assert.equal(hex(widen(0x7c00)), '0x7f800000');
  assert.equal(hex(widen(0xfc00)), '0xff800000');
});

test('widenTable writes the bits, not values, so a signalling NaN survives', () => {
  const table = widenTable(Uint16Array.of(0x3c00, 0x7c01, 0xfd23, 0x8000));
  assert.deepEqual([...new Uint32Array(table.buffer)].map(hex), ['0x3f800000', '0x7f802000', '0xffa46000', '0x80000000']);
});

test('a Uint16Array initializer is written as a float16 tensor holding its raw little-endian bits', () => {
  const h = Uint16Array.of(0x7c01, 0x8000, 0x3c00);
  const bytes = model({
    nodes: [{ op: 'Cast', inputs: ['B'], attrs: { to: 1 } }],
    inputs: {},
    initializers: { B: [h, [3]] },
    output: [3],
  });
  // TensorProto: data_type (field 2) is 10, then raw_data (field 9) holds the six bytes as they are.
  assert.ok(bytes.includes(Buffer.from([0x10, 0x0a])));
  assert.ok(bytes.includes(Buffer.from([0x4a, 0x06, 0x01, 0x7c, 0x00, 0x80, 0x00, 0x3c])));
});

test('a model imports version 1 of com.microsoft and of each domain its nodes use', () => {
  const graph = { nodes: [{ op: 'Op', domain: 'tolvi', inputs: ['A'] }], inputs: {}, output: [1] };
  // OperatorSetIdProto (ModelProto field 8): domain (field 1), version (field 2).
  const opset = (domain) => Buffer.concat([Buffer.from([0x42, domain.length + 4, 0x0a, domain.length]), Buffer.from(domain), Buffer.from([0x10, 1])]);
  const both = model(graph);
  assert.ok(both.includes(opset('com.microsoft')));
  assert.ok(both.includes(opset('tolvi')));
  const plain = model({ ...graph, nodes: [{ op: 'Op', inputs: ['A'] }] });
  assert.ok(plain.includes(opset('com.microsoft')));
  assert.ok(!plain.includes('tolvi'));
});
