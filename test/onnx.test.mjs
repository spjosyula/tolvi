import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { model, vectors, widen, widenTable } from '../tools/onnx.mjs';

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

// A protobuf message's fields, as field number -> its values in order: a BigInt for a varint, else the bytes.
function fields(b) {
  const out = {};
  let at = 0;
  const varint = () => {
    let n = 0n;
    for (let shift = 0n; ; shift += 7n) {
      assert.ok(at < b.length, 'the message ends inside a varint');
      const byte = b[at++];
      n |= BigInt(byte & 127) << shift;
      if (byte < 128) return n;
    }
  };
  const take = (n) => b.subarray(at, (at += n));
  while (at < b.length) {
    const key = Number(varint());
    const value = { 0: varint, 2: () => take(Number(varint())), 5: () => take(4) }[key & 7]();
    (out[key >> 3] ??= []).push(value);
  }
  assert.equal(at, b.length);
  return out;
}
const names = (list = []) => list.map(String);
const graphOf = (bytes) => fields(fields(bytes)[7][0]);
const initializer = (t) => fields(graphOf(model({ nodes: [], inputs: {}, initializers: { B: t }, output: [1] }))[5][0]);
// A ValueInfoProto as [name, element type, dims], a dim a BigInt or a name, and dims null for an unknown rank.
function info(b) {
  const { 1: [name], 2: [type] } = fields(b);
  const { 1: [elem], 2: shape } = fields(fields(type)[1][0]);
  const dims = shape && (fields(shape[0])[1] ?? []).map(fields).map((d) => d[1]?.[0] ?? String(d[2][0]));
  return [String(name), elem, dims ?? null];
}

test('each attribute kind is written in its own field with its type', () => {
  const attrs = { i: 3, neg: -1, l: [1, -2] };
  const node = fields(graphOf(model({ nodes: [{ op: 'Op', inputs: ['A'], attrs }], inputs: {}, output: [1] }))[1][0]);
  const [i, neg, l] = node[5].map(fields);
  assert.deepEqual([i[3], i[20]], [[3n], [2n]]);
  assert.deepEqual([neg[3], neg[20]], [[2n ** 64n - 1n], [2n]]);
  assert.deepEqual([l[8], l[20]], [[1n, 2n ** 64n - 2n], [7n]]);
  assert.throws(() => model({ nodes: [{ op: 'Op', inputs: [], attrs: { f: 0.5 } }], inputs: {}, output: [1] }));
});

test('a graph attribute holds its own nodes, initializers, inputs and outputs, and may be nested', () => {
  const inner = { nodes: [{ op: 'Identity', inputs: ['W'], outputs: ['in'] }], outputs: { in: ['float32', ['n', 2]] } };
  const body = {
    nodes: [{ op: 'If', inputs: ['c'], outputs: ['out'], attrs: { then_branch: inner, else_branch: inner } }],
    inputs: { i: ['int64', []], c: ['bool', []] },
    initializers: { k: [Uint8Array.of(7), []] },
    outputs: { c: ['bool', []], out: ['float32', null] },
  };
  const nodes = [{ op: 'Loop', inputs: ['', 'c'], attrs: { body } }];
  const loop = fields(graphOf(model({ nodes, inputs: {}, output: [1] }))[1][0]);
  const attr = fields(loop[5][0]);
  assert.deepEqual([names(attr[1]), attr[20]], [['body'], [5n]]);
  const g = fields(attr[6][0]);
  assert.deepEqual(g[11].map(info), [['i', 7n, []], ['c', 9n, []]]);
  assert.deepEqual(g[12].map(info), [['c', 9n, []], ['out', 1n, null]]);
  assert.deepEqual(names(fields(g[5][0])[8]), ['k']);
  const branches = fields(g[1][0])[5].map(fields);
  assert.deepEqual(names(branches.flatMap((b) => b[1])), ['then_branch', 'else_branch']);
  const then = fields(branches[0][6][0]);
  assert.deepEqual(names(fields(then[1][0])[1]), ['W']);
  assert.deepEqual(then[12].map(info), [['in', 1n, ['n', 2n]]]);
});

test('an omitted optional input keeps its place as an empty name', () => {
  const node = fields(graphOf(model({ nodes: [{ op: 'Op', inputs: ['A', '', 'C'] }], inputs: {}, output: [1] }))[1][0]);
  assert.deepEqual(names(node[1]), ['A', '', 'C']);
});

test('a graph input or output may have named dims or no rank, and an input may have no data', () => {
  const a = new Float32Array(6);
  const g = graphOf(model({
    nodes: [],
    inputs: { A: [a, [1, 2, 3], { shape: ['batch', 2, 'k'] }], U: [a, [6], { shape: null }], F: [a, [2, 3]], B: ['uint8', [4, 5]] },
    initializers: { B: [new Uint8Array(20), [4, 5]] },
    output: ['batch', 5],
  }));
  assert.deepEqual(g[11].map(info), [['A', 1n, ['batch', 2n, 'k']], ['U', 1n, null], ['F', 1n, [2n, 3n]], ['B', 2n, [4n, 5n]]]);
  assert.deepEqual(names(fields(g[5][0])[8]), ['B']);
  assert.deepEqual(g[12].map(info), [['Y', 1n, ['batch', 5n]]]);
});

test('the IR version and the opsets are 10, 21 and 1 unless given', () => {
  const graph = { nodes: [{ op: 'Op', domain: 'tolvi', inputs: [] }], inputs: {}, output: [1] };
  const read = (bytes) => {
    const m = fields(bytes);
    return [m[1], m[8].map(fields).map((o) => [String(o[1][0]), o[2][0]])];
  };
  assert.deepEqual(read(model(graph)), [[10n], [['', 21n], ['com.microsoft', 1n], ['tolvi', 1n]]]);
  assert.deepEqual(read(model({ ...graph, irVersion: 3, opsets: { '': 13, tolvi: 2 } })), [[3n], [['', 13n], ['com.microsoft', 1n], ['tolvi', 2n]]]);
});

test('each element type is written with its ONNX number and its raw bytes', () => {
  const cases = [
    [[Float32Array.of(1), [1]], 1n],
    [[Uint8Array.of(1, 2), [2]], 2n],
    [[Int8Array.of(-1), [1]], 3n],
    [[Uint16Array.of(0x1234), [1], { type: 'uint16' }], 4n],
    [[Int16Array.of(-2), [1]], 5n],
    [[Int32Array.of(-3), [1]], 6n],
    [[BigInt64Array.of(-4n), [1]], 7n],
    [[Uint8Array.of(1), [1], { type: 'bool' }], 9n],
    [[Uint16Array.of(0x3c00), [1]], 10n],
    [[Uint8Array.of(0x21, 0x03), [3], { type: 'int4' }], 22n],
  ];
  for (const [t, number] of cases) {
    const got = initializer(t);
    assert.deepEqual([got[1], got[2]], [t[1].map(BigInt), [number]]);
    assert.deepEqual(got[9], [Buffer.from(t[0].buffer)]);
  }
  assert.throws(() => initializer([Uint8Array.of(1), [1], { type: 'uint88' }]));
});

test('an initializer may be stored in int32_data or in a file beside the model', () => {
  const ints = initializer([Uint8Array.of(0, 127, 128, 255), [4], { store: 'int32_data' }]);
  assert.deepEqual(ints[5], [Buffer.from([0, 127, 128, 1, 255, 1])]);
  assert.equal(ints[9], undefined);
  const external = initializer([Uint8Array.of(1, 2), [2], { store: 'external' }]);
  assert.deepEqual(names(Object.values(fields(external[13][0])).flat()), ['location', 'B.data']);
  assert.deepEqual([external[14], external[9]], [[1n], undefined]);
  assert.throws(() => initializer([Uint8Array.of(1), [1], { store: 'inline' }]));
});

test('vectors writes the later runs and the external files of a model, and adds no key a plain one does not need', () => {
  const dir = mkdtempSync(join(tmpdir(), 'vectors-'));
  const out = vectors(dir);
  const plain = { nodes: [{ op: 'Op', inputs: ['A', 'B'] }], inputs: { A: [Float32Array.of(1), [1, 1]] }, output: [1] };
  const B = [Uint8Array.of(5, 6), [2], { store: 'external' }];
  out.add('plain', { engine: plain });
  out.add('more', {
    levels: ['basic'],
    engine: { ...plain, inputs: { ...plain.inputs, B: ['uint8', [2]] }, initializers: { B }, runs: [{ A: [Float32Array.of(2, 3), [2, 1]] }] },
  });
  out.done();
  const [a, b] = JSON.parse(readFileSync(join(dir, 'vectors.json')));
  const A = { type: 'float32', dims: [1, 1], file: 'plain.A.bin' };
  const side = { model: 'plain.onnx', inputs: { A } };
  assert.deepEqual(a, { name: 'plain', engine: side, stock: side });
  assert.deepEqual(b.levels, ['basic']);
  assert.deepEqual(b.engine, {
    model: 'more.onnx',
    inputs: { A: { ...A, file: 'more.A.bin' } },
    runs: [{ A: { type: 'float32', dims: [2, 1], file: 'more.1.A.bin' } }],
    externalData: [{ path: 'B.data', file: 'more.B.data' }],
  });
  assert.deepEqual(readFileSync(join(dir, 'more.1.A.bin')), Buffer.from(Float32Array.of(2, 3).buffer));
  assert.deepEqual(readFileSync(join(dir, 'more.B.data')), Buffer.from([5, 6]));
});
