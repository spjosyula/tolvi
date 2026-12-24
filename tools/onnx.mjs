import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// Writes the ONNX models of the sets' model generators and of tools/exact.mjs: fixed shapes, int attributes, float,
// float16, uint8 and int32 tensors, opset 21, and version 1 of com.microsoft and of any other domain the nodes use.
// Protobuf by hand, so the bytes depend on nothing outside this repository but the pinned Node.

// A Uint16Array is a float16 tensor everywhere in this file: its elements are the fp16 bit patterns, written as they
// are. No value ever passes through a Number, which could change a NaN's payload or signalling bit.
const TYPES = { Float32Array: [1, 'float32'], Uint8Array: [2, 'uint8'], Int32Array: [6, 'int32'], Uint16Array: [10, 'float16'] };

const varint = (n) => {
  const out = [];
  for (; n > 127; n = Math.floor(n / 128)) out.push((n % 128) | 128);
  out.push(n);
  return Buffer.from(out);
};
const int = (field, n) => Buffer.concat([varint(field * 8), varint(n)]);
const bytes = (field, b) => Buffer.concat([varint(field * 8 + 2), varint(b.length), b]);
const text = (field, s) => bytes(field, Buffer.from(s));
const each = (field, list, encode) => Buffer.concat(list.map((x) => encode(field, x)));
const raw = (data) => Buffer.from(data.buffer, data.byteOffset, data.byteLength);

const tensor = (name, [data, dims]) =>
  Buffer.concat([each(1, dims, int), int(2, TYPES[data.constructor.name][0]), text(8, name), bytes(9, raw(data))]);

const valueInfo = (name, type, dims) => {
  const shape = each(1, dims, (field, d) => bytes(field, int(1, d)));
  return Buffer.concat([text(1, name), bytes(2, bytes(1, Buffer.concat([int(1, type), bytes(2, shape)])))]);
};

const node = ({ op, inputs, outputs = ['Y'], domain = '', attrs = {} }) =>
  Buffer.concat([
    each(1, inputs, text),
    each(2, outputs, text),
    text(4, op),
    ...Object.entries(attrs).map(([name, i]) => bytes(5, Buffer.concat([text(1, name), int(3, i), int(20, 2)]))),
    text(7, domain),
  ]);

// A model with float output Y. `inputs` and `initializers` map names to [typed array, dims].
export function model({ nodes, inputs, initializers = {}, output }) {
  const graph = Buffer.concat([
    each(1, nodes, (field, n) => bytes(field, node(n))),
    text(2, 'g'),
    ...Object.entries(initializers).map(([name, t]) => bytes(5, tensor(name, t))),
    ...Object.entries(inputs).map(([name, [data, dims]]) => bytes(11, valueInfo(name, TYPES[data.constructor.name][0], dims))),
    bytes(12, valueInfo('Y', 1, output)),
  ]);
  const opset = (domain, version) => bytes(8, Buffer.concat([text(1, domain), int(2, version)]));
  const domains = new Set(['com.microsoft', ...nodes.flatMap((n) => n.domain || [])]);
  return Buffer.concat([int(1, 10), opset('', 21), ...[...domains].map((d) => opset(d, 1)), bytes(7, graph)]);
}

// A fixed stream (xorshift32), so the data is the same on every machine.
export function random(seed) {
  let x = seed;
  const next = () => {
    x ^= x << 13;
    x ^= x >>> 17;
    x ^= x << 5;
    return (x >>>= 0);
  };
  return {
    // In [-1, 1), each one exact in float32.
    floats: (n) => Float32Array.from({ length: n }, () => (next() >>> 8) / 8388608 - 1),
    bytes: (n, below = 256) => Uint8Array.from({ length: n }, () => next() % below),
    // Finite fp16 patterns (exponent below 31), either sign.
    halves: (n) => Uint16Array.from({ length: n }, () => (next() % 0x7c00) | (next() & 0x8000)),
  };
}

// Puts the 32 bits `u` at element i of a Float32Array: a NaN keeps its payload and sign.
export const setBits = (floats, i, u) => {
  new Uint32Array(floats.buffer, floats.byteOffset, floats.length)[i] = u;
};

// The float32 bits of the fp16 pattern `x`, as ONNX Runtime's MLFloat16::ToFloat gives them, in integers only: the
// exponent rebiased, a subnormal normalized, and an infinity or NaN kept with its payload shifted left by 13 and its
// quiet bit as it was.
export function widen(x) {
  const sign = (x & 0x8000) << 16;
  const em = x & 0x7fff;
  let bits;
  if (em >= 0x7c00) bits = 0x7f800000 | ((em & 0x3ff) << 13);
  else if (em >= 0x400) bits = (em << 13) + 0x38000000;
  else if (em === 0) bits = 0;
  else {
    let m = em;
    let e = 113; // the exponent of 2^-14, the smallest normal fp16
    while (!(m & 0x400)) {
      m <<= 1;
      e--;
    }
    bits = (e << 23) | ((m & 0x3ff) << 13);
  }
  return (sign | bits) >>> 0;
}

// The float32 table holding widen() of each pattern of an fp16 table, written into its bits.
export function widenTable(halves) {
  const out = new Float32Array(halves.length);
  const bits = new Uint32Array(out.buffer);
  for (let i = 0; i < halves.length; i++) bits[i] = widen(halves[i]);
  return out;
}

// A set's vectors in `dir`: per vector, the model the engine runs and the one stock runs (the same one unless
// `reference` is given), their input files, and vectors.json, which tools/exact.mjs reads.
export function vectors(dir) {
  mkdirSync(dir, { recursive: true });
  const list = [];
  const save = (base, graph) => {
    writeFileSync(join(dir, `${base}.onnx`), model(graph));
    const inputs = Object.entries(graph.inputs).map(([name, [data, dims]]) => {
      const file = `${base}.${name}.bin`;
      writeFileSync(join(dir, file), raw(data));
      return [name, { type: TYPES[data.constructor.name][1], dims, file }];
    });
    return { model: `${base}.onnx`, inputs: Object.fromEntries(inputs) };
  };
  return {
    add(name, { engine, reference, ...rest }) {
      const id = name.replaceAll(' ', '-');
      const side = save(id, engine);
      list.push({ name, ...rest, engine: side, stock: reference ? save(`${id}.ref`, reference) : side });
    },
    done: () => writeFileSync(join(dir, 'vectors.json'), `${JSON.stringify(list, null, 2)}\n`),
  };
}
