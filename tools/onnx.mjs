import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// Writes the ONNX models of the sets' model generators and of tools/exact.mjs. Protobuf by hand, so the bytes depend on
// nothing outside this repository but the pinned Node.
// A tensor is [typed array, dims], or [typed array, dims, { type, shape, store }]:
// - `type`: the element type, where the array does not tell it: 'uint16', 'bool' or 'int4' (two per byte, low bits first).
// - `shape`: for a graph input, its declared shape if not `dims`: a string is a named dim, null an unknown rank.
// - `store`: for an initializer, 'int32_data', or 'external' for a file of its own, <name>.data.

const TYPES = { float32: 1, uint8: 2, int8: 3, uint16: 4, int16: 5, int32: 6, int64: 7, bool: 9, float16: 10, int4: 22 };
// A Uint16Array is a float16 tensor unless its type is given: its elements are the fp16 bit patterns, written as they
// are. No value ever passes through a Number, which could change a NaN's payload or signalling bit.
const ARRAYS = {
  Float32Array: 'float32',
  Uint8Array: 'uint8',
  Int8Array: 'int8',
  Int16Array: 'int16',
  Int32Array: 'int32',
  BigInt64Array: 'int64',
  Uint16Array: 'float16',
};

// A negative number is written as its 64-bit two's complement, as protobuf does.
const varint = (n) => {
  const out = [];
  let x = BigInt.asUintN(64, BigInt(n));
  for (; x > 127n; x >>= 7n) out.push(Number(x & 127n) | 128);
  out.push(Number(x));
  return Buffer.from(out);
};
const int = (field, n) => Buffer.concat([varint(field * 8), varint(n)]);
const bytes = (field, b) => Buffer.concat([varint(field * 8 + 2), varint(b.length), b]);
const text = (field, s) => bytes(field, Buffer.from(s));
const each = (field, list, encode) => Buffer.concat(list.map((x) => encode(field, x)));
const raw = (data) => Buffer.from(data.buffer, data.byteOffset, data.byteLength);

const typeOf = ([data, , { type = ARRAYS[data.constructor.name] } = {}]) => type;

const STORES = {
  raw_data: (name, data) => bytes(9, raw(data)),
  int32_data: (name, data) => bytes(5, Buffer.concat(Array.from(data, varint))),
  external: (name) => Buffer.concat([bytes(13, Buffer.concat([text(1, 'location'), text(2, `${name}.data`)])), int(14, 1)]),
};

const tensor = (name, t) => {
  const [data, dims, { store = 'raw_data' } = {}] = t;
  return Buffer.concat([each(1, dims, int), int(2, TYPES[typeOf(t)]), text(8, name), STORES[store](name, data)]);
};

const valueInfo = (name, type, dims) => {
  const dim = (field, d) => bytes(field, typeof d === 'string' ? text(2, d) : int(1, d));
  const shape = dims ? bytes(2, each(1, dims, dim)) : Buffer.alloc(0);
  return Buffer.concat([text(1, name), bytes(2, bytes(1, Buffer.concat([int(1, TYPES[type]), shape])))]);
};

// An input or output that is declared only, as [type, shape], and one with data.
const declared = (t) => typeof t[0] === 'string';
const value = (name, t) => {
  if (declared(t)) return valueInfo(name, ...t);
  const [, dims, { shape = dims } = {}] = t;
  return valueInfo(name, typeOf(t), shape);
};

// An attribute's value and type: a number is an int, an array ints, and { nodes, ... } a graph.
const attribute = (x) => {
  if (Array.isArray(x)) return [each(8, x, int), int(20, 7)];
  if (x.nodes) return [bytes(6, graph(x)), int(20, 5)];
  return [int(3, x), int(20, 2)];
};

const node = ({ op, inputs, outputs = ['Y'], domain = '', attrs = {} }) =>
  Buffer.concat([
    each(1, inputs, text),
    each(2, outputs, text),
    text(4, op),
    ...Object.entries(attrs).map(([name, x]) => bytes(5, Buffer.concat([text(1, name), ...attribute(x)]))),
    text(7, domain),
  ]);

const graph = ({ nodes, inputs = {}, initializers = {}, output, outputs = { Y: ['float32', output] } }) =>
  Buffer.concat([
    each(1, nodes, (field, n) => bytes(field, node(n))),
    text(2, 'g'),
    ...Object.entries(initializers).map(([name, t]) => bytes(5, tensor(name, t))),
    ...Object.entries(inputs).map(([name, t]) => bytes(11, value(name, t))),
    ...Object.entries(outputs).map(([name, t]) => bytes(12, value(name, t))),
  ]);

// A model with float output Y of shape `output`, or with `outputs`, which maps names to [type, shape]. `inputs` and
// `initializers` map names to tensors. An input may be [type, shape] instead: nothing is fed to it, as in a subgraph, or
// for an initializer that is also listed as an input. `opsets` maps domains to versions: 21 for '' and 1 for
// com.microsoft and for the domains the main graph's nodes use, unless given.
export function model({ irVersion = 10, opsets, ...main }) {
  const domains = ['com.microsoft', ...main.nodes.flatMap((n) => n.domain || [])];
  const versions = { '': 21, ...Object.fromEntries(domains.map((d) => [d, 1])), ...opsets };
  const opset = ([domain, version]) => bytes(8, Buffer.concat([text(1, domain), int(2, version)]));
  return Buffer.concat([int(1, irVersion), ...Object.entries(versions).map(opset), bytes(7, graph(main))]);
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
// `reference` is given), their input files, and vectors.json, which tools/exact.mjs reads. A graph's `runs` are the
// inputs of later runs in the same session. External initializers must be in the main graph.
export function vectors(dir) {
  mkdirSync(dir, { recursive: true });
  const list = [];
  const save = (base, { runs, ...graph }) => {
    const write = (file, data) => {
      writeFileSync(join(dir, file), data);
      return file;
    };
    const feeds = (inputs, prefix) =>
      Object.fromEntries(
        Object.entries(inputs)
          .filter(([, t]) => !declared(t))
          .map(([name, t]) => [name, { type: typeOf(t), dims: t[1], file: write(`${prefix}.${name}.bin`, raw(t[0])) }]),
      );
    const externalData = Object.entries(graph.initializers ?? {})
      .filter(([, t]) => t[2]?.store === 'external')
      .map(([name, [data]]) => ({ path: `${name}.data`, file: write(`${base}.${name}.data`, raw(data)) }));
    return {
      model: write(`${base}.onnx`, model(graph)),
      inputs: feeds(graph.inputs, base),
      ...(runs && { runs: runs.map((inputs, i) => feeds(inputs, `${base}.${i + 1}`)) }),
      ...(externalData.length && { externalData }),
    };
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
