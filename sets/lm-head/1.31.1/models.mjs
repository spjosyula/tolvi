// The lm-head vectors for tools/exact.mjs: each operator on the engine against the graph it must equal on stock.
// - LmHeadU8 against DequantizeLinear(Q, scalar scale, scalar zero point) -> MatMul, with Q [K, N] a graph input:
//   as an initializer, the optimizer rewrites the pair into MatMulNBits, which gives other bits.
// - LmHeadF32 against FusedMatMul(transB=1) with B [N, K] an initializer, which stock pre-packs.
// - LmHeadF16, with its fp16 table h [N, K] an initializer, against FusedMatMul(transB=1) with B = W, the fp32
//   widening of h (ToFloat of each pattern, written as bits), an initializer, which stock pre-packs. No Cast of a
//   constant fp16 table appears: at level all the optimizer folds one into a new fp32 initializer.
// Run as: node models.mjs <folder>.
import { random, setBits, vectors, widenTable } from '../../../tools/onnx.mjs';

const r = random(2);
const out = vectors(process.argv[2]);
const MS = 'com.microsoft';
const TOLVI = 'tolvi';

// Puts NaN with payloads and both signs, and infinities, in the first and the last row of A [M, K].
function special(a, M, K) {
  setBits(a, 0, 0xffc00456);
  setBits(a, 5, 0x7fc00123);
  setBits(a, 40, 0x7f800000);
  setBits(a, (M - 1) * K + 7, 0x7fc00321);
  setBits(a, (M - 1) * K + 9, 0xff800000);
}

function u8(name, { M, K, N, lead = [M], nan, nanScale }) {
  const a = r.floats(M * K);
  const q = r.bytes(K * N);
  const zp = 131;
  const scale = Float32Array.of(0.0123);
  if (nan) {
    special(a, M, K);
    q[0] = zp;
    q[40 * N + 9] = zp;
  }
  if (nanScale) setBits(scale, 0, 0x7fc00789);
  // The kernel's table: ceil(N/16) panels of K rows of 16 columns, flat, the columns past N zero.
  const panels = Math.ceil(N / 16);
  const b = new Uint8Array(panels * K * 16);
  for (let k = 0; k < K; k++) for (let j = 0; j < N; j++) b[(Math.floor(j / 16) * K + k) * 16 + (j % 16)] = q[k * N + j];
  const s = [scale, []], z = [Uint8Array.of(zp), []], A = [a, [...lead, K]], output = [...lead, N];
  out.add(`u8 ${name}`, {
    engine: {
      nodes: [{ op: 'LmHeadU8', domain: TOLVI, inputs: ['A', 'B', 's', 'z'], attrs: { N } }],
      inputs: { A },
      initializers: { B: [b, [b.length]], s, z },
      output,
    },
    reference: {
      nodes: [{ op: 'DequantizeLinear', inputs: ['Q', 's', 'z'], outputs: ['W'] }, { op: 'MatMul', inputs: ['A', 'W'] }],
      inputs: { A, Q: [q, [K, N]] },
      initializers: { s, z },
      output,
    },
  });
}

// Reverses each row of `cols` values.
const reverse = (x, cols) => x.map((_, i) => x[i - (i % cols) + cols - 1 - (i % cols)]);

function f32(name, { M, K, N, lead = [M], nan, control }) {
  const a = r.floats(M * K);
  const b = r.floats(N * K);
  if (nan) {
    special(a, M, K);
    setBits(b, 3 * K + 5, 0xffc00456);
    setBits(b, 9 * K + 40, 0);
    setBits(b, 17 * K + 100, 0xff800000);
  }
  const graph = (op, a, b) => ({
    nodes: [{ op, domain: op === 'FusedMatMul' ? MS : TOLVI, inputs: ['A', 'B'], attrs: op === 'FusedMatMul' ? { transB: 1 } : {} }],
    inputs: { A: [a, [...lead, K]] },
    initializers: { B: [b, [N, K]] },
    output: [...lead, N],
  });
  // The control's reference sums the same products in the opposite order of k: A and B reversed in K.
  const reference = control ? graph('FusedMatMul', reverse(a, K), reverse(b, K)) : graph('FusedMatMul', a, b);
  out.add(`f32 ${name}`, { ...(control && { control: true }), engine: graph('LmHeadF32', a, b), reference });
}

// h for the special-values vector: a signalling NaN, a negative quiet NaN with a payload, +inf and -inf, both zeros
// and a subnormal. Each infinity is alone in its table row, which holds no NaN, and A there is not 0, so those
// outputs are infinities, compared bit for bit.
function specialTable(h, a, M, K) {
  const put = (row, k, x) => {
    h[row * K + k] = x;
    for (let m = 0; m < M; m++) if (a[m * K + k] === 0) a[m * K + k] = 0.25;
  };
  put(5, 40, 0x7c00);
  put(9, 41, 0xfc00);
  put(17, 7, 0x7d23);
  put(18, 300, 0xfe57);
  put(30, 1, 0x0000);
  put(30, 2, 0x8000);
  put(30, 3, 0x0123);
  put(30, 4, 0x8001);
}

function f16(name, { M, K, N, lead = [M], h = r.halves(N * K), nan, specialH, control }) {
  const a = r.floats(M * K);
  if (nan) special(a, M, K);
  if (specialH) specialTable(h, a, M, K);
  const graph = (op, a, b) => ({
    nodes: [{ op, domain: op === 'FusedMatMul' ? MS : TOLVI, inputs: ['A', 'B'], attrs: op === 'FusedMatMul' ? { transB: 1 } : {} }],
    inputs: { A: [a, [...lead, K]] },
    initializers: { B: [b, [N, K]] },
    output: [...lead, N],
  });
  // The control's reference sums the same products in the opposite order of k: A and the table reversed in K.
  const reference = control
    ? graph('FusedMatMul', reverse(a, K), widenTable(reverse(h, K)))
    : graph('FusedMatMul', a, widenTable(h));
  out.add(`f16 ${name}`, { ...(control && { control: true }), engine: graph('LmHeadF16', a, h), reference });
}

// The tied table, as a decoder holds it: one fp16 table feeds the token lookup and the vocabulary step. The lookup's
// rows, widened by Cast, are the vocabulary step's A, so a wrong embedding changes Y. ids is a graph input, so nothing
// is folded. Stock's graph is the same with the fp32 widening W in place of h and no Cast.
function f16Tied(name, { M, K, N }) {
  const h = r.halves(N * K);
  const ids = Int32Array.from(r.bytes(M), (x) => x % N);
  out.add(`f16 ${name}`, {
    engine: {
      nodes: [
        { op: 'Gather', inputs: ['B', 'ids'], outputs: ['E16'] },
        { op: 'Cast', inputs: ['E16'], outputs: ['E'], attrs: { to: 1 } },
        { op: 'LmHeadF16', domain: TOLVI, inputs: ['E', 'B'] },
      ],
      inputs: { ids: [ids, [M]] },
      initializers: { B: [h, [N, K]] },
      output: [M, N],
    },
    reference: {
      nodes: [
        { op: 'Gather', inputs: ['B', 'ids'], outputs: ['E'] },
        { op: 'FusedMatMul', domain: MS, inputs: ['E', 'B'], attrs: { transB: 1 } },
      ],
      inputs: { ids: [ids, [M]] },
      initializers: { B: [widenTable(h), [N, K]] },
      output: [M, N],
    },
  });
}

u8('m1 k512 n2048', { M: 1, K: 512, N: 2048 });
u8('m3 k512 n192', { M: 3, K: 512, N: 192 });
u8('m3 k512 n64', { M: 3, K: 512, N: 64 });
u8('m4 k512 n3', { M: 4, K: 512, N: 3 });
u8('m3 k512 n2048', { M: 3, K: 512, N: 2048 });
u8('m1 k512 n2050', { M: 1, K: 512, N: 2050 });
u8('m32 k128 n16', { M: 32, K: 128, N: 16 });
u8('m3 k200 n2048', { M: 3, K: 200, N: 2048 });
u8('m1 k200 n100', { M: 1, K: 200, N: 100 });
u8('m3 k512 n100', { M: 3, K: 512, N: 100 });
u8('2x3 k512 n2048', { M: 6, K: 512, N: 2048, lead: [2, 3] });
u8('m1 k512 n2048 nan inf', { M: 1, K: 512, N: 2048, nan: true });
u8('2x3 k512 n2048 nan inf', { M: 6, K: 512, N: 2048, lead: [2, 3], nan: true });
u8('m1 k512 n2048 nan scale', { M: 1, K: 512, N: 2048, nanScale: true });
u8('m3 k512 n192 nan scale', { M: 3, K: 512, N: 192, nanScale: true });
f32('m1 k512 n2048', { M: 1, K: 512, N: 2048 });
f32('m3 k512 n192', { M: 3, K: 512, N: 192 });
f32('m4 k512 n3', { M: 4, K: 512, N: 3 });
f32('m1 k512 n2050', { M: 1, K: 512, N: 2050 });
f32('m3 k300 n100', { M: 3, K: 300, N: 100 });
f32('2x3 k512 n192', { M: 6, K: 512, N: 192, lead: [2, 3] });
f32('m1 k512 n192 nan inf', { M: 1, K: 512, N: 192, nan: true });
f32('m3 k512 n192 nan inf', { M: 3, K: 512, N: 192, nan: true });
f32('control m3 k512 n192 reversed k', { M: 3, K: 512, N: 192, control: true });
f16('m1 k512 n2048', { M: 1, K: 512, N: 2048 });
f16('m3 k512 n192', { M: 3, K: 512, N: 192 });
f16('m4 k512 n3', { M: 4, K: 512, N: 3 });
f16('m1 k512 n2050', { M: 1, K: 512, N: 2050 });
f16('m3 k300 n100', { M: 3, K: 300, N: 100 });
f16('2x3 k512 n192', { M: 6, K: 512, N: 192, lead: [2, 3] });
f16('m1 k512 n192 nan inf', { M: 1, K: 512, N: 192, nan: true });
f16('m3 k512 n192 nan inf', { M: 3, K: 512, N: 192, nan: true });
f16('m1 k512 n192 special table', { M: 1, K: 512, N: 192, specialH: true });
f16('m3 k512 n192 special table', { M: 3, K: 512, N: 192, specialH: true });
// Every fp16 pattern once, [128, 512]: row r holds patterns 512r .. 512r + 511.
f16('m3 k512 n128 every pattern', { M: 3, K: 512, N: 128, h: Uint16Array.from({ length: 65536 }, (_, i) => i) });
f16Tied('m3 k512 n192 tied table', { M: 3, K: 512, N: 192 });
f16Tied('m1 k512 n2048 tied table', { M: 1, K: 512, N: 2048 });
f16('control m3 k512 n192 reversed k', { M: 3, K: 512, N: 192, control: true });
out.done();
