// The lm-head vectors for tools/exact.mjs: each operator on the engine against the graph it must equal on stock.
// - LmHeadU8 against DequantizeLinear(Q, scalar scale, scalar zero point) -> MatMul, with Q [K, N] a graph input:
//   as an initializer, the optimizer rewrites the pair into MatMulNBits, which gives other bits.
// - LmHeadF32 against FusedMatMul(transB=1) with B [N, K] an initializer, which stock pre-packs.
// Run as: node models.mjs <folder>.
import { random, setBits, vectors } from '../../../tools/onnx.mjs';

const r = random(2);
const out = vectors(process.argv[2]);
const MS = 'com.microsoft';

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
      nodes: [{ op: 'LmHeadU8', domain: MS, inputs: ['A', 'B', 's', 'z'], attrs: { N } }],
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
    nodes: [{ op, domain: MS, inputs: ['A', 'B'], attrs: op === 'FusedMatMul' ? { transB: 1 } : {} }],
    inputs: { A: [a, [...lead, K]] },
    initializers: { B: [b, [N, K]] },
    output: [...lead, N],
  });
  // The control's reference sums the same products in the opposite order of k: A and B reversed in K.
  const reference = control ? graph('FusedMatMul', reverse(a, K), reverse(b, K)) : graph('FusedMatMul', a, b);
  out.add(`f32 ${name}`, { ...(control && { control: true }), engine: graph('LmHeadF32', a, b), reference });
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
out.done();
