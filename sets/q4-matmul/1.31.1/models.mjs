// The q4-matmul vectors for tools/exact.mjs: MatMulNBits, the same model on stock and on the engine.
// `probe` is the path the engine must take: "fast" when the shape meets every condition of matmul-nbits-q4.patch,
// "stock" when it breaks one. Run as: node models.mjs <folder>.
import { random, setBits, vectors } from '../../../tools/onnx.mjs';

const r = random(1);
const out = vectors(process.argv[2]);

// MatMulNBits's B for weights q (N rows of K values below 2^bits): per column, blocks of `block` weights, `bits` per
// weight, low bits first; K padded with zeros to whole blocks.
function pack(q, N, K, bits, block) {
  const blocks = Math.ceil(K / block), blob = (block * bits) / 8;
  const b = new Uint8Array(N * blocks * blob);
  for (let n = 0; n < N; n++) {
    for (let k = 0; k < K; k++) {
      const at = n * blocks * blob + Math.floor(k / block) * blob + Math.floor(((k % block) * bits) / 8);
      b[at] |= q[n * K + k] << ((k * bits) % 8);
    }
  }
  return b;
}

// Reverses each row of `cols` values.
const reverse = (x, cols) => x.map((_, i) => x[i - (i % cols) + cols - 1 - (i % cols)]);

function q4(name, { M, K, N, lead = [M], bits = 4, block = 32, zeroPoints, gIdx, bias, add, special, probe, control }) {
  const blocks = Math.ceil(K / block), zp = Math.ceil((blocks * bits) / 8);
  const a = r.floats(M * K);
  const q = r.bytes(N * K, 2 ** bits);
  const scales = r.floats(N * blocks).map((s) => s * 0.05);
  if (special) {
    // NaN with payloads and both signs, and infinities, in A and in the scales; a signalling NaN in a scale.
    setBits(a, 5, 0x7fc00123);
    setBits(a, 40, 0x7f800000);
    setBits(a, (M - 1) * K + 7, 0xffc00456);
    setBits(a, 200, 0xff800000);
    setBits(scales, 3, 0x7fc00789);
    setBits(scales, blocks * 20 + 1, 0x7f800000);
    setBits(scales, blocks * 33, 0x7f800001);
  }
  const extra = {
    ...(zeroPoints && { Z: [r.bytes(N * zp), [N, zp]] }),
    ...(gIdx && { G: [Int32Array.from({ length: K }, (_, k) => Math.floor(k / block)), [K]] }),
    ...((bias || add) && { C: [r.floats(N), [N]] }),
  };
  const inputs = ['A', 'B', 'S', zeroPoints ? 'Z' : '', gIdx ? 'G' : '', bias ? 'C' : ''];
  while (!inputs.at(-1)) inputs.pop();
  const attrs = { K, N, bits, block_size: block };
  // With `add`, the Level 2 MatMulNBitsFusion makes C the bias input of MatMulNBits.
  const nodes = add
    ? [{ op: 'MatMulNBits', domain: 'com.microsoft', inputs, outputs: ['T'], attrs }, { op: 'Add', inputs: ['T', 'C'] }]
    : [{ op: 'MatMulNBits', domain: 'com.microsoft', inputs, attrs }];
  const graph = (a, q, scales) => ({
    nodes,
    inputs: { A: [a, [...lead, K]] },
    initializers: { B: [pack(q, N, K, bits, block), [N, blocks, (block * bits) / 8]], S: [scales, [N, blocks]], ...extra },
    output: [...lead, N],
  });
  // The control's reference sums the same products in the opposite order of k: A, the weights and the scales
  // reversed in K (K a multiple of the block).
  const reference = control && graph(reverse(a, K), reverse(q, K), reverse(scales, blocks));
  out.add(name, { probe, ...(control && { control: true, reference }), engine: graph(a, q, scales) });
}

q4('m1 k512 n2048', { M: 1, K: 512, N: 2048, probe: 'fast' });
q4('m3 k512 n192', { M: 3, K: 512, N: 192, probe: 'fast' });
q4('m16 k2048 n32', { M: 16, K: 2048, N: 32, probe: 'fast' });
q4('m1 k4096 n64', { M: 1, K: 4096, N: 64, probe: 'fast' });
q4('m3 k160 n2048', { M: 3, K: 160, N: 2048, probe: 'fast' });
q4('2x3 k512 n192', { M: 6, K: 512, N: 192, lead: [2, 3], probe: 'fast' });
q4('m3 k512 n192 bias', { M: 3, K: 512, N: 192, bias: true, probe: 'fast' });
q4('m3 k512 n192 add', { M: 3, K: 512, N: 192, add: true, probe: 'fast' });
q4('m3 k512 n192 nan inf', { M: 3, K: 512, N: 192, special: true, probe: 'fast' });
q4('m17 k512 n192', { M: 17, K: 512, N: 192, probe: 'stock' });
q4('m16 k512 n16', { M: 16, K: 512, N: 16, probe: 'stock' });
q4('m3 k512 n200', { M: 3, K: 512, N: 200, probe: 'stock' });
q4('m3 k528 n192', { M: 3, K: 528, N: 192, probe: 'stock' });
q4('m3 k512 n192 block16', { M: 3, K: 512, N: 192, block: 16, probe: 'stock' });
q4('m3 k512 n192 zero points', { M: 3, K: 512, N: 192, zeroPoints: true, probe: 'stock' });
q4('m3 k512 n192 g_idx', { M: 3, K: 512, N: 192, gIdx: true, probe: 'stock' });
q4('m3 k512 n192 8 bits', { M: 3, K: 512, N: 192, bits: 8, probe: 'stock' });
q4('control m3 k512 n192 reversed k', { M: 3, K: 512, N: 192, control: true, probe: 'fast' });
out.done();
