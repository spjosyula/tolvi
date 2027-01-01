// The lm-head vectors for tools/exact.mjs: each operator on the engine against the graph it must equal on stock.
// - LmHeadU8 against DequantizeLinear(Q, scalar scale, scalar zero point) -> MatMul, with Q [K, N] a graph input:
//   as an initializer, the optimizer rewrites the pair into MatMulNBits, which gives other bits.
// - LmHeadF32 against FusedMatMul(transB=1) with B [N, K] an initializer, which stock pre-packs.
// - LmHeadF16, with its fp16 table h [N, K] an initializer, against FusedMatMul(transB=1) with B = W, the fp32
//   widening of h (ToFloat of each pattern, written as bits), an initializer, which stock pre-packs. No Cast of a
//   constant fp16 table appears: at level all the optimizer folds one into a new fp32 initializer.
// - The rewrite into LmHeadU8 at session creation: one file with no tolvi node, on both.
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

// The rewrite of DequantizeLinear -> MatMul into LmHeadU8 at session creation (lm_head_u8_rewrite.h). The same file runs
// on both sides and holds no tolvi node. `probe` says whether the pair must reach LmHeadU8 in the probe build, for the
// graph that stock's own steps leave at each level. In a file with several pairs it proves that at least one call of
// LmHeadU8 ran, not that every pair was rewritten: the first call throws.
const r1 = random(4);
const ZERO = [Uint8Array.of(130), []];
const SCALE = [Float32Array.of(0.0123), []];
const DQ = { op: 'DequantizeLinear', inputs: ['Q', 's', 'z'], outputs: ['W'] };
const MATMUL = { op: 'MatMul', inputs: ['A', 'W'] };
const OPTIMIZED = ['all', 'extended', 'basic'];
const BOTH_KEYS = { extra: { session: { disable_quant_qdq: '1', disable_qdq_constant_folding: '1' } } };

const rewrite = (name, engine, rest) => out.add(`rewrite ${name}`, { levels: OPTIMIZED, probe: 'LmHeadU8', ...rest, engine });
const keep = (name, engine, rest) => rewrite(name, engine, { probe: 'stock', ...rest });

// The pair alone, over a table Q [K, N] in the file. At extended and all, stock makes it a MatMulNBits.
const pair = ({ M = 3, K = 20, N = 17, lead = [M], nodes = [DQ, MATMUL], ...rest } = {}) => ({
  nodes,
  inputs: { A: [r1.floats(M * K), [...lead, K]] },
  initializers: { Q: [r1.bytes(K * N), [K, N]], s: SCALE, z: ZERO },
  output: [...lead, N],
  ...rest,
});

// The layout of the published decoders: one table T [N, K] feeds the token lookup and, through a Transpose that stock
// folds, the pair. The lookup reads the same scale and zero point, so stock never makes the pair a MatMulNBits.
const decoder = (mix) => [
  { op: 'Gather', inputs: ['T', 'ids'], outputs: ['E8'] },
  { op: 'DequantizeLinear', inputs: ['E8', 's', 'z'], outputs: ['E'] },
  { op: mix, inputs: ['A', 'E'], outputs: ['H'] },
  { op: 'Transpose', inputs: ['T'], outputs: ['Q'], attrs: { perm: [1, 0] } },
  DQ,
  { op: 'MatMul', inputs: ['H', 'W'] },
];
const TIED = decoder('Add');
function tied({ M = 3, K = 20, N = 17, lead = [M], shape = lead, nan, ...rest } = {}) {
  const a = r1.floats(M * K);
  if (nan) special(a, M, K);
  return {
    nodes: TIED,
    inputs: { A: [a, [...lead, K], { shape: [...shape, K] }], ids: [Int32Array.from(r1.bytes(M), (x) => x % N), lead, { shape }] },
    initializers: { T: [r1.bytes(N * K), [N, K]], s: SCALE, z: ZERO },
    output: [...shape, N],
    ...rest,
  };
}

// The same graph with `nodes` between the MatMul, whose output is then V, and the graph's output.
const followed = (g, nodes, initializers) => ({
  ...g,
  nodes: [...g.nodes.slice(0, -1), { ...g.nodes.at(-1), outputs: ['V'] }, ...nodes],
  initializers: { ...g.initializers, ...initializers },
});
const addBias = (g) => followed(g, [{ op: 'Add', inputs: ['V', 'C'] }], { C: [r1.floats(17), [17]] });

// The same graph with an If in place of its nodes, its inputs and initializers outside the branches.
const ifNode = (then_branch, else_branch) => ({ op: 'If', inputs: ['yes'], attrs: { then_branch, else_branch } });
const inIf = (g, yes, ...branches) => ({
  ...g,
  nodes: [ifNode(...branches)],
  inputs: { ...g.inputs, yes: [Uint8Array.of(yes), [], { type: 'bool' }] },
});
const THEN = { nodes: TIED, output: [3, 17] };
const ELSE = { nodes: decoder('Sub'), output: [3, 17] };

// The shapes: K, N and rows at the ends of MLAS's blocks, and one row on both sides of N * K = 65536, where stock and the
// kernel take a second thread.
for (const [M, K, N] of [
  [1, 1, 1], [1, 1, 50], [4, 1, 17], [1, 129, 1], [1, 129, 15], [2, 129, 17], [1, 257, 17], [1, 257, 50], [4, 257, 50],
  [64, 129, 15], [512, 129, 50], [1, 255, 257], [1, 256, 256],
]) rewrite(`tied m${M} k${K} n${N}`, tied({ M, K, N }));
rewrite('tied rank 1', tied({ M: 1, lead: [] }));
rewrite('tied rank 3 one row', tied({ M: 1, lead: [1, 1] }));
rewrite('tied rank 3', tied({ M: 6, lead: [2, 3] }));
rewrite('tied rank 4', tied({ M: 6, lead: [2, 1, 3] }));
rewrite('tied one row nan inf', tied({ M: 1, K: 129, nan: true }));
rewrite('tied nan inf', tied({ K: 129, nan: true }));
for (const opset of [10, 13, 19, 23, 24, 25]) rewrite(`tied opset ${opset}`, tied({ opsets: { '': opset } }));

rewrite('untied basic', pair(), { levels: ['basic'] });
rewrite('untied one row basic', pair({ M: 1 }), { levels: ['basic'] });
keep('untied', pair(), { levels: ['all', 'extended'] });
keep('untied disabled', pair(), { levels: ['disabled'] });
// Stock cannot save a model in this build: it has no file system, and the loader throws at the write. This proves that
// both sides fail to create the session, and nothing about the patch's guard on the option: no kernel runs, so a probe
// would see nothing. That guard is checked by reading only.
out.add('rewrite optimized model path', {
  levels: ['basic'],
  fails: "Cannot read properties of null (reading 'push')",
  options: { optimizedModelFilePath: 'saved.onnx' },
  engine: pair(),
});

// The zero point, the IR version, and where the table is stored: under 128 bytes inside the model's protobuf, in its
// int32_data, behind a folded Reshape, or in a file of its own. With N = 15 the panels are under 128 bytes too.
const noZero = (inputs) => TIED.map((n) => (n.op === 'DequantizeLinear' ? { ...n, inputs: [...n.inputs.slice(0, 2), ...inputs] } : n));
rewrite('tied no zero point', tied({ nodes: noZero([]) }));
rewrite('tied empty zero point', tied({ nodes: noZero(['']) }));
{
  const g = tied({ irVersion: 3, opsets: { '': 13 } });
  const listed = { T: ['uint8', [17, 20]], s: ['float32', []], z: ['uint8', []] };
  rewrite('tied ir 3', { ...g, inputs: { ...g.inputs, ...listed } });
}
rewrite('small table', pair({ M: 1, K: 7 }), { levels: ['basic'] });
rewrite('small table and panels', pair({ M: 1, K: 7, N: 15 }), { levels: ['basic'] });
for (const store of ['int32_data', 'external']) {
  const g = pair({ M: 1 });
  rewrite(`table in ${store}`, { ...g, initializers: { ...g.initializers, Q: [...g.initializers.Q, { store }] } }, { levels: ['basic'] });
}
{
  const g = pair({ M: 1, nodes: [{ op: 'Reshape', inputs: ['R', 'dims'], outputs: ['Q'] }, DQ, MATMUL] });
  const { Q, ...rest } = g.initializers;
  const initializers = { ...rest, R: [Q[0], [340]], dims: [BigInt64Array.of(20n, 17n), [2]] };
  rewrite('table behind a reshape', { ...g, initializers }, { levels: ['basic'] });
}

// What follows the MatMul, and what else reads the DequantizeLinear, which stock first copies for each reader.
rewrite('tied symbolic add', addBias(tied({ M: 6, lead: [2, 3], shape: ['b', 'm'] })));
keep('tied 2-d add', addBias(tied()));
keep('tied symbolic add with free dims set', addBias(tied({ M: 6, lead: [2, 3], shape: ['b', 'm'] })), { options: { freeDimensionOverrides: { b: 2, m: 3 } } });
rewrite('quantized output', followed(pair(), [
  { op: 'QuantizeLinear', inputs: ['V', 'sv', 'z'], outputs: ['V8'] },
  { op: 'DequantizeLinear', inputs: ['V8', 'sv', 'z'] },
], { sv: [Float32Array.of(0.1), []] }));
{
  const g = pair({ nodes: [DQ, MATMUL, { op: 'MatMul', inputs: ['A2', 'W'], outputs: ['Y2'] }] });
  const inputs = { ...g.inputs, A2: [r1.floats(20), [1, 20]] };
  rewrite('two matmuls', { ...g, inputs, outputs: { Y: ['float32', [3, 17]], Y2: ['float32', [1, 17]] } });
}
rewrite('table also an output', pair({ outputs: { Y: ['float32', [3, 17]], W: ['float32', [20, 17]] } }));
{
  const reader = (op) => ({ nodes: [{ op, inputs: ['W'] }], output: [20, 17] });
  const g = inIf(pair(), 1, reader('Neg'), reader('Abs'));
  const nodes = [DQ, MATMUL, { ...g.nodes[0], outputs: ['V'] }];
  rewrite('table also read in a branch', { ...g, nodes, outputs: { Y: ['float32', [3, 17]], V: ['float32', [20, 17]] } });
}
const squared = () => pair({ K: 17, nodes: [DQ, { op: 'MatMul', inputs: ['W', 'W'] }], inputs: {}, output: [17, 17] });
rewrite('table on both inputs basic', squared(), { levels: ['basic'] });

// Subgraphs: the published Whisper layout, one level deeper, in a Loop, and two tables of one name.
for (const yes of [1, 0]) {
  const side = yes ? 'then' : 'else';
  rewrite(`if ${side}`, inIf(tied(), yes, THEN, ELSE));
  const own = () => pair({ inputs: {} });
  rewrite(`if ${side} two tables of one name`, { ...inIf(pair(), yes, own(), own()), initializers: {} }, { levels: ['basic'] });
}
rewrite('nested if', inIf(tied(), 1, { nodes: [ifNode(THEN, ELSE)], output: [3, 17] }, ELSE));
{
  const body = {
    nodes: [...TIED, { op: 'Identity', inputs: ['go'], outputs: ['on'] }],
    inputs: { i: ['int64', []], go: ['bool', []] },
    outputs: { on: ['bool', []], Y: ['float32', [3, 17]] },
  };
  const g = tied({ nodes: [{ op: 'Loop', inputs: ['trips', ''], attrs: { body } }], output: [2, 3, 17] });
  rewrite('loop', { ...g, initializers: { ...g.initializers, trips: [BigInt64Array.of(2n), []] } });
}
{
  const branch = (nodes) => ({ nodes, output: [3, 17] });
  const g = inIf(pair(), 1, branch([MATMUL]), branch([MATMUL]));
  keep('pair split by an if', { ...g, nodes: [DQ, ...g.nodes] });
  keep('table outside the if', inIf(pair(), 1, branch([DQ, MATMUL]), branch([DQ, MATMUL])), { levels: ['basic'] });
}

// Session options and sessions.
keep('tied quant qdq off', tied(), { options: { extra: { session: { disable_quant_qdq: '1' } } } });
rewrite('untied quant qdq and folding off', pair(), { options: BOTH_KEYS });
// Three of stock's steps fold the Transpose, so the pair goes only when all are off.
const without = (names) => ({ options: { extra: { optimization: { disable_specified_optimizers: names } } } });
rewrite('tied no constant folding', tied(), without('ConstantFolding'));
keep('tied no folding of the transpose', tied(), without('ConstantFolding;TransposeOptimizer;TransposeOptimizer_CPUExecutionProvider'));
rewrite('untied no qdq selector', pair(), without('QDQSelectorActionTransformer'));
{
  const rows = (M) => ({ A: [r1.floats(M * 20), [M, 20]], ids: [Int32Array.from(r1.bytes(M), (x) => x % 17), [M]] });
  const g = { ...tied({ M: 1, shape: ['m'] }), runs: [rows(4), rows(1)] };
  rewrite('tied one row then four then one', g);
  rewrite('tied two sessions pattern and arena', g, { sessions: 2, options: { enableMemPattern: true, enableCpuMemArena: true } });
}
// X's DequantizeLinear is the left input of one MatMul and the table of another, and stays one node with both keys. Only
// the first MatMul, with the table Q, is a pair.
{
  const g = pair({
    N: 18,
    nodes: [
      { op: 'DequantizeLinear', inputs: ['X', 's', 'z'], outputs: ['WX'] },
      DQ,
      { op: 'MatMul', inputs: ['WX', 'W'], outputs: ['V'] },
      { op: 'MatMul', inputs: ['A', 'WX'] },
    ],
    inputs: { A: [r1.floats(3 * 19), [3, 19]] },
    outputs: { Y: ['float32', [3, 20]], V: ['float32', [19, 18]] },
  });
  rewrite('one table on two sides', { ...g, initializers: { ...g.initializers, X: [r1.bytes(19 * 20), [19, 20]] } }, { options: BOTH_KEYS });
}

// One thing at a time that is not the pattern. At basic the pair would otherwise reach LmHeadU8, as 'untied basic' does.
const other = (name, initializers, rest, dq) => {
  const g = pair({ nodes: [{ ...DQ, ...dq }, MATMUL], ...rest });
  keep(name, { ...g, initializers: { ...g.initializers, ...initializers } }, { levels: ['basic'] });
};
const bytes = r1.bytes(340);
const table = (data, type) => ({ Q: [data, [20, 17], { type }] });
const noZ = { inputs: ['Q', 's'] };
other('int8 table', table(Int8Array.from(bytes)), {}, noZ);
other('uint16 table', table(Uint16Array.from(bytes, (x) => x * 257), 'uint16'), {}, noZ);
other('int16 table', table(Int16Array.from(bytes, (x) => x * 257 - 32768)), {}, noZ);
other('int4 table', table(bytes.subarray(0, 170), 'int4'), {}, noZ);
other('scale of one element', { s: [SCALE[0], [1]] });
other('zero point of one element', { z: [ZERO[0], [1]] });
other('scale per column', { s: [r1.floats(17), [17]], z: [r1.bytes(17), [17]] }, {}, { attrs: { axis: 1 } });
other('scale per block', { s: [r1.floats(2 * 17), [2, 17]], z: [r1.bytes(2 * 17), [2, 17]] }, {}, { attrs: { axis: 0, block_size: 10 } });
other('com.microsoft', {}, {}, { domain: MS });
{
  const halves = [
    { op: 'Cast', inputs: ['A'], outputs: ['H'], attrs: { to: 10 } },
    { op: 'MatMul', inputs: ['H', 'W'], outputs: ['V'] },
    { op: 'Cast', inputs: ['V'], attrs: { to: 1 } },
  ];
  other('float16 scale', { s: [Uint16Array.of(0x2266), []] }, { nodes: [DQ, ...halves] });
  other('float16 output', {}, { nodes: [{ ...DQ, attrs: { output_dtype: 10 } }, ...halves], opsets: { '': 23 } });
}
{
  const g = pair();
  const { Q, ...rest } = g.initializers;
  keep('table an input', { ...g, inputs: { ...g.inputs, Q }, initializers: rest });
  keep('table an input with a default', { ...g, inputs: { ...g.inputs, Q: ['uint8', [20, 17]] } });
  keep('3-d table', pair({ lead: [1, 3], initializers: { ...rest, Q: [r1.bytes(2 * 340), [2, 20, 17]] }, output: [2, 3, 17] }));
}
keep('table on the left', pair({ nodes: [DQ, { op: 'MatMul', inputs: ['W', 'A'] }], inputs: { A: [r1.floats(17 * 3), [17, 3]] }, output: [20, 3] }));
{
  const g = pair({ nodes: [{ op: 'DequantizeLinear', inputs: ['A8', 's', 'z'], outputs: ['A'] }, DQ, MATMUL], inputs: { A8: [r1.bytes(60), [3, 20]] } });
  rewrite('quantized a basic', g, { levels: ['basic'] });
  keep('quantized a', g, { levels: ['all', 'extended'] });
}

// Calls that fail on both sides, and a call with no rows.
{
  const wrong = (shape) => pair({ inputs: { A: [r1.floats(3 * 19), [3, 19], { shape }] }, output: ['m', 17] });
  rewrite('wrong k at run time', wrong(['m', 'k']), { levels: ['basic'], fails: 'MatMul dimension mismatch' });
  keep('wrong k in the file', wrong([3, 19]), { fails: 'Incompatible dimensions for matrix multiplication' });
}
rewrite('no rows', pair({ M: 0, inputs: { A: [new Float32Array(0), [0, 20], { shape: ['m', 20] }] }, output: ['m', 17] }), { levels: ['basic'] });

// Many pairs in one file, each layer's output the next one's input.
{
  const layers = Array.from({ length: 40 }, (_, i) => i);
  rewrite('40 pairs', {
    nodes: layers.flatMap((i) => [
      { op: 'DequantizeLinear', inputs: [`Q${i}`, 's', 'z'], outputs: [`W${i}`] },
      { op: 'MatMul', inputs: [`H${i}`, `W${i}`], outputs: [`H${i + 1}`] },
    ]),
    inputs: { H0: [r1.floats(128), [1, 128]] },
    initializers: { s: [Float32Array.of(0.001), []], z: ZERO, ...Object.fromEntries(layers.map((i) => [`Q${i}`, [r1.bytes(128 * 128), [128, 128]]])) },
    outputs: { H40: ['float32', [1, 128]] },
  }, { levels: ['basic'] });
}

// The control's reference sums the same products in the opposite order of k: A and the table's rows reversed.
{
  const M = 3, K = 257, N = 50;
  const g = pair({ M, K, N });
  const q = g.initializers.Q[0];
  const Q = [q.map((_, i) => q[(K - 1 - Math.floor(i / N)) * N + (i % N)]), [K, N]];
  const reference = { ...g, inputs: { A: [reverse(g.inputs.A[0], K), [M, K]] }, initializers: { ...g.initializers, Q } };
  rewrite('control m3 k257 n50 reversed k', g, { levels: ['basic'], control: true, reference });
}

// Cases added later, at the end so that the data of those above stays the same.
// With both keys stock does not split the DequantizeLinear, so it has two readers.
keep('table on both inputs quant qdq and folding off', squared(), { options: BOTH_KEYS });
// Pairs without a zero point, which share one made for their graph.
{
  const plain = (q, a, w, y) => [{ op: 'DequantizeLinear', inputs: [q, 's'], outputs: [w] }, { op: 'MatMul', inputs: [a, w], outputs: [y] }];
  const second = { nodes: plain('Q2', 'V', 'W2', 'Y'), initializers: { Q2: [r1.bytes(17 * 17), [17, 17]] } };
  const g = pair({ nodes: plain('Q', 'A', 'W', 'V') });
  const nodes = [...g.nodes, ...second.nodes];
  rewrite('two pairs no zero point', { ...g, nodes, initializers: { ...g.initializers, ...second.initializers } }, { levels: ['basic'] });
  const inside = inIf(g, 1, { ...second, output: [3, 17] }, { nodes: [{ op: 'Identity', inputs: ['V'] }], output: [3, 17] });
  rewrite('no zero point in the main graph and in an if', { ...inside, nodes: [...g.nodes, ...inside.nodes] }, { levels: ['basic'] });
}
{
  const g = pair({ M: 1, K: 7 });
  rewrite('small table in int32_data', { ...g, initializers: { ...g.initializers, Q: [...g.initializers.Q, { store: 'int32_data' }] } }, { levels: ['basic'] });
}
out.done();
