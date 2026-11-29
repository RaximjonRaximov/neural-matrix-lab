const test = require('node:test');
const assert = require('node:assert/strict');
const http = require('node:http');
const app = require('../server.js');

let server;
let baseUrl;

test.before((t, done) => {
  server = http.createServer(app);
  server.listen(0, () => {
    baseUrl = `http://127.0.0.1:${server.address().port}`;
    done();
  });
});

test.after((t, done) => {
  server.close(done);
});

test('GET /api/health returns deep learning engine telemetry', async () => {
  const res = await fetch(`${baseUrl}/api/health`);
  assert.equal(res.status, 200);
  const data = await res.json();
  assert.equal(data.status, 'ok');
  assert.equal(data.service, 'neural-matrix-lab-api');
  assert.equal(data.engine, 'multilayer-perceptron-v1');
});

test('GET /api/datasets lists available 2D classification topologies', async () => {
  const res = await fetch(`${baseUrl}/api/datasets`);
  assert.equal(res.status, 200);
  const data = await res.json();
  assert.ok(Array.isArray(data.datasets));
  assert.ok(data.datasets.length >= 4);
  const spiral = data.datasets.find(d => d.id === 'spiral');
  assert.ok(spiral);
  assert.equal(spiral.difficulty, 'High');
});

test('GET /api/datasets/:name generates normalized 2D coordinate points', async () => {
  const res = await fetch(`${baseUrl}/api/datasets/circle?count=100`);
  assert.equal(res.status, 200);
  const data = await res.json();
  assert.equal(data.dataset, 'circle');
  assert.equal(data.count, 100);
  assert.equal(data.points.length, 100);

  const sample = data.points[0];
  assert.ok('x1' in sample);
  assert.ok('x2' in sample);
  assert.ok(sample.label === 0 || sample.label === 1);
});

test('POST /api/models/train performs server-side MLP backpropagation', async () => {
  const payload = {
    architecture: [2, 4, 1],
    dataset: 'circle',
    epochs: 25,
    learningRate: 0.08,
    activation: 'tanh'
  };

  const res = await fetch(`${baseUrl}/api/models/train`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload)
  });

  assert.equal(res.status, 200);
  const data = await res.json();
  assert.equal(data.dataset, 'circle');
  assert.ok(typeof data.accuracy === 'number');
  assert.ok(typeof data.finalLoss === 'number');
  assert.ok(Array.isArray(data.lossHistory));
  assert.ok(data.lossHistory.length > 0);
});

test('GET /api/benchmarks compares activation function convergence speeds', async () => {
  const res = await fetch(`${baseUrl}/api/benchmarks`);
  assert.equal(res.status, 200);
  const data = await res.json();
  assert.equal(data.dataset, 'circle');
  assert.ok(Array.isArray(data.results));
  assert.equal(data.results.length, 3);
  const relu = data.results.find(r => r.activation === 'relu');
  assert.ok(relu);
  assert.ok('convergenceRate' in relu);
});
