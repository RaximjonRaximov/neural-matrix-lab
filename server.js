const express = require('express');
const cors = require('cors');
const path = require('path');

const app = express();
const PORT = process.env.PORT || 3000;

app.use(cors());
app.use(express.json());
app.use(express.static(path.join(__dirname, 'public')));

// Mathematical Dataset Generators (2D coordinates X1, X2 in range [-1, 1], label 0 or 1)
function generateDataset(name, count = 160) {
  const points = [];
  const nPerClass = Math.floor(count / 2);

  if (name === 'circle') {
    // Inner circle (1) and outer ring (0)
    for (let i = 0; i < nPerClass; i++) {
      const r = Math.sqrt(Math.random()) * 0.45;
      const theta = Math.random() * Math.PI * 2;
      points.push({ x1: r * Math.cos(theta), x2: r * Math.sin(theta), label: 1 });
    }
    for (let i = 0; i < nPerClass; i++) {
      const r = 0.65 + Math.random() * 0.3;
      const theta = Math.random() * Math.PI * 2;
      points.push({ x1: r * Math.cos(theta), x2: r * Math.sin(theta), label: 0 });
    }
  } else if (name === 'spiral') {
    // Intertwined double Archimedean spiral
    for (let i = 0; i < nPerClass; i++) {
      const r = (i / nPerClass) * 0.85 + 0.05;
      const theta = (i / nPerClass) * Math.PI * 2.8 + (Math.random() - 0.5) * 0.2;
      points.push({ x1: r * Math.cos(theta), x2: r * Math.sin(theta), label: 1 });
    }
    for (let i = 0; i < nPerClass; i++) {
      const r = (i / nPerClass) * 0.85 + 0.05;
      const theta = (i / nPerClass) * Math.PI * 2.8 + Math.PI + (Math.random() - 0.5) * 0.2;
      points.push({ x1: r * Math.cos(theta), x2: r * Math.sin(theta), label: 0 });
    }
  } else if (name === 'moons') {
    // Two interlocking crescent moons
    for (let i = 0; i < nPerClass; i++) {
      const theta = Math.random() * Math.PI;
      const r = 0.5 + (Math.random() - 0.5) * 0.1;
      points.push({ x1: r * Math.cos(theta) - 0.25, x2: r * Math.sin(theta) - 0.1, label: 1 });
    }
    for (let i = 0; i < nPerClass; i++) {
      const theta = Math.random() * Math.PI;
      const r = 0.5 + (Math.random() - 0.5) * 0.1;
      points.push({ x1: -r * Math.cos(theta) + 0.25, x2: -r * Math.sin(theta) + 0.2, label: 0 });
    }
  } else if (name === 'xor') {
    // 4 Quad XOR problem
    for (let i = 0; i < count; i++) {
      const x1 = (Math.random() * 1.6 - 0.8);
      const x2 = (Math.random() * 1.6 - 0.8);
      const label = (x1 * x2 > 0) ? 1 : 0;
      points.push({ x1, x2, label });
    }
  } else {
    // Gaussian clusters
    for (let i = 0; i < nPerClass; i++) {
      points.push({
        x1: -0.4 + (Math.random() + Math.random() - 1) * 0.35,
        x2: -0.4 + (Math.random() + Math.random() - 1) * 0.35,
        label: 1
      });
    }
    for (let i = 0; i < nPerClass; i++) {
      points.push({
        x1: 0.4 + (Math.random() + Math.random() - 1) * 0.35,
        x2: 0.4 + (Math.random() + Math.random() - 1) * 0.35,
        label: 0
      });
    }
  }
  return points;
}

// Multilayer Perceptron Core Engine (Server-side)
class MLP {
  constructor(layers = [2, 4, 1], activation = 'tanh') {
    this.layers = layers;
    this.activationName = activation;
    this.weights = [];
    this.biases = [];

    for (let l = 0; l < layers.length - 1; l++) {
      const inDim = layers[l];
      const outDim = layers[l + 1];
      // Xavier / He initialization
      const scale = Math.sqrt(2 / (inDim + outDim));
      const w = [];
      const b = [];
      for (let j = 0; j < outDim; j++) {
        b.push(0);
        const row = [];
        for (let i = 0; i < inDim; i++) {
          row.push((Math.random() * 2 - 1) * scale);
        }
        w.push(row);
      }
      this.weights.push(w);
      this.biases.push(b);
    }
  }

  act(x) {
    if (this.activationName === 'relu') return Math.max(0, x);
    if (this.activationName === 'sigmoid') return 1 / (1 + Math.exp(-Math.max(-15, Math.min(15, x))));
    return Math.tanh(x); // default Tanh
  }

  actDeriv(y) {
    if (this.activationName === 'relu') return y > 0 ? 1 : 0;
    if (this.activationName === 'sigmoid') return y * (1 - y);
    return 1 - y * y; // Tanh deriv
  }

  forward(inputs) {
    const activations = [inputs];
    let curr = inputs;

    for (let l = 0; l < this.weights.length; l++) {
      const w = this.weights[l];
      const b = this.biases[l];
      const next = [];
      for (let j = 0; j < w.length; j++) {
        let sum = b[j];
        for (let i = 0; i < curr.length; i++) {
          sum += w[j][i] * curr[i];
        }
        // Output layer uses sigmoid for binary classification
        const isLast = (l === this.weights.length - 1);
        const val = isLast ? (1 / (1 + Math.exp(-Math.max(-15, Math.min(15, sum))))) : this.act(sum);
        next.push(val);
      }
      curr = next;
      activations.push(curr);
    }
    return { output: curr[0], activations };
  }

  trainStep(inputs, target, lr = 0.05) {
    const { activations } = this.forward(inputs);
    const numLayers = this.weights.length;
    const deltas = [];

    // Output delta (BCE with Sigmoid)
    const outVal = activations[numLayers][0];
    deltas[numLayers - 1] = [outVal - target];

    // Backpropagate deltas
    for (let l = numLayers - 2; l >= 0; l--) {
      const nextDelta = deltas[l + 1];
      const nextWeight = this.weights[l + 1];
      const currAct = activations[l + 1];
      const currDelta = [];

      for (let i = 0; i < currAct.length; i++) {
        let err = 0;
        for (let j = 0; j < nextDelta.length; j++) {
          err += nextDelta[j] * nextWeight[j][i];
        }
        currDelta.push(err * this.actDeriv(currAct[i]));
      }
      deltas[l] = currDelta;
    }

    // Apply gradients
    for (let l = 0; l < numLayers; l++) {
      const prevAct = activations[l];
      const d = deltas[l];
      for (let j = 0; j < this.weights[l].length; j++) {
        this.biases[l][j] -= lr * d[j];
        for (let i = 0; i < prevAct.length; i++) {
          this.weights[l][j][i] -= lr * d[j] * prevAct[i];
        }
      }
    }

    const loss = 0.5 * Math.pow(outVal - target, 2);
    return loss;
  }
}

// Health Telemetry
app.get('/api/health', (req, res) => {
  res.json({
    status: 'ok',
    service: 'neural-matrix-lab-api',
    uptime: Math.floor(process.uptime()),
    engine: 'multilayer-perceptron-v1',
    timestamp: new Date().toISOString()
  });
});

// Datasets List & Details
app.get('/api/datasets', (req, res) => {
  res.json({
    datasets: [
      { id: 'circle', name: 'Concentric Circles', difficulty: 'Moderate', description: 'Radial non-linear boundary requiring circular activation.' },
      { id: 'spiral', name: 'Dual Spirals', difficulty: 'High', description: 'Deep intertwined topological structure requiring high non-linearity.' },
      { id: 'moons', name: 'Two Moons', difficulty: 'Moderate', description: 'Classic crescent classification boundary.' },
      { id: 'xor', name: 'Four Quadrant XOR', difficulty: 'Low-Moderate', description: 'Requires at least 1 hidden layer to resolve diagonal regions.' },
      { id: 'gaussian', name: 'Gaussian Clusters', difficulty: 'Low', description: 'Linearly separable baseline cluster distribution.' }
    ]
  });
});

app.get('/api/datasets/:name', (req, res) => {
  const name = req.params.name;
  const count = parseInt(req.query.count, 10) || 160;
  const data = generateDataset(name, count);
  res.json({ dataset: name, count: data.length, points: data });
});

// Server-side Model Training
app.post('/api/models/train', (req, res) => {
  const {
    architecture = [2, 6, 6, 1],
    dataset = 'circle',
    epochs = 40,
    learningRate = 0.08,
    activation = 'tanh'
  } = req.body || {};

  const points = generateDataset(dataset, 120);
  const mlp = new MLP(architecture, activation);
  const lossHistory = [];

  for (let epoch = 0; epoch < epochs; epoch++) {
    let epochLoss = 0;
    // Shuffle points
    const shuffled = points.slice().sort(() => Math.random() - 0.5);
    for (const p of shuffled) {
      epochLoss += mlp.trainStep([p.x1, p.x2], p.label, learningRate);
    }
    if (epoch % 5 === 0 || epoch === epochs - 1) {
      lossHistory.push({ epoch, loss: +(epochLoss / points.length).toFixed(4) });
    }
  }

  // Evaluate accuracy
  let correct = 0;
  points.forEach(p => {
    const { output } = mlp.forward([p.x1, p.x2]);
    const pred = output >= 0.5 ? 1 : 0;
    if (pred === p.label) correct++;
  });
  const accuracy = +((correct / points.length) * 100).toFixed(2);

  res.json({
    architecture,
    dataset,
    epochs,
    learningRate,
    activation,
    accuracy,
    finalLoss: lossHistory[lossHistory.length - 1].loss,
    lossHistory
  });
});

// Benchmarking Endpoint
app.get('/api/benchmarks', (req, res) => {
  const activations = ['tanh', 'relu', 'sigmoid'];
  const results = activations.map(act => {
    const mlp = new MLP([2, 6, 1], act);
    const data = generateDataset('circle', 100);
    let initialLoss = 0;
    data.forEach(p => {
      const { output } = mlp.forward([p.x1, p.x2]);
      initialLoss += 0.5 * Math.pow(output - p.label, 2);
    });

    for (let e = 0; e < 30; e++) {
      for (const p of data) {
        mlp.trainStep([p.x1, p.x2], p.label, 0.08);
      }
    }

    let finalLoss = 0;
    data.forEach(p => {
      const { output } = mlp.forward([p.x1, p.x2]);
      finalLoss += 0.5 * Math.pow(output - p.label, 2);
    });

    return {
      activation: act,
      initialLoss: +(initialLoss / data.length).toFixed(4),
      finalLoss: +(finalLoss / data.length).toFixed(4),
      convergenceRate: +((1 - finalLoss / initialLoss) * 100).toFixed(1) + '%'
    };
  });

  res.json({ dataset: 'circle', architecture: [2, 6, 1], results });
});

if (require.main === module) {
  app.listen(PORT, () => {
    console.log(`[Neural Matrix Server] Running at http://localhost:${PORT}`);
  });
}

module.exports = app;
