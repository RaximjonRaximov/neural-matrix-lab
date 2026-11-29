// NEURAL MATRIX // Client-side Deep Learning Engine & Visualizer
(function() {
  'use strict';

  // --- MLP ENGINE (Client-side) ---
  class ClientMLP {
    constructor(layers = [2, 6, 6, 1], activation = 'tanh') {
      this.layers = layers;
      this.activation = activation;
      this.initWeights();
    }

    initWeights() {
      this.weights = [];
      this.biases = [];

      for (let l = 0; l < this.layers.length - 1; l++) {
        const inDim = this.layers[l];
        const outDim = this.layers[l + 1];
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
      if (this.activation === 'relu') return Math.max(0, x);
      if (this.activation === 'sigmoid') return 1 / (1 + Math.exp(-Math.max(-15, Math.min(15, x))));
      return Math.tanh(x);
    }

    actDeriv(y) {
      if (this.activation === 'relu') return y > 0 ? 1 : 0;
      if (this.activation === 'sigmoid') return y * (1 - y);
      return 1 - y * y;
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

      const outVal = activations[numLayers][0];
      deltas[numLayers - 1] = [outVal - target];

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

      return 0.5 * Math.pow(outVal - target, 2);
    }
  }

  // --- STATE ---
  let currentDataset = 'circle';
  let hiddenLayerConfig = [6, 6];
  let learningRate = 0.05;
  let sampleNoise = 0.10;
  let activationType = 'tanh';

  let dataPoints = [];
  let model = new ClientMLP([2, ...hiddenLayerConfig, 1], activationType);

  let isTraining = false;
  let epoch = 0;
  let lossHistory = [];

  // Canvases
  const heatmapCanvas = document.getElementById('heatmap-canvas');
  const hCtx = heatmapCanvas.getContext('2d');

  const netCanvas = document.getElementById('network-canvas');
  const nCtx = netCanvas.getContext('2d');

  const lossCanvas = document.getElementById('loss-canvas');
  const lCtx = lossCanvas.getContext('2d');

  // --- DATA GENERATOR ---
  function generateData(type, count = 150) {
    const points = [];
    const n = Math.floor(count / 2);
    const noise = sampleNoise;

    if (type === 'circle') {
      for (let i = 0; i < n; i++) {
        const r = Math.sqrt(Math.random()) * 0.45;
        const theta = Math.random() * Math.PI * 2;
        points.push({
          x1: r * Math.cos(theta) + (Math.random() - 0.5) * noise,
          x2: r * Math.sin(theta) + (Math.random() - 0.5) * noise,
          label: 1
        });
      }
      for (let i = 0; i < n; i++) {
        const r = 0.65 + Math.random() * 0.3;
        const theta = Math.random() * Math.PI * 2;
        points.push({
          x1: r * Math.cos(theta) + (Math.random() - 0.5) * noise,
          x2: r * Math.sin(theta) + (Math.random() - 0.5) * noise,
          label: 0
        });
      }
    } else if (type === 'spiral') {
      for (let i = 0; i < n; i++) {
        const r = (i / n) * 0.85 + 0.05;
        const theta = (i / n) * Math.PI * 2.8 + (Math.random() - 0.5) * noise * 2;
        points.push({ x1: r * Math.cos(theta), x2: r * Math.sin(theta), label: 1 });
      }
      for (let i = 0; i < n; i++) {
        const r = (i / n) * 0.85 + 0.05;
        const theta = (i / n) * Math.PI * 2.8 + Math.PI + (Math.random() - 0.5) * noise * 2;
        points.push({ x1: r * Math.cos(theta), x2: r * Math.sin(theta), label: 0 });
      }
    } else if (type === 'moons') {
      for (let i = 0; i < n; i++) {
        const theta = Math.random() * Math.PI;
        const r = 0.5 + (Math.random() - 0.5) * noise;
        points.push({ x1: r * Math.cos(theta) - 0.25, x2: r * Math.sin(theta) - 0.1, label: 1 });
      }
      for (let i = 0; i < n; i++) {
        const theta = Math.random() * Math.PI;
        const r = 0.5 + (Math.random() - 0.5) * noise;
        points.push({ x1: -r * Math.cos(theta) + 0.25, x2: -r * Math.sin(theta) + 0.2, label: 0 });
      }
    } else if (type === 'xor') {
      for (let i = 0; i < count; i++) {
        const x1 = (Math.random() * 1.6 - 0.8);
        const x2 = (Math.random() * 1.6 - 0.8);
        const label = (x1 * x2 > 0) ? 1 : 0;
        points.push({ x1: x1 + (Math.random() - 0.5) * noise, x2: x2 + (Math.random() - 0.5) * noise, label });
      }
    } else {
      // Gaussian
      for (let i = 0; i < n; i++) {
        points.push({
          x1: -0.4 + (Math.random() + Math.random() - 1) * (0.35 + noise),
          x2: -0.4 + (Math.random() + Math.random() - 1) * (0.35 + noise),
          label: 1
        });
      }
      for (let i = 0; i < n; i++) {
        points.push({
          x1: 0.4 + (Math.random() + Math.random() - 1) * (0.35 + noise),
          x2: 0.4 + (Math.random() + Math.random() - 1) * (0.35 + noise),
          label: 0
        });
      }
    }
    return points;
  }

  // --- REBUILD MODEL ---
  function resetModel() {
    model = new ClientMLP([2, ...hiddenLayerConfig, 1], activationType);
    epoch = 0;
    lossHistory = [];
    updateTelemetry(0.25, 50.0);
  }

  // --- TRAINING STEP ---
  function trainEpoch() {
    let epochLoss = 0;
    const shuffled = dataPoints.slice().sort(() => Math.random() - 0.5);
    for (const p of shuffled) {
      epochLoss += model.trainStep([p.x1, p.x2], p.label, learningRate);
    }
    epoch++;
    const avgLoss = +(epochLoss / dataPoints.length).toFixed(4);

    let correct = 0;
    dataPoints.forEach(p => {
      const { output } = model.forward([p.x1, p.x2]);
      const pred = output >= 0.5 ? 1 : 0;
      if (pred === p.label) correct++;
    });
    const acc = +((correct / dataPoints.length) * 100).toFixed(1);

    lossHistory.push(avgLoss);
    if (lossHistory.length > 80) lossHistory.shift();

    updateTelemetry(avgLoss, acc);
  }

  function updateTelemetry(loss, acc) {
    document.getElementById('stat-epoch').textContent = epoch;
    document.getElementById('stat-loss').textContent = loss.toFixed(4);
    document.getElementById('stat-accuracy').textContent = `${acc}%`;
    drawSparkline();
  }

  function drawSparkline() {
    lCtx.clearRect(0, 0, lossCanvas.width, lossCanvas.height);
    if (lossHistory.length < 2) return;

    lCtx.beginPath();
    const w = lossCanvas.width;
    const h = lossCanvas.height;
    const step = w / (lossHistory.length - 1);

    lossHistory.forEach((v, i) => {
      const x = i * step;
      const y = h - Math.min(1, v / 0.5) * (h - 6) - 3;
      if (i === 0) lCtx.moveTo(x, y);
      else lCtx.lineTo(x, y);
    });

    lCtx.strokeStyle = '#ffee00';
    lCtx.lineWidth = 1.5;
    lCtx.stroke();
  }

  // --- RENDER HEATMAP ---
  function renderHeatmap() {
    const w = heatmapCanvas.width;
    const h = heatmapCanvas.height;
    hCtx.clearRect(0, 0, w, h);

    const res = 40; // 40x40 decision grid
    const cellW = w / res;
    const cellH = h / res;

    for (let i = 0; i < res; i++) {
      for (let j = 0; j < res; j++) {
        // Map grid cell to [-1.1, 1.1] range
        const x1 = ((i + 0.5) / res) * 2.2 - 1.1;
        const x2 = (1 - (j + 0.5) / res) * 2.2 - 1.1;

        const { output } = model.forward([x1, x2]);
        // Interpolate between Cyan [0, 243, 255] (prob=0) and Orange [255, 119, 0] (prob=1)
        const p = Math.max(0, Math.min(1, output));
        const r = Math.floor(0 * (1 - p) + 255 * p);
        const g = Math.floor(243 * (1 - p) + 119 * p);
        const b = Math.floor(255 * (1 - p) + 0 * p);
        const alpha = 0.45;

        hCtx.fillStyle = `rgba(${r}, ${g}, ${b}, ${alpha})`;
        hCtx.fillRect(i * cellW, j * cellH, cellW + 1, cellH + 1);
      }
    }

    // Draw Scatter points
    dataPoints.forEach(p => {
      const px = ((p.x1 + 1.1) / 2.2) * w;
      const py = (1 - (p.x2 + 1.1) / 2.2) * h;

      hCtx.beginPath();
      hCtx.arc(px, py, 4.5, 0, Math.PI * 2);
      hCtx.fillStyle = p.label === 1 ? '#ff7700' : '#00f3ff';
      hCtx.strokeStyle = '#ffffff';
      hCtx.lineWidth = 1.5;
      hCtx.fill();
      hCtx.stroke();
    });
  }

  // --- RENDER SYNAPSE NETWORK ---
  function renderNetwork() {
    const w = netCanvas.width;
    const h = netCanvas.height;
    nCtx.clearRect(0, 0, w, h);

    const layers = model.layers;
    const layerCols = layers.length;
    const colSpacing = (w - 80) / (layerCols - 1);

    const nodePositions = [];

    // Calculate node centers
    for (let l = 0; l < layerCols; l++) {
      const nNodes = layers[l];
      const colX = 40 + l * colSpacing;
      const rowSpacing = (h - 60) / (nNodes + 1);
      const colNodes = [];
      for (let n = 0; n < nNodes; n++) {
        colNodes.push({ x: colX, y: 30 + (n + 1) * rowSpacing });
      }
      nodePositions.push(colNodes);
    }

    // Draw Synaptic Weights (connections)
    for (let l = 0; l < model.weights.length; l++) {
      const wMatrix = model.weights[l];
      const srcNodes = nodePositions[l];
      const dstNodes = nodePositions[l + 1];

      for (let j = 0; j < wMatrix.length; j++) {
        for (let i = 0; i < wMatrix[j].length; i++) {
          const weight = wMatrix[j][i];
          const p1 = srcNodes[i];
          const p2 = dstNodes[j];

          nCtx.beginPath();
          nCtx.moveTo(p1.x, p1.y);
          nCtx.lineTo(p2.x, p2.y);

          const isPos = weight >= 0;
          const mag = Math.min(5, Math.max(0.5, Math.abs(weight) * 2.5));

          nCtx.strokeStyle = isPos ? 'rgba(0, 243, 255, 0.5)' : 'rgba(255, 0, 85, 0.5)';
          nCtx.lineWidth = mag;
          nCtx.stroke();
        }
      }
    }

    // Draw Nodes
    nodePositions.forEach((col, l) => {
      col.forEach(pos => {
        nCtx.beginPath();
        nCtx.arc(pos.x, pos.y, 8, 0, Math.PI * 2);
        nCtx.fillStyle = '#060d1f';
        nCtx.strokeStyle = l === 0 ? '#00f3ff' : (l === layerCols - 1 ? '#ffee00' : '#c9d5e4');
        nCtx.lineWidth = 2;
        nCtx.fill();
        nCtx.stroke();
      });
    });
  }

  // --- RESIZE ---
  function resize() {
    heatmapCanvas.width = heatmapCanvas.parentElement.clientWidth;
    heatmapCanvas.height = heatmapCanvas.parentElement.clientHeight;
    netCanvas.width = netCanvas.parentElement.clientWidth;
    netCanvas.height = netCanvas.parentElement.clientHeight;
    lossCanvas.width = lossCanvas.parentElement.clientWidth;
    lossCanvas.height = 50;
  }
  window.addEventListener('resize', () => {
    resize();
    renderHeatmap();
    renderNetwork();
  });

  // --- ANIMATION LOOP ---
  function loop() {
    if (isTraining) {
      trainEpoch();
      renderHeatmap();
      renderNetwork();
    }
    requestAnimationFrame(loop);
  }

  // --- CONTROLS ATTACHMENT ---
  document.getElementById('btn-train-toggle').addEventListener('click', () => {
    isTraining = !isTraining;
    document.getElementById('btn-train-toggle').textContent = isTraining ? '⏸ PAUSE TRAINING' : '▶ START TRAINING';
  });

  document.getElementById('btn-step').addEventListener('click', () => {
    trainEpoch();
    renderHeatmap();
    renderNetwork();
  });

  document.getElementById('btn-reset').addEventListener('click', () => {
    resetModel();
    renderHeatmap();
    renderNetwork();
  });

  document.querySelectorAll('.ds-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.ds-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      currentDataset = btn.dataset.ds;
      dataPoints = generateData(currentDataset);
      resetModel();
      renderHeatmap();
      renderNetwork();
    });
  });

  document.getElementById('slider-lr').addEventListener('input', e => {
    learningRate = parseFloat(e.target.value);
    document.getElementById('val-lr').textContent = learningRate.toFixed(3);
  });

  document.getElementById('slider-noise').addEventListener('input', e => {
    sampleNoise = parseInt(e.target.value, 10) / 100;
    document.getElementById('val-noise').textContent = `${e.target.value}%`;
    dataPoints = generateData(currentDataset);
    renderHeatmap();
  });

  document.getElementById('select-activation').addEventListener('change', e => {
    activationType = e.target.value;
    model.activation = activationType;
    resetModel();
    renderHeatmap();
    renderNetwork();
  });

  // Layer stepper
  document.getElementById('btn-layer-add').addEventListener('click', () => {
    if (hiddenLayerConfig.length < 3) {
      hiddenLayerConfig.push(6);
      updateArch();
    }
  });

  document.getElementById('btn-layer-sub').addEventListener('click', () => {
    if (hiddenLayerConfig.length > 1) {
      hiddenLayerConfig.pop();
      updateArch();
    }
  });

  function updateArch() {
    document.getElementById('val-hidden-layers').textContent = hiddenLayerConfig.length;
    document.getElementById('neurons-summary').textContent = `Layers: 2 → [${hiddenLayerConfig.join(', ')}] → 1`;
    resetModel();
    renderHeatmap();
    renderNetwork();
  }

  // Benchmarks Modal
  document.getElementById('btn-benchmarks').addEventListener('click', async () => {
    document.getElementById('modal-benchmarks').classList.add('active');
    const shell = document.getElementById('benchmarks-table-shell');
    shell.innerHTML = '<div class="loading-spinner">Loading benchmark telemetry...</div>';
    try {
      const res = await fetch('/api/benchmarks');
      const data = await res.json();
      let html = `<table class="bench-table"><thead><tr><th>ACTIVATION</th><th>INITIAL LOSS</th><th>FINAL LOSS</th><th>CONVERGENCE</th></tr></thead><tbody>`;
      data.results.forEach(r => {
        html += `<tr><td><strong>${r.activation.toUpperCase()}</strong></td><td>${r.initialLoss}</td><td class="glow-yellow">${r.finalLoss}</td><td class="glow-green">${r.convergenceRate}</td></tr>`;
      });
      html += `</tbody></table>`;
      shell.innerHTML = html;
    } catch (_) {
      shell.innerHTML = '<p style="color:#ff0055">Failed to fetch benchmarks.</p>';
    }
  });

  document.getElementById('btn-close-benchmarks').addEventListener('click', () => {
    document.getElementById('modal-benchmarks').classList.remove('active');
  });

  // Initial Boot
  resize();
  dataPoints = generateData(currentDataset);
  resetModel();
  renderHeatmap();
  renderNetwork();
  requestAnimationFrame(loop);

})();
