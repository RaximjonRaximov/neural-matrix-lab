# 🧠 NEURAL MATRIX // Deep Learning Playground & Decision Boundary Engine

[![CI Pipeline](https://github.com/RaximjonRaximov/neural-matrix-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/RaximjonRaximov/neural-matrix-lab/actions)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Node.js](https://img.shields.io/badge/Node.js-20.x-green.svg)](https://nodejs.org/)
[![Docker](https://img.shields.io/badge/Docker-Ready-blue.svg)](https://www.docker.com/)

> **NEURAL MATRIX** is an interactive, browser-based Deep Learning and Multilayer Perceptron (MLP) playground. Train neural networks from scratch in real-time with stochastic gradient descent (SGD) and backpropagation, watch non-linear decision boundary heatmaps bend across 2D topological datasets, inspect synaptic weight magnitudes, and benchmark convergence via an Express REST API.

---

## 🌟 Key Features

- **🌐 Live 2D Decision Boundary Heatmap:**
  - Real-time continuous probability rasterization on HTML5 Canvas.
  - Smooth color transitions between **Class 0 (Cyan)** and **Class 1 (Orange)**.
  - Overlaid scatter points with glowing halo effects and adjustable Gaussian noise.

- **🕸️ Dynamic Synaptic Weight Visualizer:**
  - Full structural view of input, hidden, and output neurons.
  - Live synaptic connection rendering: line thickness represents weight magnitude; colors denote positive (cyan) or negative (red/pink) excitatory/inhibitory weights.

- **🎛️ Interactive Hyperparameter Tuning:**
  - **Datasets:** Concentric Circle, Dual Archimedean Spiral, Two Moons, 4-Quadrant XOR, Gaussian Clusters.
  - **Activations:** Tanh (Hyperbolic Tangent), ReLU (Rectified Linear), Sigmoid (Logistic).
  - **Learning Rate:** Granular slider ($0.005$ to $0.25$).
  - **Network Architecture:** Dynamically add or remove hidden layers ($1$ to $3$ layers) with customizable neuron depths.

- **⚡ Full-Stack REST API & Telemetry:**
  - `GET /api/health` — Engine telemetry and service health.
  - `GET /api/datasets` & `GET /api/datasets/:name` — Pre-generated mathematical 2D classification datasets.
  - `POST /api/models/train` — Server-side backpropagation and training run with accuracy metrics.
  - `GET /api/benchmarks` — Automated convergence benchmarks comparing activation functions.

- **🐳 Production Ready:**
  - Alpine Linux `Dockerfile`.
  - 100% automated test suite (`node:test`).
  - Automated CI workflow with GitHub Actions.

---

## 🚀 Quick Start

### 1. Local Run

```bash
# Clone the repository
git clone https://github.com/RaximjonRaximov/neural-matrix-lab.git
cd neural-matrix-lab

# Install dependencies
npm install

# Run automated tests
npm test

# Start the server
npm start
```

Open **`http://localhost:3000`** in your browser.

---

### 2. Docker Run

```bash
docker build -t neural-matrix-lab .
docker run -d -p 3000:3000 --name neural-lab neural-matrix-lab
```

---

## 🕹️ Controls Guide

| Control | Action |
| :--- | :--- |
| **`▶ START TRAINING`** | Toggle real-time continuous backpropagation loop |
| **`⏭ STEP EPOCH`** | Train exactly one epoch on the current dataset |
| **`↺ RESET WEIGHTS`** | Re-initialize Xavier weights for the network |
| **`⭕ Circle / 🌀 Spiral`** | Switch 2D dataset topology |
| **`Hidden Layers (+ / -)`** | Dynamically adjust network depth |
| **`📊 BENCHMARKS`** | View server-side activation convergence comparison |

---

## 📄 License

MIT © [Raximjon Raximov](https://github.com/RaximjonRaximov)
