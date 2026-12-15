# Bend & Compose — Neural Network Geometry Visualizer

An interactive deep learning playground built to make the **geometry of neural networks** tangible.

> *With a bend between layers, composition becomes powerful. Each neuron of the first hidden layer splits the plane along one soft straight line. The next layer combines those half-planes into bounded regions, and later layers sculpt those regions into shapes as intricate as the data require—like intertwined spirals, impossible for any single straight line.*

Built from scratch in **TypeScript + React** with a zero-dependency neural network engine (custom backpropagation + Adam optimizer, 2D PCA latent projections, and a 3D perspective logit surface renderer).

---

## Key Features

### 1. 2D Decision Plane & Layer 1 Half-Plane Splits
- Real-time decision boundary heatmap evaluated across `[-1, +1]²` with a colorblind-safe diverging palette (**Class A**: Azure circles, **Class B**: Amber diamonds).
- Toggle **Layer 1 Split Lines** to overlay the exact straight-line thresholds (`w₁x₁ + w₂x₂ + b = 0`) learned by every neuron in the first hidden layer.
- Click the plot in **+ Class A** / **+ Class B** mode to inject custom training points on the fly.

### 2. 3D Perspective Logit Surface
- Elevates raw pre-activation logits `z(x₁, x₂)` (or post-activation `σ(z)` / `f(z)`) along the **Z-axis**.
- Interactive orbit drag, zoom controls, camera presets (`Isometric`, `Side`, `Top`), auto-spin, translucent **`z = 0` decision plane**, and elevated data-point stems.
- Visually contrasts **linear networks** (strictly flat tilted planes) against **nonlinear networks** (curved ridges and valleys piercing `z = 0`).

### 3. Interactive 2D Latent Space Sub-View
- Click any layer column header (or switch to the **Latent Space** tab) to inspect how that layer folds the 2D coordinate grid and untangles nonlinear data.
- Supports **PCA**, **Output-Axis Alignment** (projecting the final hidden layer onto the exact output weight normal `w·h + b = 0`), and custom **Neuron Pair** axes.
- Includes a live **Input → Layer morph slider** and **Animate Fold** playback plus real-time 2D linear separability metrics.

### 4. Interactive Network Graph & Weight Polarity Coloring
- Every hidden and output neuron displays a live miniature decision boundary showing its individual feature map.
- Add/remove hidden layers (0 to 3) and neurons per layer (1 to 8) interactively.
- Toggle **Weight Colors** to encode edge polarity (positive vs negative) and scale connection width/opacity by `|w|`.

### 5. Neuron Inspector (Live Formulas, Weights & Activations)
- Click any neuron in the network graph to inspect:
  - **Symbolic & plugged-in equations** (`z = Σ wᵢ·aᵢ + b`, `a = f(z)`) evaluated at the selected point.
  - **Live operating point** `(z, f(z))` plotted directly on the neuron's activation curve.
  - Complete **incoming activations, weights, and signed contributions** (`wᵢ·aᵢ`) with 1-click upstream and downstream neuron navigation.
  - **Ground-truth vs prediction status** (`Correct` / `Misclassified`) when inspecting a dataset sample.

### 6. Synchronized Point Selection Across Every View
- Click any dataset dot (or open coordinate) on the **Decision Plane**, **3D Surface**, or **Latent Space**—or use the coordinate sliders and **Class A / B Sample** buttons in the Neuron Inspector.
- The selected point stays highlighted with a high-contrast target ring, coordinate guide lines, and floating tag (`#25 (-0.18, 0.20)`), synchronized across all views and the tutor chat.

### 7. Movable & Dockable Workspace
- Drag any section header (or use the move/width toolbar buttons) to rearrange the **Decision Plane**, **Network Graph**, and **Neuron Inspector** freely.
- Switch between 1-click presets (**Default**, **Network + Inspector**, **Plane + Inspector**) or toggle **Side-by-Side / Full Width** per panel. Layout preferences persist automatically in `localStorage`.

### 8. Guided Geometric Experiments
Four 1-click presets walk step-by-step through composition:
1. **Without a Bend (Straight Line)** — Linear `[6-6]` hitting the straight-line wall on Two Spirals.
2. **First Layer Half-Planes** — Tanh `[6-6]` inspecting a single Layer 1 straight cut.
3. **Layer 2 Combines Regions** — Tanh `[6-6]` intersecting cuts into bounded regions.
4. **Conquering the Spiral** — Tanh `[8-8-4]` wrapping smoothly around both intertwined arms.

### 9. Context-Aware Neural Network Tutor
- Slide-over chat assistant (**Ask Tutor**) that sees your live dataset, architecture, activation bend, training metrics, active visualization, and the exact math of whichever neuron and point you are currently inspecting.

---

## Built-In Datasets & Activations

| Datasets | Geometric Challenge |
| :--- | :--- |
| **Two Spirals** | Intertwined arms — impossible for any single straight line |
| **XOR Quadrants** | Opposite corners match — requires at least two bent cuts |
| **Concentric Rings** | Inner core inside outer ring — encloses a closed region |
| **Two Moons** | Interleaving crescents — needs a smooth S-bend |
| **Linear Split** | Cleanly separable — solvable even with zero bends |

| Activations ("The Bend") | Behavior |
| :--- | :--- |
| **Tanh** | Smooth S-curve in `(-1, +1)`; produces crisp, soft half-planes |
| **ReLU** | Piecewise-linear hinge (`max(0.02z, z)`); folds space along sharp creases |
| **Sigmoid** | Smooth `0 → 1` squash |
| **Linear (No Bend)** | Identity (`a = z`); stacks of layers collapse into one flat line |

---

## Getting Started

### Prerequisites
- **Node.js 22+** (or compatible runtime with npm)

### 1. Clone & Install
```bash
git clone <your-repo-url>
cd <your-repo-directory>
npm install
```

### 2. Configure Environment (Optional — for Live Tutor Chat)
The entire neural network visualizer, 3D surface, latent space, and neuron inspector run **100% locally in the browser** with no API key required.

To enable the server-side **Neural Network Tutor** chat drawer, copy `.env.example` to `.env` and add your API key:
```bash
cp .env.example .env
```
Then edit `.env`:
```env
GEMINI_API_KEY="your-api-key-here"
```

### 3. Run in Development
```bash
npm run dev
```
Open [http://localhost:3000](http://localhost:3000) in your browser.

### 4. Production Build & Start
```bash
npm run build
NODE_ENV=production npm start
```

---

## Testing & Type Checking

All core mathematical, geometric, layout, and validation logic is decoupled from React and covered by unit tests using Node's native test runner (`node:test`):

```bash
# Type-check the entire codebase
npm run lint

# Run all 38 unit tests
npx tsx --test src/nn/*.test.ts src/layout/*.test.ts
```

---

## Project Structure

```text
├── server.ts                         # Express + Vite dev/prod server & SSE tutor chat endpoint
├── index.html                        # App entry point & metadata
├── src/
│   ├── App.tsx                       # Main workbench shell, training loop & synchronized state
│   ├── nn/                           # Pure TypeScript ML & geometry modules (+ unit tests)
│   │   ├── network.ts                # Custom MLP forward pass, backprop, Adam optimizer & field grid
│   │   ├── datasets.ts               # Deterministic seeded dataset generators (Spiral, XOR, Rings, Moons, Linear)
│   │   ├── inspector.ts              # Exact symbolic/numeric neuron math & upstream/downstream graph queries
│   │   ├── latent.ts                 # 2D latent space projections (Jacobi PCA, Output-axis, Neuron Pair) & grid warp
│   │   ├── surface3d.ts              # 3D logit surface evaluation, perspective projection & depth-sorted quads
│   │   ├── pointSelection.ts         # Cross-view point snapping, selection & dataset reconciliation
│   │   ├── weightStyle.ts            # Polarity & magnitude edge styling calculator
│   │   ├── assistantContext.ts       # Live sandbox mathematical snapshot builder for the tutor
│   │   └── assistantPrompt.ts        # Prompt formatting, contextual suggestions & server request validation
│   ├── layout/
│   │   └── workspaceLayout.ts        # Reorderable/dockable grid layout engine, presets & persistence
│   └── components/                   # Interactive React UI & Canvas visualizers
│       ├── DecisionPlaneCanvas.tsx   # 2D decision field, Layer 1 split lines & selected-point beacon
│       ├── LogitSurface3DCanvas.tsx  # Interactive 3D perspective logit landscape
│       ├── LatentSpaceCanvas.tsx     # Interactive 2D latent folding & morph canvas
│       ├── NetworkGraph.tsx          # Interactive network DAG with live neuron boundary thumbnails
│       ├── NeuronInspectorPanel.tsx  # Live equations, activation operating point & weights table
│       ├── ActivationAndLossPanel.tsx# Activation bend preview & real-time loss chart
│       ├── DockablePanel.tsx         # Drag-and-drop movable panel wrapper
│       ├── GuidedStages.tsx          # Progressive 4-stage guided experiments
│       └── AssistantChatDrawer.tsx   # Streaming Neural Network Tutor slide-over drawer
```

---

## Tech Stack

- **Frontend**: React 19, TypeScript, Tailwind CSS v4, HTML5 Canvas 2D, Lucide Icons
- **Backend**: Express, Vite middleware (dev) / static SPA serving (prod), Server-Sent Events (SSE)
- **Math Engine**: 100% custom TypeScript (no TensorFlow.js, PyTorch, or Three.js dependencies)

---

## License

MIT
