<div align="center">

# ManifoldLab

**Don't just train a neural network. Watch it reshape space.**

<p>
  <a href="https://aistudio.google.com">
    <img src="https://img.shields.io/badge/Built%20with-Google%20AI%20Studio-4285F4?style=for-the-badge&logo=google&logoColor=white" alt="Built with Google AI Studio" />
  </a>
</p>

### Built with [Google AI Studio](https://aistudio.google.com)

An interactive deep learning playground that makes the geometry of neural networks tangible—from a neuron's first straight-line cut to the intricate decision regions formed by composing nonlinear layers.

[Explore the repository](https://github.com/RafMdn/Neural-Network-Geometry-Visualizer) · [How to use the website](#how-to-use-the-website) · [Report a bug](https://github.com/RafMdn/Neural-Network-Geometry-Visualizer/issues) · [Request a feature](https://github.com/RafMdn/Neural-Network-Geometry-Visualizer/issues)

<br/>

![TypeScript](https://img.shields.io/badge/TypeScript-3178C6?logo=typescript&logoColor=white)
![React](https://img.shields.io/badge/React-149ECA?logo=react&logoColor=white)
![Vite](https://img.shields.io/badge/Vite-646CFF?logo=vite&logoColor=white)
![Tests](https://img.shields.io/badge/Tests-45%20passing-brightgreen)
![License](https://img.shields.io/badge/License-MIT-green)

<br/>

<img src="docs/screenshots/hero-workbench.png" alt="ManifoldLab workbench — Two Spirals decision boundary and interactive network graph" width="100%" />

<sub><em>Trained <code>[8-8-4]</code> Tanh network conquering the Two Spirals dataset alongside the live layer-by-layer network graph and weight polarity view.</em></sub>

</div>

---

> [!NOTE]
> **Built with [Google AI Studio](https://aistudio.google.com).** Want to try or customize ManifoldLab in seconds without installing anything? See [Option 1: Use it with Google AI Studio](#option-1-use-it-with-google-ai-studio) below.

> *With a bend between layers, composition becomes powerful. Each neuron in the first hidden layer splits the plane along a soft straight line. The next layer combines those half-planes into bounded regions; later layers sculpt those regions into shapes as intricate as the data require. A network learns to navigate geometry that no single straight line could ever describe.*

## The idea

Neural networks are often introduced as equations:

$$
x \rightarrow W_1x+b_1 \rightarrow f(\cdot) \rightarrow \cdots \rightarrow \hat{y}
$$

You can learn every symbol and still wonder what the network is actually doing.

The missing piece is geometry.

A neuron computes a weighted sum and applies an activation function. Geometrically, its weights and bias define a boundary; its activation determines how the space behaves around that boundary. Stack linear layers without a nonlinear activation and they collapse into one linear transformation. Add a bend, then compose layers, and the network can build increasingly expressive regions.

**ManifoldLab** turns that process into something you can see, manipulate, and inspect. Follow a point through the network, watch the decision boundary evolve, unfold hidden representations, and inspect the exact mathematics behind an individual neuron.

## Explore the workbench

### 1. 2D decision plane & Layer 1 half-plane splits

- Real-time decision-boundary heatmap evaluated across `[-1, +1]²`.
- Colorblind-conscious class encoding: **Class A** uses azure circles; **Class B** uses amber diamonds.
- Toggle **Layer 1 Split Lines** to overlay the learned neuron thresholds:

$$
w_1x_1+w_2x_2+b=0
$$

- Click the plot in **+ Class A** or **+ Class B** mode to add custom training points.

### 2. 3D perspective logit surface

- Lift raw pre-activation logits `z(x₁, x₂)`—or post-activation values—along the Z-axis.
- Orbit by dragging, zoom, use **Isometric**, **Side**, and **Top** camera presets, or enable auto-spin.
- Inspect the translucent `z = 0` decision plane and elevated stems connecting data points to the surface.
- Compare a linear network's flat, tilted plane with the curved ridges and valleys produced by nonlinear networks.

<p align="center">
  <img src="docs/screenshots/3d-logit-surface.png" alt="3D perspective logit surface alongside the live Neuron Inspector" width="100%" />
  <br/>
  <sub><em>Elevated 3D output logits <code>z(x₁, x₂)</code> piercing the <code>z = 0</code> decision plane, synced side-by-side with the Neuron Inspector.</em></sub>
</p>

### 3. Interactive 2D latent space

Select a layer column in the network graph or open the **Latent Space** tab to see how that layer transforms the input plane.

Projection modes include:

- **PCA** — a two-dimensional projection of the layer's activations.
- **Output-Axis Alignment** — projects the final hidden layer onto the output boundary's normal, `w · h + b = 0`.
- **Neuron Pair** — choose two neurons as custom projection axes.

Use the **Input → Layer** morph slider or **Animate Fold** playback to watch the representation transform. Live linear-separability metrics help reveal when a layer has made the classes easier to separate.

<p align="center">
  <img src="docs/screenshots/latent-space-folding.png" alt="Interactive 2D latent space folding — Hidden Layer 3 reaching 100% linear separability" width="100%" />
  <br/>
  <sub><em>Hidden Layer 3 unwinding the Two Spirals dataset into a linearly separable 2D projection with the warped coordinate grid and synced point highlight.</em></sub>
</p>

### 4. Interactive network graph

- Inspect a live miniature decision-boundary view for every hidden and output neuron.
- Add or remove hidden layers (**0–3**) and adjust neurons per layer (**1–8**).
- Toggle **Weight Colors** to distinguish positive and negative edge polarity.
- Connection width and opacity reflect weight magnitude, `|w|`.

### 5. Neuron inspector: formulas, weights & activations

Select any neuron to inspect its computation at the current point:

- Symbolic and substituted equations: `z = Σ wᵢ·aᵢ + b`, then `a = f(z)`.
- Its live operating point `(z, f(z))` on the activation curve.
- Incoming activations, weights, and signed contributions `wᵢ·aᵢ`.
- One-click navigation to upstream and downstream neurons.
- **Correct** / **Misclassified** status when inspecting a dataset sample.

<p align="center">
  <img src="docs/screenshots/neuron-inspector-split.png" alt="First-layer half-plane split synced with Neuron Inspector equations, weights, and operating point" width="100%" />
  <br/>
  <sub><em>Inspecting Hidden Layer 1 · Neuron 1: one straight half-plane cut paired with its exact equation, Tanh operating point, incoming weights, and outgoing connections.</em></sub>
</p>

### 6. Synchronized point selection

Select a dataset point or coordinate in the **Decision Plane**, **3D Surface**, or **Latent Space**. The same point is highlighted across the workbench and tutor context.

You can also select points using coordinate sliders and the **Class A / B Sample** controls in the Neuron Inspector. A target ring, coordinate guides, and a floating coordinate label make the active point easy to follow.

### 7. Movable, dockable 4-corner workspace

Arrange the **Decision Plane**, **Network Graph**, and **Neuron Inspector** around the way you want to investigate a network.

- **4-corner blurred layout overlay:** Click any panel header—or press and hold-drag for half a second—to blur the workbench and divide the screen into four corners with minimized previews of each view and an open 4th slot. Drop any view into a corner to swap or pair views side by side and immediately return to the live workspace.
- Switch between **Default**, **Network + Inspector**, and **Plane + Inspector** presets, or click **Arrange Grid**.
- Choose **Side-by-Side** or **Full Width** for individual panels, or use the earlier/later controls.
- Layout preferences persist automatically in `localStorage`.

<p align="center">
  <img src="docs/screenshots/layout-quadrant-overlay.png" alt="ManifoldLab 4-corner blurred workspace layout overlay" width="100%" />
  <br/>
  <sub><em>Pressing and holding a panel header (0.5s) or clicking Arrange Grid opens the blurred 4-corner spatial layout picker with minimized view previews.</em></sub>
</p>

### 8. Guided geometric experiments

Four presets turn the central idea into a sequence of experiments:

| Stage | Experiment | What to observe |
|---|---|---|
| 01 | **Without a Bend (Straight Line)** — Linear `[6-6]` | Why a linear network hits a wall on Two Spirals |
| 02 | **First Layer Half-Planes** — Tanh `[6-6]` | How each first-layer neuron creates a straight cut |
| 03 | **Layer 2 Combines Regions** — Tanh `[6-6]` | How later neurons combine the first layer's cuts |
| 04 | **Conquering the Spiral** — Tanh `[8-8-4]` | How composition can wrap around intertwined arms |

### 9. Context-aware neural network tutor

Open **Ask Tutor** to get explanations grounded in the current experiment. The tutor can receive context about the active dataset, architecture, activation function, training metrics, selected visualization, inspected neuron, and selected point.

The tutor uses a server-side Gemini integration. The visualizer itself does not require an API key.

---

## Datasets: five geometric challenges

| Dataset | Geometric challenge |
|---|---|
| **Two Spirals** | Intertwined arms that cannot be separated by one straight line |
| **XOR Quadrants** | Opposite corners share a class; multiple cuts must be composed |
| **Concentric Rings** | An inner core must be separated from an outer ring |
| **Two Moons** | Interleaving crescents call for a curved separation |
| **Linear Split** | A cleanly separable baseline that needs no nonlinear bend |

## Activations: the bend between layers

| Activation | Behavior |
|---|---|
| **Tanh** | Smooth S-curve in `(-1, +1)` |
| **ReLU** | Piecewise-linear hinge, implemented here as `max(0.02z, z)` |
| **Sigmoid** | Smooth squash from `0` to `1` |
| **Linear** | Identity, `a = z`; stacked linear layers remain linear |

## How to use the website

There are two ways to run and explore **ManifoldLab**:

### Option 1: Use it with Google AI Studio

You can launch and customize **ManifoldLab** directly in your browser without any local setup:

1. Open [Google AI Studio](https://aistudio.google.com).
2. Click the **`+`** button and select **Import from GitHub**.
3. Paste the repository link:

```text
https://github.com/RafMdn/Neural-Network-Geometry-Visualizer
```

### Option 2: Run locally

#### Prerequisites

- **Node.js 22+**
- npm

#### 1. Clone the repository

```bash
git clone https://github.com/RafMdn/Neural-Network-Geometry-Visualizer.git
cd Neural-Network-Geometry-Visualizer
```

#### 2. Install dependencies

```bash
npm install
```

#### 3. Configure the optional tutor integration

The neural network engine, training, decision plane, 3D surface, latent space, and neuron inspector run locally in the browser. **No API key is required for the core visualizer.**

To enable the Gemini-powered **Neural Network Tutor**, copy the example environment file:

```bash
cp .env.example .env
```

Add your Gemini API key to `.env`:

```env
GEMINI_API_KEY="your-api-key-here"
```

Get a key from [Google AI Studio](https://aistudio.google.com/app/apikey).

Keep the key server-side. Do not expose it in client-side code or commit your `.env` file.

#### 4. Run in development

```bash
npm run dev
```

Open [http://localhost:3000](http://localhost:3000).

#### 5. Build and run in production

```bash
npm run build
NODE_ENV=production npm start
```

---

## Testing & type checking

The core mathematical, geometric, layout, and validation logic is decoupled from React and tested with Node's native test runner (`node:test`).

```bash
# Type-check the codebase
npm run lint

# Run the unit tests
npx tsx --test src/nn/*.test.ts src/layout/*.test.ts
```

The project currently includes **45 unit tests** covering the core modules.

## Under the hood

The neural network engine is implemented in TypeScript rather than delegated to a deep-learning framework. It includes custom forward propagation, backpropagation, and an Adam optimizer, alongside the geometry and visualization utilities.

| Area | Implementation |
|---|---|
| Neural network engine | Custom TypeScript MLP, forward pass, backpropagation, Adam |
| Decision field | Grid-based evaluation of model outputs |
| Latent projections | Jacobi PCA, output-axis alignment, neuron-pair projection |
| 3D surface | Logit evaluation, perspective projection, depth-sorted quads |
| Neuron inspection | Exact symbolic/numeric neuron calculations and graph traversal |
| Point selection | Cross-view selection, snapping, and dataset reconciliation |
| Network visualization | HTML Canvas 2D |
| Tutor | Express endpoint, Gemini integration, Server-Sent Events (SSE) |

No TensorFlow.js, PyTorch, or Three.js dependency is required by the custom math engine and renderer.

## Project structure

```text
ManifoldLab/
├── server.ts                         # Express + Vite dev/prod server and SSE tutor endpoint
├── index.html                        # App entry point and metadata
├── docs/
│   └── screenshots/                  # README showcase captures
└── src/
    ├── App.tsx                       # Workbench shell, training loop, synchronized state
    ├── nn/                           # Pure TypeScript ML and geometry modules
    │   ├── network.ts                # MLP, backpropagation, Adam, field grid
    │   ├── datasets.ts               # Seeded dataset generators
    │   ├── inspector.ts              # Neuron math and graph queries
    │   ├── latent.ts                 # PCA, projections, latent grid warp
    │   ├── surface3d.ts              # 3D surface evaluation and projection
    │   ├── pointSelection.ts         # Cross-view point selection
    │   ├── weightStyle.ts            # Weight polarity and magnitude styling
    │   ├── assistantContext.ts       # Tutor context snapshot
    │   └── assistantPrompt.ts        # Tutor prompt and request validation
    ├── layout/
    │   └── workspaceLayout.ts        # Dockable layout, presets, persistence
    └── components/                   # Interactive React UI and Canvas views
        ├── DecisionPlaneCanvas.tsx
        ├── LogitSurface3DCanvas.tsx
        ├── LatentSpaceCanvas.tsx
        ├── NetworkGraph.tsx
        ├── NeuronInspectorPanel.tsx
        ├── ActivationAndLossPanel.tsx
        ├── DockablePanel.tsx
        ├── WorkspaceLayoutOverlay.tsx
        ├── GuidedStages.tsx
        └── AssistantChatDrawer.tsx
```

## Tech stack

- **Frontend:** React 19, TypeScript, Tailwind CSS v4, HTML5 Canvas 2D, Lucide Icons
- **Server:** Express, Vite middleware in development, static SPA serving in production
- **Tutor transport:** Server-Sent Events (SSE), with Gemini server integration
- **Math engine:** Custom TypeScript implementation

## A good first experiment

1. Load **Two Spirals**.
2. Select **Without a Bend (Straight Line)** and observe the best a linear network can do.
3. Switch to **First Layer Half-Planes** and inspect individual neuron boundaries.
4. Move to **Layer 2 Combines Regions** and watch those cuts become more expressive.
5. Finish with **Conquering the Spiral**. Select a point and follow it through the latent-space views and neuron inspector.

The goal is not just to see that a deeper network performs better. It is to understand *why*: each nonlinear layer changes the representation on which the next layer operates.

## Contributing

Bug reports, ideas, and pull requests are welcome.

1. Fork the repository.
2. Create a branch: `git checkout -b feat/your-feature`.
3. Make your changes.
4. Run the type check, tests, and production build.
5. Open a pull request with a clear description of the change.

For larger changes, open an issue first to discuss the proposed direction.

## License

This project is licensed under the [MIT License](LICENSE).

---

<div align="center">

**Explore the geometry. Understand the network.**

<sub>Made with <a href="https://aistudio.google.com">Google AI Studio</a></sub>

[Back to top](#manifoldlab)

</div>
