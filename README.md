[README.md](https://github.com/user-attachments/files/36380424/README.md)
<div align="center">

# Neural Network Geometry Visualizer

### Don't just train a neural network. See what it learns.

An interactive visual laboratory for understanding how neural networks transform space, build decision boundaries, and turn simple geometric operations into complex classification behavior.

[Explore the repository](https://github.com/RafMdn/Neural-Network-Geometry-Visualizer) · [Report a bug](https://github.com/RafMdn/Neural-Network-Geometry-Visualizer/issues) · [Request a feature](https://github.com/RafMdn/Neural-Network-Geometry-Visualizer/issues)

<br/>

![React](https://img.shields.io/badge/React-19-149ECA?logo=react&logoColor=white)
![TypeScript](https://img.shields.io/badge/TypeScript-7-3178C6?logo=typescript&logoColor=white)
![Vite](https://img.shields.io/badge/Vite-8-646CFF?logo=vite&logoColor=white)
![License](https://img.shields.io/badge/License-Not%20specified-lightgrey)
![Status](https://img.shields.io/badge/Project-Under%20development-orange)

</div>

---

## The idea

Neural networks are often taught as a sequence of equations:

\[
x \rightarrow W_1x+b_1 \rightarrow \sigma(\cdot) \rightarrow \cdots \rightarrow \hat{y}
\]

You learn about weights, biases, activation functions, and gradient descent. You can calculate every step—and still struggle to understand what the network is *actually doing*.

The missing piece is geometry.

A neural network doesn't merely manipulate numbers. Layer by layer, it transforms a space. Neurons create boundaries, activation functions bend and reshape representations, and deeper layers compose these transformations into increasingly expressive decision regions.

**Neural Network Geometry Visualizer** is built to make those transformations visible.

Instead of treating a trained model as a black box, explore its behavior as it learns. Follow the geometry, inspect the intermediate representations, and connect the mathematics of individual neurons to the final decision boundary.

## What you can explore

### Decision boundaries, while the network learns

Watch a network learn to separate data points and see how its decision regions evolve during training. Connect changes in the model to changes in the geometry of the classification space.

### Layer-by-layer transformations

Go beyond the final prediction. Inspect how successive layers compose their transformations and how a network builds a useful representation from its input.

### 3D logit surfaces

Explore model outputs as surfaces over the input plane. See how the network's confidence and class scores vary across space—not just at the training samples.

### Neuron-level mathematics

Open the neuron math inspector to connect a neuron's computation to its geometric effect. Follow the relationship between inputs, weights, bias, activation, and output.

### Interactive learning across datasets

Experiment with different datasets and observe how network behavior changes with the structure of the problem.

### AI-assisted explanations

The project includes a Gemini-powered assistant integration for live tutor responses. Configure a Gemini API key to enable API-backed assistance.

---

## Why geometry?

Consider a dataset with one class concentrated in the center and another surrounding it.

A single linear classifier can only draw one straight decision boundary. It cannot enclose the center with a closed region.

A neural network solves this by composing simpler operations:

1. **Linear transformations** let individual neurons respond to different directions and regions.
2. **Nonlinear activations** prevent stacked layers from collapsing into one equivalent linear transformation.
3. **Composition across layers** combines simple boundaries into more expressive regions.
4. **Training** adjusts the parameters until those regions separate the data.

That is the central idea behind this project: make the relationship between neural-network computation and geometry something you can inspect, not just memorize.

## Getting started

### Prerequisites

- Node.js 22 or newer
- npm

### 1. Clone the repository

```bash
git clone https://github.com/RafMdn/Neural-Network-Geometry-Visualizer.git
cd Neural-Network-Geometry-Visualizer
```

### 2. Install dependencies

```bash
npm install
```

### 3. Configure environment variables

Copy the example environment file:

```bash
cp .env.example .env
```

To enable Gemini-powered assistant responses, add your API key to `.env`:

```env
GEMINI_API_KEY=your_gemini_api_key
```

You can obtain a key from [Google AI Studio](https://aistudio.google.com/app/apikey).

The visualizer's core experience and Gemini-backed assistance are separate concerns; the API key is needed for Gemini API calls.

### 4. Start the development server

```bash
npm run dev
```

Open the local URL printed by Vite/server in your terminal.

### 5. Build for production

```bash
npm run build
```

To preview the production build locally:

```bash
npm run preview
```

Run the TypeScript check with:

```bash
npm run lint
```

---

## Technology

| Technology | Role |
|---|---|
| [React 19](https://react.dev/) | Interactive user interface |
| [TypeScript](https://www.typescriptlang.org/) | Application logic and type safety |
| [Vite 8](https://vite.dev/) | Development server and production build |
| [Express](https://expressjs.com/) | Server-side application endpoints |
| [Google GenAI SDK](https://ai.google.dev/gemini-api/docs) | Gemini-powered assistant integration |
| [Tailwind CSS 4](https://tailwindcss.com/) | Styling |
| [Motion](https://motion.dev/) | UI animation |
| [Lucide](https://lucide.dev/) | Icons |

## Project structure

```text
Neural-Network-Geometry-Visualizer/
├── src/
│   └── ...                 # Application source
├── .env.example            # Environment variable template
├── index.html              # Application entry HTML
├── server.ts               # Express server and Gemini integration
├── package.json            # Scripts and dependencies
├── tsconfig.json           # TypeScript configuration
└── vite.config.ts          # Vite configuration
```

The source tree may evolve as the project develops.

## Learning path

A useful way to explore the visualizer is to follow the same progression you would use to understand a neural network from first principles:

| Step | Concept | What to pay attention to |
|---|---|---|
| 01 | Input space | Where the data points live |
| 02 | Linear layer | How weights and biases define a boundary |
| 03 | Activation function | Why nonlinearity changes what a network can represent |
| 04 | Hidden representations | How layers reshape the space |
| 05 | Decision boundary | How the network separates classes |
| 06 | Logit surface | How model scores vary across the input space |
| 07 | Training | How optimization changes the geometry |

**A good experiment:** start with a dataset that cannot be separated by one straight line. Train a small network and watch how its intermediate transformations combine to create a nonlinear decision boundary.

## Contributing

Ideas, bug reports, and improvements are welcome.

1. Fork the repository.
2. Create a branch: `git checkout -b feat/your-feature`.
3. Make your changes.
4. Run the available checks: `npm run lint` and `npm run build`.
5. Open a pull request describing the change.

For larger changes, open an issue first so the direction can be discussed.

## Roadmap

Potential directions for the project include:

- [ ] More guided, concept-by-concept learning experiments
- [ ] More datasets and network configurations
- [ ] Deeper inspection of activations and intermediate representations
- [ ] Training visualizations that connect parameter updates to geometric changes
- [ ] Shareable experiment configurations

Have an idea? [Open a feature request](https://github.com/RafMdn/Neural-Network-Geometry-Visualizer/issues).

## A note on the project

This project is an educational visualizer. Its goal is to build intuition about neural-network behavior by making internal computations and geometric transformations easier to inspect.

It is not intended to replace the mathematical foundations. It is intended to help the mathematics *click*.

---

<div align="center">

**Built to make the geometry of learning visible.**

[Back to top](#neural-network-geometry-visualizer)

</div>
