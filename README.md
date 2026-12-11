# NeuralNetwork2

A from-scratch neural network playground written in plain JavaScript for Node.js. No frameworks, no dependencies — just math, `Float32Array`s, and a bit of backpropagation.

The project is organized as a progression of three implementations, each adding a capability over the previous one, plus a script that loads a trained model back from disk.

## Requirements

- [Node.js](https://nodejs.org/) (developed against Node 26; no newer language features are used, so recent LTS versions should work)

There is no `package.json` and nothing to install. The scripts only use the built-in `fs` module.

## Quick start

```bash
# 1. Single-layer network learns AND
node main.js

# 2. Network with one hidden layer learns XOR
node main2.js

# 3. Configurable deep network learns XOR and saves it to model.json
node main3.js

# 4. Load the saved model and run predictions
node run.js
```

Each script prints the network's predictions before training, periodic error reports during training, and the final predictions.

## Project layout

| File | Description |
| --- | --- |
| `main.js` | **v1** — a single-layer network (one weight matrix + biases). Trains on the AND function. |
| `main2.js` | **v2** — adds one hard-coded hidden layer. Trains on XOR. |
| `main3.js` | **v3** — arbitrary stack of hidden layers, defined by a `hiddenCounts` array. Trains on XOR until the error drops below `0.01`, then saves the model to `model.json`. |
| `run.js` | Loads `model.json`, reconstructs a v3 network from it, and runs predictions on the XOR inputs. |
| `model.json` | A trained model: architecture metadata, weights, and biases. |

## How it works

All three versions follow the same overall recipe:

1. **Initialize** weights and biases with small random values in `[-1, 1]`.
2. **Feed forward** — for each layer, compute `activation = f(bias + Σ weight · input)` where `f` is the sigmoid function.
3. **Compute error** — the squared error between the network's outputs and the expected outputs.
4. **Backpropagate** — accumulate "nudges" (gradients) for every weight and bias using the chain rule, starting from the output layer and working backwards.
5. **Apply nudges** — update each parameter with `parameter -= nudge * learningRate`.

### Version differences

- **v1** handles only an input and an output layer, so it can only learn linearly separable functions like AND.
- **v2** introduces a hidden layer, which makes XOR learnable.
- **v3** generalizes the loops to any number of hidden layers, so the architecture is just data (`hiddenCounts`). It also starts and stops training dynamically instead of using a fixed number of steps.

Training is stochastic: each step picks one random example from the small training set, and several passes are accumulated into one nudge before the weights are updated.

## Configuration

The interesting knobs are constants at the top of the training sections:

- `learningRate` — how far each update moves the weights (property on the network).
- `TRAINING_RUNS` — number of update steps (`main.js`, `main2.js`).
- `TRAINING_RUN_PASSES` — how many samples are accumulated per update.
- `ERROR_INTERVAL` — how often the averaged error is printed.

Network architecture is chosen where the network is constructed, for example:

```js
// v1: 2 inputs, 2 outputs
const nn = new NeuralNetworkv1(2, 2);

// v2: 2 inputs, 3 hidden neurons, 2 outputs
const nn = new NeuralNetworkv2(2, 3, 2);

// v3: 2 inputs, three hidden layers (5, 3 and 3 neurons), 2 outputs
const nn = new NeuralNetworkv3(2, [5, 3, 3], 2);
```

Outputs use two neurons encoded as "one-hot" vectors: `[0, 1]` means `0` and `[1, 0]` means `1`. The final answer is whichever output neuron is larger.

## Model file format

`main3.js` writes `model.json`, and `run.js` reads it:

```json
{
  "name": "xTiny1.0",
  "schemaVersion": "1.0",
  "inputCount": 2,
  "outputCount": 2,
  "hiddenCounts": [5, 3, 3],
  "activFunction": "sigmoid",
  "weights": "weights[layer][neuron][previousNeuron]",
  "biases":  "biases[layer][neuron]"
}
```

In the real file, `weights` and `biases` contain the actual numeric arrays. `run.js` rebuilds the network with `randomize: false` and then overwrites the arrays with the loaded values.

## Notes and known limitations

- `main3.js` trains in an open-ended `while (true)` loop that only stops once the error is under `0.01`. Depending on the random initial weights it can stall in a bad local minimum and keep running without converging (Ctrl+C to stop). Re-running with fresh random initialization often helps.
- `main2.js` trains on XOR even though its log lines say "AND" (the messages were copied from `main.js`); the resulting predictions `0, 1, 1, 0` are the XOR truth table.
- The `defaultOptions` object in the v3 constructor contains the misspelled key `activFuncctionDeriv`, so a custom derivative passed through options is ignored. The code currently hard-codes the sigmoid derivative in the backprop step, so this has no effect in practice.
- All code runs top to bottom at module load — there are no exports or a CLI, so each file is meant to be run directly with `node <file>`.

## License

No license has been specified for this project.
