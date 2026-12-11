class NeuralNetworkv1 {
    constructor (input_count, output_count, activFunction = sigmoid, activFunctionDeriv = sigmoidDeriv) {
        this.inputCount = input_count;
        this.outputCount = output_count;
        this.learningRate = 0.4;

        this.outputWeights = Array.from(
            { length: this.outputCount },
            () => new Float32Array(this.inputCount)
                .fill(0)
                .map((n) => Math.random() * 2 - 1)
        );
        this.outputBiases = new Float32Array(this.outputCount)
            .fill(0)
            .map((n) => Math.random() * 2 - 1);

        this.activFunction = activFunction;
        this.activFunctionDeriv = activFunctionDeriv;
    }

    getActivations (input) {
        if (this.inputCount != input.length) {
            throw new Error("Invalid Input Length");
        }

        let activation = new Float32Array(this.outputCount);
        for (let i = 0; i < this.outputCount; i++) {
            activation[i] = this.outputBiases[i];

            for (let j = 0; j < this.inputCount; j++) {
                activation[i] += this.outputWeights[i][j] * input[j];
            }

            activation[i] = this.activFunction(activation[i]);
        }

        return [activation];
    }

    feedForward (input) {
        return this.getActivations(input)[0];
    }
}

const trainingData = [
    {
        input: [0, 0],
        output: [0, 1],
    },
    {
        input: [0, 1],
        output: [0, 1],
    },
    {
        input: [1, 0],
        output: [0, 1],
    },
    {
        input: [1, 1],
        output: [1, 0],
    },
];

function sigmoid (x) {
    return 1 / (1 + Math.exp(-x));
}

function sigmoidDeriv (x) {
    return sigmoid(x) * (1 - sigmoid(x));
}

function getNudges (nudgeWeights, nudgeBiases) {
    let example = trainingData[Math.floor(Math.random() * trainingData.length)];

    // Get Activations
    let activations = nn.getActivations(example.input)[0];

    // Calculate Nudges
    for (let i = 0; i < nn.outputCount; i++) {
        for (let j = 0; j < nn.inputCount; j++) {
            nudgeWeights[i][j] += 
                example.input[j] * 
                activations[i] * (1 - activations[i]) * 
                2 * (activations[i] - example.output[i]);
        }

        nudgeBiases[i] += 
            activations[i] * (1 - activations[i]) *
            2 * (activations[i] - example.output[i]);
    }
}

function getError (act, exp) {
    // Calculate Error
    let total = 0;
    for (let i = 0; i < nn.outputCount; i++) {
        total += (act[i] - exp[i]) ** 2;
    }
    
    return total;
}

function applyNudges (nudgeWeights, nudgeBiases) {
    for (let i = 0; i < nn.outputCount; i++) {
        for (let j = 0; j < nn.inputCount; j++) {
            nn.outputWeights[i][j] -= nudgeWeights[i][j] * nn.learningRate;
        }

        nn.outputBiases[i] -= nudgeBiases[i] * nn.learningRate;
    }
}

console.log("Initializing Model...");
let nn = new NeuralNetworkv1(2, 2);

console.log("Testing Model.\n");
for (let i = 0; i < trainingData.length; i++) {
    let example = trainingData[i];

    let ff = nn.feedForward(example.input);

    let s = "";
    s += `[Test] ${example.input[0]} AND ${example.input[1]} = `;
    if (ff[0] > ff[1]) 
        s += 1
    else 
        s += 0;
    console.log(s);
}

let errorTotal = 0;
for (let i = 0; i < trainingData.length; i++) {
    let example = trainingData[i];
    let ff = nn.feedForward(example.input);
    errorTotal += getError(example.output, ff);
}

console.log(`[Start] Error: ${errorTotal / 4}`);

const TRAINING_RUNS = 2000;
const TRAINING_RUN_PASSES = 2;
const ERROR_INTERVAL = 100;

console.log("\nStarting Training. Training Steps: " + TRAINING_RUNS);
console.log("");

for (let i = 0; i < TRAINING_RUNS; i++) {
    let nudgeWeights = Array.from(
        { length: nn.outputCount },
        () => new Float32Array(nn.inputCount).fill(0)
    );
    let nudgeBiases = new Float32Array(nn.outputCount).fill(0);

    for (let i = 0; i < TRAINING_RUN_PASSES; i++) {
        getNudges(nudgeWeights, nudgeBiases);
    }
    applyNudges(nudgeWeights, nudgeBiases);
    
    if (i % ERROR_INTERVAL == ERROR_INTERVAL - 1) {
        let errorTotal = 0;
        for (let i = 0; i < trainingData.length; i++) {
            let example = trainingData[i];
            let ff = nn.feedForward(example.input);
            errorTotal += getError(example.output, ff);
        }
    
        console.log(`[Run ${i + 1}] Error: ${errorTotal / trainingData.length}`);
    }
}

console.log("\n\nFinished Training.\n");
for (let i = 0; i < trainingData.length; i++) {
    let example = trainingData[i];

    let ff = nn.feedForward(example.input);

    let s = "";
    s += `[Test] ${example.input[0]} AND ${example.input[1]} = `;
    if (ff[0] > ff[1]) 
        s += 1
    else 
        s += 0;
    console.log(s);
}

