class NeuralNetworkv2 {
    constructor (input_count, hidden_count, output_count, activFunction = sigmoid, activFunctionDeriv = sigmoidDeriv) {
        this.inputCount = input_count;
        this.hiddenCount = hidden_count;
        this.outputCount = output_count;
        this.learningRate = 0.4;

        this.hiddenWeights = Array.from(
            { length: this.hiddenCount },
            () => new Float32Array(this.inputCount)
                .fill(0)
                .map((n) => Math.random() * 2 - 1)
        );
        this.hiddenBiases = new Float32Array(this.hiddenCount)
            .fill(0)
            .map((n) => Math.random() * 2 - 1);

        this.outputWeights = Array.from(
            { length: this.outputCount },
            () => new Float32Array(this.hiddenCount)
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

        let hiddenActiv = new Float32Array(this.hiddenCount);
        let outputActiv = new Float32Array(this.outputCount);

        for (let i = 0; i < this.hiddenCount; i++) {
            hiddenActiv[i] = this.hiddenBiases[i];
            for (let j = 0; j < this.inputCount; j++)
                hiddenActiv[i] += this.hiddenWeights[i][j] * input[j];
            hiddenActiv[i] = this.activFunction(hiddenActiv[i]);
        }

        for (let i = 0; i < this.outputCount; i++) {
            outputActiv[i] = this.outputBiases[i];
            for (let j = 0; j < this.hiddenCount; j++)
                outputActiv[i] += this.outputWeights[i][j] * hiddenActiv[j];
            outputActiv[i] = this.activFunction(outputActiv[i]);
        }

        return [hiddenActiv, outputActiv];
    }

    feedForward (input) {
        return this.getActivations(input)[1];
    }
}

const trainingData = [
    {
        input: [0, 0],
        output: [0, 1],
    },
    {
        input: [0, 1],
        output: [1, 0],
    },
    {
        input: [1, 0],
        output: [1, 0],
    },
    {
        input: [1, 1],
        output: [0, 1],
    },
];

function sigmoid (x) {
    return 1 / (1 + Math.exp(-x));
}

function sigmoidDeriv (x) {
    return sigmoid(x) * (1 - sigmoid(x));
}

function getNudges (nudgeHiddenWeights, nudgeHiddenBiases, nudgeOutputWeights, nudgeOutputBiases) {
    let example = trainingData[Math.floor(Math.random() * trainingData.length)];

    // Get Activations
    let activations = nn.getActivations(example.input)
    let hiddenActiv = activations[0];
    let outputActiv = activations[1];

    // Calculate Nudges
    let nudgeActiv = new Float32Array(nn.hiddenCount).fill(0);

    for (let i = 0; i < nn.outputCount; i++) {
        for (let j = 0; j < nn.hiddenCount; j++) {
            nudgeOutputWeights[i][j] += 
                hiddenActiv[j] * 
                outputActiv[i] * (1 - outputActiv[i]) * 
                2 * (outputActiv[i] - example.output[i]);
            nudgeActiv[j] += 
                nn.outputWeights[i][j] *
                outputActiv[i] * (1 - outputActiv[i]) * 
                2 * (outputActiv[i] - example.output[i]);
        }

        nudgeOutputBiases[i] += 
            outputActiv[i] * (1 - outputActiv[i]) *
            2 * (outputActiv[i] - example.output[i]);
    }

    for (let i = 0; i < nn.hiddenCount; i++) {
        for (let j = 0; j < nn.inputCount; j++) {
            nudgeHiddenWeights[i][j] += 
                example.input[j] * 
                hiddenActiv[i] * (1 - hiddenActiv[i]) * 
                2 * nudgeActiv[i];
        }

        nudgeHiddenBiases[i] += 
            hiddenActiv[i] * (1 - hiddenActiv[i]) *
            2 * nudgeActiv[i];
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

function applyNudges (nudgeHiddenWeights, nudgeHiddenBiases, nudgeOutputWeights, nudgeOutputBiases) {
    for (let i = 0; i < nn.hiddenCount; i++) {
        for (let j = 0; j < nn.inputCount; j++)
            nn.hiddenWeights[i][j] -= nudgeHiddenWeights[i][j] * nn.learningRate;
        nn.hiddenBiases[i] -= nudgeHiddenBiases[i] * nn.learningRate;
    }
    
    for (let i = 0; i < nn.outputCount; i++) {
        for (let j = 0; j < nn.hiddenCount; j++)
            nn.outputWeights[i][j] -= nudgeOutputWeights[i][j] * nn.learningRate;
        nn.outputBiases[i] -= nudgeOutputBiases[i] * nn.learningRate;
    }
}

console.log("Initializing Model...");
let nn = new NeuralNetworkv2(2, 3, 2);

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
    let nudgeHiddenWeights = Array.from(
        { length: nn.hiddenCount },
        () => new Float32Array(nn.inputCount).fill(0)
    );
    let nudgeHiddenBiases = new Float32Array(nn.hiddenCount).fill(0);

    let nudgeOutputWeights = Array.from(
        { length: nn.outputCount },
        () => new Float32Array(nn.hiddenCount).fill(0)
    );
    let nudgeOutputBiases = new Float32Array(nn.outputCount).fill(0);

    for (let i = 0; i < TRAINING_RUN_PASSES; i++) {
        getNudges(nudgeHiddenWeights, nudgeHiddenBiases, nudgeOutputWeights, nudgeOutputBiases);
    }
    applyNudges(nudgeHiddenWeights, nudgeHiddenBiases, nudgeOutputWeights, nudgeOutputBiases);
    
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

