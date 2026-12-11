const fs = require("fs");

class NeuralNetworkv3 {
    constructor (input_count, hidden_counts, output_count, options) {
        this.inputCount = input_count;
        this.hiddensCount = hidden_counts;
        this.outputCount = output_count;
        this.learningRate = 1.0;

        let defaultOptions = {
            activFunction: sigmoid,
            activFuncctionDeriv: sigmoidDeriv,
            randomize: true,
        };
        this.finalOptions = {...defaultOptions, ...options};

        this.layersCount = [...this.hiddensCount, this.outputCount];
        this.layers = this.layersCount.length;

        if (this.finalOptions.randomize) {
            this.layersWeights = new Array(this.layersCount.length)
                .fill([])
                .map(
                    (n, i) => Array.from(
                        { length: this.layersCount[i] },
                        () => {
                            let prevLayerCount = i == 0 ? this.inputCount : this.layersCount[i - 1];
                            return new Float32Array(prevLayerCount)
                                .fill(0)
                                .map((n) => Math.random() * 2 - 1);
                        }
                    )
                );
            this.layersBiases = new Array(this.layersCount.length)
                .fill([])
                .map(
                    (n, i) => new Float32Array(this.layersCount[i])
                        .fill(0)
                        .map((n) => Math.random() * 2 - 1)
                );
        }
        else {
            this.layersWeights = new Array(this.layersCount.length)
                .fill([])
                .map(
                    (n, i) => Array.from(
                        { length: this.layersCount[i] },
                        () => {
                            let prevLayerCount = i == 0 ? this.inputCount : this.layersCount[i - 1];
                            return new Float32Array(prevLayerCount).fill(0);
                        }
                    )
                );
            this.layersBiases = new Array(this.layersCount.length)
                .fill([])
                .map(
                    (n, i) => new Float32Array(this.layersCount[i]).fill(0)
                );
        }

        this.activFunction = this.finalOptions.activFunction;
        this.activFunctionDeriv = this.finalOptions.activFunctionDeriv;
    }

    getActivations (input) {
        if (this.inputCount != input.length) {
            throw new Error("Invalid Input Length");
        }

        let layersActiv = new Array(this.layersCount.length)
            .fill([])
            .map(
                (n, i) => new Float32Array(this.layersCount[i]).fill(0)
            );
        
        for (let k = 0; k < this.layersCount.length; k++) {
            let curCount = this.layersCount[k];
            let curLayerWeights = this.layersWeights[k];
            let curLayerBiases = this.layersBiases[k];

            let prevCount = k == 0 ? this.inputCount : this.layersCount[k - 1];
            let prevLayer = k == 0 ? input : layersActiv[k - 1];

            for (let i = 0; i < curCount; i++) {
                layersActiv[k][i] = curLayerBiases[i];
                for (let j = 0; j < prevCount; j++)
                    layersActiv[k][i] += curLayerWeights[i][j] * prevLayer[j];
                layersActiv[k][i] = this.activFunction(layersActiv[k][i]);
            }
        }

        return layersActiv;
    }

    feedForward (input) {
        return this.getActivations(input)[this.layersCount.length - 1];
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

function getError (act, exp) {
    // Calculate Error
    let total = 0;
    for (let i = 0; i < nn.outputCount; i++) {
        total += (act[i] - exp[i]) ** 2;
    }
    
    return total;
}

function getNudges (nudgeLayersWeights, nudgeLayersBiases) {
    let example = trainingData[Math.floor(Math.random() * trainingData.length)];
    let activs = nn.getActivations(example.input);
    const L = nn.layers - 1;

    // Output delta: the factor 2 appears only here
    let delta = new Array(nn.layers);
    delta[L] = new Float32Array(nn.outputCount);
    for (let i = 0; i < nn.outputCount; i++) {
        const a = activs[L][i];
        delta[L][i] = 2 * (a - example.output[i]) * a * (1 - a);
    }

    for (let k = L; k >= 0; k--) {
        const prevCount = k == 0 ? nn.inputCount : nn.layersCount[k - 1];
        const prevActiv = k == 0 ? example.input : activs[k - 1];
        if (k > 0) delta[k - 1] = new Float32Array(nn.layersCount[k - 1]);

        for (let i = 0; i < nn.layersCount[k]; i++) {
            for (let j = 0; j < prevCount; j++) {
                nudgeLayersWeights[k][i][j] += prevActiv[j] * delta[k][i];
                if (k > 0) delta[k - 1][j] += nn.layersWeights[k][i][j] * delta[k][i];
            }
            nudgeLayersBiases[k][i] += delta[k][i];
        }

        // Pass the error back through this layer's sigmoid derivative
        if (k > 0)
            for (let j = 0; j < prevCount; j++)
                delta[k - 1][j] *= activs[k - 1][j] * (1 - activs[k - 1][j]);
    }
}

function applyNudges (nudgeLayersWeights, nudgeLayersBiases) {
    for (let k = 0; k < nn.layersCount.length; k++) {
        let curCount = nn.layersCount[k];

        let prevCount = k == 0 ? nn.inputCount : nn.layersCount[k - 1];

        for (let i = 0; i < curCount; i++) {
            for (let j = 0; j < prevCount; j++)
                nn.layersWeights[k][i][j] -= nudgeLayersWeights[k][i][j] * nn.learningRate;
            nn.layersBiases[k][i] -= nudgeLayersBiases[k][i] * nn.learningRate;
        }
    }
}

console.log("Initializing Model...\n");
const nn = new NeuralNetworkv3(2, [5, 3, 3], 2);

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

const TRAINING_RUN_PASSES = 3;
const ERROR_INTERVAL = 500;

console.log("\nStarting Training.");
console.log("");

let trainingPasses = 0;

while (true) {
    let nudgeLayersWeights = new Array(nn.layersCount.length)
        .fill([])
        .map(
            (n, i) => Array.from(
                { length: nn.layersCount[i] },
                () => {
                    let prevLayerCount = i == 0 ? nn.inputCount : nn.layersCount[i - 1];
                    return new Float32Array( prevLayerCount )
                        .fill(0);
                }
            )
        );
    let nudgeLayersBiases =  new Array(nn.layersCount.length)
        .fill([])
        .map(
            (n, i) => new Float32Array(nn.layersCount[i])
                .fill(0)
        );

    for (let i = 0; i < TRAINING_RUN_PASSES; i++) {
        getNudges(nudgeLayersWeights, nudgeLayersBiases);
    }
    applyNudges(nudgeLayersWeights, nudgeLayersBiases);

    if (trainingPasses % ERROR_INTERVAL == ERROR_INTERVAL - 1) {
        let errorTotal = 0;
        for (let i = 0; i < trainingData.length; i++) {
            let example = trainingData[i];
            let ff = nn.feedForward(example.input);
            errorTotal += getError(example.output, ff);
        }
    
        console.log(`[Run ${trainingPasses + 1}] Error: ${errorTotal / trainingData.length}`);

        if (errorTotal < 0.01)
            break;
    }

    trainingPasses ++;
}

console.log("\n\nFinished Training.\n");
for (let i = 0; i < trainingData.length; i++) {
    let example = trainingData[i];

    let ff = nn.feedForward(example.input);

    let s = "";
    s += `[Test] ${example.input[0]} XOR ${example.input[1]} = `;
    if (ff[0] > ff[1]) 
        s += 1
    else 
        s += 0;
    console.log(s);
}

console.log("\nSaving Model...");

const data = {
    name: "xTiny1.0",
    schemaVersion: "1.0",
    inputCount: nn.inputCount,
    outputCount: nn.outputCount,
    hiddenCounts: nn.hiddensCount,
    activFunction: "sigmoid",
    // weights[layer][neuron][previousNeuron]
    weights: nn.layersWeights.map(layer => layer.map(neuron => Array.from(neuron))),
    // biases[layer][neuron]
    biases: nn.layersBiases.map(layer => Array.from(layer)),
};

fs.writeFileSync("model.json", JSON.stringify(data, null, 2));

console.log("\nModel Saved!");

