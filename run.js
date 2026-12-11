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


console.log("Loading File From Disk...");
const loaded = JSON.parse(fs.readFileSync("model.json", "utf8"));

const nn = new NeuralNetworkv3(
    loaded.inputCount,
    loaded.hiddenCounts,
    loaded.outputCount,
    { randomize: false }
);
nn.layersWeights = loaded.weights.map(layer => layer.map(neuron => Float32Array.from(neuron)));
nn.layersBiases = loaded.biases.map(layer => Float32Array.from(layer));
console.log("Loaded!");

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

console.log();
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
