#include "spikeneuron.h"

#define SPIKE_THRESHOLD (1.0f)

SpikeParams spikeParams = {
    .valueRate     = 0.1f,
    .valueLeak     = 0.05f,
    .traceDecay    = 0.9f,
    .errTraceDecay = 0.8f,
    .errGain       = 1.0f,
    .selfErrGain   = 0.5f,
    .learnRate     = 0.002f,
    .weightDecay   = 0.99999f,
    .weightMax     = 1.0f,
};

static float frand(void) { return (float) rand() / RAND_MAX; }

static float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

static void initSpikeNeuron(SpikeNeuron* n) {
    n->x = 0.0f;
    n->v = frand();     // random phase so neurons do not fire in lockstep
    n->trace = 0.0f;
    n->spike = 0;
}

static void initSpikeLayer(int n, int nAbove, SpikeLayer* layer) {
    layer->n = n;
    layer->nAbove = nAbove;
    layer->locked = 0;
    layer->value  = (SpikeNeuron*) malloc(n * sizeof(SpikeNeuron));
    layer->errPos = (SpikeNeuron*) malloc(n * sizeof(SpikeNeuron));
    layer->errNeg = (SpikeNeuron*) malloc(n * sizeof(SpikeNeuron));
    layer->mu  = (float*) calloc(n, sizeof(float));
    layer->eps = (float*) calloc(n, sizeof(float));
    layer->rate = (float*) calloc(n, sizeof(float));
    layer->drive = (float*) calloc(n, sizeof(float));
    layer->input   = (float*) calloc(n, sizeof(float));
    layer->clamped = (char*) calloc(n, sizeof(char));
    for(int i = 0; i < n; i++) {
        initSpikeNeuron(&layer->value[i]);
        initSpikeNeuron(&layer->errPos[i]);
        initSpikeNeuron(&layer->errNeg[i]);
    }
    if(n * nAbove > 0) {
        layer->weights = (float*) malloc(n * nAbove * sizeof(float));
        // small random positive weights; learning sets their sign and size
        for(int i = 0; i < n * nAbove; i++) {
            layer->weights[i] = frand() * 0.1f;
        }
    } else {
        layer->weights = NULL;
    }
}

void initSpikeNetwork(int* layerSizes, int numLayers, SpikeNetwork* network) {
    network->numLayers = numLayers;
    network->layers = (SpikeLayer*) malloc(numLayers * sizeof(SpikeLayer));
    network->spikes = 0;
    network->errorSpikes = 0;
    for(int l = 0; l < numLayers - 1; l++) {
        initSpikeLayer(layerSizes[l], layerSizes[l + 1], &network->layers[l]);
    }
    initSpikeLayer(layerSizes[numLayers - 1], 0, &network->layers[numLayers - 1]);
    // the data layer is clamped to its input by default
    for(int i = 0; i < layerSizes[0]; i++) network->layers[0].clamped[i] = 1;
}

static void freeSpikeLayer(SpikeLayer* layer) {
    free(layer->value);
    free(layer->errPos);
    free(layer->errNeg);
    free(layer->mu);
    free(layer->eps);
    free(layer->rate);
    free(layer->drive);
    free(layer->input);
    free(layer->clamped);
    if(layer->weights) free(layer->weights);
}

void freeSpikeNetwork(SpikeNetwork* network) {
    for(int i = 0; i < network->numLayers; i++) {
        freeSpikeLayer(&network->layers[i]);
    }
    free(network->layers);
}

void resetSpikeNetworkState(SpikeNetwork* network) {
    for(int l = 0; l < network->numLayers; l++) {
        SpikeLayer* L = &network->layers[l];
        for(int i = 0; i < L->n; i++) {
            initSpikeNeuron(&L->value[i]);
            initSpikeNeuron(&L->errPos[i]);
            initSpikeNeuron(&L->errNeg[i]);
            L->mu[i] = 0;
            L->eps[i] = 0;
            L->rate[i] = 0;
        }
    }
}

// integrate-and-fire with reset by subtraction: the firing rate equals the drive (for drive in [0, 1])
static int fire(SpikeNeuron* n, float current, float traceDecay) {
    n->v += current;
    if(n->v < 0) n->v = 0;          // rectification: a neuron cannot fire a negative rate
    n->spike = (n->v >= SPIKE_THRESHOLD);
    if(n->spike) n->v -= SPIKE_THRESHOLD;
    n->trace = n->trace * traceDecay + (float) n->spike * (1.0f - traceDecay);
    return n->spike;
}

// 1) top-down predictions mu = W r_above  ->  2) error neurons spike on (r - mu)
static void computeErrors(SpikeNetwork* net) {
    SpikeParams* p = &spikeParams;
    for(int l = 0; l < net->numLayers; l++) {
        SpikeLayer* L = &net->layers[l];
        SpikeLayer* A = (l + 1 < net->numLayers) ? &net->layers[l + 1] : NULL;
        int hasPrediction = (A != NULL);
        for(int i = 0; i < L->n; i++) {
            float mu = 0;
            if(A) {
                const float* w = &L->weights[i * L->nAbove];
                const float* r = A->rate;
                for(int j = 0; j < L->nAbove; j++) mu += w[j] * r[j];
            }
            L->mu[i] = mu;
            if(!hasPrediction) {      // top layer with no prior: flat prior, no error
                L->eps[i] = 0;
                continue;
            }
            // the prediction is itself carried by a firing rate, so it is rectified to [0, 1] like the
            // value it is compared with: a silent neuron predicted to be "negatively active" has no error
            float diff = p->errGain * (L->value[i].trace - clampf(mu, 0.0f, 1.0f));
            net->errorSpikes += fire(&L->errPos[i],  diff, p->errTraceDecay);
            net->errorSpikes += fire(&L->errNeg[i], -diff, p->errTraceDecay);
            L->eps[i] = L->errPos[i].trace - L->errNeg[i].trace;
        }
    }
}

// 3) value neurons integrate errors: dx = (W^T eps_below - eps_self) - leak * x
//    (Bogacz 2017, eq. for the value nodes; f is rectification so f' = 1 when active)
static void updateValues(SpikeNetwork* net) {
    SpikeParams* p = &spikeParams;
    for(int l = 0; l < net->numLayers; l++) {
        SpikeLayer* L = &net->layers[l];
        SpikeLayer* B = (l > 0) ? &net->layers[l - 1] : NULL;
        if(B) {
            // bottom-up: error spikes from the layer below through the same synapses (W^T eps),
            // accumulated row by row so the inner loop is contiguous in memory
            float* d = L->drive;
            for(int i = 0; i < L->n; i++) d[i] = 0;
            for(int k = 0; k < B->n; k++) {
                float e = B->eps[k];
                if(e == 0.0f) continue;
                const float* w = &B->weights[k * B->nAbove];
                for(int i = 0; i < L->n; i++) d[i] += w[i] * e;
            }
        }
        for(int i = 0; i < L->n; i++) {
            SpikeNeuron* v = &L->value[i];
            if(l == 0 && L->clamped[i]) {
                v->x = L->input[i];
            } else {
                float drive = -p->selfErrGain * L->eps[i];
                if(B) drive += L->drive[i];
                v->x += p->valueRate * (drive - p->valueLeak * v->x);
                v->x = clampf(v->x, 0.0f, 1.0f);
            }
            net->spikes += fire(v, v->x, p->traceDecay);
            L->rate[i] = v->trace;
        }
    }
}

// 4) local learning, triggered by error spikes:
//    errPos_i spike -> w_ij += lr * trace_j ; errNeg_i spike -> w_ij -= lr * trace_j
//    i.e. dW = lr * eps_post * r_pre (Hebbian PC rule), computed from spikes
static void learn(SpikeNetwork* net) {
    SpikeParams* p = &spikeParams;
    for(int l = 0; l < net->numLayers; l++) {
        SpikeLayer* L = &net->layers[l];
        if(L->locked || l + 1 >= net->numLayers) continue;
        SpikeLayer* A = &net->layers[l + 1];
        int decay = (p->weightDecay != 1.0f);
        for(int i = 0; i < L->n; i++) {
            float s = (float) (L->errPos[i].spike - L->errNeg[i].spike);
            if(s == 0.0f && !decay) continue;   // event driven: only rows whose error neuron spiked
            float* w = &L->weights[i * L->nAbove];
            const float* r = A->rate;
            float ls = s * p->learnRate;
            for(int j = 0; j < L->nAbove; j++) {
                w[j] = clampf((w[j] + ls * r[j]) * p->weightDecay, -p->weightMax, p->weightMax);
            }
        }
    }
}

void updateSpikeNetwork(SpikeNetwork* network) {
    network->errorSpikes = 0;
    network->spikes = 0;
    computeErrors(network);
    updateValues(network);
    learn(network);
}

void setInputCurrents(SpikeNetwork* network, float* currents) {
    SpikeLayer* L = &network->layers[0];
    for(int i = 0; i < L->n; i++) L->input[i] = currents[i];
}

void addInputCurrents(SpikeNetwork* network, float* currents) {
    setInputCurrents(network, currents);
}

void setInputClamped(SpikeNetwork* network, int index, char clamped) {
    network->layers[0].clamped[index] = clamped;
}

void randomizeLayerWeights(SpikeNetwork* network, int layer, float lo, float hi) {
    SpikeLayer* L = &network->layers[layer];
    for(int k = 0; k < L->n * L->nAbove; k++) L->weights[k] = lo + (hi - lo) * frand();
}

void getInputSpikes(SpikeNetwork* net, char* spikes) {
    for(int i = 0; i < net->layers[0].n; i++) {
        spikes[i] = net->layers[0].value[i].spike;
    }
}

float getTotalPotential(SpikeNetwork* network) {
    float total = 0;
    for(int l = 0; l < network->numLayers; l++)
        for(int i = 0; i < network->layers[l].n; i++) total += network->layers[l].value[i].x;
    return total;
}

float getTotalErrorPotential(SpikeNetwork* network) {
    float total = 0;
    for(int l = 0; l < network->numLayers; l++)
        for(int i = 0; i < network->layers[l].n; i++) {
            float e = network->layers[l].eps[i];
            total += e * e;
        }
    return total;
}

float getWeightAverage(SpikeNetwork* network) {
    int count = 0;
    float total = 0;
    for(int l = 0; l < network->numLayers; l++) {
        SpikeLayer* L = &network->layers[l];
        for(int k = 0; k < L->n * L->nAbove; k++) { total += L->weights[k]; count++; }
    }
    return count ? total / count : 0;
}

void setNetworkLock(SpikeNetwork* network, char locked) {
    for(int i = 0; i < network->numLayers; i++) {
        network->layers[i].locked = locked;
    }
}
