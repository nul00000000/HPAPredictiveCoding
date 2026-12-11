#ifndef SPIKENEURON_H
#define SPIKENEURON_H

#include <stdlib.h>

/*
 * Spiking predictive coding network (rate-coded, integrate-and-fire).
 *
 * Layer orientation (fixed in this revision):
 *   layers[0]              = sensory / data layer (pixels + label neurons)
 *   layers[numLayers - 1]  = top of the hierarchy
 *   layers[l + 1] PREDICTS layers[l] (top-down generative direction).
 *
 * Every value neuron i in layer l has TWO error neurons:
 *   errPos[i] fires when the neuron is more active than predicted  (r_i > mu_i)
 *   errNeg[i] fires when the neuron is less active than predicted  (r_i < mu_i)
 * so the signed prediction error eps_i = r_i - mu_i can be carried by spikes,
 * which are non-negative.
 *
 * Learning is local and event driven: when errPos_i (errNeg_i) spikes, every weight
 * into the prediction of neuron i moves up (down) in proportion to the presynaptic
 * neuron's trace, i.e. dW_ij ~ eps_i * r_j (Hebbian predictive-coding rule).
 */

typedef struct {
    float x;      // somatic drive / state variable (the PC "value"), integrates errors
    float v;      // membrane potential of the integrate-and-fire spike generator
    float trace;  // exponentially filtered spike train (synaptic current / rate estimate)
    int spike;    // spiked on this timestep
} SpikeNeuron;

typedef struct {
    int n;                // neurons in this layer
    int nAbove;           // neurons in the layer above (0 for the top layer)
    SpikeNeuron* value;
    SpikeNeuron* errPos;
    SpikeNeuron* errNeg;
    float* mu;            // current top-down prediction for each neuron
    float* eps;           // signed error trace: errPos.trace - errNeg.trace
    float* rate;          // copy of value[i].trace in a contiguous array (fast dot products)
    float* drive;         // scratch: bottom-up drive W^T eps_below

    float* weights;       // n x nAbove, weights[i * nAbove + j]: neuron j above -> prediction of neuron i
                          // NULL for the top layer

    float* input;         // external input current (data layer only, used when clamped[i])
    char* clamped;        // 1: value driven by external input, 0: driven by prediction errors

    char locked;          // 1: no weight learning in this layer
} SpikeLayer;

typedef struct {
    int numLayers;
    SpikeLayer* layers;

    int spikes;       // value-neuron spikes on the last step
    int errorSpikes;  // error-neuron spikes on the last step
} SpikeNetwork;

typedef struct {
    float valueRate;      // how fast x integrates its drive
    float valueLeak;      // decay of x toward 0 (sparsity prior)
    float traceDecay;     // trace <- trace * traceDecay + spike * (1 - traceDecay)
    float errTraceDecay;  // same, for error-neuron traces
    float errGain;        // gain from (r - mu) into error neurons
    float selfErrGain;    // weight of a latent's own (top-down) error vs. bottom-up errors (relative precision)
    float learnRate;      // weight change per error spike (scaled by presynaptic trace)
    float weightDecay;    // multiplicative decay applied to all plastic weights each step
    float weightMax;      // weights are clipped to [-weightMax, weightMax]
} SpikeParams;

extern SpikeParams spikeParams;

void initSpikeNetwork(int* layerSizes, int numLayers, SpikeNetwork* network);
void freeSpikeNetwork(SpikeNetwork* network);

void resetSpikeNetworkState(SpikeNetwork* network);   // clears x, v, traces; keeps weights
void updateSpikeNetwork(SpikeNetwork* network);       // one timestep

// data-layer helpers
void setInputCurrents(SpikeNetwork* network, float* currents);       // writes layers[0].input
void addInputCurrents(SpikeNetwork* network, float* currents);       // kept for old demos: same as set
void setInputClamped(SpikeNetwork* network, int index, char clamped);
void randomizeLayerWeights(SpikeNetwork* network, int layer, float lo, float hi); // weights predicting `layer`

void getInputSpikes(SpikeNetwork* net, char* spikes);

//utilities
float getTotalPotential(SpikeNetwork* net);
float getTotalErrorPotential(SpikeNetwork* net);
float getWeightAverage(SpikeNetwork* net);
void setNetworkLock(SpikeNetwork* net, char locked);

#endif
