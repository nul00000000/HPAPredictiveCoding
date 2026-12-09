#include "spikeneuron.h"

#define SPIKE_THRESHOLD (1.0f)
#define ERROR_WEIGHTS (1.0f)
#define LATENT_LEAK (0.99f)

#define WEIGHT_INCREASE (1.1f)
#define WEIGHT_LEAK (0.993f)

void initSpikeNeuron(SpikeNeuron* n) {
	n->x = 0.0f;
	n->spike = rand() & 0x1;
}

void initSpikeLayer(int numUpper, int numLower, SpikeLayer* layer) {
	layer->numUpper = numUpper;
	layer->numLower = numLower;
    layer->locked = 0;
	layer->lower = (SpikeNeuron*) malloc(numLower * sizeof(SpikeNeuron));
	layer->error = (SpikeNeuron*) malloc(numLower * sizeof(SpikeNeuron));
	for(int i = 0; i < numLower; i++) {
		initSpikeNeuron(&layer->lower[i]);
		initSpikeNeuron(&layer->error[i]);
	}
	if(numUpper * numLower > 0) {
		layer->weights = (float*) malloc(numUpper * numLower * sizeof(float));
		for(int i = 0; i < numUpper * numLower; i++) {
			layer->weights[i] = (float) rand() / RAND_MAX;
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
	for(int i = 0; i < numLayers - 1; i++) {
		initSpikeLayer(layerSizes[i + 1], layerSizes[i], &network->layers[i]);
	}
	initSpikeLayer(0, layerSizes[numLayers - 1], &network->layers[numLayers - 1]);
}

void freeSpikeLayer(SpikeLayer* layer) {
	free(layer->lower);
	free(layer->error);
    if(layer->weights) free(layer->weights);
}

void freeSpikeNetwork(SpikeNetwork* network) {
    for(int i = 0; i < network->numLayers; i++) {
        freeSpikeLayer(&network->layers[i]);
    }
    free(network->layers);
}

//above: the layer above the one being processed
void processLayerSpikes(SpikeLayer* layer, SpikeLayer* above) {
    for(int i = 0; i < layer->numLower; i++) {
        layer->lower[i].x -= layer->error[i].spike * ERROR_WEIGHTS;
        layer->error[i].x += layer->lower[i].spike * ERROR_WEIGHTS;
        for(int j = 0; j < layer->numUpper; j++) {
            layer->lower[i].x += above->error[j].spike * layer->weights[i * layer->numUpper + j];
            //part of me thinks these spikes should decrease the weight but idk
            above->error[j].x -= layer->lower[i].spike * layer->weights[i * layer->numUpper + j];
            if(!layer->locked) {
                if(above->error[j].spike) {
                    layer->weights[i * layer->numUpper + j] *= WEIGHT_INCREASE;
                    if(layer->weights[i * layer->numUpper + j] > 1.0f) {
                        layer->weights[i * layer->numUpper + j] = 1.0f;
                    }
                }
                layer->weights[i * layer->numUpper + j] *= WEIGHT_LEAK;
            }
        }
    }
}

void processSpikes(SpikeNetwork* network) {
    for(int i = 0; i < network->numLayers - 1; i++) {
        processLayerSpikes(&network->layers[i], &network->layers[i + 1]);
    }
    processLayerSpikes(&network->layers[network->numLayers - 1], 0);
}

void createLayerSpikes(SpikeLayer* layer, int* spikes, int* errorSpikes) {
    for(int i = 0; i < layer->numLower; i++) {
        if(layer->lower[i].x < 0) layer->lower[i].x = 0;
        if(layer->error[i].x < 0) layer->error[i].x = 0;

        //leaky
        layer->lower[i].x *= LATENT_LEAK;
        layer->error[i].x *= LATENT_LEAK;

        layer->lower[i].spike = (layer->lower[i].x >= SPIKE_THRESHOLD);
        layer->error[i].spike = (layer->error[i].x >= SPIKE_THRESHOLD);
        if(layer->lower[i].spike) {
            layer->lower[i].x -= SPIKE_THRESHOLD;
            (*spikes)++;
        }
        if(layer->error[i].spike) {
            layer->error[i].x -= SPIKE_THRESHOLD;
            (*errorSpikes)++;
        }
    }
}

void createSpikes(SpikeNetwork* network) {
    for(int i = 0; i < network->numLayers; i++) {
        createLayerSpikes(&network->layers[i], &network->spikes, &network->errorSpikes);
    }
}

void updateSpikeNetwork(SpikeNetwork* network) {
    network->errorSpikes = 0;
    network->spikes = 0;
    processSpikes(network);
    createSpikes(network);
}

//assumed to have the same number of elements in currents as neurons in layer
void addLayerCurrents(SpikeLayer* layer, float* currents) {
    for(int i = 0; i < layer->numLower; i++) {
        layer->lower[i].x += currents[i];
    }
}

void addInputCurrents(SpikeNetwork* network, float* currents) {
   addLayerCurrents(&network->layers[network->numLayers - 1], currents); 
}

float getTotalPotential(SpikeNetwork* network) {
    float total = 0;
    for(int i = 0; i < network->numLayers; i++) {
        for(int j = 0; j < network->layers[i].numLower; j++) {
            total += network->layers[i].lower[j].x;
        }
    }
    return total;
}

float getTotalErrorPotential(SpikeNetwork* network) {
    float total = 0;
    for(int i = 0; i < network->numLayers; i++) {
        for(int j = 0; j < network->layers[i].numLower; j++) {
            total += network->layers[i].error[j].x;
        }
    }
    return total;
}

float getWeightAverage(SpikeNetwork* network) {
    int totalWeights = 0;
    float totalWeight = 0;
    for(int i = 0; i < network->numLayers; i++) {
        for(int j = 0; j < network->layers[i].numLower * network->layers[i].numUpper; j++) {
            totalWeights++;
            totalWeight += network->layers[i].weights[j];
        }
    }
    return totalWeight / totalWeights;
}

void setNetworkLock(SpikeNetwork* network, char locked) {
    for(int i = 0; i < network->numLayers; i++) {
        network->layers[i].locked = locked;
    }
}

void getInputSpikes(SpikeNetwork* net, char* spikes) {
    for(int i = 0; i < net->layers[0].numLower; i++) {
        spikes[i] = net->layers[0].lower[i].spike;
    }
}
