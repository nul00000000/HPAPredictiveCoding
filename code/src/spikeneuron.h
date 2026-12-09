#include <stdlib.h>

typedef struct {
    float x;
    int spike;
} SpikeNeuron;

typedef struct {
    int numUpper;
    int numLower;
    SpikeNeuron* lower;
    SpikeNeuron* error;
    float* weights; //nullptr if top layer
    char locked; //prevents weights from decaying or growing
} SpikeLayer;

typedef struct {
    int numLayers;
    SpikeLayer* layers;

    int spikes; //does not include error spikes
    int errorSpikes;
} SpikeNetwork;

void initSpikeNeuron(SpikeNeuron* n);
void initSpikeLayer(int numUpper, int numLower, SpikeLayer* layer);
void initSpikeNetwork(int* layerSizes, int numLayers, SpikeNetwork* network);

void freeSpikeLayer(SpikeLayer* layer);
void freeSpikeNetwork(SpikeNetwork* network);

void processLayerSpikes(SpikeLayer* layer, SpikeLayer* above);
void processSpikes(SpikeNetwork* net);
void createLayerSpikes(SpikeLayer* layer, int* spikes, int* errorSpikes);
void createSpikes(SpikeNetwork* net);

void updateSpikeNetwork(SpikeNetwork* net);
void addLayerCurrents(SpikeLayer* layer, float* currents);
void addInputCurrents(SpikeNetwork* net, float* currents);

//utilities
float getTotalPotential(SpikeNetwork* net);
float getTotalErrorPotential(SpikeNetwork* net);
float getWeightAverage(SpikeNetwork* net);
void setNetworkLock(SpikeNetwork* net, char locked);

void getInputSpikes(SpikeNetwork* net, char* spikes);

void trainSpikeNetwork(SpikeNetwork* net, float** inputs, int numSamples, int numTimesteps);
