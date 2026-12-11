#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <string.h>
#include "neuron.h"
#include "spikeneuron.h"
#include "lodepng.h"
#include "time.h"

//assumes 32x32
int decode(const char* filename, float* imagef) {
	int error;
	int width;
	int height;

	unsigned char* image = 0;

	error = lodepng_decode32_file(&image, &width, &height, filename);
	if(error) printf("error %u: %s\n", error, lodepng_error_text(error));

	for(int i = 0; i < 32 * 32; i++) {
		int r = image[i * 4];
		int g = image[i * 4 + 1];
		int b = image[i * 4 + 2];
		imagef[i] = ((float) r + (float) g + (float) b) / 3.0f / 256.0f;
	}

	free(image);
	return error;
}

int encode(const char* filename, float* imagef) {
	int error;

	unsigned char* image = malloc(32 * 32 * 4);

	for(int i = 0; i < 32 * 32; i++) {
		int a = (int) (fmin(fmax(imagef[i], 0.0f), 1.0f) * 255.0f);
		image[i * 4] = (char) a;
		image[i * 4 + 1] = (char) a;
		image[i * 4 + 2] = (char) a;
		image[i * 4 + 3] = 255;
	}

	error = lodepng_encode32_file(filename, image, 32, 32);
	if(error) printf("error %u: %s\n", error, lodepng_error_text(error));

	free(image);
	return error;
}

char cars[92] = " `.-':_,^=;><+!rc*/z?sLTv)J7(|Fi{C}fI31tlu[neoZ5Yxjya]2ESwqkP6h9d4VpOGbUAKXHm8RD#$Bg0MNWQ%&@";

void print128x128Img(float* img) {
	for(int i = 0; i < 128; i++) {
		for(int j = 0; j < 128; j++) {
			int ind = (int) (fmax(fmin(img[i * 128 + j], 1.0f), 0.0f) * 91.0f);
			printf("%c", cars[ind]);
			// printf("%d ", ind);
		}
		printf("\n");
	}
}

void print32x32Img(float* img) {
	for(int i = 0; i < 32; i++) {
		for(int j = 0; j < 32; j++) {
			int ind = (int) (fmax(fmin(img[i * 32 + j], 1.0f), 0.0f) * 91.0f);
			printf("%c", cars[ind]);
			// printf("%d ", ind);
		}
		printf("\n");
	}
}

void printImg(float* img, int w, int h) {
	for(int i = 0; i < h; i++) {
		for(int j = 0; j < w; j++) {
			int ind = (int) (fmax(fmin(img[i * w + j], 1.0f), 0.0f) * 91.0f);
			printf("%c", cars[ind]);
			// printf("%d ", ind);
		}
		printf("\n");
	}
}

void demo() {
	float* images[16];
	float* imageout = (float*) malloc(32 * 32 * sizeof(float));
	for(int i = 0; i < 16; i++) {
		images[i] = (float*) malloc(32 * 32 * sizeof(float));
		char name[30];
		sprintf(name, "../obamas/%da.png", i + 1);
		decode(name, images[i]);
		for(int j = 0; j < 32*32; j++) {
			imageout[j] += images[i][j] / 16.0f;
		}
	}

	encode("../obamasout/avg.png", imageout);

	Network network;
	int layerSizes[4] = {32*32, 32*8, 32*2, 16};
	initNetwork(layerSizes, 4, &network);
	randomizeNetworkLatents(&network);

	for(int i = 0; i < 3; i++) {
	    trainNetwork(&network, images, 16, 100, 100);
	    printf("Gen %d Loss: %f\n", i * 100, getLoss(&network));

	    generateOutput(&network, 4000);

	    for(int i = 0; i < 32; i++) {
	        for(int j = 0; j < 32; j++) {
	            imageout[i * 32 + j] = network.layers[0].lower[i * 32 + j].x;
	        }
	    }
	    char name[30];
	    sprintf(name, "../obamasout/%03d.png", i);
	    encode(name, imageout);
	}

	// NetworkGPU gnet;
	// copyNetworkToGPU(&network, &gnet);
	// for(int i = 0; i < 128; i++) {
	//    trainNetworkGPU(gnet, images, 32*32, 16, 400, 100);
	//    copyNetworkFromGPU(gnet, &network);

	//   printf("Gen %d Loss: %f\n", i * 100, getLoss(&network));

	// generateOutputGPU(gnet, 4000);
	// copyNetworkFromGPU(gnet, &network);

	// for(int i = 0; i < 32; i++) {
	// for(int j = 0; j < 32; j++) {
	// imageout[i * 32 + j] = network.layers[0].lower[i * 32 + j].x;
	// }
	// }
	// char name[30];
	// sprintf(name, "../obamasout/%03d.png", i);
	// encode(name, imageout);
	// }

	float tcpu;
	float tgpu = 1;
	clock_t start;
	clock_t end;

	start = clock();
	generateOutput(&network, 4000);
	end = clock();
	tcpu = (float) (end - start) * 1000 / (float)CLOCKS_PER_SEC;

	for(int i = 0; i < 32; i++) {
		for(int j = 0; j < 32; j++) {
			imageout[i * 32 + j] = network.layers[0].lower[i * 32 + j].x;
		}
	}
	encode("../obamasout/final.png", imageout);

	randomizeNetworkLatents(&network);
	/*
	   copyNetworkToGPU(&network, &gnet);
	   generateOutputGPU(gnet, 4000);
	   copyNetworkFromGPU(gnet, &network);

	   start = clock();
	   for(int i = 0; i < 10; i++) {
	   copyNetworkToGPU(&network, &gnet);
	   generateOutputGPU(gnet, 4000);
	   copyNetworkFromGPU(gnet, &network);
	   }
	   end = clock();
	   tgpu = (float) (end - start) * 1000 / (float)CLOCKS_PER_SEC / 10;
	   */
	printf("CPU: %.3f, GPU: %.3f, Speedup: %.3f\n", tcpu, tgpu, tcpu/tgpu);

	for(int i = 0; i < 32; i++) {
		for(int j = 0; j < 32; j++) {
			imageout[i * 32 + j] = network.layers[0].lower[i * 32 + j].x;
		}
	}
	encode("../obamasout/finalgpu.png", imageout);

	for(int i = 0; i < 16; i++) {
		free(images[i]);
	}
	free(imageout);
	//freeNetworkGPU(gnet);
	freeNetwork(&network);
}

static float frand01(void) { return (float) rand() / RAND_MAX; }

void freeEnergyDemo() {
    SpikeNetwork network;
    int layerSizes[5] = {10, 10, 10, 10, 10};
    float inputs[10] = {0, 0.1f, 0, 0.2f, 0, 0, 0, 0, 0, 0};
    initSpikeNetwork(layerSizes, 5, &network);
    setNetworkLock(&network, 0);
    printf("Network initialized\n");
    for(int i = 0; i < 5000; i++) {
        updateSpikeNetwork(&network);
        if(i % 50 == 0) {
            printf("%d, %d, %d, %.3f, %.3f, %.3f\n", i, 
                    network.spikes, network.errorSpikes, 
                    getTotalPotential(&network), getTotalErrorPotential(&network),
                    getWeightAverage(&network));
        }

        if(i == 3500) {
            inputs[6] = 0.15f;
        }

        addInputCurrents(&network, inputs);
    }
    printf("Done\n");
}

/*
 * Experiment 1: circular motion direction.
 *
 * Data layer (layers[0]) = 36 "current" pixels + 36 "lagged" pixels + 2 label neurons.
 * The lagged pixels see the same 6x6 image CM_LAG timesteps ago (a delay line, like the
 * delayed arm of a Reichardt / Barlow-Levick motion detector). A single frame contains
 * no information about direction, so without some memory of the past the task is
 * impossible for a generative model of the current input.
 *
 * Training: labels clamped (CW = 1 / CCW = 1). Testing: learning off, labels released,
 * so the label neurons fire only if the network's top-down prediction drives them.
 */
#define CM_PIXELS 36
#define CM_CW (2 * CM_PIXELS)
#define CM_CCW (2 * CM_PIXELS + 1)
#define CM_DATA (2 * CM_PIXELS + 2)
#define CM_HIDDEN 38
#define CM_LAYERS 4
#define CM_SPEED 0.01f      // radians per timestep (was 0.03: too fast for rate codes, see notes)
#define CM_LAG 60           // timesteps; 0.6 rad of motion between current and lagged frame
#define CM_TEST_STEPS 500
#define CM_TEST_SETTLE 100  // spikes are counted after this many steps (lag buffer must fill first)

// blob on a circle of radius 0.7 drawn on a 6x6 grid (unchanged encoding)
static void drawCircleFrame(float a, float* inputs) {
	float x = cosf(a) * 0.7f;
	float y = sinf(a) * 0.7f;
	for(int j = 0; j < 6; j++) {
		for(int k = 0; k < 6; k++) {
			float fx = (j - 2.5f) / 2.5f;
			float fy = (k - 2.5f) / 2.5f;
			float distS = 1 - (sqrtf((x - fx) * (x - fx) + (y - fy) * (y - fy)) / 8);
			inputs[j * 6 + k] = (distS * distS) > 0.9f ? (distS - 0.9f) * 10.0f : 0.0f;
		}
	}
}

typedef struct {
	float frames[CM_LAG][CM_PIXELS];
	int pos;
} LagLine;

static void resetLag(LagLine* lag) {
	memset(lag, 0, sizeof(LagLine));
}

// writes the frame from CM_LAG steps ago into inputs[CM_PIXELS..2*CM_PIXELS) and stores the current one
static void pushLag(LagLine* lag, float* inputs) {
	float* oldest = lag->frames[lag->pos];
	for(int i = 0; i < CM_PIXELS; i++) {
		inputs[CM_PIXELS + i] = oldest[i];
		oldest[i] = inputs[i];
	}
	lag->pos = (lag->pos + 1) % CM_LAG;
}

static void circularMotionTest(SpikeNetwork* network, LagLine* lag, int* correct, int* wrong) {
	float inputs[CM_DATA];
	char c = rand() & 1;
	float a = frand01() * 6.2831853f;
	int cw = 0, ccw = 0;

	setNetworkLock(network, 1);
	resetSpikeNetworkState(network);
	resetLag(lag);
	setInputClamped(network, CM_CW, 0);
	setInputClamped(network, CM_CCW, 0);
	inputs[CM_CW] = 0;
	inputs[CM_CCW] = 0;

	for(int l = 0; l < CM_TEST_STEPS; l++) {
		a += c ? CM_SPEED : -CM_SPEED;
		drawCircleFrame(a, inputs);
		pushLag(lag, inputs);
		setInputCurrents(network, inputs);
		updateSpikeNetwork(network);
		if(l >= CM_TEST_SETTLE) {
			cw  += network->layers[0].value[CM_CW].spike;
			ccw += network->layers[0].value[CM_CCW].spike;
		}
	}
	*correct = c ? cw : ccw;
	*wrong   = c ? ccw : cw;

	// back to training mode with a clean state
	setInputClamped(network, CM_CW, 1);
	setInputClamped(network, CM_CCW, 1);
	resetSpikeNetworkState(network);
	resetLag(lag);
	setNetworkLock(network, 0);
}

void circularMotionExp(int trainSteps, int testEvery) {
	float a = 0;
	char clockwise = rand() & 1;
	float inputs[CM_DATA];
	static LagLine lag;
	resetLag(&lag);

	SpikeNetwork network;
	int layerSizes[CM_LAYERS] = {CM_DATA, CM_HIDDEN, CM_HIDDEN, CM_HIDDEN};
	initSpikeNetwork(layerSizes, CM_LAYERS, &network);
	setNetworkLock(&network, 0);

	int hits = 0, tests = 0;
	printf("step,correct,wrong,diff\n");
	for(int i = 0; i < trainSteps; i++) {
		if(rand() % 1000 == 0) {
			clockwise = !clockwise;
		}
		a += clockwise ? CM_SPEED : -CM_SPEED;
		drawCircleFrame(a, inputs);
		pushLag(&lag, inputs);
		inputs[CM_CW] = clockwise;
		inputs[CM_CCW] = !clockwise;
		setInputCurrents(&network, inputs);
		updateSpikeNetwork(&network);

		if((i + 1) % testEvery == 0) {
			int correct, wrong;
			circularMotionTest(&network, &lag, &correct, &wrong);
			printf("%d,%d,%d,%d\n", i + 1, correct, wrong, correct - wrong);
			tests++;
			hits += correct > wrong;
			if(tests % 100 == 0) {
				fprintf(stderr, "step %d: %d/100 recent tests correct\n", i + 1, hits);
				hits = 0;
			}
		}
	}
	freeSpikeNetwork(&network);
}

/*
 * Experiment 2: MNIST digits (static input).
 *
 * Same layout as experiment 1: the data layer (layers[0]) holds 784 pixel neurons + 10 label
 * neurons, and the hidden layers above predict both. Each image is shown as constant input
 * currents (pixel / 255) for MN_PRESENT timesteps and then swapped for the next one; the
 * network state is reset between images.
 *   Training: the true class's label neuron is clamped to 1, the other nine to 0. Learning is
 *             switched on after MN_SETTLE steps so the latents first settle on the image.
 *   Testing:  learning off, the 10 label neurons are released; the prediction is the label
 *             neuron with the most spikes after MN_SETTLE steps (ties broken by the traces).
 */
#define MN_PIX 784
#define MN_CLASSES 10
#define MN_DATA (MN_PIX + MN_CLASSES)
#define MN_PRESENT 60     // timesteps per image (training and testing)
#define MN_SETTLE 20      // timesteps before learning / spike counting starts
#define MN_INIT_GAIN 0.5f // initial weights ~ U(-a, a), a = gain * sqrt(3 / fan-in)
#define MN_LEARN_RATE 0.001f // starting learning rate (experiment 1 uses a constant 0.002)

typedef struct {
	int count;
	unsigned char* images;  // count x 784
	unsigned char* labels;  // count
} MnistSet;

static unsigned readBE32(FILE* f) {
	unsigned char b[4];
	if(fread(b, 1, 4, f) != 4) return 0;
	return ((unsigned) b[0] << 24) | ((unsigned) b[1] << 16) | ((unsigned) b[2] << 8) | b[3];
}

// reads the raw (un-gzipped) MNIST idx files, e.g. data/mnist/train-images-idx3-ubyte
static int loadMnist(const char* dir, const char* prefix, MnistSet* set) {
	char path[512];
	snprintf(path, sizeof(path), "%s/%s-images-idx3-ubyte", dir, prefix);
	FILE* fi = fopen(path, "rb");
	if(!fi) { fprintf(stderr, "cannot open %s (run scripts/get_mnist.sh from the code folder)\n", path); return 0; }
	if(readBE32(fi) != 2051) { fprintf(stderr, "%s: not an idx3 image file\n", path); fclose(fi); return 0; }
	int n = (int) readBE32(fi);
	int rows = (int) readBE32(fi), cols = (int) readBE32(fi);
	if(rows * cols != MN_PIX) { fprintf(stderr, "%s: expected 28x28 images\n", path); fclose(fi); return 0; }

	snprintf(path, sizeof(path), "%s/%s-labels-idx1-ubyte", dir, prefix);
	FILE* fl = fopen(path, "rb");
	if(!fl) { fprintf(stderr, "cannot open %s\n", path); fclose(fi); return 0; }
	if(readBE32(fl) != 2049 || (int) readBE32(fl) != n) {
		fprintf(stderr, "%s: bad label file\n", path); fclose(fi); fclose(fl); return 0;
	}
	set->count = n;
	set->images = (unsigned char*) malloc((size_t) n * MN_PIX);
	set->labels = (unsigned char*) malloc(n);
	int ok = fread(set->images, MN_PIX, n, fi) == (size_t) n && fread(set->labels, 1, n, fl) == (size_t) n;
	fclose(fi);
	fclose(fl);
	if(!ok) fprintf(stderr, "short read in %s\n", dir);
	return ok;
}

static void freeMnist(MnistSet* set) {
	free(set->images);
	free(set->labels);
}

// pixels -> input currents; label < 0 gives all-zero label currents
static void setMnistImage(SpikeNetwork* network, const unsigned char* img, int label) {
	float inputs[MN_DATA];
	for(int i = 0; i < MN_PIX; i++) inputs[i] = img[i] / 255.0f;
	for(int c = 0; c < MN_CLASSES; c++) inputs[MN_PIX + c] = (c == label) ? 1.0f : 0.0f;
	setInputCurrents(network, inputs);
}

static void mnistTrainSample(SpikeNetwork* network, const unsigned char* img, int label) {
	resetSpikeNetworkState(network);
	setMnistImage(network, img, label);
	setNetworkLock(network, 1);
	for(int t = 0; t < MN_PRESENT; t++) {
		if(t == MN_SETTLE) setNetworkLock(network, 0);
		updateSpikeNetwork(network);
	}
	setNetworkLock(network, 1);
}

static int mnistClassify(SpikeNetwork* network, const unsigned char* img) {
	int counts[MN_CLASSES] = {0};
	float traces[MN_CLASSES] = {0};
	SpikeLayer* L = &network->layers[0];
	resetSpikeNetworkState(network);
	for(int c = 0; c < MN_CLASSES; c++) setInputClamped(network, MN_PIX + c, 0);
	setMnistImage(network, img, -1);
	setNetworkLock(network, 1);
	for(int t = 0; t < MN_PRESENT; t++) {
		updateSpikeNetwork(network);
		if(t >= MN_SETTLE) {
			for(int c = 0; c < MN_CLASSES; c++) {
				counts[c] += L->value[MN_PIX + c].spike;
				traces[c] += L->value[MN_PIX + c].trace;
			}
		}
	}
	for(int c = 0; c < MN_CLASSES; c++) setInputClamped(network, MN_PIX + c, 1);
	int best = 0;
	for(int c = 1; c < MN_CLASSES; c++) {
		if(counts[c] > counts[best] || (counts[c] == counts[best] && traces[c] > traces[best])) best = c;
	}
	return best;
}

static float mnistEvaluate(SpikeNetwork* network, MnistSet* test, int nTest, int confusion[MN_CLASSES][MN_CLASSES]) {
	int correct = 0;
	if(confusion) memset(confusion, 0, sizeof(int) * MN_CLASSES * MN_CLASSES);
	for(int k = 0; k < nTest; k++) {
		int pred = mnistClassify(network, &test->images[(size_t) k * MN_PIX]);
		int truth = test->labels[k];
		correct += (pred == truth);
		if(confusion) confusion[truth][pred]++;
	}
	return (float) correct / nTest;
}

// layers: 794 (pixels + labels) <- hidden1 [<- hidden2]
// prints CSV "epoch,trained,test_accuracy" to stdout (also evaluated every evalEvery images if > 0)
void mnistExp(const char* dir, int nTrain, int nTest, int epochs, int hidden1, int hidden2, int evalEvery) {
	MnistSet train, test;
	if(!loadMnist(dir, "train", &train)) return;
	if(!loadMnist(dir, "t10k", &test)) { freeMnist(&train); return; }
	if(nTrain > train.count) nTrain = train.count;
	if(nTest > test.count) nTest = test.count;

	spikeParams.weightDecay = 1.0f;   // no forgetting between images
	// learning rate decays linearly from MN_LEARN_RATE to 0 over the whole run (with a constant
	// rate the test accuracy keeps wandering by several percent from one checkpoint to the next)
	float baseRate = MN_LEARN_RATE;
	long totalImages = (long) nTrain * epochs;

	SpikeNetwork network;
	int layerSizes[3] = {MN_DATA, hidden1, hidden2};
	int numLayers = hidden2 > 0 ? 3 : 2;
	initSpikeNetwork(layerSizes, numLayers, &network);
	// zero-mean weights scaled by fan-in: with 784 inputs the experiment-1 init (all positive)
	// makes every hidden neuron start out nearly identical
	for(int l = 0; l < numLayers - 1; l++) {
		float a = MN_INIT_GAIN * sqrtf(3.0f / layerSizes[l + 1]);
		randomizeLayerWeights(&network, l, -a, a);
	}

	int* order = (int*) malloc(nTrain * sizeof(int));
	for(int i = 0; i < nTrain; i++) order[i] = i;
	int confusion[MN_CLASSES][MN_CLASSES];

	printf("epoch,trained,test_accuracy\n");
	float acc = mnistEvaluate(&network, &test, nTest, NULL);
	printf("0,0,%.4f\n", acc);
	fprintf(stderr, "untrained: test accuracy %.2f%% on %d images\n", 100 * acc, nTest);
	time_t start = time(NULL);
	int trained = 0;
	for(int e = 1; e <= epochs; e++) {
		for(int i = nTrain - 1; i > 0; i--) {  // shuffle each epoch
			int j = rand() % (i + 1);
			int t = order[i]; order[i] = order[j]; order[j] = t;
		}
		for(int i = 0; i < nTrain; i++) {
			int k = order[i];
			spikeParams.learnRate = baseRate * (1.0f - (float) trained / totalImages);
			mnistTrainSample(&network, &train.images[(size_t) k * MN_PIX], train.labels[k]);
			trained++;
			if(evalEvery > 0 && trained % evalEvery == 0 && i + 1 < nTrain) {
				acc = mnistEvaluate(&network, &test, nTest, NULL);
				printf("%d,%d,%.4f\n", e, trained, acc);
				fflush(stdout);
				fprintf(stderr, "epoch %d, %d images: test accuracy %.2f%% (%ld s)\n", e, trained, 100 * acc,
						(long) (time(NULL) - start));
			}
		}
		acc = mnistEvaluate(&network, &test, nTest, e == epochs ? confusion : NULL);
		printf("%d,%d,%.4f\n", e, trained, acc);
		fflush(stdout);
		fprintf(stderr, "epoch %d done, %d images: test accuracy %.2f%% on %d images (%ld s)\n", e, trained,
				100 * acc, nTest, (long) (time(NULL) - start));
	}

	if(epochs > 0) {
		fprintf(stderr, "confusion matrix (rows = true digit, columns = predicted):\n");
		for(int a = 0; a < MN_CLASSES; a++) {
			for(int b = 0; b < MN_CLASSES; b++) fprintf(stderr, "%5d", confusion[a][b]);
			fprintf(stderr, "\n");
		}
	}
	free(order);
	freeSpikeNetwork(&network);
	freeMnist(&train);
	freeMnist(&test);
}

// usage: ./main                       experiment 1, random seed
//        ./main SEED [STEPS] [EVERY]  experiment 1, fixed seed
//        ./main mnist [DIR] [TRAIN] [TEST] [EPOCHS] [HIDDEN1] [HIDDEN2] [SEED] [EVAL_EVERY]
//                                     experiment 2 (MNIST); defaults: data/mnist 60000 10000 1 128 0 1 0
//        ./main free                  free-energy demo
int main(int argc, char** argv) {
	if(argc > 1 && !strcmp(argv[1], "mnist")) {
		const char* dir = argc > 2 ? argv[2] : "data/mnist";
		int nTrain = argc > 3 ? atoi(argv[3]) : 60000;
		int nTest = argc > 4 ? atoi(argv[4]) : 10000;
		int epochs = argc > 5 ? atoi(argv[5]) : 1;
		int hidden1 = argc > 6 ? atoi(argv[6]) : 128;
		int hidden2 = argc > 7 ? atoi(argv[7]) : 0;
		unsigned seed = argc > 8 ? (unsigned) atoi(argv[8]) : 1;
		int evalEvery = argc > 9 ? atoi(argv[9]) : 0;
		srand(seed);
		fprintf(stderr, "experiment 2 (MNIST): %d train, %d test, %d epoch(s), layers 794-%d", nTrain, nTest, epochs, hidden1);
		if(hidden2 > 0) fprintf(stderr, "-%d", hidden2);
		fprintf(stderr, ", seed %u\n", seed);
		mnistExp(dir, nTrain, nTest, epochs, hidden1, hidden2, evalEvery);
		return 0;
	}
	if(argc > 1 && !strncmp(argv[1], "free", 4)) {
		printf("Spiking Predictive Coding\n");
		freeEnergyDemo();
		return 0;
	}
	unsigned seed = argc > 1 ? (unsigned) atoi(argv[1]) : (unsigned) time(NULL);
	int trainSteps = argc > 2 ? atoi(argv[2]) : 1000000;
	int testEvery = argc > 3 ? atoi(argv[3]) : 1000;
	srand(seed);
	fprintf(stderr, "experiment 1: seed %u, %d training steps, test every %d\n", seed, trainSteps, testEvery);
	circularMotionExp(trainSteps, testEvery);
	return 0;
}
