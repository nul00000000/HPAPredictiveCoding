FILES = src/main.c src/neuron.c src/lodepng.c src/spikeneuron.c
INCLUDE = include
OUT = main
CFLAGS = -O3 -Wall

all: $(OUT)

$(OUT): $(FILES) src/spikeneuron.h include/neuron.h
	gcc $(CFLAGS) -o $(OUT) $(FILES) -I$(INCLUDE) -lm

# experiment 1, fixed seed; per-test results go to output/out.csv
run: $(OUT)
	mkdir -p output
	./$(OUT) 1 > output/out.csv

# experiment 2 (MNIST): downloads the data if needed, full 60k/10k run; CSV in output/mnist.csv
mnist: $(OUT)
	sh scripts/get_mnist.sh
	mkdir -p output
	./$(OUT) mnist data/mnist 60000 10000 1 128 0 1 10000 > output/mnist.csv

clean:
	rm -f $(OUT)
