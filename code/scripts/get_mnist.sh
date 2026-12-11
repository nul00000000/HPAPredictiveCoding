#!/bin/sh
# Downloads MNIST (the original LeCun idx files) into code/data/mnist and unzips them.
# Run from the code folder:  sh scripts/get_mnist.sh
# Mirror: https://github.com/fgnt/mnist (same files as http://yann.lecun.com/exdb/mnist/)
set -e
DIR=data/mnist
URL=https://raw.githubusercontent.com/fgnt/mnist/master
mkdir -p "$DIR"
for f in train-images-idx3-ubyte train-labels-idx1-ubyte t10k-images-idx3-ubyte t10k-labels-idx1-ubyte; do
	if [ ! -f "$DIR/$f" ]; then
		echo "downloading $f"
		curl -fsSL "$URL/$f.gz" | gunzip -c > "$DIR/$f.part"
		mv "$DIR/$f.part" "$DIR/$f"
	fi
done
echo "MNIST ready in $DIR"
ls -l "$DIR"
