# Experiment 2 (MNIST digits)

All C, same spiking predictive-coding core as experiment 1 (`code/src/spikeneuron.c`).

```
cd code
sh scripts/get_mnist.sh                       # downloads MNIST into code/data/mnist (once)
make && ./main mnist data/mnist 60000 10000 1 128 0 1 10000 > out.csv
# arguments: DIR TRAIN TEST EPOCHS HIDDEN1 HIDDEN2 SEED EVAL_EVERY   (or just: make mnist)
```

## Setup

* Layers: data layer of 784 pixel neurons + 10 label neurons, one hidden layer of 128 (optionally a second hidden layer).
  This is the same layout as experiment 1: the hidden layer predicts both the image and the label.
* Each image is shown as constant input currents (pixel / 255) for 60 timesteps, then swapped for the next one;
  the network state is reset between images (as planned on the slide: "treated statically and simply swapped out").
* Training: the true label neuron is clamped to 1, the other nine to 0. Learning is off for the first 20 timesteps
  (the hidden layer settles on the image first) and on for the remaining 40.
* Testing: learning off, all 10 label neurons released. They fire only through the hidden layer's top-down prediction.
  The predicted digit is the label neuron with the most spikes in timesteps 20-60.
* One pass over the 60,000 training images, tested on all 10,000 test images. About 6 minutes on one CPU core.

## Results

Full test set (10,000 images), one pass over the 60,000 training images, seed 1:

| hidden neurons | learning rate | after 10k | 20k | 30k | 40k | 50k | 60k (end) |
|---|---|---|---|---|---|---|---|
| 128 (default) | 0.001 → 0 linear decay | 83.9 % | **85.5 %** | 84.2 % | 83.2 % | 83.1 % | 82.8 % |
| 128 | constant 0.0005 | 83.7 % | **86.4 %** | 84.4 % | 82.6 % | 84.9 % | 82.5 % |
| 256 | constant 0.0005 | 86.2 % | **87.2 %** | 85.8 % | 84.4 % | 83.4 % | 85.2 % |

Untrained: 10-20 %. Accuracy peaks after ~20k images and then drifts down by 2-3 points. The likely reason is
that the network minimises prediction error over 784 pixels + 10 labels, so after the label mapping is learned,
further training mostly refines the image reconstruction, partly at the label's expense. Stopping at the peak
(e.g. `./main mnist data/mnist 20000`) or more hidden neurons both help. Biggest confusions (128, end of run):
9 → 8 / 4, 5 → 0 / 3, 8 → 0, 1 → 8.

For context: these are one-pass results from a generative, fully spiking network with local Hebbian learning, which
has to infer the digit by predicting it, not a discriminatively trained classifier; a backprop MLP gets ~98 %.

## Changes needed to make it work (and why)

1. **Rectified predictions (core change, also used by experiment 1).** The error neurons compared a non-negative
   firing rate with a prediction that could be negative. A silent neuron predicted at -0.3 got a positive error
   forever, so Hebbian learning pushed every hidden neuron to be active for every image and the features collapsed.
   On 3k-image tests this change took accuracy from ~70 % to ~80 %. The prediction is now clamped to [0, 1], as if it were itself carried by a
   firing rate. In standard predictive coding the nonlinearity sits on the prediction (mu = W f(x)) and no error flows
   through a unit that is off (f'(x) = 0) [Bogacz 2017; Whittington & Bogacz 2017]. Experiment 1 still reaches
   98-100 % with this change.
2. **Zero-mean weight initialization scaled by fan-in** (U(-a, a), a = 0.5 * sqrt(3 / fan-in)). The experiment-1
   initialization (all weights in [0, 0.1]) is fine for 38 inputs, but with 784 inputs every hidden neuron starts out
   with almost the same prediction, so they don't differentiate (same reasoning as standard fan-in scaling, e.g.
   Glorot & Bengio 2010).
3. **Smaller learning rate with linear decay** (0.001 → 0 over the run, experiment 1 uses a constant 0.002).
   With a constant rate the test accuracy peaked and then wandered down by several percent
   (86.4 % at 20k images → 82.5 % at 60k); decaying the step size is the standard remedy for SGD-like noise
   (Robbins & Monro 1951; Bottou 2012).
4. **Engineering for 794-neuron layers**: traces kept in contiguous arrays, the bottom-up error pass done row-wise,
   and weight updates only for rows whose error neuron actually spiked (event-driven). Weight decay is off for MNIST.

## Things that were tried and did not help

* Higher precision (error gain) on the label neurons: worse (47-61 %). The hidden layer then leans on the clamped label
  during training and ends up in a different state at test time, when the label is absent.
* Discriminative layout (image at the top predicting hidden, hidden predicting labels, Whittington & Bogacz 2017):
  ~62-66 % on 3k-image tests here, also with rates instead of spikes, so it was dropped.
* Longer presentation (200 steps) or longer test readout (300 steps): no gain.
* Weight decay 0.99995 per step: worse.

## References

* Bogacz, R. (2017). A tutorial on the free-energy framework for modelling perception and learning. *J. Math. Psychol.* 76, 198-211.
* Whittington, J. C. R. & Bogacz, R. (2017). An approximation of the error backpropagation algorithm in a predictive coding network with local Hebbian synaptic plasticity. *Neural Computation* 29(5), 1229-1262.
* Glorot, X. & Bengio, Y. (2010). Understanding the difficulty of training deep feedforward neural networks. *AISTATS*.
* Robbins, H. & Monro, S. (1951). A stochastic approximation method. *Ann. Math. Statist.* 22(3), 400-407.
* Bottou, L. (2012). Stochastic gradient descent tricks. In *Neural Networks: Tricks of the Trade*, Springer.
* LeCun, Y., Cortes, C. & Burges, C. MNIST handwritten digit database (files mirrored at github.com/fgnt/mnist).
