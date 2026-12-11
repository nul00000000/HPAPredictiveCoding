# Experiment 1 (circular motion): what was wrong and what changed

Everything is still plain C (`code/src/spikeneuron.c`, `code/src/main.c`). No snnTorch.

```
cd code && make && ./main 1 > out.csv              # seed 1, 1M steps, ~20 s
python3 scripts/plot_exp1.py out.csv -o exp1.png   # optional plot
```

## Results

![before vs after](results/exp1_before_after.png)

| | test accuracy (direction label with more spikes) |
|---|---|
| original `snn` branch, 1M steps | 49.6 % (chance), mean correct-wrong = -0.1 spikes |
| fixed, 6 seeds, last 500 tests of 1M steps | 95.4 - 99.6 % |

Ablations, with everything else in the fixed version kept:

| change | accuracy |
|---|---|
| original learning rule (all weights x1.1 on an error spike, x0.993 decay) | ~50 % |
| positive-only errors (no `errNeg`) | label neurons never fire |
| no lagged frame (current frame only) | ~50 % |
| dot speed 0.03 rad/step (original), lag 20 to keep 0.6 rad | 63 - 83 %, unstable (same equations with rates instead of spikes: 100 %) |

Update (experiment 2 work): the core now also clamps each prediction to [0, 1] before it is compared with the
firing rate (see EXPERIMENT2_NOTES.md). Experiment 1 was re-checked with this change: 98-100 % on seeds 1 and 2.

## Why it did not work

1. **The learning rule could not learn anything input-specific.**
   When an error neuron spiked, *every* weight into it was multiplied by 1.1, and every weight decayed by 0.993 each step.
   Both operations scale a whole column of the weight matrix by the same factor, so the ratio between any two weights
   onto the same error neuron never changes (checked numerically: ratios stay at their random initial values).
   The rule only sets each error neuron's overall gain (homeostasis), it never assigns credit to the presynaptic neurons
   that were active. Predictive coding learning is Hebbian: dW_ij ∝ eps_i * f(x_j) (error of the postsynaptic unit times
   presynaptic activity) [Rao & Ballard 1999; Bogacz 2017; Whittington & Bogacz 2017].

2. **Errors were unsigned.** One error neuron per unit, clipped at 0, can only say "under-predicted". Over-prediction
   was invisible, so a neuron could never be pushed *up* toward its prediction, which is exactly what a free label neuron
   needs at test time. Cortical predictive processing models use separate positive and negative prediction-error
   populations for this reason [Keller & Mrsic-Flogel 2018].

3. **Inputs and readout were on different layers.** `addInputCurrents` injected the pixels and labels into
   `layers[numLayers-1]`, while `getInputSpikes` read the "label" neurons from `layers[0]`, which are hidden neurons 36/37
   that never received the label. Also, the layer that did receive data had no layer above predicting it, so nothing
   could make its unclamped label neurons fire. The values the test reported were two hidden neurons firing at fixed
   rates, which is why correct-wrong in the old output sits in two bands near ±25 that only flip sign with the test direction.

4. **The task is impossible from a single frame.** The blob at angle θ looks identical whether it is moving CW or CCW.
   A generative model that predicts the current frame can't infer direction from it, no matter how well it learns
   (confirmed by the no-lag ablation). Motion detection needs a comparison of the current input with a delayed copy:
   the classic Hassenstein-Reichardt / Barlow-Levick detector, or oriented space-time filters [Adelson & Bergen 1985].

5. **The dot moved too fast for rate-coded spikes.** At 0.03 rad/step the blob stays on a pixel for ~13 timesteps.
   A 0/1 spike train needs many timesteps to represent a value accurately (reset-by-subtraction IF neurons converge to
   the right rate, but only over long windows) [Rueckauer et al. 2017]. The same equations work at 0.03 rad/step with
   spikes replaced by rates, but with spikes they plateau around 63-83 %; at 0.01 rad/step they reach 95-100 %.

6. Smaller things: `clockwise` was uninitialised; the test ran from the training state (latents and labels still
   carried the last training direction); value neurons fired at a rate set by the instantaneous error rather than by an
   integrated state.

## What changed

`spikeneuron.c` / `spikeneuron.h` (rewritten):

* **Orientation**: `layers[0]` is the data layer, `layers[l+1]` predicts `layers[l]` through `weights`.
* **Value neurons** keep a state `x` that integrates errors, `dx = rate * (W^T eps_below - selfErrGain * eps_self - leak * x)`
  (the value-node equation in Bogacz 2017), and an integrate-and-fire spike generator with reset by subtraction, so
  the firing rate equals `x`. Every neuron has an exponential trace (synaptic current) used as its rate estimate.
* **Two error neurons per value neuron** (`errPos`, `errNeg`), IF neurons driven by ±(trace − prediction).
  Communication between layers is spikes only.
* **Learning rule**: when `errPos_i` spikes, `w_ij += lr * trace_j`; when `errNeg_i` spikes, `w_ij -= lr * trace_j`.
  This is the minimal change to the original "on an error spike, change the weights into it" idea:
  the change is now signed and proportional to how active the presynaptic neuron was (local, Hebbian, event-driven).
  Weights are signed, clipped to ±1.
* **Clamping**: data neurons are either clamped to their input current or free; a free data neuron is driven by its own
  error, so it fires at the predicted rate (pattern completion).
* `selfErrGain = 0.5`: a latent trusts the bottom-up error twice as much as the top-down prediction (a relative
  precision; Feldman & Friston 2010). With 1.0 the 4-layer net learned slowly (~70 %) because noisy predictions from
  untrained upper layers dominated the first hidden layer.

`main.c` (experiment 1):

* Data layer = 36 current pixels + **36 lagged pixels (same image 60 steps ago)** + 2 labels = 74 neurons;
  hidden layers stay at 38. This is the delay arm of a Reichardt detector expressed as extra sensory neurons.
* Speed 0.01 rad/step (lag 60 → 0.6 rad between current and lagged frame).
* Test: learning locked, network state and lag line reset, labels released, random start angle and direction,
  500 steps, spikes counted after 100 settle steps. Same CSV columns as before (`step,correct,wrong,diff`).
* `./main SEED STEPS EVERY` for reproducible runs; `./main free` still runs the free-energy demo.

Also tried: temporal predictive coding (a hidden layer predicting its own activity from its activity d steps ago
through learned recurrent weights). It did not learn the direction here, even in rate mode, so it was removed.

Not changed: `neuron.c` / `neuron.cu` (non-spiking version), the image encoding, layer count (4).
The same weight array is still used for the top-down prediction and the bottom-up error pathway (symmetric weights),
as in the original code.

## References

* Rao, R. P. N. & Ballard, D. H. (1999). Predictive coding in the visual cortex. *Nature Neuroscience* 2(1), 79-87.
* Bogacz, R. (2017). A tutorial on the free-energy framework for modelling perception and learning. *J. Math. Psychol.* 76, 198-211. doi:10.1016/j.jmp.2015.11.003
* Whittington, J. C. R. & Bogacz, R. (2017). An approximation of the error backpropagation algorithm in a predictive coding network with local Hebbian synaptic plasticity. *Neural Computation* 29(5), 1229-1262. doi:10.1162/NECO_a_00949
* Keller, G. B. & Mrsic-Flogel, T. D. (2018). Predictive processing: a canonical cortical computation. *Neuron* 100(2), 424-435. doi:10.1016/j.neuron.2018.10.003
* Adelson, E. H. & Bergen, J. R. (1985). Spatiotemporal energy models for the perception of motion. *JOSA A* 2(2), 284-299. doi:10.1364/josaa.2.000284
* Rueckauer, B. et al. (2017). Conversion of continuous-valued deep networks to efficient event-driven networks for image classification. *Front. Neurosci.* 11:682. doi:10.3389/fnins.2017.00682
* Feldman, H. & Friston, K. J. (2010). Attention, uncertainty, and free-energy. *Front. Hum. Neurosci.* 4:215. doi:10.3389/fnhum.2010.00215
