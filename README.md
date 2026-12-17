# NumPy Neural Network

A two-layer neural network trained on MNIST, written from scratch in NumPy. It uses no autograd or deep learning framework. I derived every gradient by hand, coded the backward pass directly, and checked it against numerical gradients before trusting it.

Final test accuracy is 97.77%.

## Results

| Split | Loss | Accuracy |
|---|---|---|
| Train (50,000) | 0.0164 | 99.80% |
| Validation (10,000) | 0.0738 | 97.88% |
| Test (10,000) | 0.0698 | 97.77% |

![Train vs validation loss](loss_curve.png)

Validation loss levels off around epoch 20 and reaches its lowest point at epoch 24, while training loss keeps falling. Early stopping keeps the weights from epoch 24 (the dashed line), and the run ends after 5 more epochs without improvement. The widening gap between the curves is the network starting to memorize the training set.

## The network

- Architecture: 784 inputs, one hidden layer of 128 ReLU units, 10 softmax outputs (101,770 parameters)
- Loss: cross-entropy
- Initialization: He initialization from a seeded generator, biases at zero
- Training: mini-batch gradient descent, learning rate 0.1, batch size 64. The batches are reshuffled every epoch with a seeded generator, so a rerun reproduces the same losses.
- Data: the official MNIST split of 60,000 training and 10,000 test images. The last 10,000 training images are held out for validation, which leaves 50,000 for training.

## Backpropagation

Each row of $X$ is one image, so $X$ is $(m, 784)$ for a batch of $m$ images. The forward pass:

$$Z_1 = XW_1 + b_1, \quad A_1 = \mathrm{ReLU}(Z_1), \quad Z_2 = A_1W_2 + b_2, \quad A_2 = \mathrm{softmax}(Z_2)$$

Softmax and cross-entropy combine into a simple gradient at the output, and the rest follows from the chain rule:

$$dZ_2 = \frac{1}{m}(A_2 - Y)$$

$$dW_2 = A_1^\top dZ_2, \quad db_2 = \textstyle\sum_{\text{rows}} dZ_2$$

$$dA_1 = dZ_2 W_2^\top, \quad dZ_1 = dA_1 \odot \mathbf{1}[Z_1 > 0]$$

$$dW_1 = X^\top dZ_1, \quad db_1 = \textstyle\sum_{\text{rows}} dZ_1$$

I worked these out in index notation first and then converted each one to matrix form. Writing out the shape of every array on paper beforehand caught most of the mistakes.

## Checking the gradients

To confirm the backward pass is correct, I ran a numerical gradient check on a tiny version of the network (5 inputs, 4 hidden units, 3 classes) in float64. Each parameter gets nudged up and down by $\epsilon = 10^{-5}$, the change in loss gives a central-difference estimate of its gradient, and that estimate is compared to the hand-derived gradient by relative error:

$$\frac{|g_{\text{numerical}} - g_{\text{analytic}}|}{|g_{\text{numerical}}| + |g_{\text{analytic}}|}$$

| Parameter | Worst relative error |
|---|---|
| $W_1$ | 7.54e-9 |
| $W_2$ | 1.67e-10 |
| $b_1$ | 4.48e-10 |
| $b_2$ | 4.91e-10 |

## Early stopping and weight averaging

After each epoch the network is scored on the validation set. When validation loss reaches a new low, a copy of the weights is saved. Training stops after 5 epochs without improvement and returns the saved copy.

The model also keeps an exponential moving average (EMA) of its weights with decay 0.999, updated after every mini-batch. Validation, early stopping and the final model all use the averaged weights. To see what the EMA actually does, I trained twice with the same seed, changing only the decay:

| | Val loss | Val acc | Test loss | Test acc |
|---|---|---|---|---|
| EMA (decay 0.999) | 0.0738 | 97.88% | 0.0698 | 97.77% |
| No EMA (decay 0) | 0.0743 | 97.83% | 0.0701 | 97.73% |

The EMA comes out slightly ahead on every number, but the margins are tiny: 4 more correct test images out of 10,000. One seed can't separate a gap that small from run-to-run noise. The clearer difference is in the validation curve. Without the EMA, validation loss bounces from epoch to epoch (0.0744 at epoch 21, then 0.0773 at epoch 22), and with it on, the curve is smooth. That makes early stopping less likely to pick a lucky noisy epoch as the best one. The trade-off is a slow start: a decay of 0.999 averages over roughly the last 1,000 updates, but one epoch is only about 780 updates. After the first epoch the averaged weights are still partly the random initialization, which is why validation loss starts above training loss in the plot.

## Bugs worth remembering

The first working version trained, but its loss sat at 2.303 and wouldn't move. That's $\ln 10$, the loss of a network guessing uniformly across 10 digits. Two separate bugs caused it:

- The pixels were divided by 255 twice, so the largest input value was 0.0039 instead of 1.
- He scaling was applied twice, so $W_1$ had a standard deviation of 0.0026 instead of about 0.05.

Together they made the inputs and weights so small that the network's outputs were close to uniform. A 136-epoch run on the bad setup only reached 83% training accuracy. Fixing both bugs was enough to get the network training normally.

## Running it

```
pip install numpy matplotlib
```

Open `code.ipynb` and run the cells top to bottom. The notebook loads MNIST from `mnist.npz`, which holds all 70,000 images with pixels already scaled to the 0 to 1 range, so nothing needs to be downloaded. The commented-out cells near the top show how that file was built from OpenML with scikit-learn, which is only needed to rebuild it. Training takes about a minute on a CPU. The trained weights are saved to `weights.npz`.
