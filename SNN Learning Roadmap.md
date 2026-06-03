# SNN Learning Roadmap: From Conventional Neural Networks to Brain-Inspired Intelligence

This note is organized in a "one topic, fully explained once" style. It first fills in the foundations of conventional neural networks, then moves into SNN representations, neuron dynamics, encoding methods, training algorithms, and brain-inspired extensions. Each topic tries to cover concepts, formulas, intuition, engineering implementation, strengths and weaknesses, and experimental considerations.

## 1. Foundations of Conventional Neural Networks

Although SNNs (Spiking Neural Networks) are closer to biological nervous systems in their computation mechanism, many structures, tasks, training frameworks, and evaluation methods are inherited from traditional ANNs (Artificial Neural Networks). Therefore, before learning SNNs, you should first understand basic concepts such as MLPs, CNNs, backpropagation, gradient descent, loss functions, and overfitting.

### 1.1 MLP: Multi-Layer Perceptron

An MLP (Multi-Layer Perceptron) is the most basic feedforward neural network. It usually consists of an input layer, several hidden layers, and an output layer. Each layer applies a linear transformation to the output of the previous layer and then passes it through a nonlinear activation function.

The basic computation is:

```text
z = W x + b
a = f(z)
```

where:

- `x` is the input vector.
- `W` is the weight matrix.
- `b` is the bias.
- `f` is the activation function.
- `a` is the output of the current layer.

The core idea of an MLP is to map inputs to target outputs through multiple layers of linear transformations and nonlinear activations. For example, it can map image pixels to class labels, sensor data to state predictions, or text features to sentiment categories.

Without activation functions, a multilayer linear network is still equivalent to a single linear transformation:

```text
y = W3 * W2 * W1 * x
```

This means that no matter how deep the network is, it cannot represent complex nonlinear relationships. Activation functions give the network nonlinear expressive power, which is the key reason deep neural networks can fit complex functions.

Common activation functions include:

- Sigmoid: outputs values from 0 to 1. It was common in early neural networks but is prone to vanishing gradients.
- Tanh: outputs values from -1 to 1. It is centered compared with Sigmoid, but may still suffer from vanishing gradients in deep networks.
- ReLU: `max(0, x)`. It is simple and efficient, and is widely used in CNNs and deep networks.
- Leaky ReLU: keeps a small slope in the negative region, reducing the dead ReLU problem.
- GELU and SiLU: common in modern deep networks, with smoother activation behavior.

When learning MLPs, focus on four questions:

1. How is the input transformed by linear layers?
2. Why do activation functions increase expressive power?
3. How does the loss function measure prediction error?
4. How are parameters updated through gradient descent?

These questions still exist in SNNs. The difference is that continuous activation values become discrete spikes, and static layer outputs become neuron states that evolve over time.

### 1.2 CNN: Convolutional Neural Network

A CNN (Convolutional Neural Network) is mainly used for images, videos, speech spectrograms, and other data with local structure. Unlike an MLP, which flattens the entire input and connects it densely, a CNN slides convolution kernels over space to extract local features.

Core CNN components include:

- Convolution layer: extracts local features such as edges, textures, corners, and shapes.
- Activation function: introduces nonlinear expressive power.
- Pooling layer: reduces feature map size and improves local translation invariance.
- Normalization layer: stabilizes training, such as BatchNorm.
- Classification head: maps high-level features to class outputs.

Convolution layers have three key advantages:

- Local connectivity: neighboring pixels in images are more related, and convolution naturally uses local structure.
- Parameter sharing: the same convolution kernel is reused across the whole image, reducing the number of parameters.
- Hierarchical features: shallow layers learn edges and textures, while deep layers learn parts and semantics.

CNNs are important for SNNs because many deep SNNs directly borrow CNN structures, for example:

- Using convolution layers to process images or event frames.
- Placing LIF neurons after convolution layers.
- Using spike counts or membrane potentials as classification outputs.
- Converting a trained CNN into an SNN.

A typical spiking convolutional network can be understood as:

```text
input spike sequence -> convolution layer -> LIF neuron -> convolution layer -> LIF neuron -> output layer
```

The difference from a conventional CNN is that each layer no longer outputs only continuous activations. Instead, it outputs spike sequences over multiple time steps and also maintains internal states such as membrane potentials.

### 1.3 Loss Functions

A loss function measures the gap between model predictions and true targets. Training a neural network is essentially minimizing the loss function.

Common loss functions include:

- Classification tasks: cross-entropy loss.
- Regression tasks: mean squared error.
- Metric learning: contrastive loss and triplet loss.
- Sequence tasks: CTC loss and temporal cross-entropy.

In a conventional classification network, the output layer usually produces logits for each class, then softmax and cross-entropy are used to compute the loss:

```text
prob = softmax(logits)
loss = cross_entropy(prob, label)
```

In SNNs, the loss function can act on different objects:

- Output-layer spike counts.
- Output-layer average firing rates.
- Output-layer membrane potentials.
- Outputs at every time step.
- The readout value at the final time step.

For example, classification using spike counts:

```text
score[c] = sum_t spike_output[c, t]
prediction = argmax_c score[c]
```

Membrane-potential readout can also be used:

```text
score[c] = V_output[c, T]
prediction = argmax_c score[c]
```

The former is closer to spike-event representation, while the latter may be smoother during training.

### 1.4 Backpropagation

Backpropagation is the core algorithm for training neural networks. It uses the chain rule to compute the gradient of the loss function with respect to each parameter.

The training process is usually:

1. Forward propagation: input data passes through the network to produce predictions.
2. Loss computation: predictions are compared with true labels.
3. Backward propagation: gradients of each parameter are computed from the output layer backward.
4. Parameter update: the optimizer adjusts parameters according to the gradients.

Intuitively, backpropagation answers this question:

```text
The final prediction was wrong, so how much responsibility should each previous layer's parameters take?
```

Backpropagation depends on a differentiable computation graph. In conventional ANNs, operations such as linear layers, convolution layers, ReLU, and softmax usually have defined gradients. However, the spike firing function in SNNs is a step function:

```text
spike = 1 if V >= threshold else 0
```

This function has gradient 0 almost everywhere and is non-differentiable at the threshold. Therefore, SNNs cannot directly copy ordinary backpropagation. They need surrogate gradients, temporal unrolling, or other training methods.

### 1.5 Gradient Descent and Optimizers

Gradient descent is a family of parameter optimization methods. The basic idea is to update parameters along the direction in which the loss decreases fastest.

The basic form is:

```text
theta = theta - learning_rate * gradient
```

where:

- `theta` is the model parameter.
- `learning_rate` is the learning rate.
- `gradient` is the gradient of the loss with respect to the parameter.

Common optimizers include:

- SGD: stochastic gradient descent, simple and direct.
- Momentum: introduces momentum to reduce oscillation.
- RMSProp: adaptively adjusts the learning rate according to squared gradients.
- Adam: combines Momentum and RMSProp and is very common in deep learning.

In SNNs, optimizers such as Adam and SGD are still commonly used. The truly special parts are how gradients pass through the spike function and how the time dimension is unfolded.

### 1.6 Training Set, Validation Set, Test Set, and Overfitting

When training neural networks, distinguish three kinds of data:

- Training set: used to update model parameters.
- Validation set: used to tune hyperparameters and select models.
- Test set: used only for final evaluation.

If you repeatedly modify the model according to test-set results, test-set leakage occurs. Results may look good, but generalization ability is overestimated.

Overfitting means that a model performs well on the training set but worse on new data. Common mitigation methods include:

- Increasing the amount of data.
- Using data augmentation.
- Using weight decay.
- Using Dropout.
- Using early stopping.
- Reducing model size.
- Using normalization layers.

In SNNs, firing-rate regularization can also be added:

```text
loss = task_loss + lambda * spike_rate_loss
```

This kind of regularization can limit excessive spikes and balance generalization, sparsity, and energy consumption.

## 2. Core Differences Between ANN and SNN

An SNN is not simply an ANN with its activation function replaced by binary output. It changes information representation, computation mode, temporal modeling, and hardware adaptation.

| Dimension | ANN | SNN |
| --- | --- | --- |
| Neuron output | Continuous activation value | Discrete spike |
| Time dimension | Most feedforward networks do not explicitly model time | Time is a core variable |
| Information representation | Activation strength represents information | Firing rate, firing time, and population activity represent information |
| Computation mode | Dense matrix computation | Event-driven computation |
| Training method | Backpropagation is mature and stable | STDP, surrogate gradients, ANN-to-SNN, etc. |
| Typical hardware | CPU, GPU, TPU | Neuromorphic chips and event-driven hardware |
| Main strengths | High accuracy and mature ecosystem | Low power, sparsity, low latency, temporal modeling |
| Main difficulties | High energy consumption and limited interpretability | Difficult training, newer toolchains, accuracy and deployment still developing |

One way to understand this is:

- An ANN is more like a continuous numerical function.
- An SNN is more like an event-driven dynamical system that evolves over time.

In an ANN, neurons in each layer usually participate in computation. In an SNN, only neurons that emit spikes truly transmit events. If spike activity is sparse enough and hardware can exploit that sparsity, SNNs may gain low-power advantages.

However, note that when SNNs are simulated on conventional GPUs, training cost is not necessarily low because multiple time steps must be unfolded. The low-power potential of SNNs usually requires both algorithmic sparsity and neuromorphic hardware to be fully realized.

## 3. Basic Components of SNNs

### 3.1 Spike: Pulse Event

A spike is the most basic information carrier in an SNN. It is usually represented as a binary event:

```text
spike[t] = 1 means a spike is emitted at the current time
spike[t] = 0 means no spike is emitted at the current time
```

Spikes have the following characteristics:

- Discrete: a spike either occurs or does not occur at a time point.
- Sparse: most neurons remain silent most of the time.
- Time-dependent: the firing time itself carries information.
- Event-driven: communication and computation can be reduced when there are no spikes.

In an ANN, a neuron output may be a continuous value such as `0.37` or `2.15`. In an SNN, it outputs a time-varying binary event sequence:

```text
[0, 0, 1, 0, 0, 1, 0, 0]
```

This spike train can represent information through firing count, firing time, firing order, or population activity.

### 3.2 Membrane Potential

Membrane potential is the internal state of an SNN neuron. It can be understood as the neuron's "degree of excitation" after accumulating input.

A simplified process is:

1. Input spikes arrive.
2. The neuron accumulates input according to synaptic weights.
3. The membrane potential rises or falls.
4. When the membrane potential exceeds the threshold, the neuron emits a spike.
5. After firing, the membrane potential resets or decays.

Membrane potential gives SNN neurons temporal memory. A neuron does not only look at the current input; it is also affected by past inputs.

### 3.3 Threshold

The threshold determines when a neuron emits a spike.

The basic rule is:

```text
if membrane_potential >= threshold:
    spike = 1
    reset membrane_potential
else:
    spike = 0
```

A lower threshold makes the neuron fire more easily. A higher threshold requires the neuron to accumulate more input before firing.

The threshold affects:

- Firing rate.
- Network sparsity.
- Information transmission efficiency.
- Energy consumption.
- Training stability.
- Classification or prediction accuracy.

If the threshold is unreasonable, two extremes may occur:

- Threshold too low: neurons fire frequently, the network is not sparse, and energy consumption is high.
- Threshold too high: neurons almost never fire, information cannot propagate, and training becomes difficult.

### 3.4 Synaptic Weights

Synaptic weights determine how much an input spike affects the membrane potential of the downstream neuron.

If a synaptic weight is positive, an input spike increases the membrane potential. If it is negative, an input spike inhibits the membrane potential.

A simplified representation is:

```text
input[t] = W * spike_pre[t]
```

where:

- `spike_pre[t]` is the spike of a neuron in the previous layer at time `t`.
- `W` is the synaptic weight.
- `input[t]` is the input current or input amount sent to the current neuron.

One goal of training an SNN is to learn suitable synaptic weights so the network can extract useful information from spike event streams.

## 4. Spiking Neuron Models

SNN neuron models describe how neurons accumulate input, leak, emit spikes, and reset. Common models include IF, LIF, and extended models with synaptic current or refractory periods.

### 4.1 Discrete-Time Simulation

Real nervous systems are continuous-time systems, but computers usually simulate them with discrete time steps.

Assume the total number of time steps is `T`. The network runs as follows:

```text
for t in 1, 2, ..., T:
    receive input spikes
    update synaptic current
    update membrane potential
    decide whether to emit a spike
    perform reset or state update
```

A smaller time step gives a finer simulation but increases computation cost. A larger time step is faster but may lose temporal precision.

In engineering experiments, `T` is a very important hyperparameter:

- Large `T`: information statistics are more sufficient and accuracy may be higher, but latency and computation cost increase.
- Small `T`: inference is faster and energy consumption is lower, but information may be insufficient.

### 4.2 IF Neuron

The IF (Integrate-and-Fire) neuron is one of the simplest spiking neuron models. It considers only input integration and threshold firing, without natural membrane leakage.

The discrete form can be written as:

```text
V[t] = V[t-1] + input[t]

if V[t] >= V_th:
    spike[t] = 1
    V[t] = V_reset
else:
    spike[t] = 0
```

where:

- `V[t]` is the membrane potential at time `t`.
- `input[t]` is the current input.
- `V_th` is the threshold.
- `V_reset` is the reset potential.

The intuition behind IF is:

- Input keeps accumulating.
- When accumulation reaches the threshold, the neuron emits a spike.
- After firing, the neuron resets.

The IF model is computationally simple, but it lacks a leakage mechanism and is less close to real neurons. It is good for introductory understanding, while LIF is more common in practical deep SNNs.

### 4.3 LIF Neuron

The LIF (Leaky Integrate-and-Fire) neuron adds a leakage mechanism to the IF model. Even without new input, the membrane potential gradually decays.

The continuous form is often written as:

```text
tau_m * dV/dt = -(V - V_rest) + R * I(t)
```

where:

- `tau_m` is the membrane time constant.
- `V` is the membrane potential.
- `V_rest` is the resting potential.
- `R` is the membrane resistance.
- `I(t)` is the input current.

After discretization, it is often written as:

```text
V[t] = beta * V[t-1] + input[t]
```

where:

```text
beta = exp(-dt / tau_m)
```

`beta` controls how much previous state the membrane potential keeps:

- The closer `beta` is to 1, the slower the membrane potential decays and the longer the memory.
- The closer `beta` is to 0, the faster the membrane potential decays and the smaller the effect of past input.

A more complete LIF update can be written as:

```text
V[t] = beta * V[t-1] + W * spike_pre[t]
spike[t] = H(V[t] - V_th)
V[t] = V[t] * (1 - spike[t]) + V_reset * spike[t]
```

where `H` is the step function.

Advantages of LIF:

- Relatively simple computation.
- Temporal memory.
- Closer to biological neurons than IF.
- Suitable for deep SNNs and event-data modeling.

### 4.4 Reset Mechanism

After a neuron emits a spike, its membrane potential must be reset. Common reset methods include hard reset and soft reset.

Hard reset:

```text
if spike:
    V = V_reset
```

Soft reset:

```text
if spike:
    V = V - V_th
```

Hard reset is simple and clear, but it discards the part of the membrane potential that exceeds the threshold. Soft reset preserves part of the accumulated information and can be more stable in some training tasks.

The reset mechanism affects:

- Spike firing patterns.
- Gradient propagation.
- Firing rate.
- Network stability.

### 4.5 Refractory Period

After biological neurons emit a spike, they experience a short refractory period. During this period, the neuron cannot fire again or is less likely to fire.

In SNNs, a refractory period can be implemented as:

```text
if refractory_counter > 0:
    spike = 0
    refractory_counter -= 1
else:
    update membrane potential normally and decide whether to fire
```

The refractory period can:

- Limit excessively high firing rates.
- Improve spike sparsity.
- Make neuron activity closer to biological mechanisms.

However, it also increases model complexity. Introductory experiments can omit it at first.

### 4.6 Synaptic Current Model

More complex SNNs model both synaptic current and membrane potential. An input spike no longer affects only one time step; instead, it first forms a decaying synaptic current.

A common form is:

```text
I[t] = alpha * I[t-1] + W * spike_pre[t]
V[t] = beta * V[t-1] + I[t]
```

where:

- `I[t]` is the synaptic current.
- `alpha` is the synaptic-current decay coefficient.
- `beta` is the membrane-potential decay coefficient.

This model is closer to real synaptic dynamics and makes the effect of input spikes smoother. But it introduces additional state variables and makes computation and hyperparameter tuning more complex.

## 5. Spike Encoding and Output Readout

SNNs use spikes to transmit information, so two problems must be solved:

1. How should external data be encoded into spikes?
2. How should output spikes be decoded into task results?

The encoding method greatly affects SNN accuracy, latency, firing rate, and energy consumption.

### 5.1 Rate Coding

Rate coding represents information by the spike firing frequency within a time window. The larger the input value, the more frequently the neuron fires.

For example, after image pixels are normalized:

```text
high pixel value -> high firing probability -> more spikes
low pixel value -> low firing probability -> fewer spikes
```

A common implementation is Bernoulli or Poisson encoding:

```text
spike[t] ~ Bernoulli(x)
```

where `x` is a normalized input value between 0 and 1.

Advantages:

- Simple concept.
- Easy to implement.
- Relatively robust to noise.
- Suitable for transferring from ANN to SNN.

Disadvantages:

- Requires a longer time window to estimate firing rate.
- Higher inference latency.
- May generate many spikes, weakening the low-power advantage.
- Random sampling introduces noise.

Rate coding is suitable for introductory experiments, such as training a simple SNN on MNIST images.

### 5.2 Temporal Coding

Temporal coding represents information by spike timing instead of only counting spikes.

One common form is time-to-first-spike:

```text
stronger input -> earlier first spike
weaker input -> later first spike
```

It can be mapped as:

```text
t_spike = T * (1 - x)
```

where:

- `x` is the normalized input.
- `T` is the maximum number of time steps.
- `t_spike` is the firing time.

Advantages:

- High information efficiency.
- Can represent input with fewer spikes.
- Potentially lower latency.
- Better reflects the temporal computation characteristics of SNNs.

Disadvantages:

- Sensitive to temporal precision.
- Noise may shift firing times.
- Training and implementation are more complex than rate coding.

Temporal coding is suitable for low-latency inference, event perception, and tasks sensitive to temporal order.

### 5.3 Rank-Order Coding

Rank-order coding focuses on the relative order of spikes among different neurons.

For example, the firing order of a group of input neurons may be:

```text
neuron 5 -> neuron 2 -> neuron 9 -> neuron 1
```

This order itself carries information. Compared with absolute firing time, rank-order coding focuses more on relative order.

Advantages:

- Can express information very quickly.
- Requires few spikes.
- Suitable for rapid visual recognition.

Disadvantages:

- Sensitive to noise and temporal perturbations.
- Decoding is more complex.
- Less common in engineering implementation than rate coding.

### 5.4 Population Coding

Population coding uses a group of neurons to represent a variable together, instead of letting a single neuron independently represent all information.

For example, to represent an angle `theta` from 0 to 180 degrees, multiple neurons can be set:

```text
neuron A: prefers 0 degrees
neuron B: prefers 45 degrees
neuron C: prefers 90 degrees
neuron D: prefers 135 degrees
neuron E: prefers 180 degrees
```

If the input angle is 80 degrees, neuron C responds most strongly, while B and D may also respond to some degree. The angle is then recovered from population activity.

Advantages:

- Strong expressive power.
- More robust to noise in a single neuron.
- Suitable for continuous variables.
- Closer to population representations in biological nervous systems.

Disadvantages:

- Requires more neurons.
- Encoding and decoding are more complex.
- Parameter design space is larger.

Population coding is often used in robot control, motion-direction representation, continuous-state estimation, and neural engineering models.

### 5.5 Output Decoding Methods

SNN outputs also need to be decoded. Common methods include:

- Spike count: count the total number of spikes for each output neuron.
- Average firing rate: compute the average firing rate within a time window.
- First spike: use the class whose output neuron fires first as the prediction.
- Membrane readout: read the membrane potential of output neurons.

The most common classification method is spike count:

```text
prediction = argmax_c sum_t spike[c, t]
```

For low latency, first spike can be used:

```text
prediction = the output class that emits the earliest spike
```

For smoother training, membrane-potential readout can be used:

```text
prediction = argmax_c V[c, T]
```

Choose the readout method according to the task goal:

- Simple and stable: spike count.
- Low latency: first spike.
- Smoother training: membrane readout.

## 6. SNN Training Methods

The core difficulty in training SNNs is that the spike firing function is non-differentiable. Conventional ANNs can use backpropagation directly, but SNN binary firing is discontinuous at the threshold, making gradient computation difficult.

Common training routes include:

- STDP: biologically inspired local learning.
- Surrogate Gradient: training deep SNNs with approximate gradients.
- ANN-to-SNN: train an ANN first, then convert it into an SNN.
- Reward-Modulated STDP: introduce reward signals into local plasticity.

### 6.1 The Non-Differentiability of Spikes

The firing function of an SNN is usually written as:

```text
S[t] = H(V[t] - V_th)
```

where `H` is the step function.

Its problems are:

- The gradient is 0 in most positions.
- It is discontinuous at the threshold.
- Direct backpropagation cannot update parameters effectively.

This is one of the fundamental reasons SNN training is more difficult than ordinary ANN training.

### 6.2 BPTT: Backpropagation Through Time

An SNN is a temporal dynamical system, so training usually requires unfolding the network along time, similar to training an RNN.

Membrane potential states propagate over time:

```text
V[1] -> V[2] -> V[3] -> ... -> V[T]
```

The loss may depend on multiple time steps, so gradients must propagate not only across layers but also across time. This is called BPTT (Backpropagation Through Time).

Advantages:

- Can train deep SNNs end to end.
- Can learn complex temporal dependencies.
- Works well with automatic differentiation frameworks such as PyTorch.

Disadvantages:

- Must save states at every time step, causing large memory usage.
- Longer time windows make training slower.
- May encounter vanishing or exploding gradients.

Common engineering compromises include:

- Reducing the number of time steps `T`.
- Using more efficient encoding methods.
- Applying truncated backpropagation to neuron states.
- Using mixed precision training.
- Adding spike-rate regularization to reduce activity.

### 6.3 Surrogate Gradient

Surrogate gradient is currently one of the mainstream methods for training deep SNNs.

Its core idea is:

- Forward propagation: still use the real spike firing function.
- Backward propagation: use a differentiable function to approximate the gradient of the spike function.

Forward propagation:

```text
spike = 1 if V >= V_th else 0
```

During backward propagation, the true gradient of the step function is not used. Instead, a surrogate gradient is used.

Common surrogate gradients include:

Sigmoid gradient:

```text
g(x) = sigmoid(kx) * (1 - sigmoid(kx))
```

Triangular gradient:

```text
g(x) = max(0, 1 - |x|)
```

Fast sigmoid gradient:

```text
g(x) = 1 / (1 + k * |x|)^2
```

where:

```text
x = V - V_th
```

Intuitively, surrogate gradients give larger gradients to neurons close to the threshold and smaller gradients to neurons far from the threshold.

Advantages:

- Can train multilayer deep SNNs.
- Can work with PyTorch, SpikingJelly, snnTorch, and other frameworks.
- Performs well in image classification, speech recognition, and temporal modeling.

Disadvantages:

- The surrogate gradient is an approximation, not the true gradient.
- Training stability depends on hyperparameters.
- Temporal unrolling causes high memory cost.
- Different surrogate functions may affect final performance.

### 6.4 Loss Design for SNNs

Supervision in SNNs can be applied at different time positions.

Common choices include:

- Final-time-step supervision: compute loss only on the final output.
- All-time-step supervision: compute loss at every time step.
- Spike-count supervision: count output spikes over the whole time window.
- Membrane-potential supervision: use output membrane potentials as logits.

Final-time-step supervision:

```text
loss = CE(output[T], label)
```

All-time-step supervision:

```text
loss = sum_t CE(output[t], label)
```

Spike-count supervision:

```text
score = sum_t spike_output[t]
loss = CE(score, label)
```

All-time-step supervision usually provides stronger training signals, but costs more computation. Spike-count supervision is simple and common for classification tasks. Membrane-potential supervision is smoother and sometimes easier to optimize.

### 6.5 STDP: Spike-Timing-Dependent Plasticity

STDP (Spike-Timing-Dependent Plasticity) is a biologically inspired local learning rule. It adjusts synaptic weights according to the spike timing difference between presynaptic and postsynaptic neurons.

Let:

```text
delta_t = t_post - t_pre
```

If `delta_t > 0`, the presynaptic neuron fires first and the postsynaptic neuron fires later, suggesting a possible causal relationship. The weight is strengthened:

```text
delta_w = A_plus * exp(-delta_t / tau_plus)
```

If `delta_t < 0`, the postsynaptic neuron fires first and the presynaptic neuron fires later. The weight is weakened:

```text
delta_w = -A_minus * exp(delta_t / tau_minus)
```

The intuition is:

```text
pre before post -> strengthen
post before pre -> weaken
```

Advantages of STDP:

- Strong biological plausibility.
- Local learning without a global error signal.
- Suitable for unsupervised feature learning.
- Suitable for online learning on neuromorphic hardware.

Limitations of STDP:

- Difficult to directly optimize complex task objectives.
- Usually less stable than surrogate gradients on large-scale supervised tasks.
- Parameter design depends on experience.
- Often needs additional mechanisms such as competitive learning, normalization, or reward modulation.

### 6.6 Reward-Modulated STDP

Ordinary STDP does not know the task objective; it updates weights only according to spike timing. Reward-Modulated STDP adds a reward signal on top of STDP.

The intuitive rule is:

```text
If a certain spike timing pattern brings a good result, strengthen the related connections.
If it brings a bad result, weaken the related connections.
```

It is suitable for reinforcement learning, robot control, and online adaptation tasks.

Advantages:

- Closer to task objectives than ordinary STDP.
- Preserves local learning and online learning properties.
- Suitable for low-power adaptive systems.

Disadvantages:

- Training is difficult when reward signals are sparse.
- Convergence efficiency is usually lower than gradient methods in deep reinforcement learning.
- Large-scale tasks require complex hyperparameter tuning.

### 6.7 ANN-to-SNN: Converting from ANN to SNN

ANN-to-SNN is another common route: train a conventional ANN first, then convert it into an SNN.

The basic process is:

1. Train a high-accuracy ReLU ANN.
2. Collect activation distributions for each layer.
3. Set SNN thresholds according to activation ranges.
4. Fold BatchNorm into convolution or fully connected layers.
5. Approximate ANN activations with spike firing rates.
6. Adjust the number of time steps `T` to balance accuracy and latency.

The core idea is:

```text
continuous activation in ANN ~= firing rate over a time window in SNN
```

Advantages:

- Can use mature ANN training methods.
- Converted models may achieve high accuracy.
- Suitable for static image classification and similar tasks.
- Relatively direct for engineering deployment.

Disadvantages:

- Usually depends on rate coding, so the inference time window is long.
- Does not fully exploit dynamic temporal information.
- Thresholds and normalization are critical.
- Conversion errors accumulate in deep networks.

ANN-to-SNN is not a simple format conversion. The real challenge is matching activation ranges, thresholds, normalization, and time steps.

## 7. Common SNN Frameworks

### 7.1 SpikingJelly

SpikingJelly is a PyTorch-based SNN framework. It is widely used in the Chinese SNN community and is suitable for learning and experimenting with surrogate gradients, ANN-to-SNN conversion, event-data processing, and more.

Suitable uses:

- Getting started with SNN programming.
- Training deep SNNs.
- Reproducing experiments.
- Learning encoders, neuron models, and training loops.

### 7.2 snnTorch

snnTorch is also a PyTorch-based SNN framework. Its documentation and tutorials are friendly, making it suitable for understanding LIF, surrogate gradients, and the SNN training process.

Suitable uses:

- Teaching and getting started.
- Quickly building small models.
- Understanding the basic process of training SNNs through backpropagation.

### 7.3 Norse

Norse provides spiking neural network components in the PyTorch ecosystem. It emphasizes composability and neural dynamics modeling.

Suitable uses:

- Research-oriented models.
- More flexible neuron dynamics.
- Integration with existing PyTorch projects.

### 7.4 Lava

Lava is a neuromorphic computing software framework promoted by Intel and is closely related to the Loihi ecosystem.

Suitable uses:

- Neuromorphic hardware deployment.
- Event-driven computing experiments.
- Loihi-related research.

## 8. Datasets, Tasks, and Experimental Route

### 8.1 Static Image Datasets

Static image datasets are not event data themselves, but they can be converted into spikes through encoding.

Common datasets include:

- MNIST: handwritten digits, suitable for beginners.
- Fashion-MNIST: clothing classification, slightly harder than MNIST.
- CIFAR-10: natural image classification, suitable for more advanced practice.
- ImageNet: large-scale image classification, difficult to train.

These datasets are suitable for learning:

- Rate coding.
- Surrogate gradients.
- SNN CNNs.
- ANN-to-SNN conversion.

### 8.2 Event Vision Datasets

Event vision data comes from event cameras and is more suitable for showing the event-driven advantages of SNNs.

Common datasets include:

- N-MNIST: generated by recording moving MNIST images with an event camera.
- DVS Gesture: dynamic gesture recognition.
- CIFAR10-DVS: event-camera version of CIFAR-10.
- N-Caltech101: event version of Caltech101.

Event data usually contains:

```text
(x, y, t, polarity)
```

where:

- `x, y` are pixel positions.
- `t` is the event timestamp.
- `polarity` indicates brightness increase or decrease.

Event data can be fed into SNNs directly over time, or first aggregated into time slices or event frames.

### 8.3 Temporal Tasks

SNNs are also suitable for general temporal signals, such as:

- Speech recognition.
- ECG signal classification.
- Sensor anomaly detection.
- Robot control.
- Reinforcement learning decisions.

These tasks are not only about encoding static data into spikes. They also use the ability of SNN neuron states to evolve over time.

### 8.4 Recommended Experimental Route

First experiment: LIF neuron response.

The goal is to understand how membrane potential accumulates, leaks, and fires. You can input a fixed current, change the threshold, leakage coefficient, and input strength, and observe the membrane-potential curve and spike sequence.

You should observe:

- Stronger input leads to more frequent firing.
- A higher threshold makes firing harder.
- Stronger leakage makes it harder for membrane potential to accumulate to the threshold.

Second experiment: Rate Coding + MNIST.

The goal is to understand how to convert static images into spike sequences. You can normalize MNIST pixels, generate spikes with Bernoulli sampling, build a simple fully connected SNN, and train it with surrogate gradients.

Focus on:

- How the time step count `T` affects accuracy and latency.
- How firing rate affects computation and energy consumption.
- How the surrogate-gradient shape affects training stability.

Third experiment: SNN CNN + CIFAR-10.

The goal is to migrate CNN structure into an SNN. You can use convolution layers, pooling layers, and LIF neurons, then compare the accuracy of ANN CNNs and SNN CNNs.

Focus on:

- Whether deep SNNs are easy to train.
- How BatchNorm, threshold, and time steps affect results.
- Whether spike-sparsity regularization reduces firing rate.

Fourth experiment: Event-camera dataset.

The goal is to use real event data. You can read DVS Gesture or N-MNIST and organize event streams into time slices for input to an SNN.

Focus on:

- Whether the information is insufficient when the time window is too short.
- Whether latency and computation increase when the time window is too long.
- How event-data preprocessing affects results.

## 9. Metrics for Evaluating SNNs

Evaluating SNNs should not only look at accuracy, because the value of SNNs often lies in low power, low latency, and sparse event computation.

Common metrics include:

- Accuracy: classification accuracy.
- Latency: how many time steps are needed before a result is produced.
- Spike rate: average firing rate.
- Synaptic operations: number of synaptic operations.
- Energy consumption: measured or estimated energy use.
- Memory cost: memory required for training and inference.
- Robustness: robustness to noise, perturbations, and dynamic environments.

If an SNN model has slightly lower accuracy than an ANN but is much sparser, has lower latency, and significantly reduces energy consumption, it may still be more valuable in edge intelligence and event-sensor scenarios.

Avoid reporting only accuracy without reporting time steps and firing rate. Otherwise, it is hard to judge whether the model truly reflects the advantages of SNNs.

## 10. Neuromorphic Hardware

Neuromorphic hardware is hardware designed specifically for brain-inspired computing and SNNs.

Unlike traditional GPUs, neuromorphic hardware emphasizes:

- Event-driven computation: computation happens only when spikes occur.
- Near-memory computing: reduces the cost of data movement.
- Large-scale parallelism: simulates many neurons and synapses.
- Low power: suitable for edge devices and sensor-side computing.
- Online learning: some platforms support local learning and dynamic adaptation.

Representative platforms include:

- Intel Loihi.
- IBM TrueNorth.
- SpiNNaker.
- BrainScaleS.

When SNNs run on conventional GPUs, much event sparsity cannot be converted into real energy savings, because GPUs are still better at dense matrix computation. The value of neuromorphic hardware is that it can turn sparse spike events into hardware-level low power consumption.

However, neuromorphic hardware also has challenges:

- The programming ecosystem is less mature than GPU ecosystems.
- Model migration and deployment require specialized toolchains.
- Supported neuron models and learning rules may be limited by hardware.
- Evaluation standards are not fully unified yet.

## 11. Event Cameras

An event camera is a sensor inspired by biological vision. A conventional camera outputs images at a fixed frame rate, while an event camera outputs events only when pixel brightness changes.

An event is usually represented as:

```text
(x, y, t, polarity)
```

where:

- `x, y` are pixel coordinates.
- `t` is the event timestamp.
- `polarity` indicates brightness increase or decrease.

Event cameras have the following characteristics:

- High temporal resolution.
- Large dynamic range.
- Sparse data.
- Low latency.
- Suitable for high-speed motion scenes.

Event cameras match SNNs well because both are event-driven. Event cameras output asynchronous event streams, and SNNs receive and process spike events.

Typical applications include:

- High-speed object detection.
- Robot obstacle avoidance.
- Autonomous-driving perception.
- Gesture recognition.
- Low-power vision systems.

There are two common routes for event-camera data processing:

- Preserve the event stream: use event timestamps as much as possible and feed them into SNNs or event models.
- Convert to event frames: aggregate events within a time interval into frames, then process them with CNNs or SNNs.

The former is more consistent with event-driven thinking, while the latter makes it easier to use mature deep learning tools.

## 12. Continual Learning

Continual learning studies how models can learn from continuously arriving new tasks and new data while avoiding forgetting old knowledge.

A common problem in traditional deep learning is catastrophic forgetting: after learning a new task, the model's performance on old tasks drops significantly.

Common continual learning methods include:

- Regularization methods: restrict changes to important parameters, such as EWC.
- Replay methods: keep or generate part of old data for review.
- Dynamic-structure methods: expand the network structure for new tasks.
- Local-plasticity methods: borrow learning mechanisms from biological nervous systems.

SNNs have natural connections with continual learning:

- Sparse spike activity may reduce interference between tasks.
- Local learning rules such as STDP are suitable for online updates.
- Neuromorphic hardware is suitable for real-time learning at the edge.
- The biological nervous system itself is a continual learning system.

However, continual learning in SNNs remains an open research problem. The core difficulty is balancing stability and plasticity:

- Stability: do not forget old knowledge.
- Plasticity: learn new knowledge quickly.

If a model is too stable, it cannot learn new tasks. If it is too plastic, it easily forgets old tasks.

## 13. Predictive Coding

Predictive coding is a theory from cognitive science and neuroscience, and it is also used in machine learning and brain-inspired computing.

Its basic idea is:

```text
The brain continuously predicts input and focuses on prediction errors.
```

The system does not passively receive all information. Instead, it actively generates predictions about the world. When actual input differs from prediction, error signals are transmitted and corrected.

Key concepts in predictive coding include:

- Prediction: a higher-level model's estimate of lower-level input.
- Error: the difference between actual input and prediction.
- Update: correcting internal representations according to errors.
- Hierarchical structure: high levels represent abstract causes, while low levels represent concrete perception.

When combined with SNNs, predictive coding may bring:

- Sparser information transmission.
- Lower-power perception systems.
- Stronger temporal prediction ability.
- Information processing closer to biological nervous systems.

Predictive coding is suitable for event cameras, robots, active perception, self-supervised learning, and continuous environment modeling.

From an engineering perspective, predictive coding asks: can the system transmit large amounts of information only when prediction fails? This is very close to the event-driven idea of SNNs.

## 14. Common Misunderstandings

### 14.1 SNNs Are Always More Energy-Efficient Than ANNs

Not necessarily. The energy-saving advantage of SNNs usually requires event-driven hardware support. If SNNs are simulated on GPUs, training cost may be higher than ANNs because multiple time steps must be unfolded.

A more accurate statement is:

```text
SNNs have low-power potential, but this potential requires suitable sparse activity, algorithm design, and hardware platforms to be realized.
```

### 14.2 More Spikes Are Always Better

Too few spikes mean insufficient information. Too many spikes increase energy consumption and lose the event-driven advantage.

A good SNN needs to balance information amount and sparsity.

### 14.3 STDP Can Directly Replace Backpropagation

STDP is biologically meaningful, but on complex supervised learning tasks, pure STDP is often less stable than surrogate gradients.

More realistic directions are:

- Use STDP for unsupervised pretraining.
- Use STDP for local online learning.
- Combine it with reward signals or global error signals.
- Explore low-power adaptation on neuromorphic hardware.

### 14.4 ANN-to-SNN Is Only Format Conversion

The key to ANN-to-SNN is activation distribution, threshold, time step count, and normalization. If conversion quality is poor, SNN accuracy drops significantly.

### 14.5 SNNs Are Only for Neuroscience

SNNs are indeed inspired by neuroscience, but they also have clear engineering value, such as:

- Ultra-low-power recognition on sensor-side devices.
- Real-time event-camera processing.
- Online learning on edge devices.
- Low-latency perception and control for robots.

## 15. Recommended Learning Plan

### 15.1 Phase 1: Fill in Deep Learning Foundations

Goal: write an MLP and CNN yourself and understand the complete training loop.

Recommended topics:

- Tensors and matrix multiplication.
- Activation functions.
- Loss functions.
- Backpropagation.
- Optimizers.
- Training set, validation set, and test set.
- CNN convolution, pooling, and feature maps.

Phase outcomes:

- Train an MNIST MLP with PyTorch.
- Train a CIFAR-10 CNN with PyTorch.
- Explain loss and accuracy curves.

### 15.2 Phase 2: Understand a Single Spiking Neuron

Goal: plot the membrane-potential curve and spike sequence of a LIF neuron.

Recommended topics:

- IF and LIF.
- Membrane potential.
- Threshold.
- Leakage.
- Reset.
- Refractory period.
- Synaptic current.

Phase outcomes:

- Write a single-neuron simulation program.
- Adjust parameters and observe firing patterns.
- Understand how input strength, threshold, and leakage affect spikes.

### 15.3 Phase 3: Train a Simple SNN

Goal: train a small SNN with surrogate gradients.

Recommended topics:

- Spike encoding.
- Temporal unrolling.
- BPTT.
- Surrogate gradients.
- Spike-count output.
- Firing-rate regularization.

Phase outcomes:

- Use an SNN for MNIST classification.
- Compare accuracy under different time step counts `T`.
- Measure average spike rate.

### 15.4 Phase 4: Move into Event Data and Brain-Inspired Systems

Goal: understand why SNNs are suitable for event-driven scenarios.

Recommended topics:

- Event-camera data format.
- DVS data preprocessing.
- Basic ideas of neuromorphic hardware.
- Low-power evaluation metrics.
- Continual learning and predictive coding.

Phase outcomes:

- Run a DVS Gesture or N-MNIST experiment.
- Compare frame-based processing and event-based processing.
- Write an experimental report including accuracy, latency, and spike rate.

## 16. Further Reading Keywords

English keywords:

- Spiking Neural Networks
- Leaky Integrate-and-Fire Neuron
- Surrogate Gradient Learning
- Backpropagation Through Time
- Spike-Timing-Dependent Plasticity
- ANN-to-SNN Conversion
- Event Camera
- Neuromorphic Computing
- Loihi
- DVS Gesture
- Continual Learning in SNN
- Predictive Coding
- Energy-Efficient Deep Learning

Chinese keywords:

- 脉冲神经网络
- 类脑计算
- 神经形态计算
- 替代梯度
- 脉冲编码
- 事件相机
- 持续学习
- 预测编码
- 低功耗智能

## 17. Summary Framework

SNN learning can be summarized into four core questions:

1. How do neurons generate spikes over time?
2. How is external data encoded into spikes?
3. How do network parameters learn?
4. On which hardware and tasks does this computation method have advantages?

When reading an SNN paper, you can also use these four questions to analyze it:

- What neuron model does it use?
- What encoding and readout methods does it use?
- How is it trained?
- Is its advantage accuracy, energy consumption, latency, or biological plausibility?

Reading SNN papers this way will be much clearer, and you will be less likely to get lost in model names, abbreviations, and implementation details.
