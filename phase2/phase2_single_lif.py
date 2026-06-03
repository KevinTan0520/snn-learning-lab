import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

OUTPUT_DIR = Path(__file__).resolve().parent

T = 30
beta = 0.9
threshold = 1.0
reset = 0.0
refractory_period = 0
refractory_count = 0
weight = 0.8

# input_current = np.ones(T) * weight 

pre_spike = np.zeros(T)
pre_spike[[2, 3, 4, 10, 11, 18, 22, 23, 24, 25]] = 1

exc_spike = np.zeros(T)
exc_spike[[2, 3, 4, 10, 11, 18, 22, 23, 24, 25]] = 1

inh_spike = np.zeros(T)
inh_spike[[3, 11, 23, 24]] = 1

w_exc = 0.5
w_inh = -0.4

input_current = w_exc * exc_spike + w_inh * inh_spike

print("pre_spike: ")
print(pre_spike)

# input_current = weight * pre_spike 

print("input_current: ")
print(input_current)

v = 0.0
v_trace = []
spike_trace = []
v_before_reset_trace = []

for t in range(T):
    if refractory_count > 0:
        v = reset
        spike = 0
        refractory_count -= 1
        v_before_reset_trace.append(v)
    else:
        v = beta * v + input_current[t]
        v_before_reset_trace.append(v)

        if v >= threshold:
            spike = 1
            v = reset
            refractory_count = refractory_period
        else:
            spike = 0

    v_trace.append(v)
    spike_trace.append(spike)

print("v_trace:")
print(np.round(v_trace, 3))

print("spike_trace:")
print(spike_trace)

print("spike_count:", sum(spike_trace))

time = np.arange(T)

plt.figure(figsize=(10, 5))

plt.subplot(2, 1, 1)
plt.plot(time, v_before_reset_trace, marker="o", label="membrane potential before reset")
plt.axhline(threshold, color="red", linestyle="--", label="threshold")
plt.ylabel("V")
plt.title("Single LIF Neuron")
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(2, 1, 2)
plt.step(time, spike_trace, where="mid", label="spike")
plt.xlabel("Time step")
plt.ylabel("Spike")
plt.yticks([0, 1])
plt.ylim(-0.1, 1.2)
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "phase2_single_lif_basic.png", dpi=150)
plt.close()

time = np.arange(T)

plt.figure(figsize=(10, 9))

plt.subplot(5, 1, 1)
plt.step(time, exc_spike, where="mid")
plt.ylabel("Exc")
plt.yticks([0, 1])
plt.ylim(-0.1, 1.2)
plt.grid(True, alpha=0.3)

plt.subplot(5, 1, 2)
plt.step(time, inh_spike, where="mid", color="tab:red")
plt.ylabel("Inh")
plt.yticks([0, 1])
plt.ylim(-0.1, 1.2)
plt.grid(True, alpha=0.3)

plt.subplot(5, 1, 3)
plt.bar(time, input_current, color="tab:purple")
plt.axhline(0, color="black", linewidth=0.8)
plt.ylabel("Input")
plt.grid(True, alpha=0.3)

plt.subplot(5, 1, 4)
plt.plot(time, v_before_reset_trace, marker="o", color="tab:blue", label="V before reset")
plt.axhline(threshold, color="red", linestyle="--", label="threshold")
plt.ylabel("V")
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(5, 1, 5)
plt.step(time, spike_trace, where="mid", color="tab:green")
plt.ylabel("Out")
plt.xlabel("Time step")
plt.yticks([0, 1])
plt.ylim(-0.1, 1.2)
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "phase2_exc_inh_lif_with_v.png", dpi=150)
plt.close()
