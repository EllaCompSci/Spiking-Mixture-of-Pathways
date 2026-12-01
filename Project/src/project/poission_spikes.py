from data import build_trials
from cogtasks import list_tasks
import numpy as np 
from ml_genn.utils.data import preprocess_spikes


STEPS_PER = 20          # 1 ms sim steps per Mod-Cog step; must match the model's STEPS_PER

def modcog_to_spikes(x, steps_per=STEPS_PER, sim_dt_ms=1.0, max_rate_hz=300.0,
                     lo=0.0, hi=1.0, channel_gain=None, rng=None):
    rng = rng or np.random.default_rng()
    x01 = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    rates = x01 * max_rate_hz                      
    if channel_gain is not None:
        for ch, g in channel_gain.items():
            rates[..., ch] *= g                    
    rates = np.repeat(rates, steps_per, axis=0)
    p = 1.0 - np.exp(-rates * sim_dt_ms / 1000.0)
    return rng.random(p.shape) < p


def poission_spike_generator(tasks):
    X, Y, M, lengths = build_trials("modcog", tasks, n_per_task=1000)
    X_t = X.transpose(1, 0, 2)           
    spikes = modcog_to_spikes(X_t, steps_per=STEPS_PER, channel_gain=None)
    print(spikes.shape)                            # expect (34*20, B, 115) = (680, B, 115)
    events = raster_to_events(spikes, lengths, steps_per=STEPS_PER)
    max_t = max((t.max() for t, _ in events if len(t)), default=0)
    assert max_t < 34 * STEPS_PER, f"spikes run to {max_t} ms, simulation is {34 * STEPS_PER}"
    return events, Y, X, M, lengths



def raster_to_events(spikes, lengths, steps_per, dt_ms=1.0): 
    events = []
    for b, L in enumerate(lengths):
        seg = spikes[:L * steps_per, b, :]        # drop the padding
        t_idx, n_idx = np.nonzero(seg)
        events.append((t_idx * dt_ms, n_idx))
    return events
 
import numpy as np
import matplotlib.pyplot as plt

def plot_trial(events, X, lengths, b, steps_per=20, task_dt_ms=20):
    t, ids = events[b]
    L = lengths[b]

    fig, ax = plt.subplots(2, 1, figsize=(11, 7), sharex=True)

    # input (X is (B, T, D)), x axis in ms
    ax[0].imshow(X[b, :L, :].T, aspect="auto", origin="lower",
                 extent=[0, L * task_dt_ms, 0, X.shape[2]], cmap="viridis")
    ax[0].set_ylabel("channel")
    ax[0].set_title(f"trial {b}: input")

    # spike raster
    ax[1].scatter(t, ids, s=6, marker="|", color="k")
    ax[1].set_xlim(0, L * task_dt_ms)
    ax[1].set_ylim(-0.5, X.shape[2] - 0.5)
    ax[1].set_ylabel("channel")
    ax[1].set_xlabel("time (ms)")
    ax[1].set_title(f"spikes ({len(t)} total)")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    tasks = list(list_tasks("modcog"))
    events, Y, X, M, lengths = poission_spike_generator(tasks)
    print(X.shape)
    plot_trial(events, X, lengths, 20)



