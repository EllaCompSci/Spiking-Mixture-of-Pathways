from data import build_trials
from cogtasks import list_tasks
from poission_spikes import plot_trial
import numpy as np 
from ml_genn.utils.data import preprocess_spikes
import matplotlib.pyplot as plt 




def burst_encoder(x, lengths, task_dt_ms, sim_dt_ms, hi=1.0,
                  N_max=5, T_min=2, T_max=6):
    step_per = int(np.round(task_dt_ms / sim_dt_ms))   # 20
    P = np.clip(x / hi, 0, 1)                          # (trials, steps, channels)
    n_chan = P.shape[2]

    events = []
    for n in range(P.shape[0]):                        # trials
        times = []
        ids = []
        for T in range(lengths[n]):                    # real steps of this trial
            for C in range(n_chan):                    # channels
                p = P[n, T, C]
                N = int(np.ceil(N_max * p - 1e-9))
                if N == 0:
                    continue
                elif N > 1:
                    ISI = max(1, int(np.round(T_max - (T_max - T_min) * p)))
                else:
                    ISI = T_max
                for k in range(N):
                    times.append(T * step_per + k * ISI)
                    ids.append(C)

        times = np.array(times, dtype=float)
        ids = np.array(ids, dtype=int)
        order = np.argsort(times, kind="stable")       # time-ordered for mlGeNN
        events.append((times[order], ids[order]))

    return events

def plot_trial(raw, X, lengths, b, steps_per=20, sim_dt_ms=1.0):
    """raw: list of (times_ms, ids) from burst_encoder, NOT preprocess_spikes output.
    X: (trials, steps, channels)."""
    assert X.ndim == 3 and X.shape[2] == 115, f"X looks channels-first: {X.shape}"

    task_dt_ms = steps_per * sim_dt_ms
    t, ids = raw[b]
    L = lengths[b]
    D = X.shape[2]

    fig, ax = plt.subplots(2, 1, figsize=(11, 7), sharex=True)

    # input: channels on y, time (ms) on x
    ax[0].imshow(X[b, :L, :].T, aspect="auto", origin="lower",
                 extent=[0, L * task_dt_ms, -0.5, D - 0.5], cmap="viridis")
    ax[0].set_ylabel("channel")
    ax[0].set_title(f"trial {b}: input ({L} steps, {L * task_dt_ms:.0f} ms)")

    # spike raster
    ax[1].scatter(t, ids, s=6, marker="|", color="k")
    ax[1].set_xlim(0, L * task_dt_ms)
    ax[1].set_ylim(-0.5, D - 0.5)
    ax[1].set_ylabel("channel")
    ax[1].set_xlabel("time (ms)")
    ax[1].set_title(f"spikes ({len(t)} total)")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    tasks = list(list_tasks("modcog"))
    X, Y, M, lengths = build_trials("modcog", tasks, 100)
    print(X.shape)                    # expect (trials, 34, 115)
    if X.shape[1] == 115:             # only transpose if it really is channels-first
        X = X.transpose(0, 2, 1)
    assert X.shape[1:] == (34, 115), X.shape

    raw = burst_encoder(X, lengths, task_dt_ms=20.0, sim_dt_ms=1.0)
    plot_trial(raw, X, lengths, b=0)

    events = [preprocess_spikes(t, i, X.shape[2]) for t, i in raw]   # for mlGeNN


