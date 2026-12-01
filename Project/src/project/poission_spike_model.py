from ml_genn.synapses import Exponential
import numpy as np
import matplotlib.pyplot as plt

from ml_genn import Population, Connection, Network
from ml_genn.callbacks import Checkpoint, VarRecorder, SpikeRecorder, LRDecay
from ml_genn.compilers import EventPropCompiler, InferenceCompiler
from ml_genn.connectivity import Dense
from ml_genn.initializers import Normal
from ml_genn.neurons import LeakyIntegrate, LeakyIntegrateFire, SpikeInput, AdaptiveLeakyIntegrateFire
from ml_genn.serialisers import Numpy
from ml_genn.utils.data import preprocess_spikes, calc_max_spikes
from ml_genn.losses import MeanSquareErrorCrossEntropy
from ml_genn.regularisers import SpikeCount
from ml_genn.optimisers import Adam


from time import perf_counter

from poission_spikes import poission_spike_generator
from trial_metrics import ResponseAccuracy

from cogtasks import list_tasks


STEPS_PER = 20
EXAMPLE_TIMESTEPS = 680
CHECKPOINT_INTERVAL = 1


def data_encoding(task_names=None):
    tasks = list(list_tasks("modcog"))
    print(tasks)                                   # look up the names once
    if task_names is not None:
        tasks = [t for t in tasks if t in task_names]
    spikes, Y, X, M, LENGTH = poission_spike_generator(tasks)
    X = [preprocess_spikes(t, ids, 115) for t, ids in spikes]
    print(len(X))
    return X, Y, M, LENGTH


def make_labels(Y, LENGTH):
    """Per-timestep integer labels: 0 fixation (and padding), 1..16 response."""
    Y_lab = np.repeat(Y.astype(np.int16), STEPS_PER, axis=1)
    t = np.arange(Y_lab.shape[1])[None, :]
    Y_lab[t >= (LENGTH.astype(int) * STEPS_PER)[:, None]] = 0
    if Y_lab.shape[1] < EXAMPLE_TIMESTEPS:                       # shorter task set
        Y_lab = np.pad(Y_lab, ((0, 0), (0, EXAMPLE_TIMESTEPS - Y_lab.shape[1])),
                       constant_values=0)
    return Y_lab


def clean_and_split(X, Y_lab, n_eval, seed=0):
    """Drop trials the trial-level SCE can't use, shuffle, and split.

    * mixed trials (more than one response class) - their "highest class"
      label is what skewed the classes towards 15
    * hold trials (no response class) - no trial label for the SCE
    """
    resp = Y_lab > 0
    top = np.where(resp, Y_lab, 0).max(axis=1)
    mixed = (resp & (Y_lab != top[:, None])).any(axis=1)
    hold = ~resp.any(axis=1)
    keep = ~mixed & ~hold
    print(f"dropping {mixed.sum()} mixed + {hold.sum()} hold trials, "
          f"keeping {keep.sum()} / {len(Y_lab)}")

    X = [x for x, k in zip(X, keep) if k]

    Y_lab = Y_lab[keep]

    # Data is stored in class order, so shuffle BEFORE splitting
    perm = np.random.default_rng(seed).permutation(len(X))
    X = [X[i] for i in perm]
    Y_lab = Y_lab[perm]

    assert len(X) > n_eval, f"need more than {n_eval} examples, have {len(X)}"
    n_train = len(X) - n_eval
    train_sl = slice(0, n_train)
    eval_sl = slice(n_train, n_train + n_eval)

    # Class balance check: should be roughly even now
    cls = np.where(Y_lab > 0, Y_lab, 0).max(axis=1) - 1
    print(f"{n_train} train / {n_eval} held-out trials")
    print("train classes:", np.bincount(cls[train_sl], minlength=16))
    print("eval classes: ", np.bincount(cls[eval_sl], minlength=16))
    print(f"majority-class baseline: {np.bincount(cls[eval_sl]).max() / n_eval:.3f}")

    return X, Y_lab, train_sl, eval_sl


def model(X, Y, LENGTH):
    INPUT_NUM = 115
    HIDDEN_NUM = 512
    OUT_NUM = 16
    BATCH_SIZE = 50
    TRAIN = True
    NUM_EPOCHS = 500
    N_EVAL = 50

    network = Network()
    with network:
        inp = Population(SpikeInput(max_spikes=BATCH_SIZE * calc_max_spikes(X)), INPUT_NUM, record_spikes=True)
        hid_1 = Population(LeakyIntegrateFire(v_thresh=0.7, tau_mem=50.0), HIDDEN_NUM, record_spikes=True)
        out = Population(LeakyIntegrate(tau_mem=20.0, readout="avg_var_exp_weight"), OUT_NUM, record_spikes=True)

        Connection(inp, hid_1, Dense(Normal(sd=1.0 / np.sqrt(INPUT_NUM), mean=0.2)), synapse=Exponential(5.0))
        Connection(hid_1, hid_1, Dense(Normal(sd=1.0 / np.sqrt(HIDDEN_NUM))), synapse=Exponential(5.0))
        Connection(hid_1, out, Dense(Normal(sd=0.1 / np.sqrt(HIDDEN_NUM))), synapse=Exponential(5.0))
    hidden = [hid_1]

    Y_lab = make_labels(Y, LENGTH)
    X, Y_lab, train_sl, eval_sl = clean_and_split(X, Y_lab, N_EVAL)
    X_eval, Y_eval = X[eval_sl], Y_lab[eval_sl]

    serialiser = Numpy("checkpoints")

    if TRAIN:
        compiler = EventPropCompiler(example_timesteps=EXAMPLE_TIMESTEPS,
                                     losses=MeanSquareErrorCrossEntropy(fixation_weight=0.7),
                                     batch_size=BATCH_SIZE, kernel_profiling=True,
                                     backend="cuda")

        compiled_net = compiler.compile(network, record_spikes=True,
                                        optimisers={"all_connections": {"weight": Adam(1e-3)}},
                                        regularisers={"all_hidden_populations": SpikeCount(strength=1e-6, target=7)})

        with compiled_net:
            start_time = perf_counter()
            lr_decay = LRDecay(compiled_net, every=100)
            metrics, _ = compiled_net.train({inp: X[train_sl]}, {out: Y_lab[train_sl]},
                                            num_epochs=NUM_EPOCHS, shuffle=True,
                                            metrics=ResponseAccuracy(),
                                            callbacks=["batch_progress_bar", lr_decay,
                                                       Checkpoint(serialiser, epoch_interval=CHECKPOINT_INTERVAL)])
            end_time = perf_counter()
            print(f"Training time: {end_time - start_time:.1f} s")
            print("final train accuracy:", metrics[out].result)

            # Final weights, saved with the same serialiser so network.load finds them
            compiled_net.save_connectivity((NUM_EPOCHS - 1,), serialiser)
            compiled_net.save((NUM_EPOCHS - 1,), serialiser)

    # ---- Evaluate final weights on held-out examples ----
    network.load((NUM_EPOCHS - 1,), serialiser)

    inf = InferenceCompiler(evaluate_timesteps=EXAMPLE_TIMESTEPS, batch_size=BATCH_SIZE)
    inf_net = inf.compile(network)

    with inf_net:
        eval_metrics, cb = inf_net.evaluate({inp: X_eval}, {out: Y_eval},
                                            metrics=ResponseAccuracy(),
                                            callbacks=[VarRecorder(out, "v", key="out_v")]
                                                      + [SpikeRecorder(h, key=f"h{i}") for i, h in enumerate(hidden)])
    print("held-out trial accuracy:", eval_metrics[out].result)

    layer_report(cb, len(hidden), HIDDEN_NUM, EXAMPLE_TIMESTEPS / 1000)

    v = np.array(cb["out_v"])                                        # (N_EVAL, 680, 16)
    print(v.shape)
    print("L_fix %.3f  L_resp %.3f  resp acc %.3f" % combined_loss(v, Y_eval))

    fix, resp = Y_eval == 0, Y_eval > 0
    print("max v            :", np.abs(v).max())
    print("mean |v| fixation:", np.abs(v[fix]).mean())
    print("mean |v| response:", np.abs(v[resp]).mean())
    print("spread response  :", v[resp].std(-1).mean())

    loss_plot(NUM_EPOCHS, network, serialiser, inp, out, X_eval, Y_eval, BATCH_SIZE)


def loss_plot(NUM_EPOCHS, network, serialiser, inp, out, X_eval, Y_eval, batch_size):
    # Checkpoints exist every CHECKPOINT_INTERVAL epochs, plus the final one
    EVAL_EVERY = 10
    epochs = list(range(0, NUM_EPOCHS, EVAL_EVERY))
    if epochs[-1] != NUM_EPOCHS - 1:
        epochs.append(NUM_EPOCHS - 1)

    L_fix_hist, L_resp_hist, step_acc_hist, trial_acc_hist = [], [], [], []
    for e in epochs:
        network.load((e,), serialiser)
        l_fix, l_resp, step_acc, trial_acc = evaluate(network, inp, out,
                                                      X_eval, Y_eval, batch_size)
        L_fix_hist.append(l_fix)
        L_resp_hist.append(l_resp)
        step_acc_hist.append(step_acc)
        trial_acc_hist.append(trial_acc)

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, sharex=True, figsize=(6, 7))
    ax1.plot(epochs, L_resp_hist, label="held-out")
    ax1.axhline(np.log(16), linestyle="--", color="grey", label="chance")
    ax1.set_ylabel("L_resp")
    ax1.legend()

    ax2.plot(epochs, L_fix_hist)
    ax2.set_ylabel("L_fix")

    ax3.plot(epochs, trial_acc_hist, label="trial (readout)")
    ax3.plot(epochs, step_acc_hist, label="per timestep")
    ax3.axhline(1 / 16, linestyle="--", color="grey", label="chance")
    ax3.set_ylim(0, 1)
    ax3.set_ylabel("held-out accuracy")
    ax3.set_xlabel("epoch")
    ax3.legend()

    fig.tight_layout()
    plt.savefig("training_curve.png", dpi=150)

    # Best checkpoint by held-out trial accuracy (useful for early stopping)
    best = int(np.argmax(trial_acc_hist))
    print(f"best held-out trial accuracy {trial_acc_hist[best]:.3f} at epoch {epochs[best]}")


def evaluate(network, inp, out, X_eval, Y_eval, batch_size):
    inf = InferenceCompiler(evaluate_timesteps=EXAMPLE_TIMESTEPS, batch_size=batch_size)
    inf_net = inf.compile(network)
    with inf_net:
        metric_state, cb = inf_net.evaluate({inp: X_eval}, {out: Y_eval},
                                            metrics=ResponseAccuracy(),
                                            callbacks=[VarRecorder(out, "v", key="out_v")])
    v = np.array(cb["out_v"])
    l_fix, l_resp, step_acc = combined_loss(v, Y_eval)
    return l_fix, l_resp, step_acc, metric_state[out].result


def combined_loss(v, Y_lab):
    """v: (N, T, C) output voltages; Y_lab: (N, T) labels (0 fix, 1..C resp, -1 pad)."""
    fix, resp = Y_lab == 0, Y_lab > 0
    L_fix = (v[fix] ** 2).sum(-1).mean()
    m = v.max(-1, keepdims=True)
    logp = v - m - np.log(np.exp(v - m).sum(-1, keepdims=True))
    cls = np.clip(Y_lab - 1, 0, None)                                 # class index per timestep
    logp_true = np.take_along_axis(logp, cls[..., None], -1)[..., 0]
    L_resp = -logp_true[resp].mean()
    acc = (v.argmax(-1) == cls)[resp].mean()
    return L_fix, L_resp, acc


def layer_report(cb, n_layers, n_neurons, t_sec):
    for i in range(n_layers):
        data = cb[f"h{i}"]
        if isinstance(data, tuple) and len(data) == 2:
            ids = data[1]
        else:
            ids = [d[1] for d in data]
        n_trials = len(ids)
        all_ids = np.concatenate([np.asarray(x, dtype=int) for x in ids]) if n_trials else np.array([], int)
        per_neuron = np.bincount(all_ids, minlength=n_neurons) / max(n_trials, 1)
        rate = per_neuron / t_sec
        print(f"layer {i+1}: mean {rate.mean():6.1f} Hz | max {rate.max():6.1f} Hz | Silent {np.sum(per_neuron == 0)}/{n_neurons}")


if __name__ == "__main__":
    spikes, Y, M, LENGTH = data_encoding(task_names=["go", "rtgo"])
    model(spikes, Y, LENGTH)