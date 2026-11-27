from ml_genn.synapses import Exponential
import numpy as np
import matplotlib.pyplot as plt

from ml_genn import Population, Connection, Network
from ml_genn.callbacks import Checkpoint, VarRecorder, SpikeRecorder
from ml_genn.compilers import EventPropCompiler, InferenceCompiler
from ml_genn.connectivity import Dense
from ml_genn.initializers import Normal
from ml_genn.neurons import LeakyIntegrate, LeakyIntegrateFire, SpikeInput
from ml_genn.serialisers import Numpy
from ml_genn.utils.data import preprocess_spikes, calc_max_spikes
from ml_genn.losses import MeanSquareErrorCrossEntropy
from ml_genn.regularisers import SpikeCount

from time import perf_counter

from poission_spikes import poission_spike_generator
from trial_metrics import ResponseAccuracy

from cogtasks import list_tasks


STEPS_PER = 20                 
EXAMPLE_TIMESTEPS = 680        
CHECKPOINT_INTERVAL = 1     


def data_encoding():
    tasks = list(list_tasks("modcog"))
    spikes, Y, X, M, LENGTH = poission_spike_generator(tasks)
    X = [preprocess_spikes(t, ids, 115) for t, ids in spikes]
    print(len(X))
    return X, Y, M, LENGTH


def make_labels(Y, LENGTH):
    """Per-timestep integer labels: 0 fixation, 1..16 response, -1 padding."""
    Y_lab = np.repeat(Y.astype(np.int16), STEPS_PER, axis=1)          # (N, 680)
    t = np.arange(Y_lab.shape[1])[None, :]
    Y_lab[t >= (LENGTH.astype(int) * STEPS_PER)[:, None]] = -1
    return Y_lab


def model(X, Y, LENGTH):
    INPUT_NUM = 115
    HIDDEN_NUM = 256
    OUT_NUM = int(Y.max())     
    BATCH_SIZE = 8
    TRAIN = True
    NUM_EPOCHS = 800
    N_TRAIN = 64
    N_EVAL = 32

    network = Network()
    with network:
        inp = Population(SpikeInput(max_spikes=BATCH_SIZE * calc_max_spikes(X)), INPUT_NUM, record_spikes=True)
        hid_1 = Population(LeakyIntegrateFire(v_thresh=0.7, tau_mem=50.0), HIDDEN_NUM, record_spikes=True)
        out = Population(LeakyIntegrate(tau_mem=20.0, readout="avg_var_exp_weight"), OUT_NUM, record_spikes=True)

        Connection(inp, hid_1, Dense(Normal(sd=1.0 / np.sqrt(INPUT_NUM), mean=0.6)), synapse=Exponential(5.0))
        Connection(hid_1, hid_1, Dense(Normal(sd=1.0 / np.sqrt(HIDDEN_NUM))), synapse=Exponential(5.0))
        Connection(hid_1, out, Dense(Normal(sd=0.1 / np.sqrt(HIDDEN_NUM))), synapse=Exponential(5.0))
    hidden = [hid_1]

    Y_lab = make_labels(Y, LENGTH)

    # Train on the first N_TRAIN examples, evaluate on the next N_EVAL (held out)
    train_sl = slice(0, N_TRAIN)
    eval_sl = slice(0, N_EVAL)
    assert len(X) >= N_TRAIN + N_EVAL, f"need {N_TRAIN + N_EVAL} examples, have {len(X)}"
    X_eval, Y_eval = X[eval_sl], Y_lab[eval_sl]

    serialiser = Numpy("checkpoints")

    if TRAIN:
        compiler = EventPropCompiler(example_timesteps=EXAMPLE_TIMESTEPS,
                                     losses=MeanSquareErrorCrossEntropy(),
                                     batch_size=BATCH_SIZE, kernel_profiling=True,
                                     backend="cuda")

        compiled_net = compiler.compile(network, record_spikes=True,
                                        optimisers={"all_connections": {"weight": "adam"}},
                                        regularisers={"all_hidden_populations": SpikeCount(strength=1e-6, target=14)})

        with compiled_net:
            start_time = perf_counter()
            metrics, _ = compiled_net.train({inp: X[train_sl]}, {out: Y_lab[train_sl]},
                                            num_epochs=NUM_EPOCHS, shuffle=True,
                                            metrics=ResponseAccuracy(),
                                            callbacks=["batch_progress_bar",
                                                       Checkpoint(serialiser, epoch_interval=CHECKPOINT_INTERVAL)])
            end_time = perf_counter()
            print(f"Training time: {end_time - start_time:.1f} s")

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
    epochs = list(range(0, NUM_EPOCHS, CHECKPOINT_INTERVAL))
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
    spikes, Y, M, LENGTH = data_encoding()
    model(spikes, Y, LENGTH)