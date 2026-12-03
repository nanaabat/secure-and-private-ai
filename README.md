# Differential privacy, from a column of bits

A published answer is differentially private when it would have looked almost the same had any one person been left out of the data. This repository is coursework from Udacity's [Secure and Private AI](https://www.udacity.com/course/secure-and-private-ai--ud185) course (2019). The first notebook builds that promise in code: how far a query can move when one row disappears, how a second query can recover that row, and how a calibrated amount of Laplace noise makes the two answers hard to tell apart.

The later notebooks are notes on federated learning and encrypted computation using the PySyft API from 2019. That API no longer installs. They are kept as a record of the course, and they are marked as such inside the notebooks. **If you are here to learn differential privacy, Section 1 is the notebook, and it runs.**

These are the author's solutions and notes from that course.

## Differential privacy in one sitting

The database in Section 1 is a single column of bits. Each row is a person. Each bit is a private fact, such as "has this condition" or "answered yes". A query is a function of that column: the sum, the mean, or "is the sum above a threshold".

### Neighboring databases, and sensitivity

Two databases are neighbors when they are the same list of people with one person added or removed. Section 1 builds every neighbor of a toy database explicitly (`get_parallel_dbs`) and runs the query on all of them.

The **sensitivity** of a query is the largest change in its output across any such pair. In symbols, for a numeric query $q$,

$$
\Delta q = \max_{x, y \text{ neighbors}} \lvert q(x) - q(y) \rvert
$$

On a column of bits:

| Query | Sensitivity | Why |
| --- | --- | --- |
| Sum | $1$ | Removing a person removes a single 0 or 1. |
| Mean | $1/n$ | That same 0 or 1 is diluted by $n$ rows. |
| Threshold ("is the sum above $t$?") | $0$ or $1$ | The bit flips only when the true sum sits on the threshold. The worst case is still $1$. |

A small sensitivity means one person has a small effect on the number. It does not, by itself, make the query private. The sum has sensitivity 1 and still reveals a person exactly.

### The differencing attack

Ask for the sum of everyone, then ask for the sum of everyone except row 10. The difference is row 10's bit. The same trick works for the mean and for the threshold. Section 1 demonstrates all three. Any deterministic query with nonzero sensitivity leaks in this way: the attacker submits the query twice, on two neighboring databases.

### Epsilon and delta

Randomness is what breaks the attack. A mechanism $M$ is a query plus noise. It is $(\varepsilon, \delta)$-differentially private when, for every pair of neighboring databases $x$ and $y$ and every set of outputs $S$,

$$
\Pr[M(x) \in S] \leq e^{\varepsilon} \Pr[M(y) \in S] + \delta
$$

$\varepsilon$ (epsilon) is the privacy budget. It bounds how much the *distribution* of the answer can change when one person joins or leaves. $\varepsilon = 0$ means the two distributions are identical. A smaller $\varepsilon$ is a stronger promise and requires more noise. The notebooks use $\varepsilon = 0.5$ for the Laplace demo and $\varepsilon = 0.1$ for the teacher vote. Those are lesson settings, chosen so the noise is visible.

$\delta$ (delta) is a small probability that the $\varepsilon$ bound is allowed to fail. The Laplace mechanism below achieves $\delta = 0$ (pure $\varepsilon$-differential privacy). Mechanisms that use Gaussian noise need a nonzero $\delta$. A usual requirement is that $\delta$ is much smaller than $1/n$, so the failure probability is far below the chance of pointing at one particular person.

Basic composition: if you answer $k$ queries with budgets $\varepsilon_1, \ldots, \varepsilon_k$, the combined release is $(\sum_i \varepsilon_i)$-differentially private. Asking the "same" question twice costs twice the budget. Tighter accountants (the moments accountant in the DP-SGD paper below) exist; Section 1 uses the sum.

### Randomized response (local differential privacy)

Sometimes each person must randomize their own bit before anyone aggregates, because they do not trust the aggregator. The lesson uses Warner's randomized response:

1. With probability $p$, report your true bit.
2. Otherwise report a fair coin flip.

A "yes" now has a harmless explanation, which is the plausible deniability the notebook is after. The aggregator sees a biased fraction $\tilde{a}$. The unbiased estimate of the true fraction is

$$
\hat{a} = \frac{\tilde{a} - (1-p)/2}{p}
$$

In the fair case $p = 0.5$ this is $2\tilde{a} - 0.5$, which is what the first `query` returns. The follow-up project treats `noise` as the probability of ignoring the truth and answering with the coin, so $p = 1 - \texttt{noise}$, and rescales with $(\tilde{a} - \texttt{noise}/2) / (1 - \texttt{noise})$.

Local noise is paid per person, so the estimate is poor for a small database and tightens as the number of rows grows. The notebook prints both the private estimate and the true mean at $n = 10, 100, 1000, 10000$. Run those cells more than once; a single draw at $n = 10$ is mostly coin flips.

### The Laplace mechanism (global differential privacy)

If the aggregator is trusted to see the raw rows and to add noise only to the finished query, you can add far less noise. The Laplace mechanism adds noise drawn from $\mathrm{Lap}(0, b)$ with scale

$$
b = \frac{\Delta q}{\varepsilon}
$$

and satisfies $\varepsilon$-differential privacy with $\delta = 0$.

Section 1 uses $\varepsilon = 0.5$:

- Sum, $\Delta = 1$, so $b = 2$. The released value is the true count plus a draw of typical size 2, whatever $n$ is. On 100 rows that is a small relative error. On 10 rows it is not.
- Mean, $\Delta = 1/100$ for 100 rows, so $b = 0.02$.

The noise depends on the sensitivity and on $\varepsilon$. It does not grow with $n$. That is why a global mechanism is usable for statistics, and why the lesson spends so long measuring sensitivity before drawing any noise.

The `laplacian_mechanism` function takes the database, the query, and the sensitivity, and returns `query(db) + noise`. Pass the sensitivity that matches the query. Passing the sum's sensitivity to the mean over-noises it by a factor of $n$.

### The Gaussian mechanism

The same lesson names Gaussian noise as the other standard choice and then implements Laplace. The usual calibration, from Dwork and Roth, is: for a query with L2 sensitivity $\Delta$, and for $\varepsilon \in (0, 1)$, adding noise from $\mathcal{N}(0, \sigma^2)$ with

$$
\sigma \geq \frac{\Delta \sqrt{2 \ln(1.25/\delta)}}{\varepsilon}
$$

gives $(\varepsilon, \delta)$-differential privacy. Gaussian noise needs a nonzero $\delta$. It is the noise used to train neural networks under differential privacy: clip each example's gradient so its sensitivity is bounded, average the clipped gradients, and add Gaussian noise (Abadi et al., below). Nothing in these notebooks implements that training loop. [Opacus](https://opacus.ai/) is the maintained PyTorch library that does.

### PATE

PATE (Private Aggregation of Teacher Ensembles) is how Section 1 connects the database story to learning. Papernot et al. train a model without putting private examples into the model that gets released.

1. Partition the private data among teacher models. Each teacher trains only on its own partition.
2. Take a public, unlabeled dataset. Every teacher labels every public example.
3. For each public example, count the votes for each class, add Laplace noise to the counts, and take the argmax. That is the same mechanism as above. Removing one teacher moves a single count by 1, so the histogram has sensitivity 1. With the notebook's $\varepsilon = 0.1$, the scale on each count is $b = 1/\varepsilon = 10$.
4. Train a student on the public examples with those noisy labels. Publish the student. The student never trains on a private row.

When the teachers already agree, the argmax is decided before the noise is added, and the noisy label carries less information about any one teacher. The **data-dependent epsilon** measures that case. The **data-independent epsilon** is the worst case, in which the teachers disagree and the noise is doing all of the work. The lesson demonstrates the gap by zeroing half of the teacher predictions so that many teachers report class 0, then calling `pate.perform_analysis`.

That function was part of PySyft 0.1/0.2 (`syft.frameworks.torch.differential_privacy`, later `syft.frameworks.torch.dp.pate`). It is not in current PySyft, and the release that still has it does not install on Python 3.12. The call, including `noise_eps`, `delta`, and `moments`, is left in the notebook so you can see what was being measured. The noisy-vote loop just above the import is plain NumPy and does run. It labels 10,000 fake examples from 10 teachers. With noise of scale 10 and only 10 votes, those labels are mostly noise, which is the point of the scale formula.

The closing "section project" downloads MNIST and stops. There is no trained teacher and no trained student in this repository.

## Notebooks

| Notebook | What it covers |
| --- | --- |
| [Section 1 - Differential Privacy.ipynb](Section%201%20-%20Differential%20Privacy.ipynb) | Parallel databases, sensitivity, a differencing attack, randomized response, $(\varepsilon, \delta)$-DP, the Laplace mechanism, and PATE. Read this one. |
| [Section 2 - Federated Learning.ipynb](Section%202%20-%20Federated%20Learning.ipynb) | Virtual workers, `.send` / `.get`, remote arithmetic, and a toy federated training loop on two workers. PySyft 2019. Several exercise cells are empty. |
| [Section 3 - Securing Federated Learning.ipynb](Section%203%20-%20Securing%20Federated%20Learning.ipynb) | A trusted aggregator, additive secret sharing over a prime field, fixed-point encoding, then `.share()` and `.fix_prec()` in PySyft. The encrypt/decrypt exercise is unfinished. |
| [Section 4 - Encrypted Deep Learning.ipynb](Section%204%20-%20Encrypted%20Deep%20Learning.ipynb) | Secret sharing written out in Python (this part runs), encrypted inference via PySyft, and a small Keras CNN on MNIST served with TF Encrypted. |
| [Section 4b - Encrypted Keras Client.ipynb](Section%204b%20-%20Encrypted%20Keras%20Client.ipynb) | Client that queries the servers started in Section 4. |

`short-conv-mnist.h5` is the Keras weight file the Section 4 training cell saved when the course was taken. The Udacity logo in the tree is an unused file from that upload.

Empty cells that say "try this project here" are the original prompts. Where the author solved them, the solution is the next cell. Where the next cells are empty too, the exercise was left open.

## Setup

Verified on Python 3.12, Linux, with the CPU wheels pinned in `requirements.txt`: PyTorch 2.15.0, torchvision 0.29.2, NumPy 2.5.4, Jupyter 1.1.1.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```

Open **Section 1 - Differential Privacy.ipynb** and run it from the top. The sensitivity loop over the sum prints one line per row (5,000 lines) and finishes in a few seconds; the maximum it reports is 1. The first failure you should see is

```text
ModuleNotFoundError: No module named 'syft'
```

at the PATE analysis import. Everything before that is the lesson. After that failure, run the two MNIST cells yourself if you want the dataset: training images are `(60000, 28, 28)`, test images are `(10000, 28, 28)`. The download is cached in `data/`, which is gitignored.

PySyft is not in `requirements.txt`. Installing current `syft` (0.10.x) will not make these notebooks run: `TorchHook`, `VirtualWorker`, `.send`, `.share`, `KerasHook`, and `syft.frameworks` are gone. `syft==0.2.9` is the last release that contains them, and it pins `torch~=1.4.0`, `torchvision~=0.5.0`, and `numpy~=1.18.1`. PyTorch 1.4 has no Python 3.12 wheels. Sections 2–4 were not rewritten against a new library.

## What runs, and what is legacy

Checked by executing the code cells on Python 3.12 with the pins above.

| Piece | Status |
| --- | --- |
| Section 1, through the Laplace mechanism and the NumPy PATE vote | Runs. |
| Section 1, `import pate` and `pate.perform_analysis` | Legacy PySyft. Fails with `ModuleNotFoundError`. |
| Section 1, MNIST download | Runs when those cells are executed on their own. Uses `.data` and `.targets`, and loads the test split separately. |
| Section 2, cells before `import syft` | Run. Plain tensors. |
| Section 2, from `import syft` through federated training | Legacy PySyft. |
| Section 2, the centralized `nn.Linear` fit on four points | Runs if you execute that cell after `import torch as th` and skip the PySyft cells. Loss fell across 20 steps of SGD in a direct run of those cells. |
| Section 3, secret-sharing arithmetic and `encode` / `decode` | Run. `encode(3.5)` is `35000` and `decode(35000)` is `3.5` at the notebook's base and precision. |
| Section 3, `encrypt(encode(5.5))` | `NameError`. The exercise that was supposed to define `encrypt` is empty. |
| Section 3, `.share` / `.fix_prec` / `.float_prec` | Legacy PySyft. |
| Section 4, `encode`, `encrypt`, `add`, `sub`, `imul` | Run. `5.5 + 2.3` decrypts to `7.79999999` (2.3 is not exact in binary, at 8 decimal digits of fixed point) and `5.5 * 3` decrypts to `16.5`. |
| Section 4, from `import syft` through `.share()` and encrypted inference | Legacy PySyft. |
| Section 4, the toy `Net` training cell | Runs on its own. It imports PyTorch itself. On the four-point set with targets `(0, 0, 1, 1)`, 20 steps of SGD finish with the loss near zero. |
| Section 4, Keras training, `model.share`, `model.serve`, and the `!ps` / `!kill` magics | Legacy. Needs TensorFlow plus PySyft's removed TF Encrypted workers (`tf_encrypted` 0.5.x). TensorFlow was not part of the verified install, so those cells were not executed. |
| Section 4b | Legacy client for those workers. |

Two compatibility fixes in Section 1 are worth knowing about if you compare with the 2019 version:

- Current PyTorch rejects arithmetic on bool tensors, including `1 - mask` and subtracting two comparisons. The coin-flip masks and the threshold differencing line are cast to float. The operation is the same.
- `sum_query` and `mean_query` now use the database argument they are given. They previously closed over a global `db` from an earlier cell, so the Laplace demo could noise the wrong column.

The in-notebook notes at the top of Sections 2–4b say the same thing, next to the code that fails.

## Further reading

The notebook's own reading list, plus the papers and libraries that pick up where it stops:

- Cynthia Dwork and Aaron Roth, [The Algorithmic Foundations of Differential Privacy](https://www.cis.upenn.edu/~aaroth/Papers/privacybook.pdf). The definition and the Laplace and Gaussian calibrations above are from here.
- Martin Abadi et al., [Deep Learning with Differential Privacy](https://arxiv.org/abs/1607.00133) (CCS 2016). DP-SGD and the moments accountant.
- Nicolas Papernot et al., [Semi-supervised Knowledge Transfer for Deep Learning from Private Training Data](https://arxiv.org/abs/1610.05755) (PATE, ICLR 2017).
- Nicolas Papernot et al., [Scalable Private Learning with PATE](https://arxiv.org/abs/1802.08908) (ICLR 2018). The tighter data-dependent analysis `perform_analysis` was computing.
- [Opacus](https://opacus.ai/), PyTorch training with DP-SGD. This is the practical replacement for "train a DP model" that the MNIST project was pointing at.
- [OpenDP](https://opendp.org/) and [Google's differential privacy libraries](https://github.com/google/differential-privacy), for statistics rather than for a training loop.
- [TensorFlow Privacy](https://github.com/tensorflow/privacy), the TensorFlow counterpart of Opacus.
- Michael Kearns and Aaron Roth, *The Ethical Algorithm*. The course lists it as the non-textbook next step.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Short version: fixes that keep the differential-privacy notebook honest and runnable are welcome. Please leave the PySyft notebooks as the 2019 lesson rather than porting them in place.

## License

[MIT](LICENSE). Copyright (c) 2019 Nana Aba Turkson.
