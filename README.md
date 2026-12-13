<div  align="center">

# IIRNet
Direct design of biquad filter cascades with deep learning by sampling random polynomials.

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/csteinmetz1/IIRNet/blob/main/demos/demo.ipynb)
[![arXiv](https://img.shields.io/badge/arXiv-2110.03691-b31b1b.svg)](https://arxiv.org/abs/2110.03691)

<a href="https://www.youtube.com/watch?v=B_fRxHZMJ9k" target="_blank"><img width="650px" src="docs/assets/thumbnail.png"></a>

Click here to watch the paper video explanation.


</div>


## Citation

If you use any of our code in your work please consider citing us.

```
  @inproceedings{colonel2021iirnet,
    title={Direct design of biquad filter cascades with deep learning by sampling random polynomials},
    author={Colonel, Joseph and Steinmetz, Christian J. and Michelen, Marcus and Reiss, Joshua D.},
    booktitle={ICASSP},
    year={2022}}
```

## Usage

```bash
git clone https://github.com/csteinmetz1/IIRNet.git
cd IIRNet
pip install -e .
```

### Filter design 

Start designing filters with just a few lines of code. 
In this example ([`demos/basic.py`](demos/basic.py) ) we create a 32nd order IIR filter 
to match an arbitrary response that we define over a few points. 
Internally, this specification will be interpolated to 512 points. 


<div align="center">
<img width="450px" src="docs/assets/iirnet-vertical-layers.svg">
</div>

```Python
import torch
import numpy as np
import scipy.signal
import matplotlib.pyplot as plt
from iirnet.designer import Designer

# first load IIRNet with pre-trained weights
designer = Designer()

n = 32  # Desired filter order (4, 8, 16, 32, 64)
m = [0, -3, 0, 12, 0, -6, 0]  # Magnitude response specification
mode = "linear"  # interpolation mode for specification
output = "sos"  # Output type ("sos", or "ba")

# now call the designer with parameters
sos = designer(n, m, mode=mode, output=output)

# measure and plot the response
w, h = scipy.signal.sosfreqz(sos.numpy(), fs=2)

# interpolate the target for plotting
m_int = torch.tensor(m).view(1, 1, -1).float()
m_int = torch.nn.functional.interpolate(m_int, 512, mode=mode)

fig, ax = plt.subplots(figsize=(6, 3))
plt.plot(w, 20 * np.log10(np.abs(h)), label="Estimation")
plt.plot(w, m_int.view(-1), label="Specification")
# .... more plotting ....
```

<img src="docs/assets/demo.svg">

See [`demos/basic.py`](demos/basic.py) for the full script.

### Training

We provide a set of shell scripts that will launch training jobs 
that reproduce the experiments from the paper in `configs/`.
These should be launched from the top level after installing. 

```Bash
./configs/train_hidden_dim.sh
./configs/filter_method.sh
./configs/filter_order.sh
```

### Evaluation
Running the evaluation will require both the pre-trained models (or models you trained yourself)
along with the HRTF and Guitar cabinet datasets. 
These datasets can be downloaded as follows:

First, change to the data directory and then run the download script.
```
cd data
./dl.sh
```

Note, you may need to install 7z if you don't already have it. 
```brew install p7zip``` on macOS

Next download the pre-trained checkpoints if you haven't already.

```
mkdir logs
cd logs 
wget https://zenodo.org/record/5550275/files/filter_method.zip
wget https://zenodo.org/record/5550275/files/filter_order.zip
wget https://zenodo.org/record/5550275/files/hidden_dim.zip

unzip filter_method.zip
unzip filter_order.zip
unzip hidden_dim.zip

rm filter_method.zip
rm filter_order.zip
rm hidden_dim.zip
```

Now you can run the evaluation on checkpoints from the three different experiments as follows.

```
python eval.py logs/filter_method --yw --sgd --guitar_cab --hrtf --filter_order 16
python eval.py logs/hidden_dim --yw --sgd --guitar_cab --hrtf --filter_order 16
```

For the filter order experiment we need to run the eval script across all models for every order.
```
python eval.py logs/filter_order --guitar_cab --hrtf --filter_order 4
python eval.py logs/filter_order --guitar_cab --hrtf --filter_order 8
python eval.py logs/filter_order --guitar_cab --hrtf --filter_order 16
python eval.py logs/filter_order --guitar_cab --hrtf --filter_order 32
python eval.py logs/filter_order --guitar_cab --hrtf --filter_order 64
```

Note: Requires PyTorch >=1.8

## Filter methods 

| ID  | Sampling method        | Name                  | 
| --- | ---------------------- | --------------------- |
| (A) | Normal coefficients    |  `normal_poly`        |
| (B) | Normal biquads         |  `normal_biquad`      |
| (C) | Uniform disk           |  `uniform_disk`       |
| (D) | Uniform magnitude disk |  `uniform_mag_disk`   |
| (E) | Characteristic         |  `char_poly`          |
| (F) | Uniform parametric     |  `uniform_parametric` |


## IIRNet Reproduction

Reproduced a simplified IIRNet using on-the-fly generation of 10th-order IIR filters from families C and D, constraining pole and zero magnitudes to 0.9.

Trained a small MLP with 3 hidden layers of 32 neurons over 30 epochs, using 512-point magnitude responses as inputs.

Evaluated the model against Modified Yule–Walker (MYW) on 2,000 unseen filters (1,000 per family).

### Results

**Family C**
- MLP: 1.269 dB pooled RMSE, 1.041 dB median RMSE
- MYW: 2.227 dB pooled RMSE, 0.229 dB median RMSE

**Family D**
- MLP: 1.908 dB pooled RMSE, 1.533 dB median RMSE
- MYW: 4.717 dB pooled RMSE, 0.398 dB median RMSE

The MLP achieved lower overall RMSE and more consistent predictions, while MYW achieved lower median error but performed worse on difficult examples. Both methods produced stable filters across all test cases.

Training, evaluation, and comparison scripts are included in the repository.
## Final Project: Learned Initialization for IIR Filter Design

The final project extends the previous IIRNet experiments
to investigate the accuracy, computational efficiency,
and convergence benefits of learned initialization.

### Extensions

- Expanded training and evaluation to filter families A-D.
- Introduced validation-based early stopping.
- Compared five MLP architectures across width and depth.
- Constructed a FLOPs-MSE Pareto frontier.
- Implemented adaptive Adam refinement with a maximum
  of 4000 gradient steps.
- Evaluated 1000 independent test filters per family,
  for a total of 4000 targets.

### Final Results

Pooled magnitude-response RMSE (dB):

| Family | Plain MLP | MYW | Random + GD | MLP + GD |
|--------|-----------|-----|-------------|----------|
| A | 3.7459 | 3.4469 | 2.7137 | 2.2849 |
| B | 2.1535 | 3.7264 | 1.0212 | 0.6790 |
| C | 1.5009 | 5.5548 | 0.4787 | 0.1007 |
| D | 1.0053 | 2.4335 | 0.3638 | 0.0749 |
| Overall | 2.342 | 3.954 | 1.481 | 1.193 |

The hybrid MLP-initialized refinement method:

- Achieved the lowest pooled RMSE across all four families.
- Reduced overall pooled RMSE by 69.8% relative to MYW.
- Reduced overall pooled RMSE by 19.4% relative to
  randomly initialized gradient refinement.
- Outperformed MYW on 3791 of 4000 test targets (94.8%).
- Reduced median optimization steps by approximately 68-72%.
- Achieved a 3.61x refinement-only runtime speedup
  over random initialization.

These results demonstrate that learned initialization
improves both convergence speed and final approximation
accuracy under the evaluated optimization budget and
stopping criterion.

### Architecture Efficiency

The 3x64 MLP achieved the lowest validation MSE.
The 1x32 architecture required approximately 60% fewer
FLOPs with only a 5.9% increase in validation RMSE.

### Figures

![Architecture Pareto Frontier](results/final/sweep/pareto.png)

![Refinement Convergence](results/final/refinement/test1000/convergence.png)

![Final Accuracy](results/final/refinement/test1000/figures/accuracy_comparison.png)

![Optimization Steps](results/final/refinement/test1000/figures/optimization_steps.png)

![Representative Frequency Responses](results/final/refinement/test1000/figures/frequency_responses.png)

### Reproduce Final Benchmark

Run from the repository root with the project environment
activated:

```bash
python -u -m experiments.benchmark_abcd \
  --checkpoint results/final/sweep/final_abcd_3x64/best.ckpt \
  --filters results/final/test/abcd_3x64/filters.npz \
  --device cuda \
  --limit 1000 \
  --batch-size 64 \
  --output results/final/refinement/test1000
```

Regenerate the final plots after completing the benchmark:

```bash
python -u -m experiments.plot_final
```

### Limitations

- Architecture comparisons use a finite 80-epoch ceiling.
- Optimization stopping does not guarantee global optimality.
- Runtime comparisons exclude model training and initialization.
- Family A remains more challenging than the other families
  under the evaluated model and refinement configuration.

