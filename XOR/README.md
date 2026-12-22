# OR vs XOR: learning with optimization

Two small NumPy experiments showing the difference between a linearly
separable Boolean function and a non-linearly-separable one.

- `OR.py`: logistic regression (one sigmoid neuron), binary cross-entropy,
  analytical gradient, batch gradient descent.
- `XOR.py`: a 2-8-1 multilayer perceptron, sigmoid activations, binary
  cross-entropy, backpropagation and a finite-difference gradient check.

## Data design

Each Boolean input corner is expanded into a small cloud of continuous points
with Gaussian coordinate noise. Labels remain those of the corresponding
Boolean corner. This is important: sampling uniformly over `[0, 1]^2` and
thresholding each coordinate would make even OR non-linearly separable as a
continuous region. The clustered design preserves the intended Boolean
classification problem while making 2D plots informative.

## Run

```bash
python -m pip install -r requirements.txt
python OR.py
python XOR.py
```

Figures are saved under `outputs/OR/` and `outputs/XOR/`.
