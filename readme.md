# Randomized Dendritic Neuron Model Preserving Biologically Inspired Dendritic Gating for Efficient Medical Diagnostics

## Authors

| Name | Affiliation | ORCID |
|---|---|---|
| Michael Angello Qadosy Riyadi | Department of Information Technology, Telkom University, Surabaya Campus, Surabaya, Indonesia | [0009-0003-0853-0989](https://orcid.org/0009-0003-0853-0989) |
| Adinda Mariasti Dewi | Department of Information Technology, Telkom University, Surabaya Campus, Surabaya, Indonesia | [0009-0008-1157-0478](https://orcid.org/0009-0008-1157-0478) |

---

## Abstract

This study introduces the Randomized Dendritic Neuron Model (R-DNM), a novel neuromorphic classifier that preserves the biologically inspired multiplicative gating mechanism of the dendritic layer while achieving substantial gains in computational efficiency. R-DNM fixes all hidden-layer parameters — including synaptic, linear branch, and dendritic gating layers — through random initialization, training only the output weight matrix analytically via closed-form ridge regression. This design eliminates iterative backpropagation and reduces training to a single matrix computation step. Experiments conducted on three benchmark medical datasets — the Pima Indians Diabetes Database, the Breast Cancer Wisconsin (Diagnostic) dataset, and the Cardiovascular Disease dataset — demonstrate that R-DNM delivers competitive predictive performance while achieving training and inference speeds orders of magnitude faster than conventional gradient-based models, with significantly lower memory consumption, positioning it as a practical solution for resource-constrained clinical environments.

**Keywords:** Dendritic Neuron Model, Randomized Neural Network, Extreme Learning Machine, Biologically Inspired Computing, Medical Diagnostics, Ridge Regression, Neuromorphic Architecture

---

## 1. Background and Motivation

The Dendritic Neuron Model (DNM) is a neuromorphic architecture inspired by the computational properties of biological dendrites, incorporating a synaptic aggregation layer, a linear branch propagation layer, a non-linear activation layer, and a multiplicative gating layer that selectively modulates hidden representations. While this architecture captures complex non-linear interactions with high biological fidelity, its reliance on end-to-end backpropagation introduces substantial computational and memory costs that limit its applicability in resource-constrained settings, particularly in clinical environments where rapid inference and low hardware overhead are essential.

Randomized neural network approaches — most notably Extreme Learning Machines (ELM) — have demonstrated that fixing hidden-layer parameters through random initialization and solving only the output layer analytically can achieve competitive generalization performance at a fraction of the computational cost of iteratively trained networks. However, classical randomized approaches do not incorporate the structured neuromorphic processing pipeline of the DNM, foregoing the representational advantages conferred by dendritic multiplicative gating.

This work bridges these two paradigms by proposing R-DNM: a model that fully preserves the neuromorphic non-linearities of the DNM architecture while adopting a randomization strategy for the hidden layers, enabling closed-form output optimization and dramatically accelerating training and inference.

---

## 2. Research Objectives and Contributions

The principal objectives and contributions of this work are:

1. Proposal of the Randomized Dendritic Neuron Model (R-DNM), which preserves biologically inspired dendritic multiplicative gating while fixing all hidden-layer parameters through random initialization, thereby eliminating iterative backpropagation.
2. Derivation and implementation of a closed-form ridge regression solution for the output weight matrix, reducing training complexity to $\mathcal{O}(N n_{\text{hidden}}^2 + n_{\text{hidden}}^3)$.
3. Systematic evaluation of R-DNM across multiple activation function combinations and three benchmark medical datasets, with comparison against DNM, Multi-Output Dendritic Neuron Model (MODN), Random Forest, Support Vector Machine, Multilayer Perceptron, and recent state-of-the-art methods.
4. Statistical validation of performance and computational efficiency differences using paired t-tests with effect size analysis (Cohen's d).

---

## 3. Model Architecture

### 3.1 Dendritic Neuron Model (DNM)

The DNM processes an input batch $X \in \mathbb{R}^{b \times n_{\text{input}}}$ through four sequential computational stages:

**Synaptic Layer:** Linear projection of input features.

$$S = X W_{\text{syn}} + b_{\text{syn}}$$

**Linear Branch Layer:** A second linear transformation of the synaptic output.

$$L = S W_{\text{lin}} + b_{\text{lin}}$$

**Activation Layer:** Element-wise non-linear activation producing the pre-gating hidden representation.

$$H' = f_{\text{activation}}(L)$$

**Dendritic Gating Layer:** Computation of a gating signal and multiplicative modulation of the hidden representation.

$$Z = H' W_{\text{dend}} + b_{\text{dend}}$$

$$D = f_{\text{dendrite}}(Z), \quad H = H' \odot D$$

where $\odot$ denotes the Hadamard (element-wise) product and $f_{\text{dendrite}}(\cdot)$ is the gating activation function (sigmoid by default).

**Soma (Output) Layer:** Mapping of the gated hidden representation to class probabilities via a learned output weight matrix $\beta$.

$$\text{Logits} = H\beta, \quad P_j = \frac{\exp(\text{Logits}_j)}{\sum_{k=1}^{n_{\text{classes}}} \exp(\text{Logits}_k)}$$

### 3.2 Proposed Method: Randomized Dendritic Neuron Model (R-DNM)

R-DNM retains the complete forward-pass architecture of DNM from the synaptic layer through the dendritic gating layer. The fundamental innovation is that all parameters within these layers — $W_{\text{syn}}, b_{\text{syn}}, W_{\text{lin}}, b_{\text{lin}}, W_{\text{dend}}, b_{\text{dend}}$ — are randomly initialized from a standard Gaussian distribution $\mathcal{N}(0, 0.01)$ and remain **fixed** throughout training. Only the output weight matrix $\beta$ is optimized, analytically, by minimizing a regularized least-squares objective:

$$\mathcal{J}(\beta) = \|H_{\text{train}}\beta - Y\|_F^2 + \lambda\|\beta\|_F^2$$

Setting the partial derivative to zero and solving yields the closed-form ridge regression solution:

$$\beta^* = (H_{\text{train}}^\top H_{\text{train}} + \lambda I)^{-1} H_{\text{train}}^\top Y$$

This eliminates the need for iterative backpropagation and gradient storage entirely. The training hidden matrix $H_{\text{train}}$ is computed in a single forward pass without gradient tracking, and $\beta^*$ is obtained through a single matrix inversion. The resulting training complexity is $\mathcal{O}(N n_{\text{hidden}}^2 + n_{\text{hidden}}^3)$, substantially lower than that of gradient-based optimization as dataset size $N$ grows.

In addition, the large-scale random projection of hidden parameters provides an implicit ensemble effect that enhances robustness to noise and reduces overfitting on small-to-medium datasets.

---

## 4. Experimental Setup

Three neuromorphic models — DNM, Multi-Output Dendritic Neuron Model (MODN), and R-DNM — were evaluated alongside three established baseline classifiers: Random Forest (RF), Support Vector Machine (SVM), and Multilayer Perceptron (MLP). All experiments used 10-fold cross-validation with features normalized by StandardScaler fitted exclusively on the training fold to prevent data leakage. Nine activation function combinations (sigmoid, tanh, ReLU at both the input and dendritic gating layers) were tested for all dendritic models.

Experiments were executed on a Windows 11 Home 64-bit system with an AMD Ryzen 5 6600H processor (~3.3 GHz, 12 cores), 16 GB RAM, and 8,290 MB total graphics memory. Performance was assessed using accuracy, precision, recall, F1-score, and log-loss; computational efficiency was measured through training and inference time and total memory consumption.

**Datasets:**

| Dataset | Samples | Classes | Task |
|---|---|---|---|
| Pima Indians Diabetes Database (PIDD) | 768 | 2 | Binary, moderately imbalanced |
| Breast Cancer Wisconsin (Diagnostic) | 569 | 2 | Binary, high feature separability |
| Cardiovascular Disease | ~70,000 | 2 | Binary, near 50:50 class ratio |

---

## 5. Results

### 5.1 Pima Indians Diabetes Database

R-DNM outperforms both DNM and MODN across nearly all activation configurations in terms of accuracy and F1-score. The optimal configuration — ReLU at the input layer and tanh at the dendritic gating layer (relu–tanh) — achieves an accuracy of 0.7552 ± 0.0362 and F1-score of 0.7529 ± 0.0343, compared to 0.7214 ± 0.0484 for DNM and MODN under the same configuration. Computational gains are substantial: R-DNM requires only 0.0020–0.0024 seconds for training and inference with 0.0009 MB memory, versus 0.4301–0.6597 seconds and 0.0063–0.0080 MB for DNM and MODN. Statistical testing confirms these differences are significant (F1-score: $t = -3.7695$, $p = 0.0014$, Cohen's $d = 1.6860$; computation time: $p < 0.0001$, $d = 37.68$–$49.51$).

### 5.2 Breast Cancer Wisconsin (Diagnostic)

On this highly separable dataset, DNM and MODN achieve stronger classification performance (accuracy up to 0.9719 under sigmoid–sigmoid), while R-DNM attains 0.9333 ± 0.0406 under its optimal relu–tanh configuration. Critically, R-DNM demonstrates marked stability advantages in activation settings prone to gradient instability: under relu–relu, DNM and MODN collapse to an accuracy of 0.5553 due to dead ReLU and exploding gradients, while R-DNM maintains 0.9333. Differences in F1-score between R-DNM and gradient-based models are not statistically significant ($p = 0.1231$, $d = 0.7240$), whereas computation time differences remain highly significant ($p < 0.0001$, $d = 12.18$–$17.31$).

### 5.3 Cardiovascular Disease

On this large-scale dataset (~70,000 samples), R-DNM requires 1.8955–2.0362 seconds for training and inference, compared to 7.6023–9.0608 seconds for DNM and MODN. While gradient-based models achieve higher accuracy in stable activation settings (e.g., sigmoid–sigmoid: 0.7288 versus R-DNM's 0.6919), R-DNM reverses this trend in relu-based configurations where DNM and MODN suffer from gradient instability (relu–relu: DNM accuracy 0.6333, R-DNM accuracy 0.7081).

### 5.4 Comparison with Baseline Classifiers and State-of-the-Art Methods

**Table: Comparison of Best R-DNM Configuration (ReLU–tanh) with Baseline Classifiers**

| Dataset | Method | Accuracy | F1-Score | Training Time (s) | Memory (MB) |
|---|---|---|---|---|---|
| Pima Indians Diabetes | R-DNM | 0.7552 ± 0.0362 | 0.7529 ± 0.0343 | 0.0022 ± 0.0006 | 0.0009 |
| | Random Forest | 0.7694 ± 0.0453 | 0.7649 ± 0.0470 | 4.0143 ± 0.4170 | 0.2591 |
| | SVM | 0.7617 ± 0.0296 | 0.7542 ± 0.0282 | 0.1214 ± 0.0111 | 0.0368 |
| | MLP | 0.7525 ± 0.0435 | 0.7495 ± 0.0444 | 5.0091 ± 0.3672 | 0.0593 |
| Breast Cancer Wisconsin | R-DNM | 0.9333 ± 0.0406 | 0.9325 ± 0.0415 | 0.0023 ± 0.0010 | 0.0009 |
| | SVM | 0.9754 ± 0.0195 | 0.9754 ± 0.0195 | 0.0548 ± 0.0079 | 0.0330 |
| | MLP | 0.9754 ± 0.0195 | 0.9752 ± 0.0199 | 1.4114 ± 0.1809 | 0.0691 |
| Cardiovascular Disease | R-DNM | 0.7081 ± 0.0072 | 0.7080 ± 0.0072 | 1.9344 ± 0.2140 | 0.0015 |
| | SVM | 0.7276 ± 0.0052 | 0.7273 ± 0.0052 | 1512.9478 ± 251.99 | 4.8254 |
| | MLP | 0.7341 ± 0.0046 | 0.7339 ± 0.0047 | 43.9314 ± 6.8151 | 0.0354 |

Against recent state-of-the-art methods, R-DNM achieves competitive results: on PIDD, its accuracy of 0.7552 and F1-score of 0.7529 approach ensemble-based approaches (accuracy 0.7710, F1-score 0.6900); on Breast Cancer Wisconsin, it attains 0.9333 compared to 0.9594 for an optimized Biogeography-Based Optimization dendritic model; and on Cardiovascular Disease, it reaches 0.7081 compared to 0.7552 for an attention-enhanced Feature Decomposition Deep Learning model — all while requiring training times two to three orders of magnitude lower.

---

## 6. Discussion

The results reveal a clear performance-efficiency trade-off modulated by dataset characteristics. On smaller or moderately imbalanced datasets (PIDD), R-DNM matches or exceeds conventional baselines and recent ensemble methods, benefiting from the implicit ensemble effect of large-scale random hidden representations and the robustness conferred by dendritic multiplicative gating. On datasets with high feature separability (Breast Cancer Wisconsin) or large-scale balanced distributions (Cardiovascular Disease), end-to-end gradient-based optimization tends to yield marginally superior discrimination; however, R-DNM consistently provides orders-of-magnitude improvements in computational speed and memory efficiency, and demonstrates greater resilience to gradient instabilities in ReLU-based configurations.

Current limitations include modestly reduced accuracy on highly separable or large-scale balanced datasets, limited systematic exploration of activation function combinations and ridge regularization hyperparameters, and the absence of validation on real-world clinical cohorts. Future work should explore hybrid training strategies combining randomization with selective fine-tuning of hidden parameters, extension to multi-modal clinical data, external validation on prospective patient cohorts, and hardware implementation on neuromorphic platforms to further advance scalability and energy efficiency in digital health applications.

---

## 7. Conclusion

This study introduces R-DNM, a randomized variant of the Dendritic Neuron Model that preserves biologically inspired dendritic multiplicative gating while fixing all hidden-layer parameters through random initialization and training only the output weights analytically via ridge regression. Evaluated across three benchmark medical datasets, R-DNM delivers competitive predictive performance — often approaching recent state-of-the-art ensemble and deep learning methods — with training and inference speeds substantially faster and memory requirements significantly lower than those of gradient-based models. These characteristics position R-DNM as a practical and scalable solution for early detection of non-communicable diseases in resource-constrained clinical environments.

---

## BibTeX — Repository

```bibtex
@misc{riyadi2026rdnmrepo,
  author       = {Michael Angello Qadosy Riyadi and
                  Adinda Mariasti Dewi},
  title        = {Randomized Dendritic Neuron Model Preserving Biologically
                  Inspired Dendritic Gating for Efficient Medical Diagnostics},
  year         = {2026},
  publisher    = {GitHub},
  howpublished = {\url{https://github.com/nnichaelangello/randomized-dendritic-neuron-model-medical-diagnostics-ITEGAMJETIA-3295}}
}
```

## BibTeX — Journal Article

```bibtex
@article{riyadi2026randomized,
  author    = {Michael Angello Qadosy Riyadi and
               Adinda Mariasti Dewi},
  title     = {Randomized Dendritic Neuron Model Preserving Biologically
               Inspired Dendritic Gating for Efficient Medical Diagnostics},
  journal   = {ITEGAM Journal of Engineering and Technology Innovation
               in Amazonia (ITEGAM-JETIA)},
  volume    = {12},
  number    = {57},
  pages     = {1148--1161},
  year      = {2026},
  month     = {January/February},
  doi       = {10.5935/jetia.v12i57.3295},
  url       = {https://doi.org/10.5935/jetia.v12i57.3295}
}
```
