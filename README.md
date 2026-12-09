# Unitary Reconstruction of Distant CX Gates

This repository contains an implementation of unitary reconstruction methods applied to distant controlled-NOT (CX) operations on noisy quantum hardware. A complete description of the methods and experiments can be found in the paper:

**Reece Robertson, Josey Stevens, Adrian Romer, Christiane P. Koch, and Sebastian Deffner, “Unitary Reconstruction of Distant CXs.”**  
[arXiv:2612.13501 [quant-ph]](https://arxiv.org/abs/2612.13501)

## Table of Contents

- [Introduction](#introduction)
- [Repository Structure](#repository-structure)
- [Usage](#usage)
- [License](#license)

## Introduction

On geometrically constrained quantum processors, qubits that are not directly connected cannot interact with a single physical two-qubit gate. A distant CX operation can instead be implemented by routing the control and target states through a sequence of SWAP operations until they are adjacent. The additional operations can reduce the fidelity of the resulting gate.

This project studies how the unitary part of a noisy distant CX operation changes with the physical distance between its control and target qubits. It implements two reconstruction methods: **Orthogonal Basis Reconstruction (OBR)** and **Procrustes tomography reconstruction**. The reconstructed operations are compared with ideal CX gates using average fidelity.

The experiments described in the paper use two IBM Heron r2 superconducting devices (Fez and Kingston), as well as noisy simulator data. The paper also examines whether local corrections can reduce the reconstructed gate error.

## Repository Structure

The repository is organized as follows:

```text
UnitaryReconstruction/
├── UnitaryMatrices\_Mat/          # Unitary-matrix data
├── archive/                       # Archived files
├── data/                          # Experimental or processed data
├── paperCircuits/                 # Circuits associated with the paper
├── .gitignore
├── LICENSE
├── README.md
├── calibrations.ipynb             # Calibration-related analysis
├── experiment-athens.ipynb        # Athens simulator experiments
├── experiment-fez.ipynb            # Fez experiments
├── experiment-kingston.ipynb       # Kingston experiments
└── src.py                          # Source code for reconstruction and analysis
```

The notebooks organize the experiments by device or simulator. The `src.py` file contains shared source code, while `data/` and `UnitaryMatrices_Mat/` contain files used by the analyses. `paperCircuits/` contains circuits associated with the paper.

## Usage

The experiments and analysis are presented in Jupyter notebooks. To explore them, open the relevant notebook in Jupyter and run its cells in order. The repository includes separate notebooks for calibration analysis and the Athens, Fez, and Kingston experiments.

The `src.py` file provides shared implementation code used by the project. The notebooks may depend on local data and matrix files in the repository, so keep the repository’s directory structure intact when running them.

The paper describes the reconstruction methods, circuit design, hardware experiments, and fidelity analysis in detail: [arXiv:2612.13501 [quant-ph]](https://arxiv.org/abs/2612.13501).

## License

This project is licensed under the MIT License.
