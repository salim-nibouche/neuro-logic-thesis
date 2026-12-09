# neuro-logic-thesis

[![DOI](https://zenodo.org)](https://doi.org/10.5281/zenodo.23878081)

This repository contains the code, data, training pipeles, and experimental results, developed during my PhD thesis at **[MICS Laboratory](https://mics.centralesupelec.fr/)**, **[CentraleSupélec](https://centralesupelec.fr)**, **[Université Paris-Saclay](https://universite-paris-saclay.fr)**.

## 🎓 Academic Context
* **PhD Title:** "E-Logic and Semantic Categories, a Novel Framework for Expressive Reasoning – Application to Neuro-Symbolic AI and Ontology Alignment"
* **Author:** Salim Nibouche
* **PhD Director:** Céline Hudelot (CentraleSupélec, MICS)
* **PhD Co-Supervisor:** Marc Aiguier (CentraleSupélec, MICS)
* **Doctoral School:** École doctorale n ◦ 573, interfaces : matériaux, systèmes, usages (INTERFACES)
* **PhD Specialization:** Computer Science
* **NNT** : 2026UPAST220
* **Laboratory:** [MICS (Mathématiques et Informatique pour la Complexité et les Systèmes)](https://mics.centralesupelec.fr/)
* **Institution:** [CentraleSupélec](https://centralesupelec.fr) — [Université Paris-Saclay](https://universite-paris-saclay.fr)
* **Defense Date:** 9 December 2026

<p align="center">
  <img src="logos/logo_usp_INTERFACES.png" alt="Université Paris-Saclay" height="65" />
  &nbsp;&nbsp;&nbsp;&nbsp;
  <img src="logos/Logo_CentraleSupélec.svg" alt="CentraleSupélec" height="65" />
  &nbsp;&nbsp;&nbsp;&nbsp;
  <img src="logos/mics.png" alt="MICS Lab" height="65" />
</p>

---

## 📖 Abstract
> Research in the field of artificial intelligence is very active in combining logic and learning. However, we find that current logic semantics lack in expressivity regarding quantifications. In this thesis, we propose an expressive logical framework, allowing to reason in neuro-symbolic contexts, with a framework for knowledge representation. The contributions are organized in three parts.
>
> We define E-logics, expressive categorical typed logics, interpreted into a structure called semantic category. A novel framework of retraction formalizes operations that bind variables, generalizing quantifications, with an added support for conditionality. Quantification is interpreted by the notion of estimation, generalizing fuzzy integrals.
>
> Furthermore, we propose neuro-logics, specializations of E-logics, allowing the interpretation/modelling of AI models, with a framework of semantic optimization generalizing the algorithm of gradient descent. Using conditional quantification, we construct semantic units as neural building blocks for interpretable architectures.
>
> Finally, we propose EDL, expressive description E-logics. We model subsumption using conditional quantification. We construct semantic neighbourhoods as entity embeddings encoding conceptual information; defining a semantic similarity model by double subsumption. We conduct experiments, on semantic neighbourhood similarity as an ontology alignment model, trained in a novel supervised learning pipeline.

---

## 📂 Repository Structure
```text
├── src/                # Source code
├── data/               # Datasets or scripts to download/preprocess data
├── experiments/        # Jupyter notebooks for running the experiments
├── models/             # Trained models and their history, checkpoints, and evaluations
├── temp/             
├── logos/             
├── conda.env312.yml    # Python dependencies
└── README.md
└── CITATION.cff
└── LICENSE
└── THIRD_PARTY_LICENSES.md
```

---

## 📋 Prerequisites
- **Operating System:** Linux (Ubuntu/Debian recommended) or Windows with [WSL 2](https://learn.microsoft.com/en-us/windows/wsl/) enabled.
- **Package Manager:** [Conda](https://docs.conda.io/en/latest/) (Miniconda or Anaconda).
- **Repository Manager:** [Git](https://git-scm.com).

---

## ⚙️ Installation

1. **Clone the repository and enter the folder:**
```bash
git clone git@github.com:salim-nibouche/neuro-logic-thesis.git
cd neuro-logic-thesis
```

2. **Create and activate the Conda environment:**
```bash
conda env create --file conda.env312.yml -n neuro
conda activate neuro
```

3. **Fix package errors and download required datasets:**
```bash
sed -e "s/: typing\.Dict\[str, httpcore\.SyncHTTPTransport\]//g" -i $CONDA_PREFIX/lib/python3.12/site-packages/googletrans/client.py
python -m spacy download en_core_web_md
python -m wn download oewn:2023
```

---

## 📝 Citation

If you use this software in your work, please cite it using the **"Cite this repository"** button in the right sidebar of this GitHub page, or use the Zenodo Concept DOI below:

> Nibouche, Salim. *salim-nibouche/neuro-logic-thesis*. DOI: https://doi.org/10.5281/zenodo.23878081. URL: https://github.com/salim-nibouche/neuro-logic-thesis.

*Note: For academic papers requiring strict reproducibility, please visit the Zenodo link above and cite the specific **Version DOI** corresponding to the release you used.*

---

## ⚖️ License
This project is licensed under the MIT License. See `LICENSE` for more information.

Portions of the code are adapted from third-party open-source projects. See [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) for full copyright notices and license texts.
