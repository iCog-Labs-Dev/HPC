# hopfield_jax

Unified JAX implementation of three landmark associative memory papers — **Hopfield (1982)**, **Hopfield (1984)**, and **Krotov & Hopfield (2016)** — behind a single `AssociativeMemory` protocol and a shared, paired-input comparison harness.

## Setup

```sh
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev,hopfield]'
pytest hopfield_jax -m "not slow"