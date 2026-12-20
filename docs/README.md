# How to build the docs using ReadTheDocs

## Step 0: Install the requirements
```shell
➜ conda create -n docs python=3.10
➜ conda activate docs
➜ pip install -r docs/requirements.txt
```

## Step 1: Build the docs locally

```shell
python -m sphinx -b html docs/source docs/build/html
rm -rf docs/build
```Stay in the repository root for the local build. Published documentation is built by Read the Docs; see `docs/source/notes/contributing.rst` for the GitHub checks and publication verification.
