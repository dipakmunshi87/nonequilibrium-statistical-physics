# Contributing

Thanks for your interest in `neqbayes`.

## Development setup

```bash
git clone https://github.com/dipakmunshi87/nonequilibrium-statistical-physics
cd nonequilibrium-statistical-physics
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pre-commit install
```

## Before a pull request

- `pytest` passes (add a test for new behaviour).
- `pytest --doctest-modules src/neqbayes` passes.
- `ruff check src tests` and `ruff format src tests` are clean.
- `mypy` is clean.
- Public functions have type hints and a short docstring.

## Design principle

Every physical result should be **cross-checked against an exact reference**
(dense Fokker–Planck, an analytic free energy, a finite-difference score, or a
known equilibrium limit) in the test-suite — not just asserted. This is a
companion to a set of notes, so clarity of the physics comes first.

## License

By contributing you agree that your contributions are licensed under the
GPL-3.0-or-later, the licence of this project.
