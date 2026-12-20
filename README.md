# IITP-starlab

### Troubleshooting SMIRK imports

If the setup cell raises `ModuleNotFoundError: No module named smirk.src`, check which SMIRK installation the notebook kernel sees with `import smirk; print(list(smirk.__path__))`. The notebook expects `smirk/src/smirk_encoder.py`, while the bundled [encoder](baselines/smirk/smirk_encoder.py) sits directly under `smirk/`. Use a SMIRK checkout that exposes the expected `smirk.src` package before running the cell.
