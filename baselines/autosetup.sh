#!/usr/bin/env bash
set -e

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
pip install -r requirements.txt

(cd smirk/chumpy && pip install -e .) # for chumpy
pip install --upgrade setuptools wheel
pip install "git+https://github.com/facebookresearch/pytorch3d.git@stable" --no-build-isolation
