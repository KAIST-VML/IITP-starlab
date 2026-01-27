apt-get update && apt-get install -y libgl1
conda install -c conda-forge cupy cuda-version=12.1
pip install -r anymate_requirements.txt