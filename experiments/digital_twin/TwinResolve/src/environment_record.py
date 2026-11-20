"""Record the CPU stack used for measured real-data experiments and source counts."""
import json
import platform
from pathlib import Path
import numpy
import pandas
import scipy
import sklearn
import torch

idx=pandas.read_csv('evidence/sensor_index.csv')
rows=idx.assign(available=idx.status.eq('ok')).groupby('site').available.agg(['sum','size']).to_dict('index')
raw=pandas.read_csv('data/sessions.csv.gz',dtype={'uid':str})
out={'python':platform.python_version(),'torch':torch.__version__,'numpy':numpy.__version__,'pandas':pandas.__version__,'scipy':scipy.__version__,'scikit-learn':sklearn.__version__,'sensor_file_attempts':rows,'sessions_prewindow':raw.groupby('site').size().to_dict(),'caltech_identified_users_prewindow':int(raw.loc[raw.site=='caltech','uid'].nunique()),'calibration_n_fit_eligible':len(pandas.read_csv('cache/training_sampler.csv.gz'))}
Path('results/real_environment.json').write_text(json.dumps(out,indent=2))
