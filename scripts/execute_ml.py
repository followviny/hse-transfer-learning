"""Execute ML.ipynb with saved training results; do not regenerate its text."""
from pathlib import Path
import os
import sys
import json
import nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter

ROOT = Path(__file__).resolve().parents[1]
os.environ['MPLCONFIGDIR'] = str(ROOT/'tmp/mpl')
os.environ['JUPYTER_RUNTIME_DIR'] = str(ROOT/'tmp/jupyter_runtime')
os.environ['IPYTHONDIR'] = str(ROOT/'tmp/ipython')
kernel_root = ROOT/'tmp/jupyter'
kernel_dir = kernel_root/'kernels/hse-project'
kernel_dir.mkdir(parents=True, exist_ok=True)
(kernel_dir/'kernel.json').write_text(json.dumps({
    'argv':[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],
    'display_name':'Python 3.12 (hse project)','language':'python'}))
os.environ['JUPYTER_PATH'] = str(kernel_root)
notebook = nbformat.read(ROOT/'ML.ipynb', as_version=4)
NotebookClient(notebook, timeout=600, kernel_name='hse-project',
               resources={'metadata':{'path':str(ROOT)}}).execute()
nbformat.validate(notebook)
nbformat.write(notebook, ROOT/'ML.ipynb')
html,_=HTMLExporter(template_name='lab').from_notebook_node(notebook)
(ROOT/'tmp/ML.html').write_text(html)
print(f'Executed {sum(c.cell_type == "code" for c in notebook.cells)} cells without errors')
