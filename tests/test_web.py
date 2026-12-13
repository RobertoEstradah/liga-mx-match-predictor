"""El demo calcula en JavaScript: debe dar lo mismo que pipeline/modelo.py."""
import json
import subprocess
from pathlib import Path

import numpy as np

from modelo import Modelo

WEB = Path(__file__).resolve().parents[1] / "web"


def test_js_igual_a_python(tmp_path):
    m = {"ventaja_local": 0.23, "rho": -0.06, "equipos": [
        {"nombre": "A", "ataque": 0.15, "defensa": 0.05}, {"nombre": "B", "ataque": -0.1, "defensa": 0.2}]}
    js = (f"const {{marcadores, resultado}} = require({json.dumps(str(WEB / 'app.js'))});"
          f"console.log(JSON.stringify(resultado(marcadores({json.dumps(m)}, 'A', 'B').p)))")
    salida = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
    py = Modelo(["A", "B"], np.array([0.15, -0.1]), np.array([0.05, 0.2]), 0.23, -0.06).resultado("A", "B")
    assert np.allclose(salida, py, atol=1e-9)
