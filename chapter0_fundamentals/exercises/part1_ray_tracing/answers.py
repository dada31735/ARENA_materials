# %%
import importlib.util, os, sys, tempfile, urllib.request

if (
    importlib.util.find_spec("arena_lib") is None
):  # Colab, or a notebook outside a set-up clone of the repo
    url = "https://raw.githubusercontent.com/ARENA-education/ARENA_materials/main/arena_lib/__init__.py"
    code = urllib.request.urlopen(
        url
    ).read()  # raises on a 404 or no network, before anything is written
    fetched = os.path.join(
        tempfile.gettempdir(), "arena_lib_fetch"
    )  # not next to the notebook, so never in a clone
    os.makedirs(os.path.join(fetched, "arena_lib"), exist_ok=True)
    open(os.path.join(fetched, "arena_lib", "__init__.py"), "wb").write(code)
    sys.path.append(fetched)  # last, so it never shadows an arena_lib that's set up properly

# %%
import arena_lib

exercises_dir, section_dir = arena_lib.setup("0.1")
import os
from functools import partial
from typing import Callable

import einops
import plotly.express as px
import plotly.graph_objects as go
import torch as t
from IPython.display import display
from ipywidgets import interact
from jaxtyping import Bool, Float
from torch import Tensor
from tqdm.auto import tqdm

import part1_ray_tracing.tests as tests
from part1_ray_tracing.utils import (
    render_lines_with_plotly,
    setup_widget_fig_ray,
    setup_widget_fig_triangle,
)
from arena_lib.plot import imshow

MAIN = __name__ == "__main__"
