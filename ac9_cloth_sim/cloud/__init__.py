# SPDX-License-Identifier: GPL-3.0-or-later
"""Cloud GPU (Modal): run the unchanged solver on a rented NVIDIA GPU in the user's own Modal workspace.

No Blender import here: the pieces in this folder also run in a plain Python process (Blender's own, started with
the extension's site-packages on PYTHONPATH):

  modal_app.py   the Modal app (deployed into the user's workspace by Connect)
  connect.py     Connect: checks the token, deploys the app when missing or outdated
  runner.py      stands in for `python run_stages.py ...`: sends the job to the GPU, mirrors its files back
"""
import os

APP_NAME = 'ac9-cloth-sim'
GPUS = (('L4', "L4", "Cheapest, slower"), ('L40S', "L40S", "Good speed for the price"),
        ('A100', "A100", "Faster"), ('H100', "H100", "Fastest, most expensive"))
DEFAULT_GPU = 'L40S'
# Modal rejects the old default image builder for this client version.
IMAGE_BUILDER = '2025.06'
HERE = os.path.dirname(os.path.abspath(__file__))
RUNNER = os.path.join(HERE, 'runner.py')
CONNECT = os.path.join(HERE, 'connect.py')
TOKEN_PAGE = 'https://modal.com/settings/tokens'


def app_version():
    """The version of the Modal app this add-on ships: modal_app.VERSION, computed the same way without importing
    modal (Connect records the version it set up; a run with another one asks for Connect again)."""
    import hashlib
    with open(os.path.join(HERE, 'modal_app.py'), 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()[:12]


def supported_os():
    """The GPU rebuilds the job folder at the same absolute path, which only POSIX paths allow."""
    return os.name == 'posix'


def environment(token_id, token_secret, gpu):
    """What a cloud process needs on top of the solver environment. Empty token fields: Modal's own
    configuration (~/.modal.toml or MODAL_TOKEN_* already set) is used."""
    env = {'MODAL_IMAGE_BUILDER_VERSION': IMAGE_BUILDER, 'AC9_MODAL_GPU': gpu or DEFAULT_GPU,
           'AC9_MODAL_APP': APP_NAME}
    if token_id and token_secret:
        env.update(MODAL_TOKEN_ID=token_id.strip(), MODAL_TOKEN_SECRET=token_secret.strip())
    return env
