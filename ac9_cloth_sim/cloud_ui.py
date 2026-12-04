# SPDX-License-Identifier: GPL-3.0-or-later
"""Cloud GPU in Blender: the Compute section of the preferences, Connect, and what the solver launch asks.

With Compute = Cloud GPU, Simulate starts cloud/runner.py with Blender's own Python instead of the solver, and the
stages run in the user's own Modal workspace (cloud/__init__.py). The rest of the add-on sees an ordinary solver
process writing into the job folder.
"""
import json
import os
import subprocess
import sys
import tempfile

import bpy

from . import cloud
from . import messages as MSG
from .i18n import CTX, tx, wrap

COMPUTE_ITEMS = (('LOCAL', "Local NVIDIA GPU", "Run the solver on this computer's NVIDIA GPU"),
                 ('MODAL', "Cloud GPU (Modal)", "Run the solver on a rented NVIDIA GPU in your own Modal workspace"))
_CONNECT = {'proc': None, 'status': None, 'log': None}


def prefs(context=None):
    a = (context or bpy.context).preferences.addons.get(__package__)
    return a.preferences if a else None


def enabled(context=None):
    """Compute is Cloud GPU (and this system can use it)."""
    try:
        p = prefs(context)
    except Exception:
        return False
    return bool(p) and getattr(p, 'compute', 'LOCAL') == 'MODAL' and cloud.supported_os()


def site_path():
    """The folder holding the bundled Modal client (the extension's site-packages), for a child process's
    PYTHONPATH: Blender's Python started on its own does not see it. None when it is not installed."""
    import importlib.util
    spec = importlib.util.find_spec('modal')
    if spec is None or not spec.origin:
        return None
    return os.path.dirname(os.path.dirname(spec.origin))


def environment(base, context=None):
    """`base` with what a cloud process needs: the token, the GPU type, the Modal client on PYTHONPATH."""
    p = prefs(context)
    env = dict(base)
    env.update(cloud.environment(p.modal_token_id, p.modal_token_secret, p.modal_gpu))
    site = site_path()
    if site:
        env['PYTHONPATH'] = os.pathsep.join([site] + [x for x in [env.get('PYTHONPATH')] if x])
    return env


def solver_command(python, script, args, context=None):
    """The command line of a solver start: `python script args`, or with Cloud GPU the runner that sends the same
    start to the GPU (Blender's own Python)."""
    if enabled(context):
        return [sys.executable, cloud.RUNNER, script, *args]
    return [python, script, *args]


def native_three_unavailable():
    """core/prepare_plan's hook: with Cloud GPU, Live runs the usual calculation instead of Native 3 (Native 3 keeps
    its live output in a runtime folder of its own, outside the job folder the cloud run relays)."""
    return "Cloud GPU runs the usual Live calculation" if enabled() else None


def launch_error(context=None):
    """Why a Simulate press cannot go to the cloud, else None."""
    if not cloud.supported_os():
        return "Cloud GPU is not available on Windows yet; use the local NVIDIA GPU"
    if site_path() is None:
        return "The Modal client is missing from this installation; reinstall the add-on"
    p = prefs(context)
    if getattr(p, 'modal_state', '') != 'ready':
        return "Cloud GPU is not connected: press Connect in the add-on preferences"
    if getattr(p, 'modal_version', '') != cloud.app_version():
        return "The add-on was updated: press Connect in the add-on preferences to update Cloud GPU"
    return None


def _poll_connect():
    """Timer: the Connect process's status into the preferences; stops when it ends."""
    path, proc = _CONNECT['status'], _CONNECT['proc']
    p = prefs()
    try:
        with open(path, encoding='utf-8') as f:
            row = json.load(f)
    except (OSError, ValueError, TypeError):
        row = None
    if p is not None and row:
        p.modal_state = row.get('state', '')
        p.modal_status = row.get('message', '')
        if row.get('state') == 'ready':
            p.modal_version = row.get('version', '')
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == 'PREFERENCES':
                area.tag_redraw()
    if proc is not None and proc.poll() is not None:
        if p is not None and (not row or row.get('state') in ('checking', 'deploying')):
            p.modal_state = 'failed'
            p.modal_status = tx("Connect stopped unexpectedly; see {0}", _CONNECT['log'] or '')
        _CONNECT['proc'] = None
        return None
    return 0.5


class AC9_OT_CloudConnect(bpy.types.Operator):
    """Check the Modal token and set the solver up in your Modal workspace (only when needed)"""
    bl_idname = "ac9_cloth_sim.cloud_connect"
    bl_label = "Connect"
    bl_options = {'REGISTER'}

    @classmethod
    def poll(cls, context):
        return _CONNECT['proc'] is None and cloud.supported_os()

    def execute(self, context):
        p = prefs(context)
        if site_path() is None:
            self.report({'ERROR'}, MSG.message("The Modal client is missing from this installation; reinstall the add-on"))
            return {'CANCELLED'}
        if bool(p.modal_token_id.strip()) != bool(p.modal_token_secret.strip()):
            self.report({'ERROR'}, MSG.message("Enter both the token ID and the token secret"))
            return {'CANCELLED'}
        folder = tempfile.mkdtemp(prefix='ac9_cloud_')
        _CONNECT['status'] = os.path.join(folder, 'status.json')
        _CONNECT['log'] = os.path.join(folder, 'connect_log.txt')
        env = environment(dict(os.environ, PYTHONIOENCODING='utf-8'), context)
        log = open(_CONNECT['log'], 'w', encoding='utf-8')
        _CONNECT['proc'] = subprocess.Popen([sys.executable, cloud.CONNECT, _CONNECT['status']], env=env,
                                            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        log.close()
        p.modal_state = 'checking'
        p.modal_status = tx("Checking the Modal token")
        if not bpy.app.timers.is_registered(_poll_connect):
            bpy.app.timers.register(_poll_connect, first_interval=0.5, persistent=True)
        return {'FINISHED'}


def _gpu_changed(self, context):
    # another GPU type is another deployment: Connect again before the next run
    if self.modal_state == 'ready':
        self.modal_state = ''
        self.modal_status = tx("GPU type changed: press Connect")


def _token_changed(self, context):
    if self.modal_state:
        self.modal_state = ''
        self.modal_status = tx("Token changed: press Connect")


def properties():
    """The preference properties (registered on dress.AC9ClothSimPreferences)."""
    return dict(
        compute=bpy.props.EnumProperty(name="Compute", items=COMPUTE_ITEMS, default='LOCAL',
                                       description="Where the solver runs"),
        modal_token_id=bpy.props.StringProperty(
            name="Token ID", default='', update=_token_changed,
            description="The ID of a Modal API token (starts with ak-). Empty: Modal's own configuration on this "
                        "computer is used"),
        modal_token_secret=bpy.props.StringProperty(
            name="Token Secret", default='', subtype='PASSWORD', update=_token_changed,
            description="The secret of the Modal API token (starts with as-). Kept in Blender's preferences on this "
                        "computer"),
        modal_gpu=bpy.props.EnumProperty(name="GPU", items=cloud.GPUS, default=cloud.DEFAULT_GPU,
                                         update=_gpu_changed,
                                         description="The GPU type the solver runs on (billed by Modal per second)"),
        modal_state=bpy.props.StringProperty(default='', options={'HIDDEN'}),
        modal_status=bpy.props.StringProperty(default='', options={'HIDDEN'}),
        modal_version=bpy.props.StringProperty(default='', options={'HIDDEN'}),   # what Connect set up
    )


def draw(layout, p):
    box = layout.box()
    box.label(text="Compute", text_ctxt=CTX)
    box.row().prop(p, 'compute', expand=True)
    if p.compute != 'MODAL':
        return
    if not cloud.supported_os():
        for line in wrap(tx("Cloud GPU is not available on Windows yet; use the local NVIDIA GPU"), 60):
            box.label(text=line, translate=False, icon='ERROR')
        return
    col = box.column()
    col.prop(p, 'modal_token_id')
    col.prop(p, 'modal_token_secret')
    row = col.row()
    row.operator('wm.url_open', text="Create a Modal Token", text_ctxt=CTX, icon='URL').url = cloud.TOKEN_PAGE
    col.prop(p, 'modal_gpu')
    row = col.row()
    row.operator(AC9_OT_CloudConnect.bl_idname, icon='WORLD')
    icon = {'ready': 'CHECKMARK', 'failed': 'ERROR', 'checking': 'SORTTIME', 'deploying': 'SORTTIME'}.get(
        p.modal_state, 'INFO')
    message = p.modal_status or tx("Not connected")
    for i, line in enumerate(wrap(message, 60)):
        col.label(text=line, translate=False, icon=icon if i == 0 else 'BLANK1')
    for line in wrap(tx("Simulate runs in the cloud. Pulling the cloth (Ctrl+drag) answers after a short network delay"), 60):
        col.label(text=line, translate=False)


CLASSES = (AC9_OT_CloudConnect,)
