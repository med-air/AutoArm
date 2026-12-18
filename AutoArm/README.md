# AutoArm runtime

This directory contains the Surgical Copilot Qt desktop app, FastAPI backend, task and safety runtime, and the inference source required by the launcher. The main window can open without model assets.

## GUI-only review

From the repository root on Ubuntu 22.04, follow the [system prerequisites](../README.md#install-dependencies), then run the following commands.

```bash
python3.10 -m venv "$HOME/.venvs/autoarm-gui"
source "$HOME/.venvs/autoarm-gui/bin/activate"
python -m pip install -r AutoArm/GUI_QT_English/requirements-review.txt
python -m pip check
```

### Launch and inspect the application

```bash
python AutoArm/GUI_QT_English/run.py
```

This starts the same desktop entry point as `./run_vppv_stack.sh --gui-only` using the active Python environment. The shell launcher is for workstations with Conda and defaults to the `csros_2` environment.

**Expected result.** The terminal prints `GUI_QT_STARTUP_BUILD`. The SurRoL window shows **STAGE 1 - PREOPERATIVE PREP** and **BOOT SELF-CHECK**. Review the workflow in the sidebar and close the window to stop the local server. GUI-only skips the local SAM2S service. Hardware controls remain available. On a review machine, stop at the initial screen before connecting devices, calibrating or running tasks.

**Tested setup.** On Ubuntu 22.04.5 LTS (x86-64) with Python 3.10.12, installing the Python dependencies took about 3 minutes over broadband. The initial page was visible within 3 seconds in an offscreen Qt test. Download speed and desktop hardware affect these times. To reopen the application, activate the same environment and rerun the launch command.

## Run the full stack

See the [workstation installation guide](INSTALL.md) for robot dependencies and SDK setup.

From the AutoArm repository root:

```bash
cd AutoArm
./run_vppv_stack.sh
```

The launcher uses the original Conda environments, `csros_2` for the GUI and hardware runtime and `csros_sam2s_py310` for SAM2S. Set `GUI_ENV` or `SAM2S_ENV` to use equivalent environments with the CSR SDK, audio, CUDA, and Python dependencies installed. The GUI environment uses the bundled legacy Ultralytics code for FastSAM. The screw worker uses the separate interpreter configured by `GUI_QT_SCREW_DETECTION_PYTHON` or the existing `~/screw_yolo11_workspace/.venv/bin/python` when available. Its dependencies are listed in `vppv_voice/tool screw localization/requirements.txt`.

The launcher starts both processes in the current terminal and binds SAM2S to localhost. Use `./run_vppv_stack.sh --gui-only` to open the desktop app independently. An existing SAM2S endpoint can be selected in that mode with `SAM2S_HOST` and `SAM2S_PORT`.

## Install model assets

Place the files under `AutoArm/models/` or set `SURGICALCOPILOT_MODEL_DIR` to an absolute directory with this layout. The repository ignores the default model directory.

| Directory under `models/` | Files |
| --- | --- |
| `sam2s/` | `checkpoint_sam2s.pt` and a complete local copy of the `openai/clip-vit-base-patch32` model and tokenizer in `clip-vit-base-patch32/` |
| `stereo/` | `sceneflow.pth` |
| `segmentation/` | `FastSAM-x.pt` for the FastSAM fallback |
| `tracking/` | `scaled_offline.pth` for CoTracker |
| `policy/` | The task policy and visual regressor checkpoint pairs named in `vppv_voice/config/runtime_options.py`. Vessel clipping uses `vessel_policy_20260815.pth` and `vmodel_0818.pt`. Tissue retraction uses the checkpoint pair for its selected task variant. |
| `screw/` | `screw_detector_mlca_yolo11n_new.pt`, `screw_detector_lca_yolo11n.pt`, and `screw_detector_cadier_yolo11n_new.pt` |
| `voice/` | `tiny-finetuned_400_data.pt` for Whisper and the configured wake-word `.tflite` files. The runtime also recognizes the original `hey_sierrol.tflite` and `hey_serroll.tflite` files here. |
| `cad/` | Optional `large_clip_applier.json` and `cdf_head.json` for the trajectory preview |

`SAM2S_CLIP_DIR` and `SURGICALCOPILOT_WHISPER_CHECKPOINT` can point to an existing CLIP directory and Whisper checkpoint by absolute path. Optional speaker verification uses the model and enrollment paths in `vppv_voice/config/config.yaml`.

The camera source configuration and the active stereo calibration from the source checkout are included. Set `SURGICALCOPILOT_CAMERA_CALIBRATION_DIR` to the directory containing `camera_params.py` and `endoscope_calibration.yaml` when using a different calibration.
