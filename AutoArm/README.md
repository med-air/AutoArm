# AutoArm runtime

This directory contains the Surgical Copilot Qt desktop app, FastAPI backend, task and safety runtime, and the inference source required by the launcher. Supply the model assets separately.

## Run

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
