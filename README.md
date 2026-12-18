# AutoArm

This repository contains the code used for the first-in-human study of a fully-autonomous assistive arm in robotic surgery.

## Repository structure

| Directory | Contents | Where to start |
| --- | --- | --- |
| [AutoArm/](AutoArm/README.md) | Main application used in the study. `GUI_QT_English/` contains the Qt desktop window, web interface and local FastAPI server. `vppv_voice/` integrates voice input, visual perception, task execution and robot safety checks. `path_planner/` contains depth processing utilities. | Reviewers can launch the main application in GUI-only mode using the steps below. |
| [VPPV/](VPPV/README.md) | Simulation and learning framework. `Training/` covers data generation, visual regression and policy learning. The other modules cover benchmarks, scene simulation, haptic guidance and deployment. | Follow the [training guide](VPPV/Training/README.md) in a separate environment for simulation experiments. |
| [Paper_Figures/](Paper_Figures/) | Source data and plotting scripts for Figure 5b and 5c, plus voice command validation and speaker verification examples in `Supplementary/`. | See [Reproduce the paper results](#reproduce-the-paper-results) for the CPU examples. |

## Run the main application in GUI-only mode

Start here to review the desktop application without a robot. The Qt window and the local FastAPI server run together. Opening the initial screen requires a desktop display and loopback networking. It requires no robot SDK, camera, GPU, SAM2S server or model weights.

### Install dependencies

Use a terminal in the repository root, where `AutoArm/`, `VPPV/` and `Paper_Figures/` are siblings. On Ubuntu 22.04, install the system packages once if missing.

```bash
sudo apt-get update
sudo apt-get install python3.10 python3.10-venv libgl1 libglib2.0-0 libxcb-cursor0 libxkbcommon-x11-0 libnss3 libasound2
```

Create an isolated Python environment and install the [GUI dependencies](AutoArm/GUI_QT_English/requirements-review.txt).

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

**Expected result.** The terminal prints `GUI_QT_STARTUP_BUILD`. The SurRoL window shows **STAGE 1 - PREOPERATIVE PREP** and **BOOT SELF-CHECK**. To process with the following workflow and task initializations, a hardware device connection is needed. 


## Reproduce the paper results

The offline examples run on a CPU without a robot, GPU, microphone or display. We tested Ubuntu 22.04.5 LTS (x86-64), Python 3.10.12 and an Intel Core i9-14900K.

With Python 3.10 and its venv module installed, run from the repository root in Bash. Keep the environment outside the checkout.

```bash
python3.10 -m venv "$HOME/.venvs/autoarm-demo"
source "$HOME/.venvs/autoarm-demo/bin/activate"
python -m pip install -r requirements-demo.txt
python -m pip check
```

### Run the examples

Use the activated environment from the repository root. Each command runs independently.

```bash
python Paper_Figures/Supplementary/Voice_Command_Validation/reproduce.py
python "Paper_Figures/Fig. 5/plot_5b_5c.py"
```

For authorized users with the six recordings, enrollment profile and encoder in the [speaker verification package](Paper_Figures/Supplementary/Speaker_Verification/README.md), run the following command locally.

```bash
python Paper_Figures/Supplementary/Speaker_Verification/reproduce.py
```


