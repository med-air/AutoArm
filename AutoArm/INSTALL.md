# AutoArm workstation installation

For the CPU examples, follow the [reviewer instructions](../README.md). This guide covers the robot workstation. Run commands in Bash from the repository root with Conda initialized. Use fresh environment names if these names are already in use.

## Hardware and system software

The reference workstation runs Ubuntu 22.04.5 LTS on x86-64. The runtime needs an NVIDIA GPU visible as `cuda:0`, a driver compatible with the CUDA 12.8 PyTorch builds, a graphical desktop, a calibrated stereo camera, audio input and output for voice interaction, and a compatible robot controller with its CSR SDK. Use the calibration for the actual camera and robot setup.

Install Conda and the system build, audio, MPI, graphics and video dependencies. On Ubuntu the following packages cover the primary native dependencies.

```bash
sudo apt-get update
sudo apt-get install build-essential portaudio19-dev libopenmpi-dev openmpi-bin ffmpeg libgl1 libglib2.0-0 libxcb-cursor0
nvidia-smi
```

The Python versions and direct package pins below come from existing workstation environments. A complete clean installation and end-to-end hardware run remain unverified. Installation time depends on GPU downloads and SDK provisioning. The CPU demo timings in the root README apply only to those examples.

## 1. Desktop application and robot interface

```bash
conda create -n csros_2 python=3.9.18 pip
conda activate csros_2
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r AutoArm/requirements-gui.txt
```

Install the robot vendor's Python 3.9 CSR SDK and native libraries in this environment using the vendor's installation procedure. The reference package is `csrk` 1.0.0.0. Source the vendor environment if required. Use the package's PyCSR binding once. Adding the inner csrk directory to PYTHONPATH can load a second copy of the native extension and crash Python. The GUI runtime handles the import alias.

```bash
python -m pip check
python -c 'from csrk import PyCSR; from csrk.arm_proxy import ArmProxy; print(PyCSR.Vector)'
python -c 'import PySide6, cv2, fastapi, pyaudio, torch; print(torch.__version__, torch.cuda.is_available())'
```

Expect the Vector class and a CUDA availability result of `True`. FastSAM uses the bundled Ultralytics source. Keep the newer screw detector in a separate interpreter.

## 2. SAM2S service

```bash
conda create -n csros_sam2s_py310 python=3.10.20 pip
conda activate csros_sam2s_py310
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r AutoArm/requirements-sam2s.txt
python -m pip check
python -c 'import cv2, hydra, iopath, torch, transformers; print(torch.__version__, torch.cuda.is_available())'
```

The launcher loads the bundled SAM2S source and defaults to localhost port 17345. The CUDA check should print `True`.

## 3. Screw localization worker

For tasks using screw localization, run the following in the same shell that will start the application.

```bash
conda create -n autoarm_screw python=3.9.18 pip
conda activate autoarm_screw
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r "AutoArm/vppv_voice/tool screw localization/requirements.txt"
python -m pip check
export GUI_QT_SCREW_DETECTION_PYTHON="$CONDA_PREFIX/bin/python"
```

## 4. Check the launcher

```bash
bash -n AutoArm/run_vppv_stack.sh
./AutoArm/run_vppv_stack.sh --help
```

These checks print usage without starting any devices. Set `GUI_ENV` and `SAM2S_ENV` if you chose different Conda environment names. Review the [runtime configuration and asset layout](README.md) before launching. The launcher stops existing stack processes from this checkout. The `--gui-only` option skips the local SAM2S server and can still access hardware. Use the lab's hardware verification procedure before enabling motion.
