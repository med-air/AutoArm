# Figure 5 | Instrument speeds and simultaneous 3D motion

Run from this directory with Python 3.9 or later. Tested with Python 3.9.18, NumPy 1.24.3 and Matplotlib 3.8.3.

```bash
python -m pip install -r requirements.txt
python plot_5b_5c.py
```

For a single panel run `python 5b/reproduce.py` or `python 5c/reproduce.py`. Each panel writes PDF, PNG and SVG to its own `outputs/`. The original PNG in each `reference/` directory matches the corresponding image embedded in the submitted manuscript. Font substitution and 3D axis padding in older Matplotlib versions can change the layout.

## 5b | R13 instrument-tip speeds

[Plotting script](5b/plotting/plot_fig5b_speed.py) · [Reference](5b/reference/fig5b_speed.png)



## 5c | R10 endoscope and assistive arm motion

[Plotting script](5c/plotting/plot_fig5c_3d.py) · [Reference](5c/reference/fig5c_3d.png)

R10_CDF_Pose_Per_Frame.csv provides world positions in mm and XYZW quaternions. The plot uses 66 frames per arm in the 3.62–5.82 s clip window and subtracts the origin (842, 16, −99) mm. PSA2 is the optical center. PSA4 is the modeled tool tip. The PSA1 and PSA3 ellipsoids summarize motion using principal axes and display radii clipped to 2–5.2 mm.

