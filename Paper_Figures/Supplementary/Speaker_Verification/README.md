# Speaker verification

Run from this directory with Python 3.10–3.13 on CPU.

```bash
python -m pip install -r requirements.txt
python reproduce.py
```

The bundled CAM++ encoder computes a normalized embedding for each WAV. Cosine similarity to the doctor's enrolled profile determines acceptance at the stored threshold (0.437158). The three target clips should be accepted and the three clips from other speakers rejected. These calibration clips demonstrate inference. We selected target 3 for high similarity and non-target 1 for low similarity. The six examples cannot estimate verification accuracy.

The recordings and 192-dimensional voice profile contain biometric information. The profile omits enrollment filenames. Restrict access to authorized users.

## Extraction-to-score latency

For each clip, the script warms up once and averages 10 timed CPU runs using two threads. Timing starts with stream creation for the decoded waveform and ends when the cosine score is available. It includes waveform ingestion, CAM++ embedding extraction, normalization and scoring. It excludes model and profile loading, WAV decoding, thresholding and printing.

The overall mean covers 60 runs on six selected clips. Timing varies with clip length, hardware and system load.
