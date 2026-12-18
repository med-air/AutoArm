# Voice command validation

Run `python3 reproduce.py` with Python 3.8+ (standard library only). The script prints manuscript statistics from saved predictions and measurements. It requires no audio, model weights or plotting software.

- `wakeword.csv` contains 561 clean positive recordings scored at a threshold of 0.5. The clean baseline pools these with 513 clean commands.
- `commands.csv` contains reference and predicted intents for the same 513 commands under 18 conditions. Perturbation rates use commands alone. The submitted plot omitted white noise at 10 dB without a documented technical criterion. Its result is included for transparency. Reference labels come from the original recognition categories and lack independent transcription.
- `clinical.csv` provides aggregate success and attempt counts for each surgeon and task.
- `acoustics.csv` contains 101 clip measurements grouped by surgeon. For Surgeon 3, the manuscript values of 159.8 Hz and 4.8 syllables/s require rounding the means to two decimals before rounding to one. The script shows four decimals so the difference is visible.
