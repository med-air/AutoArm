"""Recompute manuscript voice-command statistics from saved observations."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

DATA = Path(__file__).resolve().parent / "source_data"


def read(name, count):
    with (DATA / name).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != count:
        raise ValueError(f"{name} requires {count} rows")
    return rows


def rate(label, correct, total):
    print(f"{label:<36} {correct:4}/{total:<4}  {100 * correct / total:5.1f}%")


def main():
    wake = read("wakeword.csv", 561)
    hits = sum(float(row["score_or"]) >= 0.5 for row in wake)
    commands = defaultdict(list)
    for row in read("commands.csv", 18 * 513):
        commands[row["condition"]].append(row["reference_label"] == row["predicted_intent"])
    if len(commands) != 18 or any(len(group) != 513 for group in commands.values()):
        raise ValueError("Expected 513 commands per condition")

    clean = commands.pop("clean")
    rate("Clean wakeword + command", hits + sum(clean), len(wake) + len(clean))
    print("\nCommand recognition")
    for condition, trials in commands.items():
        note = " (unplotted)" if condition == "white_10dB" else ""
        rate(condition + note, sum(trials), len(trials))

    print("\nClinical success")
    for row in read("clinical.csv", 6):
        rate(row["surgeon"] + " " + row["task"], int(row["success"]), int(row["total"]))

    clips = defaultdict(list)
    for row in read("acoustics.csv", 101):
        clips[row["surgeon"]].append(row)
    print("\nAcoustic means     n    F0 (Hz)   Centroid (Hz)   Syllables/s")
    for surgeon, rows in sorted(clips.items()):
        fields = ("f0_mean_hz", "centroid_mean_hz", "classified_syllabic_rate_s")
        f0, centroid, speed = [mean(float(r[k]) for r in rows) for k in fields]
        print(f"{surgeon:<17} {len(rows):2} {f0:10.4f} {centroid:15.4f} {speed:13.4f}")


if __name__ == "__main__":
    main()
