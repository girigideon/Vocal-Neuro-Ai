"""
Dataset Inspection Script for VocalNeuro AI.
Inspects raw audio files in data/raw/Voice_Dataset to determine counts, audio formats,
sample rates, channels, durations, file sizes, corrupted files, and speaker/subject patterns.
Outputs structured JSON and Markdown reports to data/reports/.
"""

import os
import sys
import glob
import json
import hashlib
from pathlib import Path
import soundfile as sf
import numpy as np

def compute_file_hash(filepath: str, block_size: int = 65536) -> str:
    """Compute SHA-256 hash of a file for duplicate detection."""
    sha = hashlib.sha256()
    with open(filepath, 'rb') as f:
        while chunk := f.read(block_size):
            sha.update(chunk)
    return sha.hexdigest()

def inspect_dataset(raw_dir: str = "data/raw/Voice_Dataset", output_dir: str = "data/reports"):
    raw_path = Path(raw_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if not raw_path.exists():
        raise FileNotFoundError(f"Raw dataset directory does not exist at {raw_path.resolve()}")

    classes = ["Healthy", "Parkinsons"]
    records = []
    seen_hashes = {}
    duplicates = []

    print(f"Scanning dataset in: {raw_path.resolve()}")

    for class_name in classes:
        class_folder = raw_path / class_name
        if not class_folder.exists():
            print(f"Warning: Class folder {class_name} not found in {raw_path}")
            continue

        audio_files = sorted(list(class_folder.glob("*.*")))
        print(f"Found {len(audio_files)} files in {class_name}")

        for file_path in audio_files:
            if file_path.is_dir():
                continue
            
            ext = file_path.suffix.lower()
            file_size = file_path.stat().st_size
            file_hash = compute_file_hash(str(file_path))

            if file_hash in seen_hashes:
                duplicates.append({
                    "original": seen_hashes[file_hash],
                    "duplicate": str(file_path.relative_to(raw_path.parent.parent)),
                    "hash": file_hash
                })
            else:
                seen_hashes[file_hash] = str(file_path.relative_to(raw_path.parent.parent))

            # Inspect audio using soundfile
            is_valid = True
            error_msg = None
            sample_rate = None
            channels = None
            duration = 0.0
            subtype = None
            format_name = None

            try:
                if file_size == 0:
                    is_valid = False
                    error_msg = "Empty file (0 bytes)"
                else:
                    info = sf.info(str(file_path))
                    sample_rate = info.samplerate
                    channels = info.channels
                    duration = info.duration
                    subtype = info.subtype
                    format_name = info.format
            except Exception as e:
                is_valid = False
                error_msg = str(e)

            # Analyze subject identifier heuristic from filename
            # Often filenames look like 'ID01_834_...', 'sample_01', 'P1_...', 'H_...', etc.
            stem = file_path.stem
            records.append({
                "filename": file_path.name,
                "relative_path": str(file_path.relative_to(raw_path.parent.parent)).replace("\\", "/"),
                "class_label": class_name,
                "extension": ext,
                "file_size_bytes": file_size,
                "file_size_kb": round(file_size / 1024, 2),
                "is_valid": is_valid,
                "error_message": error_msg,
                "sample_rate": sample_rate,
                "channels": channels,
                "duration_seconds": round(duration, 4) if duration else 0.0,
                "subtype": subtype,
                "format": format_name,
                "file_hash": file_hash,
                "stem": stem
            })

    # Summary Statistics
    total_files = len(records)
    valid_files = [r for r in records if r["is_valid"]]
    corrupted_files = [r for r in records if not r["is_valid"]]

    healthy_records = [r for r in records if r["class_label"] == "Healthy"]
    parkinsons_records = [r for r in records if r["class_label"] == "Parkinsons"]

    durations = [r["duration_seconds"] for r in valid_files]
    sample_rates = {}
    channels_dist = {}
    formats_dist = {}

    for r in valid_files:
        sr = r["sample_rate"]
        sample_rates[sr] = sample_rates.get(sr, 0) + 1
        ch = r["channels"]
        channels_dist[ch] = channels_dist.get(ch, 0) + 1
        fmt = r["format"]
        formats_dist[fmt] = formats_dist.get(fmt, 0) + 1

    dur_summary = {
        "min": float(np.min(durations)) if durations else 0.0,
        "max": float(np.max(durations)) if durations else 0.0,
        "mean": float(np.mean(durations)) if durations else 0.0,
        "median": float(np.median(durations)) if durations else 0.0,
        "std": float(np.std(durations)) if durations else 0.0
    }

    report_data = {
        "summary": {
            "total_files": total_files,
            "valid_files": len(valid_files),
            "corrupted_files": len(corrupted_files),
            "duplicates_count": len(duplicates),
            "class_distribution": {
                "Healthy": len(healthy_records),
                "Parkinsons": len(parkinsons_records)
            },
            "formats": formats_dist,
            "sample_rates": sample_rates,
            "channels": channels_dist,
            "duration_stats_seconds": dur_summary
        },
        "corrupted_details": corrupted_files,
        "duplicates": duplicates,
        "records_sample": records[:10]  # First 10 for reference
    }

    json_file = out_path / "dataset_inspection_report.json"
    with open(json_file, "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=2)

    # Generate Markdown Report
    md_content = f"""# VocalNeuro AI — Dataset Inspection Report

**Dataset Path:** `{raw_dir}`  
**Total Audio Files Found:** {total_files}  
**Valid/Readable Files:** {len(valid_files)}  
**Corrupted/Unreadable Files:** {len(corrupted_files)}  
**Exact Duplicates Detected:** {len(duplicates)}  

---

## 1. Class Distribution
| Class Label | File Count | Percentage |
| :--- | :--- | :--- |
| **Healthy** | {len(healthy_records)} | {len(healthy_records)/total_files*100:.1f}% |
| **Parkinsons** | {len(parkinsons_records)} | {len(parkinsons_records)/total_files*100:.1f}% |
| **Total** | {total_files} | 100.0% |

---

## 2. Audio Format & Technical Properties
- **Supported Formats:** {', '.join([f'{k} ({v} files)' for k, v in formats_dist.items()])}
- **Sample Rates:** {', '.join([f'{k} Hz ({v} files)' for k, v in sample_rates.items()])}
- **Audio Channels:** {', '.join([f'{"Mono" if k==1 else "Stereo" if k==2 else str(k)+"-ch"} ({v} files)' for k, v in channels_dist.items()])}

---

## 3. Duration Characteristics (Seconds)
- **Minimum Duration:** {dur_summary['min']:.2f} s
- **Maximum Duration:** {dur_summary['max']:.2f} s
- **Mean Duration:** {dur_summary['mean']:.2f} s
- **Median Duration:** {dur_summary['median']:.2f} s
- **Standard Deviation:** {dur_summary['std']:.2f} s

---

## 4. Subject and Speaker ID Analysis
Filenames were analyzed for speaker groupings and naming patterns:
"""
    # Sample file stems from both classes
    healthy_stems = [r["stem"] for r in healthy_records[:5]]
    parkinsons_stems = [r["stem"] for r in parkinsons_records[:5]]
    md_content += f"- **Sample Healthy Filenames:** {', '.join(healthy_stems)}\n"
    md_content += f"- **Sample Parkinsons Filenames:** {', '.join(parkinsons_stems)}\n\n"

    if duplicates:
        md_content += f"## 5. Duplicate Files\n"
        for dup in duplicates[:10]:
            md_content += f"- Original: `{dup['original']}` <-> Duplicate: `{dup['duplicate']}`\n"
    else:
        md_content += "## 5. Duplicate Files\nNo identical hash duplicates detected.\n"

    md_file = out_path / "dataset_inspection_report.md"
    with open(md_file, "w", encoding="utf-8") as f:
        f.write(md_content)

    print(f"\nInspection complete!")
    print(f"Total: {total_files} files (Healthy: {len(healthy_records)}, Parkinsons: {len(parkinsons_records)})")
    print(f"Sample rates: {sample_rates}")
    print(f"Channels: {channels_dist}")
    print(f"Duration mean: {dur_summary['mean']:.2f}s (min: {dur_summary['min']:.2f}s, max: {dur_summary['max']:.2f}s)")
    print(f"Report saved to {json_file} and {md_file}")

    return report_data, records

if __name__ == "__main__":
    inspect_dataset()
