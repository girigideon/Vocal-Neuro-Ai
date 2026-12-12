# VocalNeuro AI — Sample Prediction Verification Report

| Sample Description | Split | Ground Truth | Screening Category | Model Class (Confidence) | Instability Score |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Train Set Sample** | `train` | Healthy | Class 2 — Voice Instability / Variation | Healthy (99.6%) | 37.1/100 |
| **Validation Set Sample** | `validation` | Healthy | Class 2 — Voice Instability / Variation | Healthy (99.6%) | 37.1/100 |
| **Unseen Held-out Test Sample (Healthy)** | `test` | Healthy | Class 2 — Voice Instability / Variation | Healthy (98.5%) | 53.9/100 |
| **Unseen Held-out Test Sample (Parkinsons)** | `test` | Parkinsons | Class 3 — Parkinson's-Associated Voice Pattern | Parkinsons (86.9%) | 58.0/100 |
| **Synthetic Silence Test (Audio Quality Check)** | `N/A` | Invalid/Silent | Inconclusive / Retake Recording | N/A | N/A |
