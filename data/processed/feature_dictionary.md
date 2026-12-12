# VocalNeuro AI — Acoustic Feature Dictionary

Total Features Extracted: 78

| Feature Name | Category | Unit | Clinical/Acoustic Description |
| :--- | :--- | :--- | :--- |
| `f0_mean` | Fundamental Frequency (Pitch) | Hz | Average fundamental vocal fold vibration frequency during phonation. |
| `f0_std` | Fundamental Frequency (Pitch) | Hz | Standard deviation of pitch across voiced frames; reflects frequency tremor and instability. |
| `f0_min` | Fundamental Frequency (Pitch) | Hz | Lowest detected fundamental frequency. |
| `f0_max` | Fundamental Frequency (Pitch) | Hz | Highest detected fundamental frequency. |
| `f0_range` | Fundamental Frequency (Pitch) | Hz | Pitch range (f0_max - f0_min) over the sustained phonation. |
| `jitter_local` | Pitch Perturbation (Jitter) | % | Cycle-to-cycle relative perturbation of fundamental frequency periods. |
| `jitter_rap` | Pitch Perturbation (Jitter) | % | Relative Average Perturbation; 3-point cycle-to-cycle period perturbation quotient. |
| `jitter_ppq5` | Pitch Perturbation (Jitter) | % | Five-point Period Perturbation Quotient; period variation evaluated across 5 consecutive cycles. |
| `shimmer_local` | Amplitude Perturbation (Shimmer) | % | Cycle-to-cycle relative perturbation of peak acoustic pressure amplitudes. |
| `shimmer_db` | Amplitude Perturbation (Shimmer) | dB | Cycle-to-cycle amplitude perturbation measured in decibels. |
| `shimmer_apq3` | Amplitude Perturbation (Shimmer) | % | Three-point Amplitude Perturbation Quotient. |
| `shimmer_apq5` | Amplitude Perturbation (Shimmer) | % | Five-point Amplitude Perturbation Quotient. |
| `hnr` | Harmonics & Glottal Noise | dB | Harmonics-to-Noise Ratio; proportion of periodic vocal fold harmonics to turbulent aspiration noise. |
| `spectral_centroid_mean` | Spectral Properties | Hz | Average center of mass of the audio power spectrum; corresponds to perceived vocal brightness/sharpness. |
| `spectral_centroid_std` | Spectral Properties | Hz | Variability of spectral center of mass over time. |
| `spectral_bandwidth_mean` | Spectral Properties | Hz | Average spectral spread around the centroid. |
| `spectral_bandwidth_std` | Spectral Properties | Hz | Variability of spectral bandwidth. |
| `spectral_rolloff_mean` | Spectral Properties | Hz | Frequency below which 85% of total spectral power is concentrated. |
| `spectral_rolloff_std` | Spectral Properties | Hz | Variability of 85% spectral rolloff frequency. |
| `spectral_flatness_mean` | Spectral Properties | ratio [0-1] | Mean spectral flatness (Wiener entropy); ratio of geometric mean to arithmetic mean of spectrum. |
| `spectral_flatness_std` | Spectral Properties | ratio [0-1] | Variability of spectral flatness. |
| `zero_crossing_rate_mean` | Spectral Properties | rate | Mean rate of signal sign-changes per frame; reflects high-frequency noisiness. |
| `zero_crossing_rate_std` | Spectral Properties | rate | Standard deviation of zero-crossing rate. |
| `rms_energy_mean` | Energy & Intensity | amplitude | Mean root-mean-square energy level across frames. |
| `rms_energy_std` | Energy & Intensity | amplitude | Temporal variation and dynamics in acoustic energy. |
| `energy_entropy` | Energy & Intensity | entropy | Shannon entropy of frame energy distribution; quantifies sudden bursts vs steady phonation. |
| `mfcc_1_mean` | Cepstral Biomarkers (MFCC) | coeff | Mean Mel-Frequency Cepstral Coefficient 1; represents vocal tract filter shape. |
| `mfcc_1_std` | Cepstral Biomarkers (MFCC) | coeff | Standard deviation of Mel-Frequency Cepstral Coefficient 1 over time. |
| `delta_mfcc_1_mean` | Cepstral Dynamics (Delta-MFCC) | coeff/s | Mean first temporal derivative (velocity) of MFCC 1. |
| `delta_mfcc_1_std` | Cepstral Dynamics (Delta-MFCC) | coeff/s | Standard deviation of first temporal derivative of MFCC 1. |
| `mfcc_2_mean` | Cepstral Biomarkers (MFCC) | coeff | Mean Mel-Frequency Cepstral Coefficient 2; represents vocal tract filter shape. |
| `mfcc_2_std` | Cepstral Biomarkers (MFCC) | coeff | Standard deviation of Mel-Frequency Cepstral Coefficient 2 over time. |
| `delta_mfcc_2_mean` | Cepstral Dynamics (Delta-MFCC) | coeff/s | Mean first temporal derivative (velocity) of MFCC 2. |
| `delta_mfcc_2_std` | Cepstral Dynamics (Delta-MFCC) | coeff/s | Standard deviation of first temporal derivative of MFCC 2. |
| `mfcc_3_mean` | Cepstral Biomarkers (MFCC) | coeff | Mean Mel-Frequency Cepstral Coefficient 3; represents vocal tract filter shape. |
| `mfcc_3_std` | Cepstral Biomarkers (MFCC) | coeff | Standard deviation of Mel-Frequency Cepstral Coefficient 3 over time. |
| `delta_mfcc_3_mean` | Cepstral Dynamics (Delta-MFCC) | coeff/s | Mean first temporal derivative (velocity) of MFCC 3. |
| `delta_mfcc_3_std` | Cepstral Dynamics (Delta-MFCC) | coeff/s | Standard deviation of first temporal derivative of MFCC 3. |
| `mfcc_4_mean` | Cepstral Biomarkers (MFCC) | coeff | Mean Mel-Frequency Cepstral Coefficient 4; represents vocal tract filter shape. |
| `mfcc_4_std` | Cepstral Biomarkers (MFCC) | coeff | Standard deviation of Mel-Frequency Cepstral Coefficient 4 over time. |
| `delta_mfcc_4_mean` | Cepstral Dynamics (Delta-MFCC) | coeff/s | Mean first temporal derivative (velocity) of MFCC 4. |
| `delta_mfcc_4_std` | Cepstral Dynamics (Delta-MFCC) | coeff/s | Standard deviation of first temporal derivative of MFCC 4. |
| `mfcc_5_mean` | Cepstral Biomarkers (MFCC) | coeff | Mean Mel-Frequency Cepstral Coefficient 5; represents vocal tract filter shape. |
| `mfcc_5_std` | Cepstral Biomarkers (MFCC) | coeff | Standard deviation of Mel-Frequency Cepstral Coefficient 5 over time. |
| `delta_mfcc_5_mean` | Cepstral Dynamics (Delta-MFCC) | coeff/s | Mean first temporal derivative (velocity) of MFCC 5. |
| `delta_mfcc_5_std` | Cepstral Dynamics (Delta-MFCC) | coeff/s | Standard deviation of first temporal derivative of MFCC 5. |
| `mfcc_6_mean` | Cepstral Biomarkers (MFCC) | coeff | Mean Mel-Frequency Cepstral Coefficient 6; represents vocal tract filter shape. |
| `mfcc_6_std` | Cepstral Biomarkers (MFCC) | coeff | Standard deviation of Mel-Frequency Cepstral Coefficient 6 over time. |
| `delta_mfcc_6_mean` | Cepstral Dynamics (Delta-MFCC) | coeff/s | Mean first temporal derivative (velocity) of MFCC 6. |
| `delta_mfcc_6_std` | Cepstral Dynamics (Delta-MFCC) | coeff/s | Standard deviation of first temporal derivative of MFCC 6. |
| `mfcc_7_mean` | Cepstral Biomarkers (MFCC) | coeff | Mean Mel-Frequency Cepstral Coefficient 7; represents vocal tract filter shape. |
| `mfcc_7_std` | Cepstral Biomarkers (MFCC) | coeff | Standard deviation of Mel-Frequency Cepstral Coefficient 7 over time. |
| `delta_mfcc_7_mean` | Cepstral Dynamics (Delta-MFCC) | coeff/s | Mean first temporal derivative (velocity) of MFCC 7. |
| `delta_mfcc_7_std` | Cepstral Dynamics (Delta-MFCC) | coeff/s | Standard deviation of first temporal derivative of MFCC 7. |
| `mfcc_8_mean` | Cepstral Biomarkers (MFCC) | coeff | Mean Mel-Frequency Cepstral Coefficient 8; represents vocal tract filter shape. |
| `mfcc_8_std` | Cepstral Biomarkers (MFCC) | coeff | Standard deviation of Mel-Frequency Cepstral Coefficient 8 over time. |
| `delta_mfcc_8_mean` | Cepstral Dynamics (Delta-MFCC) | coeff/s | Mean first temporal derivative (velocity) of MFCC 8. |
| `delta_mfcc_8_std` | Cepstral Dynamics (Delta-MFCC) | coeff/s | Standard deviation of first temporal derivative of MFCC 8. |
| `mfcc_9_mean` | Cepstral Biomarkers (MFCC) | coeff | Mean Mel-Frequency Cepstral Coefficient 9; represents vocal tract filter shape. |
| `mfcc_9_std` | Cepstral Biomarkers (MFCC) | coeff | Standard deviation of Mel-Frequency Cepstral Coefficient 9 over time. |
| `delta_mfcc_9_mean` | Cepstral Dynamics (Delta-MFCC) | coeff/s | Mean first temporal derivative (velocity) of MFCC 9. |
| `delta_mfcc_9_std` | Cepstral Dynamics (Delta-MFCC) | coeff/s | Standard deviation of first temporal derivative of MFCC 9. |
| `mfcc_10_mean` | Cepstral Biomarkers (MFCC) | coeff | Mean Mel-Frequency Cepstral Coefficient 10; represents vocal tract filter shape. |
| `mfcc_10_std` | Cepstral Biomarkers (MFCC) | coeff | Standard deviation of Mel-Frequency Cepstral Coefficient 10 over time. |
| `delta_mfcc_10_mean` | Cepstral Dynamics (Delta-MFCC) | coeff/s | Mean first temporal derivative (velocity) of MFCC 10. |
| `delta_mfcc_10_std` | Cepstral Dynamics (Delta-MFCC) | coeff/s | Standard deviation of first temporal derivative of MFCC 10. |
| `mfcc_11_mean` | Cepstral Biomarkers (MFCC) | coeff | Mean Mel-Frequency Cepstral Coefficient 11; represents vocal tract filter shape. |
| `mfcc_11_std` | Cepstral Biomarkers (MFCC) | coeff | Standard deviation of Mel-Frequency Cepstral Coefficient 11 over time. |
| `delta_mfcc_11_mean` | Cepstral Dynamics (Delta-MFCC) | coeff/s | Mean first temporal derivative (velocity) of MFCC 11. |
| `delta_mfcc_11_std` | Cepstral Dynamics (Delta-MFCC) | coeff/s | Standard deviation of first temporal derivative of MFCC 11. |
| `mfcc_12_mean` | Cepstral Biomarkers (MFCC) | coeff | Mean Mel-Frequency Cepstral Coefficient 12; represents vocal tract filter shape. |
| `mfcc_12_std` | Cepstral Biomarkers (MFCC) | coeff | Standard deviation of Mel-Frequency Cepstral Coefficient 12 over time. |
| `delta_mfcc_12_mean` | Cepstral Dynamics (Delta-MFCC) | coeff/s | Mean first temporal derivative (velocity) of MFCC 12. |
| `delta_mfcc_12_std` | Cepstral Dynamics (Delta-MFCC) | coeff/s | Standard deviation of first temporal derivative of MFCC 12. |
| `mfcc_13_mean` | Cepstral Biomarkers (MFCC) | coeff | Mean Mel-Frequency Cepstral Coefficient 13; represents vocal tract filter shape. |
| `mfcc_13_std` | Cepstral Biomarkers (MFCC) | coeff | Standard deviation of Mel-Frequency Cepstral Coefficient 13 over time. |
| `delta_mfcc_13_mean` | Cepstral Dynamics (Delta-MFCC) | coeff/s | Mean first temporal derivative (velocity) of MFCC 13. |
| `delta_mfcc_13_std` | Cepstral Dynamics (Delta-MFCC) | coeff/s | Standard deviation of first temporal derivative of MFCC 13. |
