"""
Verification and Quality-Control Script for Preprocessing and Montage Harmonization.
Tests causal Butterworth filtering (0.5-45 Hz), 50 Hz European notch,
polyphase decimation (512 Hz -> 256 Hz), and 18-channel Double-Banana derivation.
Generates verification plots and QC report.
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.data.edf_loader import IncrementalEDFLoader
from src.data.channel_mapper import ChannelMapper
from src.data.preprocessing import EEGPreprocessor

siena_dir = r"D:\Sandhu_Siena_EEG"
output_dir = os.path.join(PROJECT_ROOT, "experiments", "figures")
os.makedirs(output_dir, exist_ok=True)

# Select PN00-1 as representative
edf_path = os.path.join(siena_dir, "PN00", "PN00-1.edf")
loader = IncrementalEDFLoader(edf_path)
mapper = ChannelMapper(loader.labels)
preprocessor = EEGPreprocessor(target_fs=256.0, low_cutoff=0.5, high_cutoff=45.0, notch_freq=50.0, causal=True)

req_indices = mapper.get_required_channel_indices()
fs_orig = loader.get_sampling_rate(req_indices[0])

# Read 10-second segment containing background (start=100.0)
raw_bg = loader.read_window_sec(start_sec=100.0, duration_sec=10.0, channel_indices=req_indices)
montage_bg = mapper.transform(raw_bg)
clean_bg, is_valid_bg, metrics_bg = preprocessor.process_window(montage_bg, orig_fs=fs_orig)

# Read 10-second segment containing seizure onset in PN00-1 (onset is 1143.0s)
raw_sz = loader.read_window_sec(start_sec=1150.0, duration_sec=10.0, channel_indices=req_indices)
montage_sz = mapper.transform(raw_sz)
clean_sz, is_valid_sz, metrics_sz = preprocessor.process_window(montage_sz, orig_fs=fs_orig)

print("Preprocessing QC Metrics:")
print("Background Window (100s - 110s):")
print("  Valid Quality:", is_valid_bg)
print("  Max Abs Amp:", metrics_bg['max_abs_amplitude_uv'], "uV")
print("  Min Variance:", metrics_bg['min_channel_variance_uv2'], "uV^2")
print("Seizure Window (1150s - 1160s):")
print("  Valid Quality:", is_valid_sz)
print("  Max Abs Amp:", metrics_sz['max_abs_amplitude_uv'], "uV")
print("  Min Variance:", metrics_sz['min_channel_variance_uv2'], "uV^2")

# Create verification plot
fig, axes = plt.subplots(3, 2, figsize=(16, 12), sharex=False)
plt.subplots_adjust(hspace=0.35, wspace=0.25)

t_raw = np.linspace(0, 10, raw_bg.shape[1])
t_proc = np.linspace(0, 10, clean_bg.shape[1])

# Panel 1: Raw Referential EEG (Fp1, F3, C3, P3, O1)
ax1 = axes[0, 0]
for idx, ch_name in enumerate(['Fp1', 'F3', 'C3', 'P3', 'O1']):
    if ch_name in loader.labels:
        l_idx = loader.labels.index(ch_name)
        # find in raw_bg
        if l_idx in req_indices:
            sub_i = req_indices.index(l_idx)
            ax1.plot(t_raw, raw_bg[sub_i] + idx * 80.0, label=ch_name, lw=0.8)
ax1.set_title("A. Raw Referential Siena EEG (Left Parasagittal)", fontsize=11, fontweight='bold')
ax1.set_ylabel("Electrode (+ offset uV)")
ax1.set_xlabel("Time (s)")
ax1.legend(loc='upper right', fontsize=8)
ax1.grid(True, alpha=0.3)

# Panel 2: Derived 18-Channel Bipolar Montage (Background)
ax2 = axes[0, 1]
offsets = np.arange(18) * 3.0
for ch_i in range(18):
    ax2.plot(t_proc, clean_bg[ch_i] + offsets[ch_i], lw=0.7, color='navy')
ax2.set_title("B. Harmonized 18-Ch Double-Banana (Background, Causal 256 Hz)", fontsize=11, fontweight='bold')
ax2.set_yticks(offsets)
ax2.set_yticklabels(ChannelMapper.TARGET_CHANNELS, fontsize=7)
ax2.set_xlabel("Time (s)")
ax2.grid(True, alpha=0.3)

# Panel 3: Power Spectral Density (Raw vs Filtered)
ax3 = axes[1, 0]
from scipy import signal as sp_signal
f_raw, p_raw = sp_signal.welch(raw_bg[0], fs=fs_orig, nperseg=1024)
f_filt, p_filt = sp_signal.welch(montage_bg[0], fs=fs_orig, nperseg=1024)
f_clean, p_clean = sp_signal.welch(clean_bg[0], fs=256.0, nperseg=512)

ax3.semilogy(f_raw, p_raw, label=f"Raw Referential ({fs_orig:.0f} Hz)", color='gray', lw=1.0)
ax3.semilogy(f_clean, p_clean, label="Causal Filtered + Resampled (256 Hz)", color='crimson', lw=1.2)
ax3.axvline(50.0, color='darkgreen', ls='--', lw=1.0, label="50 Hz Notch")
ax3.axvline(0.5, color='darkorange', ls=':', lw=1.0, label="0.5 Hz Highpass")
ax3.axvline(45.0, color='purple', ls=':', lw=1.0, label="45 Hz Lowpass")
ax3.set_xlim([0, 100])
ax3.set_title("C. Spectral Density & Filter Response (FP1-F7)", fontsize=11, fontweight='bold')
ax3.set_xlabel("Frequency (Hz)")
ax3.set_ylabel("PSD (uV^2 / Hz)")
ax3.legend(fontsize=8)
ax3.grid(True, alpha=0.3)

# Panel 4: Seizure vs Background Amplitude Profile
ax4 = axes[1, 1]
ax4.plot(t_proc, clean_bg[0], label="Background (FP1-F7)", color='blue', alpha=0.7, lw=0.9)
ax4.plot(t_proc, clean_sz[0], label="Ictal Seizure (FP1-F7)", color='red', alpha=0.8, lw=1.1)
ax4.set_title("D. Ictal Rhythm vs Background Dynamic Range", fontsize=11, fontweight='bold')
ax4.set_xlabel("Time (s)")
ax4.set_ylabel("Normalized Amplitude (z-score)")
ax4.legend(fontsize=8)
ax4.grid(True, alpha=0.3)

# Panel 5: Full 18-Channel Ictal Seizure Montage (1150s - 1160s)
ax5 = axes[2, 0]
for ch_i in range(18):
    ax5.plot(t_proc, clean_sz[ch_i] + offsets[ch_i], lw=0.8, color='crimson')
ax5.set_title("E. Full 18-Ch Montage during Ictal Discharge (Seizure)", fontsize=11, fontweight='bold')
ax5.set_yticks(offsets)
ax5.set_yticklabels(ChannelMapper.TARGET_CHANNELS, fontsize=7)
ax5.set_xlabel("Time (s)")
ax5.grid(True, alpha=0.3)

# Panel 6: Derivation Matrix Sparsity and Polarity
ax6 = axes[2, 1]
M = mapper.transformation_matrix
im = ax6.imshow(M, cmap='coolwarm', aspect='auto', vmin=-1, vmax=1)
ax6.set_title("F. Linear Derivation Matrix Polarity (18 x N_raw)", fontsize=11, fontweight='bold')
ax6.set_xlabel("Raw Loaded Channel Index")
ax6.set_ylabel("Target Bipolar Derivation")
ax6.set_yticks(range(18))
ax6.set_yticklabels(ChannelMapper.TARGET_CHANNELS, fontsize=7)
plt.colorbar(im, ax=ax6, orientation='vertical', fraction=0.046, pad=0.04)

fig_path = os.path.join(output_dir, "montage_and_preprocessing_verification.png")
plt.savefig(fig_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"Montage and preprocessing verification figure saved: {fig_path}")
