"""
Live EEG Signal Analysis Dashboard

Reads raw EEG over serial from a Backyard Brains SpikerBox-style device, applies
a live bandpass + 60Hz notch filter (scipy sosfilt), extracts Welch PSD band
powers (Delta/Theta/Alpha/Beta/LowGamma/HighGamma), and visualizes everything in
real time across 4 panels: raw filtered signal, band power trends, incremental
PCA, and periodic t-SNE — plus an experimental feature that auto-presses spacebar
on detected blink-amplitude spikes (the feature meant to drive EEG Flappy Bird).

Status: works on real SpikerBox hardware; the dynamic spike threshold
(SPIKE_THRESHOLD_STD_FACTOR / MIN_ABSOLUTE_SPIKE_AMPLITUDE) may need live tuning
against your own blink amplitudes for reliable detection. Spike detection now
scans every sample in each per-frame chunk against a rolling ~1s baseline (not
just the latest sample), so it arms in under a second and doesn't miss spikes
that land between animation frames.
"""

import os
import serial
import time
import collections
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from scipy.fft import rfft, rfftfreq
from scipy.signal import butter, iirnotch, sosfilt, sosfilt_zi, welch
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import IncrementalPCA
from sklearn.manifold import TSNE
import datetime
from pynput.keyboard import Key, Controller as KeyboardController

# --- User Configuration ---
# Override via environment variable rather than editing this file, e.g.:
#   Windows:      set EEG_SERIAL_PORT=COM5
#   macOS/Linux:  export EEG_SERIAL_PORT=/dev/tty.usbmodem14201
SERIAL_PORT = os.environ.get("EEG_SERIAL_PORT", "COM8")
BAUD_RATE = 230400
PACKET_SIZE = 2
MARKER_MASK = 0x80
VALUE_MASK_BYTE1 = 0x07
SYNC_TIMEOUT_S = 0.25

ESTIMATED_SAMPLING_RATE_HZ = 11520.0
NYQUIST_FREQ = ESTIMATED_SAMPLING_RATE_HZ / 2.0
FILTER_LOWCUT_HZ = 0.5
FILTER_HIGHCUT_HZ = 70.0
ENABLE_NOTCH_FILTER = True
NOTCH_FREQ_HZ = 60.0
NOTCH_QUALITY_FACTOR = 30.0

RAW_DATA_BUFFER_SECONDS = 1.5
FILTERED_DATA_BUFFER_SIZE = int(ESTIMATED_SAMPLING_RATE_HZ * RAW_DATA_BUFFER_SECONDS)
SERIAL_READ_BUFFER_SECONDS = 0.25
SERIAL_READ_BUFFER_SIZE = int(ESTIMATED_SAMPLING_RATE_HZ * SERIAL_READ_BUFFER_SECONDS)

serial_read_buffer = collections.deque(maxlen=SERIAL_READ_BUFFER_SIZE)
filtered_data_buffer = collections.deque(maxlen=FILTERED_DATA_BUFFER_SIZE)
initial_fill_value = np.nan
for _ in range(FILTERED_DATA_BUFFER_SIZE):
    filtered_data_buffer.append(initial_fill_value)

FEATURE_WINDOW_SECONDS = 0.5
FEATURE_WINDOW_SIZE = int(ESTIMATED_SAMPLING_RATE_HZ * FEATURE_WINDOW_SECONDS)
FEATURE_UPDATE_INTERVAL_SAMPLES = int(ESTIMATED_SAMPLING_RATE_HZ / 3)

N_PCA_COMPONENTS = 2
N_TSNE_COMPONENTS = 2
MAX_FEATURE_VECTORS = 100
TSNE_MAX_POINTS = MAX_FEATURE_VECTORS
feature_vectors_buffer = collections.deque(maxlen=MAX_FEATURE_VECTORS)
pca_results_buffer = collections.deque(maxlen=MAX_FEATURE_VECTORS)
tsne_results_buffer = collections.deque(maxlen=MAX_FEATURE_VECTORS)
NUM_BANDS = 6
band_names = ['Delta', 'Theta', 'Alpha', 'Beta', 'LowGamma', 'HighGamma']
band_power_history = collections.deque(maxlen=MAX_FEATURE_VECTORS)

initial_pca_fill = (np.nan, np.nan) if N_PCA_COMPONENTS >= 2 else np.nan
initial_tsne_fill = (np.nan, np.nan)
initial_band_power_fill = [np.nan] * NUM_BANDS
for _ in range(MAX_FEATURE_VECTORS):
    pca_results_buffer.append(initial_pca_fill)
    tsne_results_buffer.append(initial_tsne_fill)
    band_power_history.append(initial_band_power_fill)

ipca = IncrementalPCA(n_components=N_PCA_COMPONENTS)
scaler = StandardScaler()
tsne_model = TSNE(n_components=N_TSNE_COMPONENTS, perplexity=min(25, MAX_FEATURE_VECTORS-1 if MAX_FEATURE_VECTORS >1 else 25),
                  learning_rate='auto', init='pca', max_iter=250, random_state=42, method='barnes_hut')

MIN_FEATURES_FOR_INITIAL_FIT = 20
features_for_fitting_scaler = []
features_for_fitting_ipca = []
has_fitted_scaler = False
has_fitted_ipca = False

TSNE_UPDATE_INTERVAL_SECONDS = 7
last_tsne_update_time = 0
tsne_data_to_plot_cache = np.array([])

ENABLE_AUTO_SPIKE_DETECTION = False
SPIKE_THRESHOLD_STD_FACTOR = 5.0
SPIKE_REFRACTORY_PERIOD_S = 0.75
SPIKE_BASELINE_WINDOW_S = 1.0
SPIKE_BASELINE_WINDOW_SAMPLES = int(ESTIMATED_SAMPLING_RATE_HZ * SPIKE_BASELINE_WINDOW_S)
# The detector must see at least this fraction of a real baseline window (in
# actual signal samples, i.e. ~0.5 s at ESTIMATED_SAMPLING_RATE_HZ) before it arms.
SPIKE_BASELINE_MIN_FILL_FRACTION = 0.5
MIN_ABSOLUTE_SPIKE_AMPLITUDE = 15.0
SPIKE_INDICATOR_FRAMES = 12

# --- Blink (EOG) artifact rejection ---------------------------------------
# A blink is a huge, slow, monophasic deflection. It sits inside the 0.5-70 Hz
# passband, so the bandpass cannot remove it, and because power scales with
# amplitude squared a single blink dumps enormous energy into Delta and Theta.
# That is exactly what makes the band-power traces jump every time you blink,
# and it propagates straight into PCA and t-SNE: without rejection the dominant
# axis of the "neural manifold" is really just how recently you blinked.
#
# Rejection here is amplitude-threshold interpolation, the standard first-pass
# approach: samples whose absolute deviation from the window median exceeds the
# threshold are marked as artifact, the marked runs are padded outward slightly
# to catch the shoulders of the deflection, and the signal is linearly
# interpolated across them before feature extraction. The raw trace stays
# untouched, so you can still see the blink on the oscilloscope panel; only the
# features fed to Welch/PCA/t-SNE are cleaned.
ENABLE_BLINK_REJECTION = True
BLINK_REJECT_THRESHOLD = 60.0     # absolute deviation from median counted as EOG
# Kept small deliberately: the feature window is only FEATURE_WINDOW_SECONDS
# (0.5 s) long, so 0.06 s of padding per side would burn 24% of the window on
# padding alone and push almost every window past the drop threshold.
BLINK_REJECT_PAD_S = 0.02         # widen each artifact run by this much per side
# Interpolation is only trustworthy for artifacts that occupy a small slice of
# the window. Past this fraction there is not enough clean signal left to
# reconstruct from, and interpolating anyway smears energy into Alpha/Beta and
# fabricates a spectrum that was never measured. Heavily contaminated windows
# are dropped instead, which is what epoch rejection does in standard EEG
# preprocessing: the band traces hold flat across the blink rather than lying.
BLINK_MAX_INTERP_FRACTION = 0.25
blink_samples_rejected = 0        # running count, shown on the dashboard
blink_windows_dropped = 0

keyboard_controller = None
last_spike_time = 0
spike_event_count = 0
spike_indicator_frames_left = 0
spike_detection_baseline_buffer = collections.deque(maxlen=SPIKE_BASELINE_WINDOW_SAMPLES)

sos_bandpass = butter(N=3, Wn=[FILTER_LOWCUT_HZ / NYQUIST_FREQ, FILTER_HIGHCUT_HZ / NYQUIST_FREQ],
                      btype='bandpass', analog=False, output='sos')
if ENABLE_NOTCH_FILTER:
    b_notch, a_notch = iirnotch(w0=NOTCH_FREQ_HZ / NYQUIST_FREQ, Q=NOTCH_QUALITY_FACTOR)
    sos_notch = np.atleast_2d(np.concatenate((b_notch, a_notch)))
    zi_notch_global = sosfilt_zi(sos_notch)
else:
    sos_notch = None; zi_notch_global = None
zi_bandpass_global = sosfilt_zi(sos_bandpass)

fig = plt.figure(figsize=(16, 12))
gs = fig.add_gridspec(4, 1, height_ratios=[2, 2, 3, 3])
ax_raw = fig.add_subplot(gs[0])
ax_bands = fig.add_subplot(gs[1])
ax_pca = fig.add_subplot(gs[2])
ax_tsne = fig.add_subplot(gs[3])
fig.tight_layout(pad=3.0, h_pad=4.0)

x_for_filtered_plot = np.arange(FILTERED_DATA_BUFFER_SIZE)
line_filtered, = ax_raw.plot(x_for_filtered_plot, list(filtered_data_buffer), color='deepskyblue', linewidth=0.9)
ax_raw.set_ylim(-75, 75); ax_raw.set_xlim(0, FILTERED_DATA_BUFFER_SIZE -1)
ax_raw.set_title("Live Filtered EEG Data"); ax_raw.set_ylabel("Amplitude (Filtered)")
ax_raw.set_xlabel(f"Time (samples, last ~{RAW_DATA_BUFFER_SECONDS:.1f}s at {ESTIMATED_SAMPLING_RATE_HZ:.0f} Hz)")
ax_raw.grid(True, linestyle=':', alpha=0.6)
dynamic_ylim_text_raw = ax_raw.text(0.01, 0.95, '', transform=ax_raw.transAxes, fontsize=9, ha='left', va='top', bbox=dict(boxstyle='round,pad=0.3', fc='lightyellow', alpha=0.7))
spike_indicator_text = ax_raw.text(0.99, 0.95, '', transform=ax_raw.transAxes, fontsize=12, ha='right', va='top',
                                   color='white', bbox=dict(boxstyle='round,pad=0.35', fc='crimson', alpha=0.9))

band_lines = []
band_colors = ['blue', 'green', 'red', 'purple', 'orange', 'saddlebrown']
for i in range(NUM_BANDS):
    line, = ax_bands.plot([], [], color=band_colors[i], label=band_names[i], linewidth=1.5)
    band_lines.append(line)
ax_bands.set_ylim(-12, 5); ax_bands.set_xlim(0, MAX_FEATURE_VECTORS -1 if MAX_FEATURE_VECTORS >1 else 1)
ax_bands.set_title("Log Power Bands Over Time"); ax_bands.set_ylabel("Log10 Power")
ax_bands.legend(loc='upper right', fontsize='medium'); ax_bands.grid(True, linestyle=':', alpha=0.6)
ax_bands.set_xlabel("Feature Window Index")
blink_reject_text = ax_bands.text(0.01, 0.95, '', transform=ax_bands.transAxes, fontsize=9,
                                  ha='left', va='top',
                                  bbox=dict(boxstyle='round,pad=0.3', fc='lightcyan', alpha=0.75))

pca_scatter = ax_pca.scatter([], [], c=[], cmap='viridis_r', alpha=0.65, s=30, vmin=0, vmax=MAX_FEATURE_VECTORS)
ax_pca.set_title(f"PCA of EEG Features ({N_PCA_COMPONENTS}D)"); ax_pca.set_xlabel("PC1"); ax_pca.set_ylabel("PC2" if N_PCA_COMPONENTS >=2 else "")
ax_pca.grid(True, linestyle=':', alpha=0.6); ax_pca.set_ylim(-4, 4); ax_pca.set_xlim(-4,4)
dynamic_ylim_text_pca = ax_pca.text(0.01, 0.95, '', transform=ax_pca.transAxes, fontsize=9, ha='left', va='top', bbox=dict(boxstyle='round,pad=0.3', fc='lightyellow', alpha=0.7))

tsne_scatter = ax_tsne.scatter([], [], c=[], cmap='plasma_r', alpha=0.7, s=35, vmin=0, vmax=MAX_FEATURE_VECTORS)
ax_tsne.set_title("t-SNE of EEG Features (2D)"); ax_tsne.set_xlabel("t-SNE Dim 1"); ax_tsne.set_ylabel("t-SNE Dim 2")
ax_tsne.grid(True, linestyle=':', alpha=0.6)
dynamic_ylim_text_tsne = ax_tsne.text(0.01, 0.95, '', transform=ax_tsne.transAxes, fontsize=9, ha='left', va='top', bbox=dict(boxstyle='round,pad=0.3', fc='lightyellow', alpha=0.7))

ser = None; is_running = True; print_debug = False

def connect_serial():
    global ser
    try:
        ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=0.005)
        print(f"Connected: {SERIAL_PORT} @ {BAUD_RATE}bps.")
        time.sleep(0.1); ser.reset_input_buffer()
        print(f"Bytes waiting after connect/reset: {ser.in_waiting}")
        return True
    except Exception as e:
        print(f"Serial connect error ({SERIAL_PORT} @ {BAUD_RATE}bps): {e}"); return False

def find_first_byte_with_marker(s, marker, timeout):
    st = time.monotonic(); bf = bytearray()
    while time.monotonic() - st < timeout:
        if s.in_waiting > 0:
            b = s.read(1)
            if not b: continue
            bf.append(b[0])
            if (b[0] & marker) == marker: return b[0], bf[:-1]
        else: time.sleep(0.00001)
    return None, bf

def read_and_parse_one_sample(s):
    b1, _ = find_first_byte_with_marker(s, MARKER_MASK, SYNC_TIMEOUT_S)
    if b1 is None: return None
    b2_c = s.read(1)
    if not b2_c: return None
    b2 = b2_c[0]
    if (b2 & MARKER_MASK) != 0: return None
    return ((b1 & VALUE_MASK_BYTE1) << 7) | b2

def apply_filters_to_chunk(chunk, zi_bp_in, zi_n_in):
    data = np.array(chunk, dtype=float)
    f_bp, zo_bp = sosfilt(sos_bandpass, data, zi=zi_bp_in)
    if ENABLE_NOTCH_FILTER and sos_notch is not None and zi_n_in is not None:
        f_fin, zo_n = sosfilt(sos_notch, f_bp, zi=zi_n_in)
    else:
        f_fin = f_bp; zo_n = zi_n_in
    return f_fin, zo_bp, zo_n

def suppress_blink_artifacts(sig, threshold=None, fs=None, pad_s=None):
    """Linearly interpolate across supra-threshold EOG deflections.

    Returns (cleaned_signal, n_samples_replaced). If nothing crosses threshold
    the input array is returned untouched. If the artifact swallows essentially
    the whole window there is nothing clean left to interpolate from, so the
    window is returned as-is and the caller can decide to drop it.
    """
    threshold = BLINK_REJECT_THRESHOLD if threshold is None else threshold
    fs = ESTIMATED_SAMPLING_RATE_HZ if fs is None else fs
    pad_s = BLINK_REJECT_PAD_S if pad_s is None else pad_s

    sig = np.asarray(sig, dtype=float)
    if sig.size < 3:
        return sig, 0

    # Median, not mean: a large blink drags the mean toward itself and would
    # partially hide the very deviation being measured.
    centre = np.median(sig)
    bad = np.abs(sig - centre) > threshold
    if not bad.any():
        return sig, 0

    # Widen each flagged run so the rising/falling shoulders of the blink, which
    # sit under the threshold but are still artifact, get replaced too.
    pad = max(1, int(fs * pad_s))
    idx = np.flatnonzero(bad)
    widened = np.zeros_like(bad)
    for i in idx:
        widened[max(0, i - pad):min(sig.size, i + pad + 1)] = True

    good = ~widened
    if good.sum() < max(3, int(0.2 * sig.size)):
        # Almost nothing survives; interpolating would invent the whole window.
        return sig, int(widened.sum())

    cleaned = sig.copy()
    cleaned[widened] = np.interp(np.flatnonzero(widened), np.flatnonzero(good), sig[good])
    return cleaned, int(widened.sum())


def extract_features_from_filtered(window):
    global print_debug, band_names, NUM_BANDS, ESTIMATED_SAMPLING_RATE_HZ, NYQUIST_FREQ, FEATURE_WINDOW_SIZE
    global NOTCH_FREQ_HZ, FILTER_HIGHCUT_HZ, FILTER_LOWCUT_HZ, ENABLE_NOTCH_FILTER, animation_frame_count

    # `window` may arrive as a list or as a numpy array (the blink-rejection path
    # returns an array), so length-check it explicitly rather than with `not`,
    # which is ambiguous for arrays.
    if window is None or len(window) < int(ESTIMATED_SAMPLING_RATE_HZ * 0.05):
        return None
    sig = np.array(window, dtype=float); sig = sig[~np.isnan(sig)]
    
    min_len_for_analysis = int(ESTIMATED_SAMPLING_RATE_HZ * 0.1) 
    if len(sig) < min_len_for_analysis:
        return None
    
    N = len(sig)
    N_welch_nperseg = N 
    
    if N_welch_nperseg < 4:
        return None

    lg_upper = (NOTCH_FREQ_HZ - 5) if ENABLE_NOTCH_FILTER else min(55, FILTER_HIGHCUT_HZ - 1)
    hg_lower = (NOTCH_FREQ_HZ + 5) if ENABLE_NOTCH_FILTER else min(65, FILTER_HIGHCUT_HZ - 1)
    hg_upper = FILTER_HIGHCUT_HZ
    if hg_lower >= hg_upper:
        hg_lower = hg_upper - min(5, hg_upper-0.1)
        if hg_lower < ( (NOTCH_FREQ_HZ + 5) if ENABLE_NOTCH_FILTER else 65 ):
             hg_lower = (NOTCH_FREQ_HZ + 5) if ENABLE_NOTCH_FILTER else 65
        if hg_lower >= hg_upper:
             hg_lower = hg_upper

    bands_def = {
        'Delta': (0.5, 4), 'Theta': (4, 8), 'Alpha': (8, 13), 'Beta': (13, 30),
        'LowGamma': (30, lg_upper),
        'HighGamma': (hg_lower, hg_upper)
    }

    try:
        freqs, psd = welch(sig, fs=ESTIMATED_SAMPLING_RATE_HZ, nperseg=N_welch_nperseg,
                           nfft=N_welch_nperseg, 
                           scaling='density', noverlap=N_welch_nperseg // 2)
    except ValueError:
        return None

    powers = []
    df = freqs[1] - freqs[0] if len(freqs) > 1 else 1.0 

    for name in band_names:
        if name not in bands_def: powers.append(-12.0); continue
        low, high = bands_def[name]
        
        if high <= low or high > NYQUIST_FREQ + 1 or low < 0 : 
            powers.append(-12.0)
            continue
        
        idx = np.where((freqs >= low) & (freqs <= high))[0]
        if len(idx) > 0:
            p = np.sum(psd[idx]) * df 
            powers.append(np.log10(p) if p > 1e-12 else -12.0)
        else:
            powers.append(-12.0)
    
    if len(powers) != NUM_BANDS:
        return None

    var = np.var(sig); mean = np.mean(sig)
    fv = np.array(powers + [mean, np.log10(var) if var > 1e-9 else -9.0])
    
    if np.any(np.isnan(fv)) or np.any(np.isinf(fv)):
        return None
    return fv

current_zi_bandpass = zi_bandpass_global
current_zi_notch = zi_notch_global if ENABLE_NOTCH_FILTER else None
raw_samples_since_last_feature = 0
animation_frame_count = 0
last_ylim_update_time = 0

def check_for_spike_and_trigger_key(new_filtered_samples):
    """Scan EVERY filtered sample produced since the last animation frame.

    Previously this took a single scalar (the last sample of the frame), so the
    baseline deque filled at one value per *frame* instead of one per *sample*:
    the 50%-full arming condition needed 5760 frames (~5 minutes at 20 fps) and
    the resulting "1 second baseline" was really a multi-minute, 20 Hz-decimated
    sketch of the signal. Everything that peaked between frame boundaries -- i.e.
    almost every blink, since the serial stream runs ~576x faster than the plot
    redraws -- was invisible to the detector.

    Now the whole per-frame chunk goes in, so SPIKE_BASELINE_WINDOW_SAMPLES
    really is SPIKE_BASELINE_WINDOW_S seconds of signal and arming takes ~0.5 s.
    """
    global last_spike_time, keyboard_controller, spike_detection_baseline_buffer, ENABLE_AUTO_SPIKE_DETECTION
    global SPIKE_THRESHOLD_STD_FACTOR, SPIKE_REFRACTORY_PERIOD_S, MIN_ABSOLUTE_SPIKE_AMPLITUDE, animation_frame_count
    global spike_event_count, spike_indicator_frames_left, print_debug

    if not ENABLE_AUTO_SPIKE_DETECTION or keyboard_controller is None:
        return

    chunk = np.asarray(new_filtered_samples, dtype=float)
    chunk = chunk[~np.isnan(chunk)]
    if chunk.size == 0:
        return

    # Baseline is the *preceding* signal, computed before this chunk is folded in,
    # so a large blink can't inflate the very statistics meant to detect it.
    baseline_data = np.array(spike_detection_baseline_buffer, dtype=float)
    spike_detection_baseline_buffer.extend(chunk.tolist())

    if baseline_data.size < SPIKE_BASELINE_WINDOW_SAMPLES * SPIKE_BASELINE_MIN_FILL_FRACTION:
        return

    current_time = time.monotonic()
    if (current_time - last_spike_time) < SPIKE_REFRACTORY_PERIOD_S:
        return

    baseline_mean = np.mean(baseline_data)
    baseline_std = np.std(baseline_data)

    if baseline_std < 1e-2 : baseline_std = 1e-2

    threshold_value_std_component = SPIKE_THRESHOLD_STD_FACTOR * baseline_std
    threshold_value = baseline_mean + threshold_value_std_component
    effective_min_abs_spike = max(MIN_ABSOLUTE_SPIKE_AMPLITUDE, 2.5 * baseline_std)

    # Vectorised per-sample test over the whole chunk (was: one scalar per frame).
    heights = chunk - baseline_mean
    crossings = np.nonzero((chunk > threshold_value) & (heights > effective_min_abs_spike))[0]

    if print_debug:
        peak_val = float(np.max(chunk))
        print(f"SpikeDet Check: n={chunk.size}, PeakVal={peak_val:.2f}, Mean={baseline_mean:.2f}, STD={baseline_std:.2f}, "
              f"Thresh={threshold_value:.2f} (Factor*STD: {threshold_value_std_component:.2f}), "
              f"MinAbsHeightReq={effective_min_abs_spike:.2f}, "
              f"ActualHeight={(peak_val - baseline_mean):.2f}")

    if crossings.size > 0:
        idx = int(crossings[0])
        current_eeg_value = float(chunk[idx])
        # Sub-frame timing: how far into this chunk the crossing actually happened.
        spike_time = current_time - (chunk.size - 1 - idx) / ESTIMATED_SAMPLING_RATE_HZ
        timestamp_event = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        print(f"--- AUTO-SPIKE DETECTED at {timestamp_event}! Val: {current_eeg_value:.2f} > Thresh: {threshold_value:.2f} ---")

        print(">>> ATTEMPTING TO PRESS SPACEBAR! Ensure game window is ACTIVE & FOCUSED! <<<")
        try:
            keyboard_controller.press(Key.space)
            time.sleep(0.05)
            keyboard_controller.release(Key.space)
            print("--- Spacebar Press/Release command sent by pynput. Check game! ---")
            last_spike_time = spike_time
            spike_event_count += 1
            spike_indicator_frames_left = SPIKE_INDICATOR_FRAMES
        except Exception as e:
            print(f"!!! ERROR trying to simulate spacebar press: {e} !!!")

def update_plots(frame):
    global serial_read_buffer, filtered_data_buffer, feature_vectors_buffer, pca_results_buffer, tsne_results_buffer, band_power_history
    global ipca, scaler, raw_samples_since_last_feature, features_for_fitting_scaler, features_for_fitting_ipca
    global has_fitted_scaler, has_fitted_ipca, is_running, animation_frame_count, print_debug
    global current_zi_bandpass, current_zi_notch, last_ylim_update_time, last_tsne_update_time, tsne_data_to_plot_cache
    global spike_indicator_frames_left, blink_samples_rejected, blink_windows_dropped

    animation_frame_count += 1
    new_raw_samples = []
    if ser and ser.is_open and is_running:
        max_s = int(ESTIMATED_SAMPLING_RATE_HZ * (ani_interval_ms / 1000.0)) + int(ESTIMATED_SAMPLING_RATE_HZ * 0.05)
        for _ in range(max_s):
            s = read_and_parse_one_sample(ser)
            if s is not None: new_raw_samples.append(s)
            elif ser.in_waiting < PACKET_SIZE : break
    
    if new_raw_samples: serial_read_buffer.extend(new_raw_samples)

    processed_filtered_this_frame = []
    min_chunk = int(ESTIMATED_SAMPLING_RATE_HZ / 60)
    while len(serial_read_buffer) >= min_chunk:
        chunk = [serial_read_buffer.popleft() for _ in range(min_chunk)]
        if not chunk: break
        f_chunk, next_zi_bp, next_zi_n = apply_filters_to_chunk(chunk, current_zi_bandpass, current_zi_notch)
        current_zi_bandpass, current_zi_notch = next_zi_bp, next_zi_n
        processed_filtered_this_frame.extend(f_chunk)

    updated_artists = []

    if processed_filtered_this_frame:
        filtered_data_buffer.extend(processed_filtered_this_frame)
        line_filtered.set_ydata(list(filtered_data_buffer)) 
        updated_artists.append(line_filtered)

        if ENABLE_AUTO_SPIKE_DETECTION and processed_filtered_this_frame:
             # Pass EVERY sample filtered this frame, not just the last one.
             check_for_spike_and_trigger_key(processed_filtered_this_frame)

        raw_samples_since_last_feature += len(processed_filtered_this_frame)
        ctime = time.monotonic()
        if ctime - last_ylim_update_time > 0.5:
            valid_data = [v for v in filtered_data_buffer if not np.isnan(v)]
            if len(valid_data) > FILTERED_DATA_BUFFER_SIZE * 0.05:
                dmin, dmax = np.min(valid_data), np.max(valid_data)
                dr = dmax - dmin if dmax - dmin > 0.2 else 0.2
                pad = dr * 0.15
                ax_raw.set_ylim(dmin - pad, dmax + pad)
                dynamic_ylim_text_raw.set_text(f'Ylim: [{dmin-pad:.2f}, {dmax+pad:.2f}]')
            last_ylim_update_time = ctime

    if raw_samples_since_last_feature >= FEATURE_UPDATE_INTERVAL_SAMPLES:
        raw_samples_since_last_feature = 0
        window_for_features = list(filtered_data_buffer)[-FEATURE_WINDOW_SIZE:]
        valid_points_in_window = [p for p in window_for_features if not np.isnan(p)]
        if len(valid_points_in_window) > FEATURE_WINDOW_SIZE * 0.8:
            # Clean EOG artifacts out of the *features* only. The raw panel above
            # still plots the untouched signal, so blinks stay visible there while
            # the band powers, PCA and t-SNE stop being driven by them.
            drop_window = False
            if ENABLE_BLINK_REJECTION:
                cleaned, n_rejected = suppress_blink_artifacts(valid_points_in_window)
                if n_rejected:
                    blink_samples_rejected += n_rejected
                    if n_rejected > BLINK_MAX_INTERP_FRACTION * len(valid_points_in_window):
                        drop_window = True
                        blink_windows_dropped += 1
                valid_points_in_window = cleaned
            features = None if drop_window else extract_features_from_filtered(valid_points_in_window)
            if features is not None and len(features) == (NUM_BANDS + 2):
                band_power_history.append(features[:NUM_BANDS])
                if band_lines[0] not in updated_artists : updated_artists.extend(band_lines)

                if not has_fitted_scaler:
                    features_for_fitting_scaler.append(features)
                    if len(features_for_fitting_scaler) >= MIN_FEATURES_FOR_INITIAL_FIT:
                        scaler.fit(np.array(features_for_fitting_scaler)); has_fitted_scaler = True
                        print("Scaler fitted."); features_for_fitting_scaler = []
                
                if has_fitted_scaler and not has_fitted_ipca:
                    scaled_f = scaler.transform(features.reshape(1, -1))
                    features_for_fitting_ipca.append(scaled_f.flatten())
                    if len(features_for_fitting_ipca) >= MIN_FEATURES_FOR_INITIAL_FIT:
                        ipca.partial_fit(np.array(features_for_fitting_ipca)); has_fitted_ipca = True
                        print("IPCA fitted."); features_for_fitting_ipca = []
                
                if has_fitted_scaler and has_fitted_ipca:
                    scaled_f = scaler.transform(features.reshape(1, -1))
                    feature_vectors_buffer.append(scaled_f.flatten())
                    pca_transformed = ipca.partial_fit(scaled_f).transform(scaled_f)[0]
                    pca_results_buffer.append(tuple(pca_transformed) if N_PCA_COMPONENTS >=2 else pca_transformed[0])
                    if pca_scatter not in updated_artists: updated_artists.append(pca_scatter)
                    
                    ctime = time.monotonic()
                    if ctime - last_tsne_update_time > TSNE_UPDATE_INTERVAL_SECONDS:
                        if len(feature_vectors_buffer) >= max(MIN_FEATURES_FOR_INITIAL_FIT, tsne_model.perplexity + 5) :
                            current_features_for_tsne = np.array(list(feature_vectors_buffer))[-TSNE_MAX_POINTS:]
                            try:
                                tsne_embedding = tsne_model.fit_transform(current_features_for_tsne)
                                tsne_data_to_plot_cache = tsne_embedding
                            except Exception as e: print(f"t-SNE error: {e}")
                        last_tsne_update_time = ctime
    
    bp_data = np.array(list(band_power_history)).T 
    if bp_data.ndim == 2 and bp_data.shape[0] == NUM_BANDS and bp_data.shape[1] > 0:
        x_band_plot = np.arange(bp_data.shape[1])
        for i, line in enumerate(band_lines):
            line.set_data(x_band_plot, bp_data[i,:])
        ax_bands.set_xlim(0, bp_data.shape[1] -1 if bp_data.shape[1]>1 else 1)
        all_finite_powers = bp_data[np.isfinite(bp_data)]
        if all_finite_powers.size > 0:
            min_pow, max_pow = np.min(all_finite_powers), np.max(all_finite_powers)
            if max_pow - min_pow < 1.0:
                 mid_pow = (max_pow + min_pow) / 2
                 min_pow, max_pow = mid_pow - 2.5, mid_pow + 2.5
            ax_bands.set_ylim(min_pow - 0.5, max_pow + 0.5)
        else: ax_bands.set_ylim(-12, 5)

    if has_fitted_ipca and len(pca_results_buffer) > 0:
        pca_data_np = np.array(list(pca_results_buffer))
        valid_pca = pca_data_np[~np.isnan(pca_data_np).any(axis=1)]
        if valid_pca.shape[0] > 0:
            pca_scatter.set_offsets(valid_pca[:, :N_PCA_COMPONENTS])
            pca_scatter.set_array(np.arange(valid_pca.shape[0]))
            if animation_frame_count % 10 == 0: update_scatter_plot_limits(ax_pca, valid_pca, dynamic_ylim_text_pca, "PCA")

    if tsne_data_to_plot_cache.shape[0] > 0:
        valid_tsne = tsne_data_to_plot_cache[~np.isnan(tsne_data_to_plot_cache).any(axis=1)]
        if valid_tsne.shape[0] > 0:
            tsne_scatter.set_offsets(valid_tsne)
            tsne_scatter.set_array(np.arange(valid_tsne.shape[0]))
            if animation_frame_count % 10 == 0: update_scatter_plot_limits(ax_tsne, valid_tsne, dynamic_ylim_text_tsne, "tSNE")
            if tsne_scatter not in updated_artists: updated_artists.append(tsne_scatter)

    if ENABLE_BLINK_REJECTION:
        blink_reject_text.set_text(
            f"Blink rejection ON  (thr {BLINK_REJECT_THRESHOLD:.0f}, "
            f"{blink_samples_rejected} samples interpolated, "
            f"{blink_windows_dropped} windows dropped)")
    else:
        blink_reject_text.set_text("Blink rejection OFF  (EOG artifacts feed the features)")
    if blink_reject_text not in updated_artists:
        updated_artists.append(blink_reject_text)

    if spike_indicator_frames_left > 0:
        spike_indicator_text.set_text(f"BLINK SPIKE #{spike_event_count}  ->  SPACEBAR SENT")
        spike_indicator_frames_left -= 1
    elif spike_indicator_text.get_text():
        spike_indicator_text.set_text('')
    if spike_indicator_text not in updated_artists: updated_artists.append(spike_indicator_text)

    return updated_artists

def update_scatter_plot_limits(ax, data, text_artist, plot_name):
    if data.shape[0] < 2: return
    min_d0, max_d0 = np.min(data[:,0]), np.max(data[:,0])
    min_d1, max_d1 = np.min(data[:,1]), np.max(data[:,1])
    range_d0 = max_d0 - min_d0; range_d1 = max_d1 - min_d1
    p0 = range_d0 * 0.1 if range_d0 > 0.01 else 0.1
    p1 = range_d1 * 0.1 if range_d1 > 0.01 else 0.1
    ax.set_xlim(min_d0 - p0, max_d0 + p0); ax.set_ylim(min_d1 - p1, max_d1 + p1)
    text_artist.set_text(f'X:[{min_d0-p0:.1f},{max_d0+p0:.1f}] Y:[{min_d1-p1:.1f},{max_d1+p1:.1f}]')

def on_close_event(evt): global is_running; print("Plot closed. Stopping."); is_running = False

ani_interval_ms = 50

def build_control_panel():
    """Small separate window: blink-rejection on/off plus its threshold slider."""
    from matplotlib.widgets import CheckButtons, Slider

    ctrl_fig = plt.figure("EEG Dashboard Controls", figsize=(5.2, 2.0))
    ctrl_fig.subplots_adjust(left=0.30, right=0.95, top=0.85, bottom=0.30)

    ax_check = ctrl_fig.add_axes([0.03, 0.55, 0.24, 0.32])
    ax_check.set_frame_on(False)
    check = CheckButtons(ax_check, ['Blink rejection'], [ENABLE_BLINK_REJECTION])

    ax_slider = ctrl_fig.add_axes([0.33, 0.30, 0.60, 0.14])
    slider = Slider(ax_slider, 'Reject above', 10.0, 250.0,
                    valinit=BLINK_REJECT_THRESHOLD, valstep=5.0)

    ctrl_fig.text(0.03, 0.10,
                  "Lower = more aggressive. Raw trace is never modified;\n"
                  "only the features feeding band power / PCA / t-SNE are cleaned.",
                  fontsize=7.5, va='bottom')

    def on_check(_label):
        globals()['ENABLE_BLINK_REJECTION'] = not ENABLE_BLINK_REJECTION
        print(f"Blink rejection {'ON' if ENABLE_BLINK_REJECTION else 'OFF'}")

    def on_slide(val):
        globals()['BLINK_REJECT_THRESHOLD'] = float(val)

    check.on_clicked(on_check)
    slider.on_changed(on_slide)
    return ctrl_fig, check, slider


def main():
    """Connect to the SpikerBox and run the live 4-panel dashboard."""
    global keyboard_controller, ENABLE_AUTO_SPIKE_DETECTION

    import argparse
    parser = argparse.ArgumentParser(description="Live EEG Signal Analysis Dashboard")
    parser.add_argument('--port', default=SERIAL_PORT,
                        help=f'Serial port for the SpikerBox (default: {SERIAL_PORT}, '
                             'or set the EEG_SERIAL_PORT env var)')
    parser.add_argument('--auto-spike', action='store_true',
                        help='Enable the blink-spike detector that presses spacebar '
                             '(the trigger that drives EEG Flappy Bird)')
    parser.add_argument('--debug', action='store_true',
                        help='Print per-frame spike-detector statistics')
    args = parser.parse_args()

    globals()['SERIAL_PORT'] = args.port
    globals()['print_debug'] = args.debug

    if args.auto_spike:
        ENABLE_AUTO_SPIKE_DETECTION = True
        try:
            keyboard_controller = KeyboardController()
            print("Auto blink-spike -> spacebar ENABLED. Keep the game window focused.")
        except Exception as e:
            print(f"Could not create a keyboard controller ({e}); auto-spike disabled.")
            ENABLE_AUTO_SPIKE_DETECTION = False

    if not connect_serial():
        print("Could not open the serial port. Check the cable, the port name, and that "
              "nothing else (Arduino IDE, another script) is holding it open.")
        return

    fig.canvas.mpl_connect('close_event', on_close_event)

    # Control panel lives in its own small window rather than stealing space from
    # the four data panels (and so that importing this module for offline demo
    # rendering doesn't create any widgets).
    ctrl = build_control_panel()
    globals()['_ctrl'] = ctrl  # widgets are GC-sensitive; keep them alive

    # cache_frame_data=False: this is an unbounded live stream, so matplotlib
    # must not retain every frame's artists.
    ani = animation.FuncAnimation(fig, update_plots, interval=ani_interval_ms,
                                  blit=False, cache_frame_data=False)
    globals()['_ani'] = ani  # keep a reference alive; FuncAnimation is GC-sensitive

    print("Dashboard running. Close the plot window to stop.")
    try:
        plt.show()
    finally:
        if ser and ser.is_open:
            ser.close()
            print("Serial port closed.")


if __name__ == '__main__':
    main()
