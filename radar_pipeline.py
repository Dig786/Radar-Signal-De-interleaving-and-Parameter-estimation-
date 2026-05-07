"""
Radar Signal De-interleaving and Parameter Estimation Pipeline
"""

import numpy as np
import os, sys

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

FS = 1_000_000
NUM_CHANNELS = 4
D_OVER_LAMBDA = 0.5

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "dsp_assignment_data")


def detect_pulses(signal, fs, smooth_len=50, threshold_factor=5.0,
                  min_pulse_samples=100, merge_gap=50):
    power = np.abs(signal) ** 2

    kernel = np.ones(smooth_len) / smooth_len
    power_smooth = np.convolve(power, kernel, mode='same')

    noise_floor = np.median(power_smooth)
    threshold = noise_floor * threshold_factor

    mask = power_smooth > threshold

    diff = np.diff(mask.astype(np.int8))
    rising = np.where(diff == 1)[0] + 1
    falling = np.where(diff == -1)[0] + 1

    if mask[0]:
        rising = np.concatenate([[0], rising])
    if mask[-1]:
        falling = np.concatenate([falling, [len(mask)]])

    n_pairs = min(len(rising), len(falling))
    pulses = []
    for i in range(n_pairs):
        s, e = rising[i], falling[i]
        if e - s >= min_pulse_samples:
            pk = np.max(power[s:e])
            pulses.append((s, e, pk))

    merged = []
    for p in pulses:
        if merged and p[0] - merged[-1][1] <= merge_gap:
            prev = merged[-1]
            merged[-1] = (prev[0], p[1], max(prev[2], p[2]))
        else:
            merged.append(p)

    return merged


def reject_echoes(pulses, fs, max_echo_delay_us=200, power_ratio_db=3.0):
    max_delay_samples = int(max_echo_delay_us * 1e-6 * fs)
    ratio_lin = 10 ** (power_ratio_db / 10)

    keep = [True] * len(pulses)
    for i in range(len(pulses)):
        if not keep[i]:
            continue
        for j in range(i + 1, len(pulses)):
            if not keep[j]:
                continue
            delay = pulses[j][0] - pulses[i][1]
            if delay > max_delay_samples:
                break
            if delay >= 0:
                if pulses[i][2] > pulses[j][2] * ratio_lin:
                    keep[j] = False
                elif pulses[j][2] > pulses[i][2] * ratio_lin:
                    keep[i] = False
                    break

    return [p for p, k in zip(pulses, keep) if k]


def estimate_carrier_freq(segment, fs):
    n = len(segment)
    nfft = max(4096, int(2 ** np.ceil(np.log2(n * 8))))

    # Hann window
    t = np.arange(n)
    window = 0.5 * (1.0 - np.cos(2.0 * np.pi * t / (n - 1)))
    windowed = segment * window

    spectrum = np.fft.fft(windowed, n=nfft)
    mag = np.abs(spectrum)

    peak_idx = np.argmax(mag)

    # parabolic interpolation for sub-bin accuracy
    if 1 <= peak_idx <= nfft - 2:
        alpha = np.log(mag[peak_idx - 1] + 1e-30)
        beta  = np.log(mag[peak_idx]     + 1e-30)
        gamma = np.log(mag[peak_idx + 1] + 1e-30)
        denom = alpha - 2.0 * beta + gamma
        if abs(denom) > 1e-30:
            delta = 0.5 * (alpha - gamma) / denom
        else:
            delta = 0.0
        refined_bin = peak_idx + delta
    else:
        refined_bin = float(peak_idx)

    fc = refined_bin * fs / nfft

    if fc > fs / 2:
        fc -= fs

    return fc


def steering_vector(theta_deg, num_elements=4, d_over_lambda=0.5):
    m = np.arange(num_elements)
    return np.exp(1j * 2.0 * np.pi * d_over_lambda * m *
                  np.sin(np.radians(theta_deg)))


def music_doa(multi_ch_segment, num_sources=1):
    M, L = multi_ch_segment.shape
    if L < M:
        return phase_diff_doa(multi_ch_segment)

    # spatial covariance with forward-backward averaging
    R = multi_ch_segment @ multi_ch_segment.conj().T / L
    J = np.fliplr(np.eye(M))
    R = 0.5 * (R + J @ R.conj() @ J)

    eigvals, eigvecs = np.linalg.eigh(R)
    En = eigvecs[:, :M - num_sources]  # noise subspace

    # coarse scan
    angles_coarse = np.arange(-90, 90.5, 0.5)
    spec_coarse = np.zeros(len(angles_coarse))
    for i, theta in enumerate(angles_coarse):
        a = steering_vector(theta, M).reshape(-1, 1)
        d = a.conj().T @ En @ En.conj().T @ a
        spec_coarse[i] = 1.0 / (np.abs(d[0, 0]) + 1e-30)

    pk = angles_coarse[np.argmax(spec_coarse)]

    # fine scan around peak
    angles_fine = np.arange(pk - 1.0, pk + 1.01, 0.02)
    spec_fine = np.zeros(len(angles_fine))
    for i, theta in enumerate(angles_fine):
        a = steering_vector(theta, M).reshape(-1, 1)
        d = a.conj().T @ En @ En.conj().T @ a
        spec_fine[i] = 1.0 / (np.abs(d[0, 0]) + 1e-30)

    return angles_fine[np.argmax(spec_fine)]


def phase_diff_doa(multi_ch_segment):
    M = multi_ch_segment.shape[0]
    phases = []
    for m in range(M - 1):
        xcorr = np.sum(multi_ch_segment[m + 1] *
                       np.conj(multi_ch_segment[m]))
        phases.append(np.angle(xcorr))
    avg_phase = np.mean(phases)
    sin_theta = avg_phase / (2.0 * np.pi * D_OVER_LAMBDA)
    sin_theta = np.clip(sin_theta, -1.0, 1.0)
    return np.degrees(np.arcsin(sin_theta))


def dbscan(features, eps, min_samples=2):
    n = features.shape[0]
    labels = -np.ones(n, dtype=int)
    visited = np.zeros(n, dtype=bool)

    diff = features[:, None, :] - features[None, :, :]
    dist = np.sqrt(np.sum(diff ** 2, axis=2))

    cluster_id = 0
    for i in range(n):
        if visited[i]:
            continue
        visited[i] = True
        nbrs = np.where(dist[i] < eps)[0]
        if len(nbrs) < min_samples:
            continue
        labels[i] = cluster_id
        queue = list(nbrs)
        qi = 0
        while qi < len(queue):
            q = queue[qi]
            if not visited[q]:
                visited[q] = True
                q_nbrs = np.where(dist[q] < eps)[0]
                if len(q_nbrs) >= min_samples:
                    queue.extend(q_nbrs.tolist())
            if labels[q] == -1:
                labels[q] = cluster_id
            qi += 1
        cluster_id += 1

    return labels


def estimate_pri(pulse_start_samples, fs):
    if len(pulse_start_samples) < 2:
        return None

    intervals_ms = np.diff(pulse_start_samples) / fs * 1000.0

    if len(intervals_ms) < 2:
        return intervals_ms[0]

    bin_w = 0.1
    lo, hi = intervals_ms.min() - bin_w, intervals_ms.max() + bin_w
    n_bins = max(int((hi - lo) / bin_w), 1)
    counts = np.zeros(n_bins)
    for v in intervals_ms:
        idx = min(int((v - lo) / bin_w), n_bins - 1)
        counts[idx] += 1

    peak_bin = np.argmax(counts)
    center = lo + (peak_bin + 0.5) * bin_w

    mask = np.abs(intervals_ms - center) < bin_w * 3
    if np.any(mask):
        return float(np.mean(intervals_ms[mask]))
    return float(np.median(intervals_ms))


def process_dataset(filepath, dataset_name, threshold_factor=5.0):
    print(f"\n{'='*65}")
    print(f"  Processing: {dataset_name}")
    print(f"{'='*65}")

    data = np.load(filepath)
    n_ch, n_samp = data.shape
    print(f"  Shape: ({n_ch}, {n_samp}), Duration: {n_samp/FS*1000:.1f} ms")

    print("\n  [Step 1] Pulse detection (envelope thresholding)...")
    ch0 = data[0, :]
    pulses = detect_pulses(ch0, FS, smooth_len=50,
                           threshold_factor=threshold_factor,
                           min_pulse_samples=100, merge_gap=50)
    print(f"    Detected: {len(pulses)} raw pulses")

    print("  [Step 2] Multipath echo rejection...")
    pulses = reject_echoes(pulses, FS)
    print(f"    Remaining: {len(pulses)} pulses")

    if not pulses:
        print("  ** No pulses detected! **")
        return []

    print("  [Step 3] Carrier frequency estimation (FFT + parabolic)...")
    print("  [Step 4] DoA estimation (MUSIC algorithm)...")
    fc_vals, doa_vals, starts = [], [], []
    for s, e, _ in pulses:
        fc_vals.append(estimate_carrier_freq(data[0, s:e], FS))
        doa_vals.append(music_doa(data[:, s:e], num_sources=1))
        starts.append(s)

    fc_arr  = np.array(fc_vals)
    doa_arr = np.array(doa_vals)
    starts_arr = np.array(starts)

    print(f"    Freq range : [{fc_arr.min():.0f}, {fc_arr.max():.0f}] Hz")
    print(f"    DoA  range : [{doa_arr.min():.1f}, {doa_arr.max():.1f}] deg")

    print("  [Step 5] De-interleaving (frequency-based clustering)...")
    fc_norm = (fc_arr / (FS / 2)).reshape(-1, 1)

    best_labels, best_nc = None, 0
    for eps in [0.05, 0.08, 0.1, 0.15, 0.2, 0.25]:
        lab = dbscan(fc_norm, eps=eps, min_samples=2)
        nc = len(set(lab)) - (1 if -1 in lab else 0)
        if 2 <= nc <= 10:
            best_labels, best_nc = lab, nc
            break
        if nc > best_nc:
            best_labels, best_nc = lab, nc

    if best_labels is None or best_nc == 0:
        best_labels = np.zeros(len(pulses), dtype=int)
        best_nc = 1

    print(f"    Frequency clusters found: {best_nc}")

    print("  [Step 6] PRI & DoA estimation per emitter...")
    emitters = []
    for cid in range(best_nc):
        mask = best_labels == cid
        if mask.sum() < 2:
            continue

        cluster_fc   = fc_arr[mask]
        cluster_doa  = doa_arr[mask]
        cluster_starts = np.sort(starts_arr[mask])

        doa_median = float(np.median(cluster_doa))

        # filter out multipath echoes by DoA deviation
        doa_inliers = np.abs(cluster_doa - doa_median) < 15.0
        if np.sum(doa_inliers) >= 2:
            doa_est = float(np.mean(cluster_doa[doa_inliers]))
            inlier_starts = np.sort(starts_arr[mask][doa_inliers])
            pri = estimate_pri(inlier_starts, FS)
            n_pulses = int(np.sum(doa_inliers))
        else:
            doa_est = doa_median
            pri = estimate_pri(cluster_starts, FS)
            n_pulses = int(mask.sum())

        emitters.append({
            'id': cid + 1,
            'fc_hz': float(np.mean(cluster_fc)),
            'pri_ms': pri,
            'doa_deg': doa_est,
            'n_pulses': n_pulses,
        })

    emitters.sort(key=lambda e: e['fc_hz'])
    for i, em in enumerate(emitters):
        em['id'] = i + 1

    return emitters


def print_results(emitters, dataset_name):
    w = 65
    print(f"\n  +{'-'*(w-2)}+")
    print(f"  | {'RESULTS: ' + dataset_name:<{w-4}} |")
    print(f"  +{'------+----------------+-----------+-----------+---------'}+")
    print(f"  |  ID  | Carrier (Hz)   | PRI (ms)  | DoA (deg) | Pulses  |")
    print(f"  +{'------+----------------+-----------+-----------+---------'}+")
    for e in emitters:
        pri_s = f"{e['pri_ms']:.3f}" if e['pri_ms'] else "N/A"
        print(f"  | {e['id']:>4} | {e['fc_hz']:>14.1f} | {pri_s:>9} | "
              f"{e['doa_deg']:>+8.2f}  | {e['n_pulses']:>7} |")
    print(f"  +{'------+----------------+-----------+-----------+---------'}+")


def main():
    print("=" * 65)
    print("  RADAR SIGNAL DE-INTERLEAVING & PARAMETER ESTIMATION")
    print("  Constraints: numpy-only (no scipy / sklearn)")
    print("=" * 65)

    datasets = [
        ("dataset_A_capture.npy", "Dataset A  (High SNR)"),
        ("dataset_B_capture.npy", "Dataset B  (Low SNR)"),
    ]

    all_results = {}
    for fname, label in datasets:
        fpath = os.path.join(DATA_DIR, fname)
        if not os.path.exists(fpath):
            print(f"\n  ERROR: {fpath} not found!")
            continue

        tf = 3.5 if "B" in fname else 5.0
        emitters = process_dataset(fpath, label, threshold_factor=tf)
        print_results(emitters, label)
        all_results[label] = emitters

    print(f"\n{'='*65}")
    print("  PIPELINE COMPLETE")
    print(f"{'='*65}")
    return all_results


if __name__ == "__main__":
    main()
