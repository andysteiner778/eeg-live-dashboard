# Live EEG Signal Analysis Dashboard

The real-time signal-processing engine behind the EEG work: streams raw EEG from a Backyard Brains SpikerBox over serial, applies a live bandpass + 60Hz notch filter with persistent filter state (scipy sosfilt), extracts Welch PSD band powers (Delta/Theta/Alpha/Beta/Low & High Gamma), and feeds them into incremental PCA plus a periodically recomputed t-SNE embedding, all drawn across a 4-panel live Matplotlib dashboard. A blink-spike detector watches the filtered signal and fires a spacebar keypress, the mechanism that drives EEG Flappy Bird.

## Run it

Requires a real Backyard Brains SpikerBox on serial. The blink-spike auto-trigger may need threshold tuning against your own blink amplitudes.

1. Install dependencies.

   ```
   pip install pyserial numpy matplotlib scipy scikit-learn
   ```
2. Connect your SpikerBox and set EEG_SERIAL_PORT to match your OS (defaults to COM8 if unset).

   ```
   # Windows
   setx EEG_SERIAL_PORT "COM5"
   
   # macOS / Linux
   export EEG_SERIAL_PORT="/dev/tty.usbmodem14201"
   ```
3. Run it.

   ```
   python eeg_live_analysis_dashboard.py
   ```
4. Watch the 4-panel live dashboard: filtered waveform, band power, incremental PCA, and periodic t-SNE. Add --auto-spike to arm the blink detector, which shows a red badge and sends a spacebar keypress on each detection (this is the trigger that drives EEG Flappy Bird). It's opt-in so the script can't hijack your keyboard by surprise.

   ```
   python eeg_live_analysis_dashboard.py --auto-spike
   python eeg_live_analysis_dashboard.py --port COM5 --debug
   ```
5. If detection feels too sensitive or not sensitive enough, adjust SPIKE_THRESHOLD_STD_FACTOR / MIN_ABSOLUTE_SPIKE_AMPLITUDE near the top of the script.

Note: The demo video above uses synthetic signal data, not a live SpikerBox capture.

Part of [my portfolio](https://andysteiner778.github.io/AndySteiner/).
