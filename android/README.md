# GaitAuth for Android and iOS

The app uses Kotlin Multiplatform, Compose Multiplatform Material 3,
Coroutines and KTensorFlow 2.0. The Gradle project is in `android/`.
Both platforms package the model and its calibrated threshold directly from
`results/wisdm_cnn_owner32.tflite` and `results/wisdm_cnn_owner32.json`.

## Android

Use JDK 21 and Android SDK 37 to build an APK for Android 8 or newer.
Open `android/` in Android Studio or run:

```sh
cd android
./gradlew assembleDebug
```

APK output is `app/build/outputs/apk/debug/app-debug.apk`.
The foreground service continues collecting after the activity is backgrounded.
On Android 13 and newer, notification visibility depends on system settings.

## iOS

Use macOS, Xcode, JDK 21 and CocoaPods. The deployment target is iOS 15.
Run the following from the repository root:

```sh
cd android
./gradlew :app:podInstall
open iosApp/GaitAuth.xcworkspace
```

Select the **GaitAuth** scheme and a simulator or iPhone. For a physical
device, configure the signing team and a bundle identifier available to you
in Xcode. After modifying the Podfile, rerun `podInstall`. The CocoaPods
integration supplies the native TensorFlow Lite binaries required by
KTensorFlow. iOS runs gait collection while the app is open and stops it
when the app enters the background.

## Try a session

Tap **Начать сессию** and walk with your phone. The screen shows its first
score after collecting a 10-second window and updates every 5 seconds.
Tap **Остановить** to end the session. For live Core Motion samples use
a physical iPhone.

The model uses WISDM participant 32 as a reference profile. The score
describes how the window matches that profile. Personal enrollment, walking
detection and device access control remain separate research tasks.

## Architecture

- `app/src/commonMain` contains the domain use case, preprocessing,
  Compose screen and shared KTensorFlow adapter. The domain depends on the
  accelerometer and inference interfaces.
- `app/src/androidMain` connects SensorManager and the Android foreground
  service to the common code.
- `app/src/iosMain` connects Core Motion to the same use case. The Swift
  application in `iosApp/` hosts the Compose view controller.
- Sessions work with a 20 Hz resampled stream, reset after gaps greater than
  150 ms and apply the existing Butterworth filter and z-score normalization
  to each window before inference.

## Record and export accelerometer data

1. Tap **Записать акселерометр**. The recording runs without loading the
   classifier. Walk for at least 15 seconds to collect multiple windows.
2. Tap **Остановить**. The app shows sample count, measured frequency,
   gaps over 150 ms and the number of windows accepted by preprocessing.
   Android can continue collecting in the foreground service after the app
   is minimized. iOS finalizes the recording when the app enters the background.
3. Tap **Экспорт CSV**. On Android, choose a save location. On iOS, use the
   share sheet to save to Files or send the recording to your computer.

The CSV contains `timestamp_ns,ax_m_s2,ay_m_s2,az_m_s2`. Timestamps come
from the sensor's monotonic clock. The axes use the same convention and
units as the model input before filtering, interpolation and normalization.
Each completed session is saved to a separate app-private file. The
export button opens the most recent completed recording.

Frequency is the number of positive intervals of at most 150 ms divided
by their total duration. The window count uses the model's 20 Hz grid,
200 samples per window and a 100-sample stride. This count describes
technical continuity of the signal. Walking and identity require
separate labels.

## Compare exported recordings

From the repository root, use the Python environment with the project
requirements installed:

```sh
python -m scripts.analyze_mobile_csv \
  --android recordings/android.csv --iphone recordings/iphone.csv \
  --output-dir results/mobile_comparison
```

Repeat either option to include multiple sessions. The script writes
`summary.csv` with one row per session, `gaps.csv` with the source CSV
line and duration of each long interval, and `intervals.png` with
overlaid histograms normalized per session. The histogram and percentiles
use positive intervals of up to 150 ms. The summary reports the fraction
of positive intervals exceeding 150 ms separately.

The window counter starts a new 20 Hz grid at the first valid sample after
a clock reset, a non-finite axis value or a gap over 150 ms. Duplicate
timestamps do not add grid samples. It counts complete 200-sample windows
with a stride of 100 samples, matching the app.
