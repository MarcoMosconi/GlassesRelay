# Glasses Relay: watch your Ray-Ban Meta camera live on your laptop

```
Ray-Ban Meta ──Bluetooth/Wi-Fi──▶ Android phone (Glasses Relay app) ──Wi-Fi──▶ laptop browser
                                   I420 frames → JPEG → MJPEG server :8080      http://<phone-ip>:8080
```

You don't install anything on the laptop to watch: just open the address in any browser.
`laptop/record.py` is optional and saves every frame with timestamps.

## What you need

- Android phone running Android 12 or newer, with the **Meta AI** app installed and your glasses paired
- **Android Studio** (2025.1 or newer) on your laptop, plus a USB cable for the phone
- The phone and the laptop on the **same Wi-Fi network** (or the laptop joined to the phone's hotspot)

## One-time setup

1. **Turn on Developer Mode in the Meta AI app.** This lets an unpublished app like this one use
   the glasses without registering it with Meta. If you can't find the setting, Meta's guide is at
   https://wearables.developer.meta.com/docs/develop/. Developer Mode can switch itself off after
   Meta AI or firmware updates, so check it again if things stop working.
2. **Turn on USB debugging on the phone.** Settings → About phone → tap *Build number* 7 times,
   then Settings → System → Developer options → *USB debugging*.
3. **Open the `android/` folder in Android Studio.** Let Gradle sync; it downloads Meta's toolkit
   from Maven Central with no token needed. Plug in the phone and press **Run ▶**.

## Every time

1. Put the glasses on (hinges open) and open **Glasses Relay** on the phone.
2. First run only: tap **Connect to Meta AI**, approve in the Meta AI app, and you're sent back.
3. Tap **Start streaming**. The first time, Meta AI asks you to allow camera access; allow it.
4. On the laptop, open the address shown at the top of the app, e.g. `http://192.168.1.42:8080`.

The viewer page has **Rotate**, **Snapshot** (saves a JPEG) and **Fullscreen** buttons, plus live
resolution, fps and frame count. Several browsers can watch at the same time.

Once streaming, you can leave the app or turn the screen off: a notification shows the stream is
running and has a **Stop** button. On Android 13+, allow notifications when asked, or the stream
runs without a visible notification. Some phone brands (Xiaomi, Huawei, Samsung…) still kill
background apps aggressively; if the stream stops after a few minutes, set Glasses Relay's battery
usage to *Unrestricted* in Android settings.

## Recording on the laptop (optional)

```bash
cd laptop
python3 record.py 192.168.1.42                 # Ctrl+C to stop
python3 record.py 192.168.1.42 --seconds 60 --mp4
```

You get a folder of `frame_000001.jpg …` plus `frames.csv`, which records for each frame the
glasses' own timestamp (`glasses_pts_us`), the phone's clock and the laptop's clock. With `--mp4`
and ffmpeg installed, it also builds an `.mp4`. You can also record straight to video with
ffmpeg: `ffmpeg -i http://192.168.1.42:8080/stream -c:v libx264 out.mp4`

## Voice guidance prototype

The laptop guide keeps a short rolling buffer from `/stream`, uses laptop push-to-talk with local
Whisper transcription, asks a local Qwen2.5-VL model for one brief grounded reply, and speaks it
through the laptop's selected audio output. If the glasses are paired to the laptop as an audio
output, select them in the laptop sound settings. Audio capture stops before speech playback so the
assistant does not transcribe itself. The first version has a fixed checklist for verifying this
glasses stream setup; the model cannot mark the checklist complete. It only reports success after
the laptop has received an MJPEG frame and the relay `/status` says streaming.

```bash
cd laptop
python3 -m pip install -r ../requirements.txt
python3 guide.py http://192.168.1.42:8080
```

For glasses-microphone input, first tap **Listen on glasses** in the Android app, then run
`python3 guide.py http://192.168.1.42:8080 --glasses-mic`. Speak, then press Enter on the laptop to
submit the latest glasses transcription. The phone exposes it through the local `/transcript`
endpoint, which the laptop consumes once.

First run downloads Whisper and Qwen model weights from Hugging Face. `QWEN_MODEL` and
`WHISPER_MODEL` can select different local model names. `--no-tts` prints replies without speaking.
The Qwen2.5-VL 3B default is intended as a local starter model; performance depends on laptop memory
and hardware. Linux audio playback may need a system TTS engine such as eSpeak for `pyttsx3`.

While video is live, tap **Tap to talk on glasses** in the Android app to start Meta's experimental
on-glasses speech recognition. Tap **Stop talking** when you finish. The app displays the final
transcription and shares it with the laptop guide. The first use requires microphone permission
through Meta AI. Laptop push-to-talk with local Whisper remains available as a fallback.

## Other endpoints

| URL | What it returns |
|---|---|
| `/` | viewer page |
| `/stream` | MJPEG stream; works in OpenCV: `cv2.VideoCapture("http://ip:8080/stream")` |
| `/snapshot.jpg` | latest frame |
| `/status` | JSON: `streaming, width, height, fps, frames, viewers` |

## Settings and limits

- Resolution: 360×640, 504×896 (default) or 720×1280 (the maximum the toolkit allows). Frame rate:
  7, 15, 24 or 30 fps. Both apply the next time you tap Start.
  Meta notes that over Bluetooth a lower resolution or frame rate often looks *better* per frame.
- Meta's glasses speech recognition and microphone audio are experimental and intended for
  development/beta channels. The optional Android speech control requires the microphone permission.
- The glasses can stop the stream if they get too hot, the battery is low, or the hinges close.
  The app then shows the reason.

## Troubleshooting

- **Laptop can't open the page.** Check that both devices are on the same network. Guest or
  office Wi-Fi often blocks devices from reaching each other; the phone's hotspot always works.
- **"Glasses: … no eligible device" or the stream never starts.** Check Developer Mode, check
  that the glasses are connected in Meta AI, then close and reopen the app.
- **Gradle sync fails on the toolkit.** Check that the version in
  `android/gradle/libs.versions.toml` (`mwdat = "1.0.1"`) still exists at
  https://central.sonatype.com/artifact/com.meta.wearable/mwdat-core/versions, and bump it if not.
