# Glasses Relay: watch your Ray-Ban Meta camera live on your laptop

```
Ray-Ban Meta ──Bluetooth/Wi-Fi──▶ Android phone (Glasses Relay app) ──Wi-Fi──▶ laptop browser
                                   I420 frames → JPEG → MJPEG server :8080      http://<phone-ip>:8080
```

You don't install anything on the laptop to watch: just open the address in any browser.
`laptop/record.py` is optional and saves every frame with timestamps.

## What you need

- Android phone running Android 12 or newer. Glasses mode also needs the **Meta AI** app and paired
  Ray-Ban Meta glasses; phone camera mode works without them.
- **Android Studio** (2025.1 or newer) on your laptop, plus a USB cable for the phone
- The phone and the laptop on the **same Wi-Fi network** (or the laptop joined to the phone's hotspot)

## One-time setup

1. For glasses mode, **turn on Developer Mode in the Meta AI app.** This lets an unpublished app like this one use
   the glasses without registering it with Meta. If you can't find the setting, Meta's guide is at
   https://wearables.developer.meta.com/docs/develop/. Developer Mode can switch itself off after
   Meta AI or firmware updates, so check it again if things stop working.
2. **Turn on USB debugging on the phone.** Settings → About phone → tap *Build number* 7 times,
   then Settings → System → Developer options → *USB debugging*.
3. **Open the `android/` folder in Android Studio.** Let Gradle sync; it downloads Meta's toolkit
   from Maven Central with no token needed. Plug in the phone and press **Run ▶**.

## Every time

1. Put the glasses on (hinges open) and open **Glasses Relay** on the phone.
2. Choose **Glasses** or **Phone camera**. For glasses mode, first run only: tap **Connect to Meta AI**,
   approve in the Meta AI app, and you're sent back.
3. Tap the matching start button. The first time,
   glasses mode asks Meta AI for camera access; phone mode asks Android for camera access.
   Both sources use the same laptop stream URL and `/stream` endpoint.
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

The single `guide.py` script keeps a rolling video buffer and polls the phone for final glasses
transcripts. After you tap **Stop talking** in the phone app, it prints the question and a short Qwen2.5-VL
location answer in the laptop terminal. The answer uses up to 30 seconds of time-spaced camera frames
as visual memory, along with recent V-JEPA action predictions. The live overlay and NOW/NEXT summaries
continue running. Adjust the visual lookback with `--memory-seconds` and `--memory-frames`.
The question and answer also appear over the video window for 12 seconds by default; change that
duration with `--answer-display-seconds`.

By default, a background V-JEPA 2 model continuously analyzes sampled video and predicts current and
near-future action categories. The latest `NOW`/`NEXT` predictions are included in Qwen's prompt on
each spoken question, alongside the actual frames. JEPA's checkpoint predicts action labels rather than
object locations, so Qwen uses the images to ground answers such as where a mouse is. If the object
does not appear in the retained frames, the answer should say it cannot be located from that view.

```bash
cd laptop
python3 -m pip install -r ../requirements.txt
python3 guide.py http://192.168.1.42:8080
```

First run downloads JEPA and Qwen model weights from Hugging Face. `QWEN_MODEL` can select a
different local vision model. `--no-tts` prints replies without speaking.
The Qwen2.5-VL 3B default is intended as a local starter model; performance depends on laptop memory
and hardware. Linux audio playback may need a system TTS engine such as eSpeak for `pyttsx3`.

While video is live, tap **Tap to talk on glasses** in the Android app to start Meta's experimental
on-glasses speech recognition. Tap **Stop talking** when you finish. The app displays and saves its
final transcript; the laptop guide detects it automatically. The first use requires microphone
permission through Meta AI.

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
