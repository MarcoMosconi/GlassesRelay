package com.example.glassesrelay

import android.app.Activity
import android.app.Application
import android.content.Context
import android.content.Intent
import android.graphics.BitmapFactory
import android.util.Log
import android.util.Size
import androidx.camera.core.CameraSelector
import android.graphics.Bitmap
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import java.io.ByteArrayOutputStream
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.lifecycle.LifecycleOwner
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.asImageBitmap
import com.meta.wearable.dat.camera.Camera
import com.meta.wearable.dat.camera.Stream
import com.meta.wearable.dat.camera.addCamera
import com.meta.wearable.dat.camera.types.StreamConfiguration
import com.meta.wearable.dat.camera.types.StreamState
import com.meta.wearable.dat.camera.types.VideoFrame
import com.meta.wearable.dat.camera.types.VideoQuality
import com.meta.wearable.dat.core.Wearables
import com.meta.wearable.dat.core.selectors.AutoDeviceSelector
import com.meta.wearable.dat.core.session.DeviceSession
import com.meta.wearable.dat.core.session.DeviceSessionState
import com.meta.wearable.dat.core.types.Permission
import com.meta.wearable.dat.core.types.PermissionStatus
import com.meta.wearable.dat.core.types.RegistrationState
import com.meta.wearable.dat.speech.Speech
import com.meta.wearable.dat.speech.addSpeech
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch

enum class CameraSource { GLASSES, PHONE }

data class RelayUi(
    val source: CameraSource = CameraSource.GLASSES,
    val sdkReady: Boolean = false,
    val registration: RegistrationState = RegistrationState.UNAVAILABLE,
    val glassesFound: Int = 0,
    val sessionState: DeviceSessionState = DeviceSessionState.IDLE,
    val streamState: StreamState = StreamState.STOPPED,
    val quality: VideoQuality = VideoQuality.MEDIUM,
    val fps: Int = 24,
    val jpegQuality: Int = 80,
    val busy: Boolean = false,
    val urls: List<String> = emptyList(),
    val liveFps: Double = 0.0,
    val viewers: Int = 0,
    val resolution: String = "",
    val error: String? = null,
    val listening: Boolean = false,
    val transcript: String = "",
) {
  val isRegistered: Boolean
    get() =
        registration == RegistrationState.REGISTERED ||
            registration == RegistrationState.UNREGISTERING
  val isActive: Boolean
    get() = (sessionState != DeviceSessionState.IDLE && sessionState != DeviceSessionState.STOPPED) ||
        (source == CameraSource.PHONE && streamState == StreamState.STREAMING)
}

/**
 * Everything that talks to the glasses and serves the video. It lives as long as the app's process,
 * not as long as the screen, so streaming keeps going after you leave the app. While a stream is
 * running, [RelayService] keeps the process alive in the background.
 */
class RelayEngine private constructor(private val app: Application) {

  private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)

  private val _ui = MutableStateFlow(RelayUi())
  val ui: StateFlow<RelayUi> = _ui.asStateFlow()

  private val _preview = MutableStateFlow<ImageBitmap?>(null)
  val preview: StateFlow<ImageBitmap?> = _preview.asStateFlow()

  val server = MjpegServer(PORT)
  private val encoder = JpegEncoder()
  private val encodeThread = Executors.newSingleThreadExecutor()
  private val encoding = AtomicBoolean(false)
  private var previewCounter = 0

  private var session: DeviceSession? = null
  private var camera: Camera? = null
  private var stream: Stream? = null
  private var speech: Speech? = null
  private val jobs = mutableListOf<Job>()
  private var monitoring = false
  private var sdkInitialized = false
  private var phoneProvider: ProcessCameraProvider? = null
  private val phoneAnalysisExecutor = Executors.newSingleThreadExecutor()
  @Volatile private var phoneCaptureRunning = false
  // Phone-microphone push-to-talk (phone camera mode). Created on first use, on the main thread.
  private val phoneListener by lazy {
    PhoneListener(
        app,
        onFinal = { text ->
          server.publishTranscript(text)
          _ui.update { it.copy(transcript = text, error = null) }
        },
        onListening = { on -> _ui.update { it.copy(listening = on) } },
        onProblem = { msg -> _ui.update { it.copy(error = msg) } },
    )
  }
  private var phoneLastFrameNs = 0L
  private val phoneJpeg = ByteArrayOutputStream(256 * 1024)

  init {
    server.speaker = GlassesSpeaker(app)   // POST /speak -> glasses speakers (via Bluetooth audio)
    try {
      server.start()
    } catch (e: Exception) {
      _ui.update { it.copy(error = "Could not open port $PORT: ${e.message}") }
    }
    // Refresh addresses + live stats once a second.
    scope.launch {
      while (true) {
        _ui.update {
          it.copy(
              urls = MjpegServer.localAddresses().map { ip -> "http://$ip:$PORT" },
              liveFps = server.fps(),
              viewers = server.viewerCount,
          )
        }
        delay(1000)
      }
    }
  }

  /** Call once the Bluetooth permissions are granted. Safe to call again. */
  fun initSdk(context: Context) {
    if (!sdkInitialized) {
      Wearables.initialize(context)
      sdkInitialized = true
    }
    onSdkReady()
  }

  private fun onSdkReady() {
    if (monitoring) return
    monitoring = true
    _ui.update { it.copy(sdkReady = true) }
    scope.launch {
      Wearables.registrationState.collect { s ->
        _ui.update { it.copy(registration = s) }
      }
    }
    scope.launch {
      Wearables.devices.collect { d -> _ui.update { it.copy(glassesFound = d.size) } }
    }
  }

  fun register(activity: Activity) = Wearables.startRegistration(activity)

  fun unregister(activity: Activity) = Wearables.startUnregistration(activity)

  fun setQuality(q: VideoQuality) = _ui.update { it.copy(quality = q) }

  fun setFps(f: Int) = _ui.update { it.copy(fps = f) }

  fun setJpegQuality(q: Int) = _ui.update { it.copy(jpegQuality = q) }

  fun setSource(source: CameraSource) = _ui.update { it.copy(source = source) }

  fun clearError() = _ui.update { it.copy(error = null) }

  fun showError(message: String) = _ui.update { it.copy(error = message) }

  /** Start the experimental on-glasses speech recognizer after an explicit user action. */
  fun startListening(requestPermission: suspend (Permission) -> PermissionStatus) {
    if (session == null || !_ui.value.isActive) return
    scope.launch {
      var status: PermissionStatus = PermissionStatus.Denied
      Wearables.checkPermissionStatus(Permission.MICROPHONE)
          .onSuccess { status = it }
          .onFailure { e, _ -> fail("Microphone permission check failed: ${e.description}") }
      if (status != PermissionStatus.Granted) status = requestPermission(Permission.MICROPHONE)
      if (status != PermissionStatus.Granted) {
        fail("Glasses microphone access was not granted.")
        return@launch
      }
      speech?.let { existing ->
        existing.start().onSuccess {
          _ui.update { it.copy(listening = true, error = null) }
        }.onFailure { e, _ -> fail("Could not restart glasses speech: ${e.description}") }
        return@launch
      }
      val s = session ?: return@launch
      s.addSpeech()
          .onSuccess { capability ->
            speech = capability
            jobs += scope.launch {
              capability.transcriptions.collect { result ->
                if (result != null && result.isFinal) {
                  server.publishTranscript(result.text)
                  _ui.update { it.copy(transcript = result.text) }
                }
              }
            }
            capability.start().onSuccess {
              _ui.update { it.copy(listening = true, error = null) }
            }.onFailure { e, _ -> fail("Could not start glasses speech: ${e.description}") }
          }
          .onFailure { e, _ -> fail("Could not attach glasses microphone: ${e.description}") }
    }
  }

  fun stopListening() {
    if (_ui.value.source == CameraSource.PHONE) {
      phoneListener.stop()   // listening turns false when the final text arrives
      return
    }
    val current = speech ?: return
    current.stop()
    _ui.update { it.copy(listening = false) }
  }

  /** Phone camera mode: push-to-talk on the phone's microphone (needs RECORD_AUDIO). Main thread. */
  fun startPhoneListening() {
    if (_ui.value.source != CameraSource.PHONE || !_ui.value.isActive) return
    _ui.update { it.copy(error = null) }
    phoneListener.start()
  }

  private fun fail(msg: String) {
    Log.e(TAG, msg)
    _ui.update { it.copy(error = msg, busy = false) }
    if (session == null) stopService() // failed before anything started
  }

  // The service only exists to keep the process alive while streaming in the background.
  private fun startService(phoneCamera: Boolean = false) {
    try {
      app.startForegroundService(
          Intent(app, RelayService::class.java).putExtra(RelayService.EXTRA_PHONE_CAMERA, phoneCamera)
      )
    } catch (e: Exception) {
      // Android refuses if the app is already in the background; streaming then only works
      // while the app is open.
      Log.w(TAG, "could not start foreground service", e)
    }
  }

  private fun stopService() {
    app.stopService(Intent(app, RelayService::class.java))
  }

  /** Camera permission → session → camera → stream. */
  fun start(requestPermission: suspend (Permission) -> PermissionStatus) {
    if (_ui.value.isActive || _ui.value.busy) return
    _ui.update { it.copy(busy = true, error = null) }
    startService() // now, while the app is on screen: Android forbids it from the background
    scope.launch {
      var status: PermissionStatus = PermissionStatus.Denied
      Wearables.checkPermissionStatus(Permission.CAMERA)
          .onSuccess { status = it }
          .onFailure { e, _ -> fail("Permission check failed: ${e.description}") }
      if (status != PermissionStatus.Granted) {
        status = requestPermission(Permission.CAMERA)
      }
      if (status != PermissionStatus.Granted) {
        fail("Camera access on the glasses was not granted (approve it in the Meta AI app).")
        return@launch
      }
      openSession()
    }
  }

  /**
   * Start the phone's back camera and publish its frames through the same MJPEG relay.
   * Uses CameraX ImageAnalysis (a continuous video feed), throttled to the fps chosen in the app.
   * (Still captures with ImageCapture.takePicture topped out at about 2 fps.)
   */
  fun startPhoneCamera(owner: LifecycleOwner) {
    if (_ui.value.isActive || _ui.value.busy) return
    _ui.update { it.copy(busy = true, error = null, source = CameraSource.PHONE) }
    startService(phoneCamera = true)
    val future = ProcessCameraProvider.getInstance(app)
    future.addListener({
      try {
        val provider = future.get()
        val analysis = ImageAnalysis.Builder()
            .setResolutionSelector(
                ResolutionSelector.Builder()
                    .setResolutionStrategy(
                        ResolutionStrategy(Size(1280, 720), ResolutionStrategy.FALLBACK_RULE_CLOSEST_LOWER_THEN_HIGHER))
                    .build())
            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)  // drop frames, never lag
            .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
            .setOutputImageRotationEnabled(true)                                 // upright frames
            .build()
        phoneLastFrameNs = 0L
        phoneCaptureRunning = true
        analysis.setAnalyzer(phoneAnalysisExecutor) { image -> onPhoneFrame(image) }
        provider.unbindAll()
        provider.bindToLifecycle(owner, CameraSelector.DEFAULT_BACK_CAMERA, analysis)
        phoneProvider = provider
        server.streaming = true
        _ui.update { it.copy(busy = false, streamState = StreamState.STREAMING, sessionState = DeviceSessionState.IDLE) }
      } catch (e: Exception) {
        fail("Could not start phone camera: ${e.message}")
        teardownPhoneCamera()
      }
    }, app.mainExecutor)
  }

  /** Runs on phoneAnalysisExecutor for every camera frame. */
  private fun onPhoneFrame(image: ImageProxy) {
    try {
      if (!phoneCaptureRunning) return
      val now = System.nanoTime()
      val minGapNs = 1_000_000_000L / _ui.value.fps.coerceAtLeast(1)
      if (phoneLastFrameNs != 0L && now - phoneLastFrameNs < minGapNs * 9 / 10) return
      phoneLastFrameNs = now
      val bitmap = image.toBitmap()   // rotation already applied
      phoneJpeg.reset()
      bitmap.compress(Bitmap.CompressFormat.JPEG, _ui.value.jpegQuality, phoneJpeg)
      val jpeg = phoneJpeg.toByteArray()
      server.publish(jpeg, bitmap.width, bitmap.height, image.imageInfo.timestamp / 1_000)
      updatePreview(jpeg, bitmap.width, bitmap.height)
      if (_ui.value.resolution.isEmpty()) _ui.update { it.copy(resolution = "${bitmap.width}×${bitmap.height}") }
    } catch (e: Exception) {
      Log.w(TAG, "phone camera frame failed", e)
    } finally {
      image.close()
    }
  }

  private fun teardownPhoneCamera() {
    phoneCaptureRunning = false
    phoneProvider?.unbindAll()
    phoneProvider = null
  }

  private fun openSession() {
    Wearables.createSession(AutoDeviceSelector())
        .onSuccess { s ->
          session = s
          jobs += scope.launch {
            s.errors.collect { e -> fail("Glasses: ${e.description}") }
          }
          jobs += scope.launch {
            s.state.collect { state ->
              _ui.update { it.copy(sessionState = state) }
              if (state == DeviceSessionState.STARTED && camera == null) addCamera(s)
              if (state == DeviceSessionState.STOPPED) teardown()
            }
          }
          s.start() // subscribe first, then start
        }
        .onFailure { e, _ -> fail("Could not connect to glasses: ${e.description}") }
  }

  private fun addCamera(s: DeviceSession) {
    val cfg = _ui.value
    s.addCamera(StreamConfiguration(videoQuality = cfg.quality, frameRate = cfg.fps))
        .onSuccess { cam ->
          camera = cam
          val st = cam.stream
          stream = st
          jobs += scope.launch(Dispatchers.Default) {
            st.videoStream.collect { onFrame(it) }
          }
          jobs += scope.launch {
            st.state.collect { state ->
              server.streaming = state == StreamState.STREAMING
              _ui.update { it.copy(streamState = state, busy = false) }
            }
          }
          jobs += scope.launch {
            st.errorStream.collect { e -> fail("Stream: ${e.description}") }
          }
          st.start().onFailure { e, _ -> fail("Could not start camera: ${e.description}") }
        }
        .onFailure { e, _ -> fail("Could not add camera: ${e.description}") }
  }

  private fun onFrame(frame: VideoFrame) {
    // The SDK may reuse the buffer after we return, and encoding is slower than copying, so:
    // copy now, encode on a background thread, and drop frames if the encoder is still busy.
    if (frame.isCompressed) return
    if (!encoding.compareAndSet(false, true)) return
    val w = frame.width
    val h = frame.height
    val pts = frame.presentationTimeUs
    val raw = encoder.copyI420(frame.buffer, w, h)
    if (raw == null) {
      encoding.set(false)
      return
    }
    val q = _ui.value.jpegQuality
    encodeThread.execute {
      try {
        val jpeg = encoder.encode(raw, w, h, q)
        server.publish(jpeg, w, h, pts)
        updatePreview(jpeg, w, h)
        if (_ui.value.resolution.isEmpty()) _ui.update { it.copy(resolution = "${w}×$h") }
      } catch (e: Exception) {
        Log.w(TAG, "encode failed", e)
      } finally {
        encoding.set(false)
      }
    }
  }

  private fun updatePreview(jpeg: ByteArray, width: Int, height: Int) {
    // Only decode an on-screen preview when the screen is showing it.
    if (_preview.subscriptionCount.value > 0 && previewCounter++ % 3 == 0) {
      val opts = BitmapFactory.Options().apply { inSampleSize = 2 }
      BitmapFactory.decodeByteArray(jpeg, 0, jpeg.size, opts)?.let { _preview.value = it.asImageBitmap() }
    }
  }

  fun stop() {
    if (_ui.value.source == CameraSource.PHONE) {
      if (_ui.value.listening) phoneListener.cancel()
      teardownPhoneCamera()
      server.streaming = false
      _preview.value = null
      stopService()
      _ui.update { it.copy(streamState = StreamState.STOPPED, busy = false, resolution = "", listening = false) }
      return
    }
    val s = session ?: return teardown()
    _ui.update { it.copy(busy = true) }
    camera?.stop()
    s.stop() // stopping the session cascades to the camera; STOPPED triggers teardown()
  }

  private fun teardown() {
    teardownPhoneCamera()
    speech?.stop()
    speech = null
    jobs.forEach { it.cancel() }
    jobs.clear()
    camera = null
    stream = null
    session = null
    server.streaming = false
    _preview.value = null
    stopService()
    _ui.update {
      it.copy(
          sessionState = DeviceSessionState.STOPPED,
          streamState = StreamState.STOPPED,
          busy = false,
          resolution = "",
          listening = false,
      )
    }
  }

  companion object {
    const val PORT = 8080
    private const val TAG = "GlassesRelay"

    @Volatile private var instance: RelayEngine? = null

    fun get(app: Application): RelayEngine =
        instance ?: synchronized(this) { instance ?: RelayEngine(app).also { instance = it } }
  }
}
