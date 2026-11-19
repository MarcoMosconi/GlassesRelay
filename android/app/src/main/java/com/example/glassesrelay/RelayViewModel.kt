package com.example.glassesrelay

import android.app.Activity
import android.app.Application
import android.graphics.BitmapFactory
import android.util.Log
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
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
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch

data class RelayUi(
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
) {
  val isRegistered: Boolean
    get() =
        registration == RegistrationState.REGISTERED ||
            registration == RegistrationState.UNREGISTERING
  val isActive: Boolean
    get() = sessionState != DeviceSessionState.IDLE && sessionState != DeviceSessionState.STOPPED
}

class RelayViewModel(app: Application) : AndroidViewModel(app) {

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
  private val jobs = mutableListOf<Job>()
  private var monitoring = false

  init {
    try {
      server.start()
    } catch (e: Exception) {
      _ui.update { it.copy(error = "Could not open port $PORT: ${e.message}") }
    }
    // Refresh addresses + live stats once a second.
    viewModelScope.launch {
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

  /** Call once the DAT SDK has been initialized. */
  fun onSdkReady() {
    if (monitoring) return
    monitoring = true
    _ui.update { it.copy(sdkReady = true) }
    viewModelScope.launch {
      Wearables.registrationState.collect { s -> _ui.update { it.copy(registration = s) } }
    }
    viewModelScope.launch {
      Wearables.devices.collect { d -> _ui.update { it.copy(glassesFound = d.size) } }
    }
  }

  fun register(activity: Activity) = Wearables.startRegistration(activity)

  fun unregister(activity: Activity) = Wearables.startUnregistration(activity)

  fun setQuality(q: VideoQuality) = _ui.update { it.copy(quality = q) }

  fun setFps(f: Int) = _ui.update { it.copy(fps = f) }

  fun setJpegQuality(q: Int) = _ui.update { it.copy(jpegQuality = q) }

  fun clearError() = _ui.update { it.copy(error = null) }

  private fun fail(msg: String) {
    Log.e(TAG, msg)
    _ui.update { it.copy(error = msg, busy = false) }
  }

  /** Camera permission → session → camera → stream. */
  fun start(requestPermission: suspend (Permission) -> PermissionStatus) {
    if (_ui.value.isActive || _ui.value.busy) return
    _ui.update { it.copy(busy = true, error = null) }
    viewModelScope.launch {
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

  private fun openSession() {
    Wearables.createSession(AutoDeviceSelector())
        .onSuccess { s ->
          session = s
          jobs += viewModelScope.launch {
            s.errors.collect { e -> fail("Glasses: ${e.description}") }
          }
          jobs += viewModelScope.launch {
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
          jobs += viewModelScope.launch(Dispatchers.Default) {
            st.videoStream.collect { onFrame(it) }
          }
          jobs += viewModelScope.launch {
            st.state.collect { state ->
              server.streaming = state == StreamState.STREAMING
              _ui.update { it.copy(streamState = state, busy = false) }
            }
          }
          jobs += viewModelScope.launch {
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
        if (_ui.value.resolution.isEmpty()) _ui.update { it.copy(resolution = "${w}×$h") }
        if (previewCounter++ % 3 == 0) {
          val opts = BitmapFactory.Options().apply { inSampleSize = 2 }
          BitmapFactory.decodeByteArray(jpeg, 0, jpeg.size, opts)?.let {
            _preview.value = it.asImageBitmap()
          }
        }
      } catch (e: Exception) {
        Log.w(TAG, "encode failed", e)
      } finally {
        encoding.set(false)
      }
    }
  }

  fun stop() {
    val s = session ?: return teardown()
    _ui.update { it.copy(busy = true) }
    camera?.stop()
    s.stop() // stopping the session cascades to the camera; STOPPED triggers teardown()
  }

  private fun teardown() {
    jobs.forEach { it.cancel() }
    jobs.clear()
    camera = null
    stream = null
    session = null
    server.streaming = false
    _preview.value = null
    _ui.update {
      it.copy(
          sessionState = DeviceSessionState.STOPPED,
          streamState = StreamState.STOPPED,
          busy = false,
          resolution = "",
      )
    }
  }

  override fun onCleared() {
    super.onCleared()
    session?.stop()
    server.stop()
    encodeThread.shutdown()
  }

  companion object {
    const val PORT = 8080
    private const val TAG = "GlassesRelay"
  }
}
