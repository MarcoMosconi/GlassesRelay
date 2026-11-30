package com.example.glassesrelay

import android.Manifest.permission.BLUETOOTH
import android.Manifest.permission.BLUETOOTH_CONNECT
import android.Manifest.permission.CAMERA
import android.Manifest.permission.INTERNET
import android.Manifest.permission.POST_NOTIFICATIONS
import android.Manifest.permission.RECORD_AUDIO
import android.os.Bundle
import android.view.WindowManager
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts.RequestMultiplePermissions
import androidx.activity.result.contract.ActivityResultContracts.RequestPermission
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.meta.wearable.dat.camera.types.StreamState
import com.meta.wearable.dat.camera.types.VideoQuality
import com.meta.wearable.dat.core.Wearables
import com.meta.wearable.dat.core.types.Permission
import com.meta.wearable.dat.core.types.PermissionStatus
import kotlin.coroutines.resume
import kotlinx.coroutines.CancellableContinuation
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock

class MainActivity : ComponentActivity() {

  // Lives for the whole process, so streaming survives this screen being closed.
  private val vm by lazy { RelayEngine.get(application) }

  // Step 1: Android Bluetooth permissions, then initialize the Meta toolkit.
  // Notifications are optional: without them streaming still works, the notification is just hidden.
  private val androidPermissions =
      registerForActivityResult(RequestMultiplePermissions()) { result ->
        if (result.filterKeys { it != POST_NOTIFICATIONS }.values.all { it }) {
          vm.initSdk(this)
        }
      }

  // Step 2: glasses camera permission, granted through the Meta AI app.
  private var permissionContinuation: CancellableContinuation<PermissionStatus>? = null
  private val permissionMutex = Mutex()
  private val wearablesPermission =
      registerForActivityResult(Wearables.RequestPermissionContract()) { result ->
        permissionContinuation?.resume(result.getOrDefault(PermissionStatus.Denied))
        permissionContinuation = null
      }

  private suspend fun requestWearablesPermission(permission: Permission): PermissionStatus =
      permissionMutex.withLock {
        suspendCancellableCoroutine { cont ->
          permissionContinuation = cont
          cont.invokeOnCancellation { permissionContinuation = null }
          wearablesPermission.launch(permission)
        }
      }

  override fun onCreate(savedInstanceState: Bundle?) {
    super.onCreate(savedInstanceState)
    window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
    setContent {
      MaterialTheme(colorScheme = darkColorScheme()) {
        RelayScreen(
            vm = vm,
            onRegister = { vm.register(this) },
            onUnregister = { vm.unregister(this) },
            onStartGlasses = { vm.start(::requestWearablesPermission) },
            onStartPhone = ::requestPhoneCamera,
            onRequestPermission = ::requestWearablesPermission,
            onPhoneMic = ::requestPhoneMic,
        )
      }
    }
  }

  private val phoneCameraPermission = registerForActivityResult(RequestPermission()) { granted ->
    if (granted) vm.startPhoneCamera(this)
    else vm.showError("Phone camera permission was not granted.")
  }

  private val phoneMicPermission = registerForActivityResult(RequestPermission()) { granted ->
    if (granted) vm.startPhoneListening()
    else vm.showError("Microphone permission was not granted.")
  }

  private fun requestPhoneMic() {
    if (checkSelfPermission(RECORD_AUDIO) == android.content.pm.PackageManager.PERMISSION_GRANTED) {
      vm.startPhoneListening()
    } else {
      phoneMicPermission.launch(RECORD_AUDIO)
    }
  }

  private fun requestPhoneCamera() {
    if (checkSelfPermission(CAMERA) == android.content.pm.PackageManager.PERMISSION_GRANTED) {
      vm.startPhoneCamera(this)
    } else {
      phoneCameraPermission.launch(CAMERA)
    }
  }

  override fun onStart() {
    super.onStart()
    androidPermissions.launch(arrayOf(BLUETOOTH, BLUETOOTH_CONNECT, INTERNET, POST_NOTIFICATIONS))
  }
}

@Composable
private fun RelayScreen(
    vm: RelayEngine,
    onRegister: () -> Unit,
    onUnregister: () -> Unit,
    onStartGlasses: () -> Unit,
    onStartPhone: () -> Unit,
    onRequestPermission: suspend (Permission) -> PermissionStatus,
    onPhoneMic: () -> Unit,
) {
  val ui by vm.ui.collectAsStateWithLifecycle()
  val preview by vm.preview.collectAsStateWithLifecycle()
  val live = ui.streamState == StreamState.STREAMING
  val phoneSource = ui.source == CameraSource.PHONE

  Column(
      Modifier.fillMaxSize()
          .background(Color(0xFF0B0B0C))
          .safeDrawingPadding()
          .verticalScroll(rememberScrollState())
          .padding(20.dp),
      verticalArrangement = Arrangement.spacedBy(14.dp),
  ) {
    Text("Glasses Relay", fontSize = 24.sp, fontWeight = FontWeight.SemiBold, color = Color.White)

    Text("Camera source", color = Color(0xFF9A9AA0), fontSize = 13.sp)
    Choice(
        listOf(CameraSource.GLASSES to "Glasses", CameraSource.PHONE to "Phone camera"),
        ui.source,
        enabled = !ui.isActive && !ui.busy,
        onPick = vm::setSource,
    )

    // Where to point the laptop
    Column(
        Modifier.fillMaxWidth()
            .clip(RoundedCornerShape(12.dp))
            .background(Color(0xFF18181B))
            .padding(14.dp),
    ) {
      Text("On your laptop, open:", color = Color(0xFF9A9AA0), fontSize = 13.sp)
      if (ui.urls.isEmpty()) {
        Text("Connect the phone to Wi-Fi (or turn on its hotspot)", color = Color(0xFFF5A524))
      } else {
        ui.urls.forEach {
          Text(it, color = Color.White, fontSize = 20.sp, fontFamily = FontFamily.Monospace)
        }
      }
      Text(
          "Laptop must be on the same network. Viewers: ${ui.viewers}",
          color = Color(0xFF9A9AA0),
          fontSize = 12.sp,
      )
    }

    // Status
    val status =
        when {
          phoneSource && ui.busy -> "Starting phone camera…"
          phoneSource && live -> "PHONE CAMERA LIVE · ${ui.resolution} · ${"%.0f".format(ui.liveFps)} fps"
          phoneSource -> "Ready · phone back camera"
          !ui.sdkReady -> "Waiting for Bluetooth permission…"
          !ui.isRegistered -> "Step 1: tap Connect to link this app in Meta AI"
          live -> "LIVE · ${ui.resolution} · ${"%.0f".format(ui.liveFps)} fps"
          ui.isActive -> "Connecting to glasses… (${ui.sessionState} / ${ui.streamState})"
          else -> "Ready · glasses seen: ${ui.glassesFound}"
        }
    Text(status, color = if (live) Color(0xFFE5484D) else Color.White, fontSize = 16.sp)
    ui.error?.let {
      Row(verticalAlignment = Alignment.CenterVertically) {
        Text(it, color = Color(0xFFF5A524), fontSize = 13.sp, modifier = Modifier.weight(1f))
        TextButton(onClick = vm::clearError) { Text("OK") }
      }
    }

    // Preview
    Box(
        Modifier.fillMaxWidth()
            .height(300.dp)
            .clip(RoundedCornerShape(12.dp))
            .background(Color.Black),
        contentAlignment = Alignment.Center,
    ) {
      val img = preview
      if (img != null) {
        Image(img, contentDescription = if (phoneSource) "Phone camera preview" else "Glasses preview", contentScale = ContentScale.Fit)
      } else {
        Text("No video", color = Color(0xFF55555A))
      }
    }

    // Main controls
    if (live) {
      val micName = if (phoneSource) "Phone microphone" else "Glasses microphone"
      OutlinedButton(
          onClick = {
            when {
              ui.listening -> vm.stopListening()
              phoneSource -> onPhoneMic()
              else -> vm.startListening(onRequestPermission)
            }
          },
          modifier = Modifier.fillMaxWidth(),
      ) {
        Text(if (ui.listening) "Stop talking" else if (phoneSource) "Tap to talk on phone" else "Tap to talk on glasses")
      }
      Text(
          if (ui.transcript.isBlank()) "$micName: ${if (ui.listening) "listening… tap Stop talking when done" else "off"}"
          else "Heard: ${ui.transcript}",
          color = Color(0xFF9A9AA0),
          fontSize = 13.sp,
      )
    }

    if (!phoneSource && !ui.isRegistered) {
      Button(onClick = onRegister, enabled = ui.sdkReady, modifier = Modifier.fillMaxWidth()) {
        Text("Connect to Meta AI")
      }
    } else if (!ui.isActive) {
      Button(
          onClick = if (phoneSource) onStartPhone else onStartGlasses,
          enabled = !ui.busy && (phoneSource || (ui.isRegistered && ui.sdkReady)),
          modifier = Modifier.fillMaxWidth().height(52.dp),
      ) {
        Text(if (ui.busy) "Starting…" else if (phoneSource) "Start phone camera stream" else "Start glasses stream", fontSize = 16.sp)
      }
    } else {
      Button(
          onClick = vm::stop,
          colors = ButtonDefaults.buttonColors(containerColor = Color(0xFFE5484D)),
          modifier = Modifier.fillMaxWidth().height(52.dp),
      ) {
        Text("Stop", fontSize = 16.sp)
      }
    }

    // Glasses SDK resolution choices do not apply to the phone camera; the frame rate does.
    if (phoneSource) {
      Text(
          "Phone camera uses the back camera at up to 1280×720, at the frame rate below.",
          color = Color(0xFF6E6E73),
          fontSize = 12.sp,
      )
    } else {
      Text("Resolution", color = Color(0xFF9A9AA0), fontSize = 13.sp)
      Choice(
          listOf(
              VideoQuality.LOW to "360×640",
              VideoQuality.MEDIUM to "504×896",
              VideoQuality.HIGH to "720×1280",
          ),
          ui.quality,
          enabled = !ui.isActive,
          onPick = vm::setQuality,
      )
    }
    Text("Frame rate", color = Color(0xFF9A9AA0), fontSize = 13.sp)
    Choice(
        listOf(7, 15, 24, 30).map { it to "$it fps" },
        ui.fps,
        enabled = !ui.isActive,
        onPick = vm::setFps,
    )
    Text("JPEG quality (to laptop)", color = Color(0xFF9A9AA0), fontSize = 13.sp)
    Choice(
        listOf(60 to "Low", 80 to "Medium", 92 to "High"),
        ui.jpegQuality,
        enabled = !phoneSource || !ui.isActive,
        onPick = vm::setJpegQuality,
    )
    Text(
        (if (phoneSource) "Phone camera mode does not use the glasses microphone. "
        else "Over Bluetooth the glasses often look sharper at a lower resolution/frame rate. ") +
            "Streaming continues if you leave the app; stop it here or from the notification.",
        color = Color(0xFF6E6E73),
        fontSize = 12.sp,
    )

    if (ui.isRegistered && !ui.isActive) {
      Spacer(Modifier.height(8.dp))
      TextButton(onClick = onUnregister) { Text("Disconnect app from Meta AI") }
    }
  }
}

@Composable
private fun <T> Choice(
    options: List<Pair<T, String>>,
    selected: T,
    enabled: Boolean,
    onPick: (T) -> Unit,
) {
  val pad = PaddingValues(horizontal = 12.dp, vertical = 6.dp)
  Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
    options.forEach { (value, label) ->
      if (value == selected) {
        Button(onClick = {}, enabled = enabled, contentPadding = pad) {
          Text(label, fontSize = 12.sp)
        }
      } else {
        OutlinedButton(onClick = { onPick(value) }, enabled = enabled, contentPadding = pad) {
          Text(label, fontSize = 12.sp)
        }
      }
    }
  }
}
