package com.example.glassesrelay

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Intent
import android.content.pm.ServiceInfo
import android.net.wifi.WifiManager
import android.os.IBinder
import android.os.PowerManager

/**
 * Keeps streaming alive when you leave the app. [RelayEngine] starts it when you tap Start and
 * stops it when the stream ends. It does no work itself: being a foreground service (with its
 * notification) stops Android from killing the process, and the wake lock and Wi-Fi lock stop the
 * CPU and Wi-Fi from sleeping when the screen turns off.
 */
class RelayService : Service() {

  private var wakeLock: PowerManager.WakeLock? = null
  private var wifiLock: WifiManager.WifiLock? = null

  override fun onBind(intent: Intent?): IBinder? = null

  override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
    if (intent?.action == ACTION_STOP) {
      // "Stop" button in the notification. The engine stops the stream, then stops this service.
      RelayEngine.get(application).stop()
      return START_NOT_STICKY
    }
    startForeground(
        NOTIFICATION_ID,
        buildNotification(),
        if (intent?.getBooleanExtra(EXTRA_PHONE_CAMERA, false) == true)
            ServiceInfo.FOREGROUND_SERVICE_TYPE_CAMERA
        else ServiceInfo.FOREGROUND_SERVICE_TYPE_CONNECTED_DEVICE,
    )
    acquireLocks()
    // If Android kills the process anyway, don't restart it: the glasses session is gone.
    return START_NOT_STICKY
  }

  override fun onDestroy() {
    wakeLock?.takeIf { it.isHeld }?.release()
    wifiLock?.takeIf { it.isHeld }?.release()
    wakeLock = null
    wifiLock = null
    super.onDestroy()
  }

  private fun acquireLocks() {
    if (wakeLock == null) {
      wakeLock =
          getSystemService(PowerManager::class.java)
              .newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "GlassesRelay:stream")
              .apply { acquire() }
    }
    if (wifiLock == null) {
      @Suppress("DEPRECATION") // still honored on many devices; harmless where it isn't
      wifiLock =
          getSystemService(WifiManager::class.java)
              .createWifiLock(WifiManager.WIFI_MODE_FULL_HIGH_PERF, "GlassesRelay:stream")
              .apply { acquire() }
    }
  }

  private fun buildNotification(): Notification {
    val nm = getSystemService(NotificationManager::class.java)
    nm.createNotificationChannel(
        NotificationChannel(CHANNEL_ID, "Streaming", NotificationManager.IMPORTANCE_LOW)
    )
    val open =
        PendingIntent.getActivity(
            this,
            0,
            Intent(this, MainActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP),
            PendingIntent.FLAG_IMMUTABLE,
        )
    val stop =
        PendingIntent.getService(
            this,
            1,
            Intent(this, RelayService::class.java).setAction(ACTION_STOP),
            PendingIntent.FLAG_IMMUTABLE,
        )
    val url =
        MjpegServer.localAddresses().firstOrNull()?.let { "http://$it:${RelayEngine.PORT}" }
            ?: "no Wi-Fi network"
    return Notification.Builder(this, CHANNEL_ID)
        .setSmallIcon(android.R.drawable.presence_video_online)
        .setContentTitle("Streaming camera")
        .setContentText(url)
        .setContentIntent(open)
        .setOngoing(true)
        .addAction(Notification.Action.Builder(null, "Stop", stop).build())
        .build()
  }

  companion object {
    const val EXTRA_PHONE_CAMERA = "phone_camera"
    private const val CHANNEL_ID = "streaming"
    private const val NOTIFICATION_ID = 1
    private const val ACTION_STOP = "com.example.glassesrelay.STOP"
  }
}
