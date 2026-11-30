package com.example.glassesrelay

import android.util.Log
import java.io.BufferedInputStream
import java.io.IOException
import java.io.OutputStream
import java.net.Inet4Address
import java.net.NetworkInterface
import java.net.ServerSocket
import java.net.Socket
import java.net.SocketException
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference

/**
 * A tiny HTTP server on the phone. Any browser on the same network can open
 * `http://<phone-ip>:8080/` to watch the glasses live.
 *
 * Endpoints:
 *   /              viewer page
 *   /stream        MJPEG (multipart/x-mixed-replace) live feed
 *   /snapshot.jpg  latest frame
 *   /status        JSON: streaming, resolution, fps, frame count, viewers
 *   /transcript    last text heard by the glasses microphone (emptied when read)
 *   POST /speak    {"text": "...", "wait": true, "lang": "it"} -> spoken on the glasses' speakers
 */
class MjpegServer(val port: Int = 8080) {

  class Frame(
      val jpeg: ByteArray,
      val seq: Long,
      val width: Int,
      val height: Int,
      val glassesPtsUs: Long,
      val phoneTimeMs: Long,
  )

  private val lock = java.lang.Object()
  @Volatile private var latest: Frame? = null
  private val latestTranscript = AtomicReference("")
  @Volatile var streaming: Boolean = false
  private var seq = 0L
  private val clients = AtomicInteger(0)
  private val pool = Executors.newCachedThreadPool()
  @Volatile private var serverSocket: ServerSocket? = null
  /** Set by RelayEngine; null until text-to-speech is created. */
  @Volatile var speaker: GlassesSpeaker? = null

  // Rolling fps over the last second.
  private val stamps = ArrayDeque<Long>()

  val viewerCount: Int get() = clients.get()

  fun fps(): Double = synchronized(stamps) {
    val now = System.currentTimeMillis()
    while (stamps.isNotEmpty() && now - stamps.first() > 1000) stamps.removeFirst()
    stamps.size.toDouble()
  }

  fun publish(jpeg: ByteArray, width: Int, height: Int, glassesPtsUs: Long) {
    val now = System.currentTimeMillis()
    synchronized(stamps) { stamps.addLast(now) }
    synchronized(lock) {
      seq += 1
      latest = Frame(jpeg, seq, width, height, glassesPtsUs, now)
      lock.notifyAll()
    }
  }

  fun publishTranscript(text: String) { latestTranscript.set(text) }

  private fun takeTranscript(): String = latestTranscript.getAndSet("")

  fun start() {
    if (serverSocket != null) return
    val socket = ServerSocket(port).apply { reuseAddress = true }
    serverSocket = socket
    Thread({
      while (!socket.isClosed) {
        try {
          val client = socket.accept()
          pool.execute { handle(client) }
        } catch (e: SocketException) {
          break
        } catch (e: IOException) {
          Log.w(TAG, "accept failed", e)
        }
      }
    }, "mjpeg-accept").apply { isDaemon = true }.start()
  }

  fun stop() {
    try { serverSocket?.close() } catch (_: IOException) {}
    serverSocket = null
    synchronized(lock) { lock.notifyAll() }
  }

  private fun handle(socket: Socket) {
    socket.use { s ->
      try {
        s.tcpNoDelay = true
        val input = BufferedInputStream(s.getInputStream())
        val requestLine = readLine(input) ?: return
        var contentLength = 0
        while (true) { // read headers; only Content-Length matters (for POST /speak)
          val line = readLine(input) ?: break
          if (line.isEmpty()) break
          if (line.startsWith("content-length:", ignoreCase = true))
              contentLength = line.substringAfter(':').trim().toIntOrNull() ?: 0
        }
        val parts = requestLine.split(" ")
        val method = parts.getOrNull(0) ?: "GET"
        val path = parts.getOrNull(1)?.substringBefore('?') ?: "/"
        val out = s.getOutputStream()
        when (path) {
          "/", "/index.html" -> send(out, 200, "text/html; charset=utf-8", VIEWER_HTML.toByteArray())
          "/stream" -> stream(out)
          "/snapshot.jpg" -> {
            val f = latest
            if (f == null) send(out, 503, "text/plain", "No frame yet".toByteArray())
            else send(out, 200, "image/jpeg", f.jpeg)
          }
          "/transcript" -> send(out, 200, "text/plain; charset=utf-8", takeTranscript().toByteArray(Charsets.UTF_8))
          "/status" -> send(out, 200, "application/json", statusJson().toByteArray())
          "/speak" -> {
            if (method != "POST") {
              send(out, 405, "application/json", "{\"error\":\"use POST\"}".toByteArray())
            } else {
              val body = readBody(input, contentLength.coerceIn(0, MAX_BODY))
              val sp = speaker
              val (code, json) =
                  if (sp == null) 503 to "{\"error\":\"text-to-speech not created\"}"
                  else handleSpeak(sp, body)
              send(out, code, "application/json", json.toByteArray())
            }
          }
          else -> send(out, 404, "text/plain", "Not found".toByteArray())
        }
      } catch (_: IOException) {
        // Viewer went away; nothing to do.
      }
    }
  }

  private fun stream(out: OutputStream) {
    out.write(
        ("HTTP/1.1 200 OK\r\n" +
                "Content-Type: multipart/x-mixed-replace; boundary=$BOUNDARY\r\n" +
                "Cache-Control: no-cache, no-store\r\n" +
                "Pragma: no-cache\r\n" +
                "Access-Control-Allow-Origin: *\r\n" +
                "Connection: close\r\n\r\n")
            .toByteArray())
    out.flush()
    clients.incrementAndGet()
    try {
      var lastSeq = 0L
      while (serverSocket != null) {
        val frame: Frame? = synchronized(lock) {
          if ((latest?.seq ?: 0L) <= lastSeq) lock.wait(1000)
          latest
        }
        if (frame == null || frame.seq <= lastSeq) continue
        lastSeq = frame.seq
        out.write(
            ("--$BOUNDARY\r\n" +
                    "Content-Type: image/jpeg\r\n" +
                    "Content-Length: ${frame.jpeg.size}\r\n" +
                    "X-Frame-Seq: ${frame.seq}\r\n" +
                    "X-Glasses-Pts-Us: ${frame.glassesPtsUs}\r\n" +
                    "X-Phone-Time-Ms: ${frame.phoneTimeMs}\r\n\r\n")
                .toByteArray())
        out.write(frame.jpeg)
        out.write("\r\n".toByteArray())
        out.flush()
      }
    } finally {
      clients.decrementAndGet()
    }
  }

  private fun statusJson(): String {
    val f = latest
    return "{\"streaming\":$streaming,\"width\":${f?.width ?: 0},\"height\":${f?.height ?: 0}," +
        "\"fps\":${"%.1f".format(java.util.Locale.US, fps())},\"frames\":${f?.seq ?: 0}," +
        "\"viewers\":${clients.get()}}"
  }

  private fun send(out: OutputStream, code: Int, type: String, body: ByteArray) {
    val reason = when (code) {
      200 -> "OK"; 400 -> "Bad Request"; 404 -> "Not Found"; 405 -> "Method Not Allowed"
      else -> "Service Unavailable"
    }
    out.write(
        ("HTTP/1.1 $code $reason\r\nContent-Type: $type\r\nContent-Length: ${body.size}\r\n" +
                "Cache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n")
            .toByteArray())
    out.write(body)
    out.flush()
  }

  private fun readBody(input: BufferedInputStream, length: Int): String {
    val buf = ByteArray(length)
    var read = 0
    while (read < length) {
      val n = input.read(buf, read, length - read)
      if (n < 0) break
      read += n
    }
    return String(buf, 0, read, Charsets.UTF_8)
  }

  private fun readLine(input: BufferedInputStream): String? {
    val sb = StringBuilder()
    while (true) {
      val c = input.read()
      if (c == -1) return if (sb.isEmpty()) null else sb.toString()
      if (c == '\n'.code) return sb.toString().trimEnd('\r')
      if (sb.length < 8192) sb.append(c.toChar())
    }
  }

  companion object {
    private const val TAG = "MjpegServer"
    private const val BOUNDARY = "glassesframe"
    private const val MAX_BODY = 64 * 1024

    /** Every IPv4 LAN address of the phone (Wi-Fi, and hotspot if it's on). */
    fun localAddresses(): List<String> =
        try {
          NetworkInterface.getNetworkInterfaces().toList()
              .filter { it.isUp && !it.isLoopback }
              .flatMap { it.inetAddresses.toList() }
              .filterIsInstance<Inet4Address>()
              .filter { it.isSiteLocalAddress }
              .map { it.hostAddress ?: "" }
              .filter { it.isNotEmpty() }
              .distinct()
        } catch (e: Exception) {
          emptyList()
        }

    private val VIEWER_HTML =
        """
        <!doctype html>
        <html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
        <title>Ray-Ban Meta – live</title>
        <style>
          html,body{margin:0;height:100%;background:#0b0b0c;color:#e8e8ea;font:14px system-ui,-apple-system,Segoe UI,sans-serif}
          header{display:flex;gap:12px;align-items:center;padding:10px 16px;border-bottom:1px solid #222}
          header b{font-size:15px}
          #dot{width:9px;height:9px;border-radius:50%;background:#555;display:inline-block}
          #dot.on{background:#e5484d;box-shadow:0 0 8px #e5484d}
          #stat{color:#9a9aa0;font-variant-numeric:tabular-nums}
          .sp{flex:1}
          button{background:#1d1d20;color:#e8e8ea;border:1px solid #333;border-radius:6px;padding:6px 12px;cursor:pointer}
          button:hover{background:#26262a}
          main{height:calc(100% - 52px);display:flex;align-items:center;justify-content:center;overflow:hidden}
          #v{max-width:100%;max-height:100%;transition:transform .2s}
          #v.r90,#v.r270{max-width:calc(100vh - 52px);max-height:100vw}
          #msg{position:absolute;color:#9a9aa0}
        </style></head><body>
        <header><span id="dot"></span><b>Ray-Ban Meta</b><span id="stat">connecting…</span><span class="sp"></span>
          <button onclick="rot()">Rotate</button>
          <button onclick="snap()">Snapshot</button>
          <button onclick="document.documentElement.requestFullscreen()">Fullscreen</button></header>
        <main><span id="msg">Waiting for video from the glasses…</span><img id="v" alt=""></main>
        <script>
          const v=document.getElementById('v'),msg=document.getElementById('msg');
          let r=+(localStorage.getItem('rot')||0);
          function applyRot(){v.style.transform='rotate('+r+'deg)';v.className='r'+r}
          function rot(){r=(r+90)%360;try{localStorage.setItem('rot',r)}catch(e){}applyRot()}
          function snap(){const a=document.createElement('a');a.href='/snapshot.jpg?'+Date.now();
            a.download='camera-'+new Date().toISOString().replace(/[:.]/g,'-')+'.jpg';a.click()}
          function connect(){v.src='/stream?'+Date.now()}
          v.onload=()=>{msg.style.display='none'};
          v.onerror=()=>{msg.style.display='';msg.textContent='Connection lost – retrying…';setTimeout(connect,1500)};
          applyRot();connect();
          setInterval(async()=>{try{const s=await (await fetch('/status',{cache:'no-store'})).json();
            document.getElementById('dot').className=s.streaming?'on':'';
            document.getElementById('stat').textContent=s.streaming
              ?(s.width+'×'+s.height+' · '+s.fps+' fps · frame '+s.frames+' · '+s.viewers+' viewer(s)')
              :'camera not streaming – press Start on the phone';
          }catch(e){document.getElementById('stat').textContent='phone unreachable'}},1000);
        </script></body></html>
        """.trimIndent()
  }
}
