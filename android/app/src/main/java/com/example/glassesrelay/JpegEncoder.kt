package com.example.glassesrelay

import android.graphics.ImageFormat
import android.graphics.Rect
import android.graphics.YuvImage
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer

/**
 * Converts the raw frames the glasses deliver into JPEGs a browser can show.
 *
 * With `compressVideo = false` (the default) the toolkit decodes on the phone and hands us I420:
 * a full Y plane, then a quarter-size U plane, then a quarter-size V plane. Android's built-in
 * JPEG encoder ([YuvImage]) wants NV21 (Y plane followed by interleaved V/U), so we re-pack the
 * chroma and let the hardware-friendly encoder do the rest.
 */
class JpegEncoder {
  private var nv21: ByteArray = ByteArray(0)
  private val out = ByteArrayOutputStream(256 * 1024)

  /** Copies an I420 frame out of the SDK buffer. Must run inside the frame collector. */
  fun copyI420(buffer: ByteBuffer, width: Int, height: Int): ByteArray? {
    val needed = width * height * 3 / 2
    val src = buffer.duplicate()
    if (width <= 0 || height <= 0 || src.remaining() < needed) return null
    val bytes = ByteArray(needed)
    src.get(bytes)
    return bytes
  }

  fun encode(i420: ByteArray, width: Int, height: Int, quality: Int): ByteArray {
    val ySize = width * height
    val quarter = ySize / 4
    if (nv21.size != ySize + 2 * quarter) nv21 = ByteArray(ySize + 2 * quarter)

    System.arraycopy(i420, 0, nv21, 0, ySize)
    val uStart = ySize
    val vStart = ySize + quarter
    var o = ySize
    for (i in 0 until quarter) {
      nv21[o++] = i420[vStart + i]
      nv21[o++] = i420[uStart + i]
    }

    out.reset()
    YuvImage(nv21, ImageFormat.NV21, width, height, null)
        .compressToJpeg(Rect(0, 0, width, height), quality, out)
    return out.toByteArray()
  }
}
