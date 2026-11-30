// GlassesSpeaker.kt — speaks text with Android's built-in TextToSpeech. When the glasses are
// connected to the phone over Bluetooth, Android sends this audio to the glasses' speakers.
//
// Served by MjpegServer as:
//   POST /speak   body: {"text": "...", "wait": true, "lang": "it"}   (lang optional, BCP-47)
//   200 {"ok": true}            -> spoken (after it finished, if wait=true)
//   400 {"error": "..."}        -> missing text / bad JSON
//   503 {"error": "..."}        -> TTS engine not ready

package com.example.glassesrelay

import android.content.Context
import android.media.AudioAttributes
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import org.json.JSONObject
import java.util.Locale
import java.util.UUID
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit

class GlassesSpeaker(context: Context) {

    @Volatile private var ready = false
    private val pending = ConcurrentHashMap<String, CountDownLatch>()

    private val tts: TextToSpeech = TextToSpeech(context.applicationContext) { status ->
        if (status == TextToSpeech.SUCCESS) {
            tts.language = Locale.US
            // USAGE_ASSISTANT plays over Bluetooth media (A2DP) to the glasses.
            // If the app keeps a Bluetooth SCO link open for the glasses microphone,
            // use USAGE_VOICE_COMMUNICATION instead so audio follows the SCO route.
            tts.setAudioAttributes(
                AudioAttributes.Builder()
                    .setUsage(AudioAttributes.USAGE_ASSISTANT)
                    .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                    .build()
            )
            tts.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
                override fun onStart(id: String) {}
                override fun onDone(id: String) { pending.remove(id)?.countDown() }
                @Deprecated("Deprecated in Java")
                override fun onError(id: String) { pending.remove(id)?.countDown() }
                override fun onError(id: String, errorCode: Int) { pending.remove(id)?.countDown() }
            })
            ready = true
        }
    }

    val isReady: Boolean get() = ready

    /** Speak [text], replacing anything still playing. Blocks until done if [wait]. */
    fun speak(text: String, wait: Boolean, timeoutMs: Long = 30_000, lang: String = ""): Boolean {
        if (!ready) return false
        if (lang.isNotEmpty()) setLanguage(lang)
        val id = UUID.randomUUID().toString()
        val latch = CountDownLatch(1)
        if (wait) pending[id] = latch
        val result = tts.speak(text, TextToSpeech.QUEUE_FLUSH, null, id)
        if (result != TextToSpeech.SUCCESS) { pending.remove(id); return false }
        if (wait) latch.await(timeoutMs, TimeUnit.MILLISECONDS)
        return true
    }

    @Volatile private var currentLang = ""

    private fun setLanguage(lang: String) {
        if (lang == currentLang) return
        val result = tts.setLanguage(Locale.forLanguageTag(lang))
        if (result != TextToSpeech.LANG_MISSING_DATA && result != TextToSpeech.LANG_NOT_SUPPORTED) currentLang = lang
    }

    fun shutdown() { tts.stop(); tts.shutdown() }
}

/**
 * Body of the POST /speak route. Call it from the server's request handler
 * (it runs on the server's worker thread, never the main thread, because it can block).
 * Returns (HTTP status, JSON response body).
 */
fun handleSpeak(speaker: GlassesSpeaker, requestBody: String): Pair<Int, String> {
    val json = try { JSONObject(requestBody) } catch (e: Exception) {
        return 400 to """{"error":"body must be JSON"}"""
    }
    val text = json.optString("text").trim()
    if (text.isEmpty()) return 400 to """{"error":"missing text"}"""
    if (!speaker.isReady) return 503 to """{"error":"text-to-speech not ready"}"""
    val wait = json.optBoolean("wait", true)
    val lang = json.optString("lang").trim()
    val ok = speaker.speak(text, wait, timeoutMs = 5_000L + 150L * text.length, lang = lang)
    return if (ok) 200 to """{"ok":true}""" else 503 to """{"error":"speak failed"}"""
}
