package com.example.glassesrelay

import android.content.Context
import android.content.Intent
import android.os.Bundle
import android.speech.RecognitionListener
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import java.util.Locale

/**
 * Push-to-talk on the PHONE's microphone, for when the phone camera is the video source
 * (the glasses' own speech recognizer needs a glasses session).
 *
 * Uses Android's SpeechRecognizer (Google's speech service on most phones) in the phone's
 * language. One utterance per start(): it ends when you call stop() or when you stop talking,
 * and the final text goes to [onFinal]. All calls must be made on the main thread.
 */
class PhoneListener(
    private val context: Context,
    private val onFinal: (String) -> Unit,
    private val onListening: (Boolean) -> Unit,
    private val onProblem: (String) -> Unit,
) {
  private var recognizer: SpeechRecognizer? = null

  val available: Boolean get() = SpeechRecognizer.isRecognitionAvailable(context)

  fun start() {
    if (!available) {
      onProblem("No speech recognition service on this phone (install or enable the Google app).")
      return
    }
    val r = recognizer ?: SpeechRecognizer.createSpeechRecognizer(context).also {
      it.setRecognitionListener(listener)
      recognizer = it
    }
    val intent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
      putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
      putExtra(RecognizerIntent.EXTRA_LANGUAGE, Locale.getDefault().toLanguageTag())
      putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, false)
      // Hints only; many recognizers ignore them. Give people time to think between words.
      putExtra(RecognizerIntent.EXTRA_SPEECH_INPUT_COMPLETE_SILENCE_LENGTH_MILLIS, 2500L)
      putExtra(RecognizerIntent.EXTRA_SPEECH_INPUT_POSSIBLY_COMPLETE_SILENCE_LENGTH_MILLIS, 2500L)
    }
    r.cancel()
    r.startListening(intent)
    onListening(true)
  }

  /** Stop recording; the recognizer still delivers the final text for what was said. */
  fun stop() = recognizer?.stopListening()

  /** Stop and forget; nothing is delivered. */
  fun cancel() {
    recognizer?.cancel()
    onListening(false)
  }

  fun destroy() {
    recognizer?.destroy()
    recognizer = null
  }

  private val listener = object : RecognitionListener {
    override fun onResults(results: Bundle?) {
      onListening(false)
      val text = results?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)?.firstOrNull()?.trim()
      if (text.isNullOrEmpty()) onProblem("Didn't catch that, tap to talk again.") else onFinal(text)
    }

    override fun onError(error: Int) {
      onListening(false)
      onProblem(
          when (error) {
            SpeechRecognizer.ERROR_NO_MATCH, SpeechRecognizer.ERROR_SPEECH_TIMEOUT ->
                "Didn't catch that, tap to talk again."
            SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS -> "Microphone permission was not granted."
            SpeechRecognizer.ERROR_NETWORK, SpeechRecognizer.ERROR_NETWORK_TIMEOUT ->
                "Speech recognition needs the internet (or an offline language pack)."
            SpeechRecognizer.ERROR_RECOGNIZER_BUSY -> "Speech recognizer busy, try again."
            else -> "Speech recognition error ($error)."
          })
    }

    override fun onReadyForSpeech(params: Bundle?) {}
    override fun onBeginningOfSpeech() {}
    override fun onRmsChanged(rmsdB: Float) {}
    override fun onBufferReceived(buffer: ByteArray?) {}
    override fun onEndOfSpeech() {}
    override fun onPartialResults(partialResults: Bundle?) {}
    override fun onEvent(eventType: Int, params: Bundle?) {}
  }
}
