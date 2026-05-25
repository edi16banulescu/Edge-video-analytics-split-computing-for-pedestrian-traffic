package com.eduard.edgevideo.inference

import android.content.Context
import android.graphics.Bitmap
import android.util.Log
import androidx.core.graphics.scale
import com.eduard.edgevideo.data.network.NetworkModule
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.RequestBody.Companion.toRequestBody
import org.tensorflow.lite.Interpreter
import java.io.Closeable
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel

/**
 * Split-computing detector.
 *
 * Head (on-device): head.tflite  — image_tensor → [1, 19, 19, 512] float32 feature map
 * Tail (server):    frozen_inference_graph.pb fed via POST /v1/split-inference
 *
 * The feature map is serialized as raw little-endian float32 bytes (722 KB per frame)
 * and sent to the server, which runs the SSD postprocessor and returns detections JSON.
 *
 * Metrics logged to logcat tag METRICS_SPLIT:
 *   headMs  — head TFLite inference time
 *   netMs   — round-trip HTTP time (upload + server inference + download)
 *   serverMs — server-reported inference time (subset of netMs)
 *   persons — detected person count from server
 */
class SplitPersonDetector(
    context: Context,
    modelPath: String = HEAD_MODEL_PATH,
) : Closeable {

    private val interpreter: Interpreter?
    private val inputWidth: Int
    private val inputHeight: Int
    private val featureMapSize: Int

    init {
        val loaded = runCatching {
            Interpreter(loadModelFile(context, modelPath), Interpreter.Options().setNumThreads(4))
        }.getOrNull()
        interpreter = loaded

        val shape = loaded?.getInputTensor(0)?.shape()
        inputHeight = shape?.getOrNull(1) ?: 300
        inputWidth  = shape?.getOrNull(2) ?: 300

        val outShape = loaded?.getOutputTensor(0)?.shape()
        featureMapSize = outShape?.fold(1, Int::times) ?: (1 * 19 * 19 * 512)

        Log.d(TAG, "Head model: input=[${inputHeight}x${inputWidth}] featureMapFloats=$featureMapSize")
    }

    fun isReady(): Boolean = interpreter != null

    suspend fun detect(bitmap: Bitmap): DetectionResult = withContext(Dispatchers.IO) {
        val tfLite = interpreter ?: return@withContext DetectionResult(0, 0f, 0L)

        // ── Head inference ────────────────────────────────────────────────────
        val headStart = System.currentTimeMillis()
        val inputBuffer = bitmapToBuffer(bitmap)
        val featureMap = Array(1) { Array(19) { Array(19) { FloatArray(512) } } }
        tfLite.run(inputBuffer, featureMap)
        val headMs = System.currentTimeMillis() - headStart

        // Serialize [1,19,19,512] float32 to bytes (native = little-endian on Android)
        val bytes = ByteBuffer.allocate(featureMapSize * 4).order(ByteOrder.nativeOrder())
        for (h in 0 until 19) for (w in 0 until 19) for (c in 0 until 512) {
            bytes.putFloat(featureMap[0][h][w][c])
        }
        val body = bytes.array().toRequestBody("application/octet-stream".toMediaType())

        // ── Server tail inference ─────────────────────────────────────────────
        val netStart = System.currentTimeMillis()
        val response = runCatching {
            NetworkModule.api.splitInference(body)
        }.getOrNull()
        val netMs = System.currentTimeMillis() - netStart

        if (response == null || !response.isSuccessful || response.body() == null) {
            Log.w(TAG, "Split inference request failed: ${response?.code()}")
            return@withContext DetectionResult(0, 0f, headMs + netMs)
        }

        val result = response.body()!!
        Log.d(TAG, "METRICS_SPLIT frame headMs=$headMs netMs=$netMs serverMs=${result.serverInferenceMs} persons=${result.detectedPersons} confidence=${"%.3f".format(result.averageConfidence)}")

        DetectionResult(
            detectedPersons   = result.detectedPersons,
            averageConfidence = result.averageConfidence,
            latencyMs         = headMs + netMs,
            headLatencyMs     = headMs,
            networkRttMs      = netMs,
            serverInferenceMs = result.serverInferenceMs.toLong(),
        )
    }

    override fun close() {
        interpreter?.close()
    }

    private fun bitmapToBuffer(bitmap: Bitmap): ByteBuffer {
        val resized = bitmap.scale(inputWidth, inputHeight)
        val buf = ByteBuffer.allocateDirect(inputWidth * inputHeight * 3 * 4).order(ByteOrder.nativeOrder())
        val pixels = IntArray(inputWidth * inputHeight)
        resized.getPixels(pixels, 0, inputWidth, 0, 0, inputWidth, inputHeight)
        for (pixel in pixels) {
            buf.putFloat(((pixel shr 16 and 0xFF) / 127.5f) - 1f)
            buf.putFloat(((pixel shr 8  and 0xFF) / 127.5f) - 1f)
            buf.putFloat(((pixel        and 0xFF) / 127.5f) - 1f)
        }
        buf.rewind()
        return buf
    }

    companion object {
        const val HEAD_MODEL_PATH = "models/head.tflite"
        private const val TAG = "SplitDetector"

        private fun loadModelFile(context: Context, path: String): MappedByteBuffer {
            val descriptor = context.assets.openFd(path)
            return FileInputStream(descriptor.fileDescriptor).use { input ->
                input.channel.map(FileChannel.MapMode.READ_ONLY, descriptor.startOffset, descriptor.declaredLength)
            }
        }
    }
}
