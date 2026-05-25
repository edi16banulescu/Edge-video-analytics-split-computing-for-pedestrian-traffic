package com.eduard.edgevideo

import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import androidx.lifecycle.lifecycleScope
import com.eduard.edgevideo.camera.ImageProxyBitmapConverter
import com.eduard.edgevideo.data.model.InferenceEvent
import com.eduard.edgevideo.data.network.EventPublisher
import com.eduard.edgevideo.databinding.ActivityMainBinding
import com.eduard.edgevideo.inference.AdaptationBenchmark
import com.eduard.edgevideo.inference.SplitPersonDetector
import com.eduard.edgevideo.inference.TFLitePersonDetector
import android.graphics.Bitmap
import android.graphics.Matrix
import com.google.common.util.concurrent.ListenableFuture
import dagger.hilt.android.AndroidEntryPoint
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import java.util.UUID
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicLong
import javax.inject.Inject

@AndroidEntryPoint
class MainActivity : AppCompatActivity() {
    private lateinit var binding: ActivityMainBinding
    private lateinit var detector: TFLitePersonDetector
    private var splitDetector: SplitPersonDetector? = null
    @Volatile private var useSplitMode = false

    @Inject lateinit var publisher: EventPublisher

    private val frameIndex = AtomicLong(0)
    private val analyzerExecutor = Executors.newSingleThreadExecutor()
    private val sessionId = UUID.randomUUID().toString()
    private val deviceId by lazy { getOrCreateDeviceId() }

    private val detectionWindow = ArrayDeque<Int>(SMOOTHING_WINDOW)
    private fun smoothedCount(raw: Int): Int {
        if (detectionWindow.size >= SMOOTHING_WINDOW) detectionWindow.removeFirst()
        detectionWindow.addLast(raw)
        return detectionWindow.average().toInt()
    }

    private val cameraPermissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted) {
            startCamera()
        } else {
            binding.modelStatusText.text = getString(R.string.camera_permission_denied)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        detector = TFLitePersonDetector(this)

        if (BuildConfig.SPLIT_COMPUTING_ENABLED) {
            splitDetector = SplitPersonDetector(this)
            val splitReady = splitDetector!!.isReady()
            binding.modelStatusText.text = if (splitReady) "Benchmarking paths…" else "Split mode: head.tflite missing"

            if (splitReady && detector.isModelReady()) {
                lifecycleScope.launch {
                    val bench = AdaptationBenchmark.run(detector, splitDetector!!)
                    useSplitMode = bench.useSplitMode
                    binding.modelStatusText.text =
                        "Mode: ${if (useSplitMode) "SPLIT" else "ON-DEVICE"} — ${bench.reason}"
                }
            }
        } else {
            binding.modelStatusText.text = if (detector.isModelReady()) {
                getString(R.string.model_ready, TFLitePersonDetector.MODEL_PATH)
            } else {
                getString(R.string.model_missing)
            }
        }

        if (hasCameraPermission()) {
            startCamera()
        } else {
            cameraPermissionLauncher.launch(Manifest.permission.CAMERA)
        }

        lifecycleScope.launch {
            while (isActive) {
                binding.networkText.text = getString(R.string.server_queue, publisher.pendingCount())
                delay(3000)
            }
        }
    }

    private fun hasCameraPermission(): Boolean {
        return ContextCompat.checkSelfPermission(
            this,
            Manifest.permission.CAMERA
        ) == PackageManager.PERMISSION_GRANTED
    }

    private fun startCamera() {
        val cameraProviderFuture: ListenableFuture<ProcessCameraProvider> =
            ProcessCameraProvider.getInstance(this)

        cameraProviderFuture.addListener({
            val cameraProvider = cameraProviderFuture.get()

            val preview = Preview.Builder().build().also {
                it.surfaceProvider = binding.previewView.surfaceProvider
            }

            val analysis = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .build()

            analysis.setAnalyzer(analyzerExecutor) { image ->
                val currentFrame = frameIndex.incrementAndGet()

                if (currentFrame % 5L != 0L) {
                    image.close()
                    return@setAnalyzer
                }

                val rotation = image.imageInfo.rotationDegrees
                val bitmap = runCatching { ImageProxyBitmapConverter.toBitmap(image) }.getOrNull()
                image.close()

                if (bitmap == null) {
                    return@setAnalyzer
                }

                val oriented = if (rotation != 0) {
                    val matrix = Matrix().apply { postRotate(rotation.toFloat()) }
                    Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
                } else bitmap

                val split = splitDetector
                if (useSplitMode && split != null) {
                    // Split path: suspend function, must run in a coroutine
                    lifecycleScope.launch {
                        val result = split.detect(oriented)
                        val event = InferenceEvent(
                            sessionId         = sessionId,
                            deviceId          = deviceId,
                            timestampEpochMs  = System.currentTimeMillis(),
                            frameIndex        = currentFrame,
                            inferenceLatencyMs = result.headLatencyMs,
                            networkRttMs      = result.networkRttMs,
                            detectedPersons   = result.detectedPersons,
                            averageConfidence = result.averageConfidence,
                            headLatencyMs     = result.headLatencyMs,
                            serverInferenceMs = result.serverInferenceMs,
                            inferenceMode     = "split",
                        )
                        val displayCount = smoothedCount(result.detectedPersons)
                        publisher.publish(event)
                        binding.personCountText.text = getString(R.string.persons_count, displayCount)
                        binding.latencyText.text = "head=${result.headLatencyMs}ms net=${result.networkRttMs}ms"
                        binding.networkText.text = getString(R.string.server_queue, publisher.pendingCount())
                    }
                } else {
                    // On-device path: blocking, runs on analyzerExecutor
                    val result = detector.detect(oriented)
                    val event = InferenceEvent(
                        sessionId         = sessionId,
                        deviceId          = deviceId,
                        timestampEpochMs  = System.currentTimeMillis(),
                        frameIndex        = currentFrame,
                        inferenceLatencyMs = result.latencyMs,
                        detectedPersons   = result.detectedPersons,
                        averageConfidence = result.averageConfidence,
                        inferenceMode     = "on_device",
                    )
                    lifecycleScope.launch {
                        val displayCount = smoothedCount(result.detectedPersons)
                        publisher.publish(event)
                        binding.personCountText.text = getString(R.string.persons_count, displayCount)
                        binding.latencyText.text = getString(R.string.latency_ms, result.latencyMs)
                        binding.networkText.text = getString(R.string.server_queue, publisher.pendingCount())
                    }
                }
            }

            cameraProvider.unbindAll()
            cameraProvider.bindToLifecycle(
                this,
                CameraSelector.DEFAULT_BACK_CAMERA,
                preview,
                analysis
            )
        }, ContextCompat.getMainExecutor(this))
    }

    override fun onDestroy() {
        super.onDestroy()
        analyzerExecutor.shutdown()
        splitDetector?.close()
    }

    private fun getOrCreateDeviceId(): String {
        val prefs = getSharedPreferences("device_prefs", MODE_PRIVATE)
        val existing = prefs.getString(KEY_DEVICE_ID, null)
        if (!existing.isNullOrBlank()) {
            return existing
        }

        val generated = UUID.randomUUID().toString()
        prefs.edit().putString(KEY_DEVICE_ID, generated).apply()
        return generated
    }

    companion object {
        private const val KEY_DEVICE_ID = "device_id"
        private const val SMOOTHING_WINDOW = 8
    }
}
