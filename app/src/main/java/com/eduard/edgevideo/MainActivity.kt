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
import com.eduard.edgevideo.data.network.NetworkModule
import com.eduard.edgevideo.databinding.ActivityMainBinding
import com.eduard.edgevideo.inference.TFLitePersonDetector
import com.google.common.util.concurrent.ListenableFuture
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.UUID
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicLong

class MainActivity : AppCompatActivity() {
    private lateinit var binding: ActivityMainBinding
    private lateinit var detector: TFLitePersonDetector
    private val publisher = EventPublisher(NetworkModule.api)
    private val frameIndex = AtomicLong(0)
    private val analyzerExecutor = Executors.newSingleThreadExecutor()
    private val sessionId = UUID.randomUUID().toString()
    private val deviceId by lazy { getOrCreateDeviceId() }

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
        binding.modelStatusText.text = if (detector.isModelReady()) {
            getString(R.string.model_ready, TFLitePersonDetector.MODEL_PATH)
        } else {
            getString(R.string.model_missing)
        }

        if (hasCameraPermission()) {
            startCamera()
        } else {
            cameraPermissionLauncher.launch(Manifest.permission.CAMERA)
        }

        lifecycleScope.launch {
            while (isActive) {
                val pending = publisher.pendingCount()
                binding.networkText.text = getString(R.string.server_queue, pending)
                publisher.flush()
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

                val bitmap = runCatching { ImageProxyBitmapConverter.toBitmap(image) }.getOrNull()
                image.close()

                if (bitmap == null) {
                    return@setAnalyzer
                }

                val result = detector.detect(bitmap)
                val event = InferenceEvent(
                    sessionId = sessionId,
                    deviceId = deviceId,
                    timestampEpochMs = System.currentTimeMillis(),
                    frameIndex = currentFrame,
                    inferenceLatencyMs = result.latencyMs,
                    detectedPersons = result.detectedPersons,
                    averageConfidence = result.averageConfidence
                )

                lifecycleScope.launch {
                    val sent = withContext(Dispatchers.IO) { publisher.publish(event) }
                    binding.personCountText.text = getString(R.string.persons_count, result.detectedPersons)
                    binding.latencyText.text = getString(R.string.latency_ms, result.latencyMs)
                    binding.networkText.text = if (sent) {
                        getString(R.string.server_event_sent)
                    } else {
                        getString(R.string.server_queued)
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
    }
}

