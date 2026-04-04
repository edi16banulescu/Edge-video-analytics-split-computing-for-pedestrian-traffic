package com.eduard.edgevideo

import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
import android.provider.Settings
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

    private val cameraPermissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted) {
            startCamera()
        } else {
            binding.modelStatusText.text = "Camera permission denied"
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        detector = TFLitePersonDetector(this)
        binding.modelStatusText.text = if (detector.isModelReady()) {
            "Model: ready (${TFLitePersonDetector.MODEL_PATH})"
        } else {
            "Model missing. Add assets/models/person_detection.tflite"
        }

        if (hasCameraPermission()) {
            startCamera()
        } else {
            cameraPermissionLauncher.launch(Manifest.permission.CAMERA)
        }

        lifecycleScope.launch {
            while (isActive) {
                val pending = publisher.pendingCount()
                binding.networkText.text = "Server queue: $pending"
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
        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)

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
                    deviceId = Settings.Secure.getString(contentResolver, Settings.Secure.ANDROID_ID),
                    timestampEpochMs = System.currentTimeMillis(),
                    frameIndex = currentFrame,
                    inferenceLatencyMs = result.latencyMs,
                    detectedPersons = result.detectedPersons,
                    averageConfidence = result.averageConfidence
                )

                lifecycleScope.launch {
                    val sent = withContext(Dispatchers.IO) { publisher.publish(event) }
                    binding.personCountText.text = "Persons: ${result.detectedPersons}"
                    binding.latencyText.text = "Latency: ${result.latencyMs} ms"
                    binding.networkText.text = if (sent) "Server: event sent" else "Server: queued (offline?)"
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
}

