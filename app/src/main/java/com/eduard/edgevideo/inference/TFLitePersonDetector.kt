package com.eduard.edgevideo.inference

import android.content.Context
import android.graphics.Bitmap
import org.tensorflow.lite.support.image.TensorImage
import org.tensorflow.lite.task.vision.detector.ObjectDetector

class TFLitePersonDetector(context: Context) {
    private val objectDetector: ObjectDetector?

    init {
        objectDetector = runCatching {
            val options = ObjectDetector.ObjectDetectorOptions.builder()
                .setScoreThreshold(0.35f)
                .setMaxResults(10)
                .build()

            ObjectDetector.createFromFileAndOptions(
                context,
                MODEL_PATH,
                options
            )
        }.getOrNull()
    }

    fun isModelReady(): Boolean = objectDetector != null

    fun detect(bitmap: Bitmap): DetectionResult {
        val detector = objectDetector ?: return DetectionResult(
            detectedPersons = 0,
            averageConfidence = 0f,
            latencyMs = 0L
        )

        val start = System.currentTimeMillis()
        val results = detector.detect(TensorImage.fromBitmap(bitmap))
        val latency = System.currentTimeMillis() - start

        val personCandidates = results.filter { detection ->
            detection.categories.any { category ->
                category.label.contains("person", ignoreCase = true)
            }
        }

        val selected = if (personCandidates.isEmpty()) results else personCandidates
        val confidences = selected.mapNotNull { it.categories.firstOrNull()?.score }

        val avgConfidence = if (confidences.isEmpty()) 0f else confidences.average().toFloat()

        return DetectionResult(
            detectedPersons = selected.size,
            averageConfidence = avgConfidence,
            latencyMs = latency
        )
    }

    companion object {
        const val MODEL_PATH = "models/person_detection.tflite"
    }
}

