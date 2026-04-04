package com.eduard.edgevideo.inference

data class DetectionResult(
    val detectedPersons: Int,
    val averageConfidence: Float,
    val latencyMs: Long
)

