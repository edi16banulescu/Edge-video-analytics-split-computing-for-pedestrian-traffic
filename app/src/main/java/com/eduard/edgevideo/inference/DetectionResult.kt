package com.eduard.edgevideo.inference

data class DetectionResult(
    val detectedPersons: Int,
    val averageConfidence: Float,
    val latencyMs: Long,
    // Split-mode breakdown — all zero for on-device mode
    val headLatencyMs: Long = 0L,
    val networkRttMs: Long = 0L,
    val serverInferenceMs: Long = 0L,
)

