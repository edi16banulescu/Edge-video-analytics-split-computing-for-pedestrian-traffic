package com.eduard.edgevideo.data.model

data class InferenceEvent(
    val sessionId: String,
    val deviceId: String,
    val timestampEpochMs: Long,
    val frameIndex: Long,
    val inferenceLatencyMs: Long,
    val detectedPersons: Int,
    val averageConfidence: Float,
    val appVersion: String = "0.1.0-mvp",
    val networkRttMs: Long = 0,
    // Split-mode breakdown (0 for on-device mode)
    val headLatencyMs: Long = 0,
    val serverInferenceMs: Long = 0,
    val inferenceMode: String = "on_device",  // "on_device" | "split"
)

