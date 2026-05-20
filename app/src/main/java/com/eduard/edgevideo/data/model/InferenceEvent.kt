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
)

