package com.eduard.edgevideo.data.model

data class SplitInferenceResponse(
    val detectedPersons: Int,
    val averageConfidence: Float,
    val detections: List<RemoteDetection>,
    val serverInferenceMs: Int,
)

data class RemoteDetection(
    val classId: Int,
    val score: Float,
    val box: List<Float>,
)
