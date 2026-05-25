package com.eduard.edgevideo.data.local

import androidx.room.Entity
import androidx.room.PrimaryKey
import com.eduard.edgevideo.data.model.InferenceEvent

@Entity(tableName = "pending_events")
data class PendingEventEntity(
    @PrimaryKey(autoGenerate = true) val id: Long = 0,
    val sessionId: String,
    val deviceId: String,
    val timestampEpochMs: Long,
    val frameIndex: Long,
    val inferenceLatencyMs: Long,
    val detectedPersons: Int,
    val averageConfidence: Float,
    val appVersion: String,
    val networkRttMs: Long = 0,
    val headLatencyMs: Long = 0,
    val serverInferenceMs: Long = 0,
    val inferenceMode: String = "on_device",
)

fun InferenceEvent.toEntity() = PendingEventEntity(
    sessionId = sessionId,
    deviceId = deviceId,
    timestampEpochMs = timestampEpochMs,
    frameIndex = frameIndex,
    inferenceLatencyMs = inferenceLatencyMs,
    detectedPersons = detectedPersons,
    averageConfidence = averageConfidence,
    appVersion = appVersion,
    networkRttMs = networkRttMs,
    headLatencyMs = headLatencyMs,
    serverInferenceMs = serverInferenceMs,
    inferenceMode = inferenceMode,
)

fun PendingEventEntity.toInferenceEvent() = InferenceEvent(
    sessionId = sessionId,
    deviceId = deviceId,
    timestampEpochMs = timestampEpochMs,
    frameIndex = frameIndex,
    inferenceLatencyMs = inferenceLatencyMs,
    detectedPersons = detectedPersons,
    averageConfidence = averageConfidence,
    appVersion = appVersion,
    networkRttMs = networkRttMs,
    headLatencyMs = headLatencyMs,
    serverInferenceMs = serverInferenceMs,
    inferenceMode = inferenceMode,
)
