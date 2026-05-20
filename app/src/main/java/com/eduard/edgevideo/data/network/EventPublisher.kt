package com.eduard.edgevideo.data.network

import javax.inject.Inject
import androidx.work.BackoffPolicy
import androidx.work.Constraints
import androidx.work.ExistingWorkPolicy
import androidx.work.NetworkType
import androidx.work.OneTimeWorkRequestBuilder
import androidx.work.WorkManager
import com.eduard.edgevideo.data.local.PendingEventDao
import com.eduard.edgevideo.data.local.toEntity
import com.eduard.edgevideo.data.model.InferenceEvent
import com.eduard.edgevideo.worker.UploadWorker
import java.util.concurrent.TimeUnit

class EventPublisher @Inject constructor(
    private val dao: PendingEventDao,
    private val workManager: WorkManager,
) {
    suspend fun publish(event: InferenceEvent) {
        dao.insert(event.toEntity())
        enqueueUpload()
    }

    fun flush() = enqueueUpload()

    suspend fun pendingCount(): Int = dao.count()

    private fun enqueueUpload() {
        val request = OneTimeWorkRequestBuilder<UploadWorker>()
            .setConstraints(
                Constraints.Builder()
                    .setRequiredNetworkType(NetworkType.CONNECTED)
                    .build()
            )
            .setBackoffCriteria(BackoffPolicy.EXPONENTIAL, 10, TimeUnit.SECONDS)
            .build()
        workManager.enqueueUniqueWork(WORK_NAME, ExistingWorkPolicy.KEEP, request)
    }

    companion object {
        private const val WORK_NAME = "inference-upload"
    }
}
