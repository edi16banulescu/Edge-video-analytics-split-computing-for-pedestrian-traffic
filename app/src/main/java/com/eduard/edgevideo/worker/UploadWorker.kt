package com.eduard.edgevideo.worker

import android.content.Context
import android.util.Log
import androidx.hilt.work.HiltWorker
import androidx.work.CoroutineWorker
import androidx.work.WorkerParameters
import com.eduard.edgevideo.data.local.PendingEventDao
import com.eduard.edgevideo.data.local.toInferenceEvent
import com.eduard.edgevideo.data.network.InferenceApi
import dagger.assisted.Assisted
import dagger.assisted.AssistedInject

@HiltWorker
class UploadWorker @AssistedInject constructor(
    @Assisted appContext: Context,
    @Assisted params: WorkerParameters,
    private val dao: PendingEventDao,
    private val api: InferenceApi,
) : CoroutineWorker(appContext, params) {

    override suspend fun doWork(): Result {
        val pending = dao.getAll()

        for (entity in pending) {
            val start = System.currentTimeMillis()
            val response = runCatching {
                api.postInferenceEvent(entity.toInferenceEvent())
            }.getOrNull()
            val rtt = System.currentTimeMillis() - start

            if (response?.isSuccessful == true) {
                dao.delete(entity)
                Log.i(
                    TAG,
                    "frame=${entity.frameIndex} " +
                        "inferenceMs=${entity.inferenceLatencyMs} " +
                        "networkRttMs=$rtt " +
                        "persons=${entity.detectedPersons} " +
                        "confidence=${"%.2f".format(entity.averageConfidence)}"
                )
            } else {
                return Result.retry()
            }
        }
        return Result.success()
    }

    companion object {
        const val TAG = "METRICS"
    }
}
