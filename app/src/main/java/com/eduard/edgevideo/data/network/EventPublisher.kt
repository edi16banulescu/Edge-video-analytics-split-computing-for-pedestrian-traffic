package com.eduard.edgevideo.data.network

import com.eduard.edgevideo.data.model.InferenceEvent
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock

class EventPublisher(
    private val api: InferenceApi
) {
    private val mutex = Mutex()
    private val backlog = ArrayDeque<InferenceEvent>()

    suspend fun publish(event: InferenceEvent): Boolean {
        mutex.withLock {
            backlog.addLast(event)
        }
        return flush()
    }

    suspend fun flush(): Boolean {
        return mutex.withLock {
            var allSent = true
            while (backlog.isNotEmpty()) {
                val response = runCatching {
                    api.postInferenceEvent(backlog.first())
                }.getOrNull()

                if (response?.isSuccessful == true) {
                    backlog.removeFirst()
                } else {
                    allSent = false
                    break
                }
            }
            allSent
        }
    }

    suspend fun pendingCount(): Int = mutex.withLock { backlog.size }
}

