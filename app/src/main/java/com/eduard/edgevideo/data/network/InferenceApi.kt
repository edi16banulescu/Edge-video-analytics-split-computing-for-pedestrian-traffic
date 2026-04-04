package com.eduard.edgevideo.data.network

import com.eduard.edgevideo.data.model.InferenceEvent
import retrofit2.Response
import retrofit2.http.Body
import retrofit2.http.POST

interface InferenceApi {
    @POST("/v1/inference-events")
    suspend fun postInferenceEvent(@Body payload: InferenceEvent): Response<Unit>
}

