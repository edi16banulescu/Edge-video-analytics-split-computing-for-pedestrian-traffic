package com.eduard.edgevideo.data.network

import com.eduard.edgevideo.data.model.InferenceEvent
import com.eduard.edgevideo.data.model.SplitInferenceResponse
import okhttp3.RequestBody
import retrofit2.Response
import retrofit2.http.Body
import retrofit2.http.Headers
import retrofit2.http.POST

interface InferenceApi {
    @POST("/v1/inference-events")
    suspend fun postInferenceEvent(@Body payload: InferenceEvent): Response<Unit>

    @Headers("Content-Type: application/octet-stream")
    @POST("/v1/split-inference")
    suspend fun splitInference(@Body body: RequestBody): Response<SplitInferenceResponse>
}

