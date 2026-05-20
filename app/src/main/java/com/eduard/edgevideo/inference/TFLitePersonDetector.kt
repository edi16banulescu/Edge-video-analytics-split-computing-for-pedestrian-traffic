package com.eduard.edgevideo.inference

import android.content.Context
import android.graphics.Bitmap
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import java.io.Closeable
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import androidx.core.graphics.scale

class TFLitePersonDetector(context: Context) : Closeable {
    private val interpreter: Interpreter?
    private val inputWidth: Int
    private val inputHeight: Int
    private val inputChannels: Int
    private val inputDataType: DataType?
    private val outputBoxesIndex: Int?
    private val outputScoresIndex: Int?
    private val outputClassesIndex: Int?
    private val outputCountIndex: Int?
    private val detectionCapacity: Int

    init {
        val loadedInterpreter = runCatching {
            Interpreter(
                loadModelFile(context, MODEL_PATH),
                Interpreter.Options().setNumThreads(4)
            )
        }.getOrNull()

        interpreter = loadedInterpreter

        val inputTensor = loadedInterpreter?.getInputTensor(0)
        val inputShape = inputTensor?.shape()
        inputHeight = inputShape?.getOrNull(1) ?: 0
        inputWidth = inputShape?.getOrNull(2) ?: 0
        inputChannels = inputShape?.getOrNull(3) ?: 3
        inputDataType = inputTensor?.dataType()

        val outputDetails = loadedInterpreter?.let { interpreter ->
            (0 until interpreter.outputTensorCount).map { index ->
                index to interpreter.getOutputTensor(index)
            }
        }.orEmpty()

        val boxes = outputDetails.firstOrNull { (_, tensor) ->
            val shape = tensor.shape()
            shape.size == 3 && shape.lastOrNull() == 4
        }?.first
        val scores = outputDetails.firstOrNull { (_, tensor) ->
            val shape = tensor.shape()
            shape.size >= 2 && shape.lastOrNull() != 4
        }?.first
        val classes = outputDetails.firstOrNull { (index, tensor) ->
            index != boxes && index != scores && tensor.shape().size >= 2
        }?.first
        val count = outputDetails.firstOrNull { (_, tensor) ->
            tensor.shape().contentEquals(intArrayOf(1)) || tensor.shape().contentEquals(intArrayOf())
        }?.first

        outputBoxesIndex = boxes
        outputScoresIndex = scores
        outputClassesIndex = classes
        outputCountIndex = count

        detectionCapacity = outputDetails.firstOrNull { (_, tensor) ->
            val shape = tensor.shape()
            shape.size >= 2 && shape[shape.size - 1] > 0
        }?.second?.shape()?.getOrNull(1) ?: 10
    }

    fun isModelReady(): Boolean = interpreter != null && inputWidth > 0 && inputHeight > 0

    fun detect(bitmap: Bitmap): DetectionResult {
        val tfLite = interpreter ?: return DetectionResult(
            detectedPersons = 0,
            averageConfidence = 0f,
            latencyMs = 0L
        )

        if (inputWidth <= 0 || inputHeight <= 0) {
            return DetectionResult(
                detectedPersons = 0,
                averageConfidence = 0f,
                latencyMs = 0L
            )
        }

        val start = System.currentTimeMillis()
        val inputBuffer = bitmapToInputBuffer(bitmap)

        val boxes = outputBoxesIndex?.let { Array(1) { Array(detectionCapacity) { FloatArray(4) } } }
        val scores = outputScoresIndex?.let { Array(1) { FloatArray(detectionCapacity) } }
        val classes = outputClassesIndex?.let { Array(1) { FloatArray(detectionCapacity) } }
        val count = outputCountIndex?.let { FloatArray(1) }

        val outputs = mutableMapOf<Int, Any>()
        if (boxes != null) outputs[outputBoxesIndex] = boxes
        if (scores != null) outputs[outputScoresIndex] = scores
        if (classes != null) outputs[outputClassesIndex] = classes
        if (count != null) outputs[outputCountIndex] = count

        runCatching {
            tfLite.runForMultipleInputsOutputs(arrayOf(inputBuffer), outputs)
        }

        val latency = System.currentTimeMillis() - start

        val threshold = 0.35f
        val detectionCount = when {
            count != null && count.isNotEmpty() && count[0] > 0 -> count[0].toInt()
            scores != null && scores.isNotEmpty() -> scores[0].size
            else -> 0
        }

        var detectedPersons = 0
        var confidenceSum = 0f

        for (index in 0 until detectionCount.coerceAtMost(detectionCapacity)) {
            val score = scores?.get(0)?.get(index) ?: continue
            if (score < threshold) continue
            // class 0 = person in COCO-trained models; skip if a class tensor exists and disagrees
            val classId = classes?.get(0)?.get(index)?.toInt() ?: 0
            if (classId != 0) continue

            detectedPersons += 1
            confidenceSum += score
        }

        val avgConfidence = if (detectedPersons == 0) 0f else confidenceSum / detectedPersons

        return DetectionResult(
            detectedPersons = detectedPersons,
            averageConfidence = avgConfidence,
            latencyMs = latency
        )
    }

    override fun close() {
        interpreter?.close()
    }

    private fun bitmapToInputBuffer(bitmap: Bitmap): ByteBuffer {
        val resized = bitmap.scale(inputWidth, inputHeight)
        val bufferSize = inputWidth * inputHeight * inputChannels * when (inputDataType) {
            DataType.FLOAT32 -> 4
            else -> 1
        }

        val byteBuffer = ByteBuffer.allocateDirect(bufferSize).order(ByteOrder.nativeOrder())
        val pixels = IntArray(inputWidth * inputHeight)
        resized.getPixels(pixels, 0, inputWidth, 0, 0, inputWidth, inputHeight)

        for (pixel in pixels) {
            val r = (pixel shr 16 and 0xFF)
            val g = (pixel shr 8 and 0xFF)
            val b = (pixel and 0xFF)

            when (inputDataType) {
                DataType.FLOAT32 -> {
                    byteBuffer.putFloat(r / 255.0f)
                    byteBuffer.putFloat(g / 255.0f)
                    byteBuffer.putFloat(b / 255.0f)
                }
                else -> {
                    byteBuffer.put(r.toByte())
                    byteBuffer.put(g.toByte())
                    byteBuffer.put(b.toByte())
                }
            }
        }

        byteBuffer.rewind()
        return byteBuffer
    }

    companion object {
        const val MODEL_PATH = "models/person_detection.tflite"

        private fun loadModelFile(context: Context, path: String): MappedByteBuffer {
            val descriptor = context.assets.openFd(path)
            FileInputStream(descriptor.fileDescriptor).use { input ->
                val channel = input.channel
                return channel.map(FileChannel.MapMode.READ_ONLY, descriptor.startOffset, descriptor.declaredLength)
            }
        }
    }
}

