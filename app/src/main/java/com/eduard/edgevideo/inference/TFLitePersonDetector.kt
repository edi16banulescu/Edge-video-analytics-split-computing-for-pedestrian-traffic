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
import android.util.Log
import androidx.core.graphics.scale
import com.eduard.edgevideo.BuildConfig

class TFLitePersonDetector(
    context: Context,
    modelPath: String = MODEL_PATH
) : Closeable {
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
    private val outputIsInt8: Boolean
    private val scoresScale: Float
    private val scoresZeroPoint: Int
    private val classesScale: Float
    private val classesZeroPoint: Int

    init {
        val loadedInterpreter = runCatching {
            Interpreter(
                loadModelFile(context, modelPath),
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
        val count = outputDetails.firstOrNull { (_, tensor) ->
            tensor.shape().contentEquals(intArrayOf(1)) || tensor.shape().contentEquals(intArrayOf())
        }?.first
        val scores = outputDetails.firstOrNull { (_, tensor) ->
            tensor.name().contains("score", ignoreCase = true)
        }?.first ?: outputDetails.filter { (index, tensor) ->
            index != boxes && index != count && tensor.shape().size >= 2
        }.maxByOrNull { (index, _) -> index }?.first
        val classes = outputDetails.firstOrNull { (_, tensor) ->
            tensor.name().contains("class", ignoreCase = true)
        }?.first ?: outputDetails.filter { (index, tensor) ->
            index != boxes && index != count && index != scores && tensor.shape().size >= 2
        }.firstOrNull()?.first

        outputBoxesIndex = boxes
        outputScoresIndex = scores
        outputClassesIndex = classes
        outputCountIndex = count

        val scoresTensor = outputDetails.firstOrNull { (i, _) -> i == scores }?.second
        outputIsInt8 = scoresTensor?.dataType() == DataType.INT8
        scoresScale = scoresTensor?.quantizationParams()?.scale ?: 1f
        scoresZeroPoint = scoresTensor?.quantizationParams()?.zeroPoint ?: 0
        val classesTensor = outputDetails.firstOrNull { (i, _) -> i == classes }?.second
        classesScale = classesTensor?.quantizationParams()?.scale ?: 1f
        classesZeroPoint = classesTensor?.quantizationParams()?.zeroPoint ?: 0

        Log.d(TAG, "=== TFLite model tensors ===")
        Log.d(TAG, "Input: ${inputDataType} [${inputHeight}x${inputWidth}x${inputChannels}]")
        outputDetails.forEach { (i, t) ->
            Log.d(TAG, "Output[$i] name='${t.name()}' shape=${t.shape().toList()} dtype=${t.dataType()}")
        }
        Log.d(TAG, "Assigned → boxes=$boxes scores=$scores classes=$classes count=$count (int8=$outputIsInt8)")

        detectionCapacity = scores?.let { scoreIdx ->
            outputDetails.firstOrNull { (index, _) -> index == scoreIdx }
                ?.second?.shape()?.getOrNull(1)
        } ?: outputDetails.firstOrNull { (_, tensor) ->
            val shape = tensor.shape()
            shape.size >= 2 && shape[shape.size - 1] > 0
        }?.second?.shape()?.getOrNull(1) ?: 10
    }

    fun isModelReady(): Boolean = interpreter != null && inputWidth > 0 && inputHeight > 0

    fun detect(bitmap: Bitmap): DetectionResult {
        val tfLite = interpreter ?: return DetectionResult(0, 0f, 0L)
        if (inputWidth <= 0 || inputHeight <= 0) return DetectionResult(0, 0f, 0L)

        val start = System.currentTimeMillis()
        val inputBuffer = bitmapToInputBuffer(bitmap)
        val threshold = 0.35f

        return if (outputIsInt8) detectInt8(tfLite, inputBuffer, start, threshold)
        else detectFloat(tfLite, inputBuffer, start, threshold)
    }

    private fun detectInt8(
        tfLite: Interpreter,
        inputBuffer: ByteBuffer,
        start: Long,
        threshold: Float
    ): DetectionResult {
        val boxesRaw = outputBoxesIndex?.let { Array(1) { Array(detectionCapacity) { ByteArray(4) } } }
        val scoresRaw = outputScoresIndex?.let { Array(1) { ByteArray(detectionCapacity) } }
        val classesRaw = outputClassesIndex?.let { Array(1) { ByteArray(detectionCapacity) } }
        val countRaw = outputCountIndex?.let { ByteArray(1) }

        val outputs = mutableMapOf<Int, Any>()
        if (boxesRaw != null) outputs[outputBoxesIndex!!] = boxesRaw
        if (scoresRaw != null) outputs[outputScoresIndex!!] = scoresRaw
        if (classesRaw != null) outputs[outputClassesIndex!!] = classesRaw
        if (countRaw != null) outputs[outputCountIndex!!] = countRaw

        val inferenceError = runCatching {
            tfLite.runForMultipleInputsOutputs(arrayOf(inputBuffer), outputs)
        }.exceptionOrNull()
        if (inferenceError != null) Log.e(TAG, "Inference failed: $inferenceError")

        val latency = System.currentTimeMillis() - start

        scoresRaw?.get(0)?.take(5)?.forEachIndexed { i, raw ->
            val score = (scoresScale * (raw.toInt() - scoresZeroPoint)).coerceAtLeast(0f)
            val rawClass = classesRaw?.get(0)?.get(i)?.toInt() ?: -1
            val cls = (classesScale * (rawClass - classesZeroPoint)).toInt()
            Log.d(TAG, "  det[$i] score=${"%.3f".format(score)} class=$cls (rawClass=$rawClass scale=$classesScale zp=$classesZeroPoint)")
        }

        val detectionCount = when {
            countRaw != null && countRaw.isNotEmpty() -> countRaw[0].toInt() and 0xFF
            scoresRaw != null -> scoresRaw[0].size
            else -> 0
        }

        val candidates = mutableListOf<Pair<Float, FloatArray>>()
        var confidenceSum = 0f
        for (index in 0 until detectionCount.coerceAtMost(detectionCapacity)) {
            val raw = scoresRaw?.get(0)?.get(index) ?: continue
            val score = (scoresScale * (raw.toInt() - scoresZeroPoint)).coerceAtLeast(0f)
            if (score < threshold) continue
            val classRaw = classesRaw?.get(0)?.get(index) ?: 0.toByte()
            val classId = (classesScale * (classRaw.toInt() - classesZeroPoint)).toInt()
            if (classId != PERSON_CLASS_ID) continue
            val box = boxesRaw?.get(0)?.get(index)
                ?.map { (it.toInt() and 0xFF) / 255f }?.toFloatArray() ?: FloatArray(4)
            candidates.add(score to box)
            confidenceSum += score
        }
        val detectedPersons = nmsCount(candidates)

        return DetectionResult(
            detectedPersons = detectedPersons,
            averageConfidence = if (detectedPersons == 0) 0f else confidenceSum / detectedPersons,
            latencyMs = latency
        )
    }

    private fun detectFloat(
        tfLite: Interpreter,
        inputBuffer: ByteBuffer,
        start: Long,
        threshold: Float
    ): DetectionResult {
        val boxes = outputBoxesIndex?.let { Array(1) { Array(detectionCapacity) { FloatArray(4) } } }
        val scores = outputScoresIndex?.let { Array(1) { FloatArray(detectionCapacity) } }
        val classes = outputClassesIndex?.let { Array(1) { FloatArray(detectionCapacity) } }
        val count = outputCountIndex?.let { FloatArray(1) }

        val outputs = mutableMapOf<Int, Any>()
        if (boxes != null) outputs[outputBoxesIndex!!] = boxes
        if (scores != null) outputs[outputScoresIndex!!] = scores
        if (classes != null) outputs[outputClassesIndex!!] = classes
        if (count != null) outputs[outputCountIndex!!] = count

        val inferenceError = runCatching {
            tfLite.runForMultipleInputsOutputs(arrayOf(inputBuffer), outputs)
        }.exceptionOrNull()
        if (inferenceError != null) Log.e(TAG, "Inference failed: $inferenceError")

        val latency = System.currentTimeMillis() - start

        scores?.get(0)?.take(5)?.forEachIndexed { i, s ->
            val cls = classes?.get(0)?.get(i)?.toInt() ?: -1
            Log.d(TAG, "  det[$i] score=${"%.3f".format(s)} class=$cls")
        }

        val detectionCount = when {
            count != null && count.isNotEmpty() && count[0] > 0 -> count[0].toInt()
            scores != null && scores.isNotEmpty() -> scores[0].size
            else -> 0
        }

        val candidates = mutableListOf<Pair<Float, FloatArray>>()
        var confidenceSum = 0f
        for (index in 0 until detectionCount.coerceAtMost(detectionCapacity)) {
            val score = scores?.get(0)?.get(index) ?: continue
            if (score < threshold) continue
            val classId = classes?.get(0)?.get(index)?.toInt() ?: 0
            if (classId != PERSON_CLASS_ID) continue
            val box = boxes?.get(0)?.get(index) ?: FloatArray(4)
            candidates.add(score to box)
            confidenceSum += score
        }
        val detectedPersons = nmsCount(candidates)

        return DetectionResult(
            detectedPersons = detectedPersons,
            averageConfidence = if (detectedPersons == 0) 0f else confidenceSum / detectedPersons,
            latencyMs = latency
        )
    }

    override fun close() {
        interpreter?.close()
    }

    private fun nmsCount(candidates: List<Pair<Float, FloatArray>>): Int {
        val sorted = candidates.sortedByDescending { it.first }
        val kept = mutableListOf<FloatArray>()
        for ((_, box) in sorted) {
            if (kept.none { iou(it, box) > NMS_IOU_THRESHOLD }) kept.add(box)
        }
        return kept.size
    }

    private fun iou(a: FloatArray, b: FloatArray): Float {
        // boxes are [ymin, xmin, ymax, xmax]
        val interYmin = maxOf(a[0], b[0])
        val interXmin = maxOf(a[1], b[1])
        val interYmax = minOf(a[2], b[2])
        val interXmax = minOf(a[3], b[3])
        val interArea = maxOf(0f, interYmax - interYmin) * maxOf(0f, interXmax - interXmin)
        if (interArea == 0f) return 0f
        val aArea = (a[2] - a[0]) * (a[3] - a[1])
        val bArea = (b[2] - b[0]) * (b[3] - b[1])
        return interArea / (aArea + bArea - interArea)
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
                    byteBuffer.putFloat(r / 127.5f - 1.0f)
                    byteBuffer.putFloat(g / 127.5f - 1.0f)
                    byteBuffer.putFloat(b / 127.5f - 1.0f)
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
        val MODEL_PATH: String get() = BuildConfig.TFLITE_MODEL_PATH
        // COCO-trained TF model zoo models use class 1 for person (0 = background).
        // MediaPipe / 0-indexed COCO models use class 0. Adjust if detections are wrong.
        const val PERSON_CLASS_ID = 0
        private const val NMS_IOU_THRESHOLD = 0.5f
        private const val TAG = "TFLiteDetector"

        private fun loadModelFile(context: Context, path: String): MappedByteBuffer {
            val descriptor = context.assets.openFd(path)
            FileInputStream(descriptor.fileDescriptor).use { input ->
                val channel = input.channel
                return channel.map(FileChannel.MapMode.READ_ONLY, descriptor.startOffset, descriptor.declaredLength)
            }
        }
    }
}
