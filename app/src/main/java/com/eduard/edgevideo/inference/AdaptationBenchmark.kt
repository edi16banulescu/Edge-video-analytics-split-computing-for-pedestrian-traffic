package com.eduard.edgevideo.inference

import android.graphics.Bitmap
import android.util.Log
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

/**
 * Static adaptation benchmark.
 *
 * Runs [rounds] synthetic frames through both the on-device detector and the
 * split detector, then returns which path had the lower median total latency.
 *
 * "Static" means the decision is made once at startup and held for the entire
 * session — it is not updated frame-by-frame.
 *
 * Median is used instead of mean to dampen JIT / GC spikes on the first few frames.
 */
object AdaptationBenchmark {

    private const val TAG = "AdaptationBenchmark"
    private const val WARMUP = 2   // frames run but not counted
    private const val ROUNDS = 5   // frames counted per path

    data class BenchmarkResult(
        val useSplitMode: Boolean,
        val onDeviceMedianMs: Long,
        val splitMedianMs: Long,
        val reason: String,
    )

    suspend fun run(
        onDevice: TFLitePersonDetector,
        split: SplitPersonDetector,
    ): BenchmarkResult = withContext(Dispatchers.IO) {
        val probe = Bitmap.createBitmap(300, 300, Bitmap.Config.ARGB_8888)

        Log.i(TAG, "Starting adaptation benchmark (warmup=$WARMUP rounds=$ROUNDS)…")

        // Warm up both paths so JIT / TFLite initialisation doesn't skew results
        repeat(WARMUP) {
            onDevice.detect(probe)
            split.detect(probe)
        }

        val onDeviceTimes = LongArray(ROUNDS)
        val splitTimes    = LongArray(ROUNDS)

        repeat(ROUNDS) { i ->
            val od = onDevice.detect(probe)
            onDeviceTimes[i] = od.latencyMs

            val sp = split.detect(probe)
            splitTimes[i] = sp.latencyMs  // headMs + networkRttMs
        }

        val onDeviceMedian = median(onDeviceTimes)
        val splitMedian    = median(splitTimes)

        Log.i(TAG, "on-device median=${onDeviceMedian}ms  split median=${splitMedian}ms")
        onDeviceTimes.forEachIndexed { i, v -> Log.d(TAG, "  on_device[$i]=${v}ms") }
        splitTimes.forEachIndexed    { i, v -> Log.d(TAG, "  split[$i]=${v}ms") }

        val useSplit = splitMedian < onDeviceMedian
        val reason = if (useSplit) {
            "split (${splitMedian}ms) faster than on-device (${onDeviceMedian}ms)"
        } else {
            "on-device (${onDeviceMedian}ms) faster than split (${splitMedian}ms)"
        }

        Log.i(TAG, "Decision → ${if (useSplit) "SPLIT" else "ON-DEVICE"} — $reason")

        BenchmarkResult(
            useSplitMode       = useSplit,
            onDeviceMedianMs   = onDeviceMedian,
            splitMedianMs      = splitMedian,
            reason             = reason,
        )
    }

    private fun median(values: LongArray): Long {
        val sorted = values.sorted()
        val mid = sorted.size / 2
        return if (sorted.size % 2 == 0) (sorted[mid - 1] + sorted[mid]) / 2
        else sorted[mid]
    }
}
