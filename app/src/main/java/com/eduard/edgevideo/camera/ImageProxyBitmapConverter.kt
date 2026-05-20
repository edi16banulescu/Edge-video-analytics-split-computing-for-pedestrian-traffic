package com.eduard.edgevideo.camera

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.ImageFormat
import android.graphics.Rect
import android.graphics.YuvImage
import androidx.camera.core.ImageProxy
import java.io.ByteArrayOutputStream

object ImageProxyBitmapConverter {
    fun toBitmap(image: ImageProxy): Bitmap {
        val yBuffer = image.planes[0].buffer
        val uBuffer = image.planes[1].buffer
        val vBuffer = image.planes[2].buffer

        val ySize = yBuffer.remaining()
        val nv21 = ByteArray(image.width * image.height * 3 / 2)
        yBuffer.get(nv21, 0, ySize)

        if (image.planes[1].pixelStride == 2) {
            // Semi-planar (most Android devices): vBuffer already contains interleaved VU data
            val vBytes = ByteArray(vBuffer.remaining()).also { vBuffer.get(it) }
            System.arraycopy(vBytes, 0, nv21, ySize, vBytes.size.coerceAtMost(nv21.size - ySize))
        } else {
            // Fully planar (rare): interleave V and U manually
            val vBytes = ByteArray(vBuffer.remaining()).also { vBuffer.get(it) }
            val uBytes = ByteArray(uBuffer.remaining()).also { uBuffer.get(it) }
            var offset = ySize
            for (i in vBytes.indices) {
                if (offset < nv21.size) nv21[offset++] = vBytes[i]
                if (i < uBytes.size && offset < nv21.size) nv21[offset++] = uBytes[i]
            }
        }

        val yuvImage = YuvImage(nv21, ImageFormat.NV21, image.width, image.height, null)
        val out = ByteArrayOutputStream()
        yuvImage.compressToJpeg(Rect(0, 0, image.width, image.height), 80, out)
        return BitmapFactory.decodeByteArray(out.toByteArray(), 0, out.size())
    }
}

