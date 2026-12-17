package edu.spbstu.gait.data

import edu.spbstu.gait.domain.Acceleration
import edu.spbstu.gait.domain.Accelerometer
import kotlinx.cinterop.ExperimentalForeignApi
import kotlinx.cinterop.useContents
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.flow.callbackFlow
import platform.CoreMotion.CMMotionManager
import platform.Foundation.NSOperationQueue
import kotlin.math.roundToLong

internal class AccelerometerUnavailable : IllegalStateException()

@OptIn(ExperimentalForeignApi::class)
internal class CoreMotionAccelerometer : Accelerometer {
    override fun samples() = callbackFlow {
        val motion = CMMotionManager()
        if (!motion.accelerometerAvailable) throw AccelerometerUnavailable()
        val queue = NSOperationQueue().apply { maxConcurrentOperationCount = 1 }
        motion.accelerometerUpdateInterval = 0.05
        motion.startAccelerometerUpdatesToQueue(queue) { measurement, error ->
            if (error != null) {
                close(AccelerometerUnavailable())
            } else if (measurement != null) {
                // Match Android's specific-force convention and m/s² units.
                val axes = measurement.acceleration.useContents {
                    floatArrayOf((-x * 9.80665).toFloat(), (-y * 9.80665).toFloat(), (-z * 9.80665).toFloat())
                }
                trySend(Acceleration((measurement.timestamp * 1e9).roundToLong(), axes))
            }
        }
        awaitClose {
            motion.stopAccelerometerUpdates()
            queue.cancelAllOperations()
        }
    }
}
