package edu.spbstu.gait.data

import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import edu.spbstu.gait.domain.Acceleration
import edu.spbstu.gait.domain.Accelerometer
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.flow.callbackFlow

internal class AccelerometerUnavailable : IllegalStateException()

internal class AndroidAccelerometer(private val sensors: SensorManager) : Accelerometer {
    override fun samples() = callbackFlow {
        val sensor = sensors.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)
            ?: throw AccelerometerUnavailable()
        val listener = object : SensorEventListener {
            override fun onSensorChanged(event: SensorEvent) {
                trySend(Acceleration(event.timestamp, event.values.copyOf(3)))
            }

            override fun onAccuracyChanged(sensor: Sensor, accuracy: Int) = Unit
        }
        if (!sensors.registerListener(listener, sensor, 50_000)) throw AccelerometerUnavailable()
        awaitClose { sensors.unregisterListener(listener) }
    }
}
