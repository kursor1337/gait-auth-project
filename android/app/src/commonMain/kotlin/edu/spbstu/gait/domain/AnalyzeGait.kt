package edu.spbstu.gait.domain

import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlin.time.measureTimedValue

internal data class Acceleration(val nanos: Long, val axes: FloatArray)

internal interface Accelerometer {
    fun samples(): Flow<Acceleration>
}

internal interface GaitModel : AutoCloseable {
    val threshold: Double
    fun score(window: Array<FloatArray>): Float
}

internal data class GaitDecision(val score: Float, val threshold: Double, val milliseconds: Double) {
    val accepted: Boolean get() = score.toDouble() >= threshold
}

internal data class GaitUpdate(val samples: Int, val decision: GaitDecision? = null)

internal class AnalyzeGait(
    private val accelerometer: Accelerometer,
    private val openModel: suspend () -> GaitModel,
) {
    operator fun invoke(): Flow<GaitUpdate> = flow {
        openModel().use { model ->
            val buffer = GaitWindow()
            emit(GaitUpdate(0))
            accelerometer.samples().collect { sample ->
                val window = buffer.add(sample)
                val decision = window?.let {
                    val (score, duration) = measureTimedValue { model.score(it) }
                    GaitDecision(score, model.threshold, duration.inWholeNanoseconds / 1e6)
                }
                emit(GaitUpdate(buffer.count, decision))
            }
        }
    }
}
