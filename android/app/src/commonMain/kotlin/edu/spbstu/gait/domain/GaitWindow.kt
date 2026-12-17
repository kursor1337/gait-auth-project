package edu.spbstu.gait.domain

import kotlin.math.sqrt

/** Resampling and SciPy-compatible preprocessing for the exported model. */
internal class GaitWindow {
    private val samples = Array(SIZE) { DoubleArray(3) }
    private val previous = FloatArray(3)
    private var previousTime: Long? = null
    private var nextTime = 0L
    var count = 0
        private set

    fun add(sample: Acceleration): Array<FloatArray>? {
        val (time, axes) = sample
        if (axes.any { !it.isFinite() }) {
            previousTime = null
            count = 0
            return null
        }
        val lastTime = previousTime
        if (time == lastTime) return null
        val anchor = if (lastTime == null || time < lastTime || time - lastTime > MAX_GAP) {
            count = 0
            nextTime = time
            axes.copyInto(previous)
            time
        } else {
            lastTime
        }

        var result: Array<FloatArray>? = null
        while (nextTime <= time) {
            val fraction = if (time == anchor) 0.0 else (nextTime - anchor).toDouble() / (time - anchor)
            for (axis in 0..2) {
                samples[count][axis] = previous[axis] + fraction * (axes[axis].toDouble() - previous[axis])
            }
            count++
            nextTime += PERIOD
            if (count == SIZE) {
                result = preprocess(samples)
                for (index in 0 until SIZE - STRIDE) samples[index + STRIDE].copyInto(samples[index])
                count -= STRIDE
            }
        }
        previousTime = time
        axes.copyInto(previous)
        return result
    }

    companion object {
        const val SIZE = 200
        private const val STRIDE = 100
        private const val PERIOD = 50_000_000L
        const val MAX_GAP = 150_000_000L
        private const val PAD = 15
        // SciPy butter(4, 8 / 10) and lfilter_zi, matching the WISDM export.
        private val b = doubleArrayOf(0.43284664499029174, 1.731386579961167,
            2.5970798699417506, 1.731386579961167, 0.43284664499029174)
        private val a = doubleArrayOf(1.0, 2.3695130071820376, 2.3139884144158804,
            1.0546654058785676, 0.18737949236818494)
        private val zi = doubleArrayOf(0.56715335500970787, 1.2052797822305776,
            0.92218832670470663, 0.24546715262210686)

        fun preprocess(samples: Array<DoubleArray>): Array<FloatArray> {
            val window = Array(SIZE) { FloatArray(3) }
            for (axis in 0..2) {
                val padded = DoubleArray(SIZE + 2 * PAD)
                for (index in 0 until SIZE) padded[PAD + index] = samples[index][axis]
                for (index in 0 until PAD) {
                    padded[PAD - 1 - index] = 2 * samples[0][axis] - samples[index + 1][axis]
                    padded[PAD + SIZE + index] = 2 * samples[SIZE - 1][axis] - samples[SIZE - 2 - index][axis]
                }
                filter(padded)
                padded.reverse()
                filter(padded)
                padded.reverse()
                val range = PAD until PAD + SIZE
                val mean = range.sumOf { padded[it] } / SIZE
                val variance = range.sumOf {
                    val centered = padded[it] - mean
                    centered * centered
                } / SIZE
                val scale = sqrt(variance) + 1e-8
                for (index in 0 until SIZE) {
                    window[index][axis] = ((padded[PAD + index] - mean) / scale).toFloat()
                }
            }
            return window
        }

        private fun filter(input: DoubleArray) {
            val state = DoubleArray(zi.size) { zi[it] * input[0] }
            for (index in input.indices) {
                val sample = input[index]
                val result = b[0] * sample + state[0]
                for (j in 0 until state.lastIndex) {
                    state[j] = b[j + 1] * sample + state[j + 1] - a[j + 1] * result
                }
                state[state.lastIndex] = b.last() * sample - a.last() * result
                input[index] = result
            }
        }
    }
}
