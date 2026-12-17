package edu.spbstu.gait.domain

internal data class RecordingSummary(
    val samples: Int = 0,
    val gaps: Int = 0,
    val maxGapMs: Double = 0.0,
    val duplicateTimestamps: Int = 0,
    val clockResets: Int = 0,
    val invalidSamples: Int = 0,
    val windows: Int = 0,
    val measuredHz: Double? = null,
)

internal class RecordingDiagnostics {
    private val buffer = GaitWindow()
    private var previous: Long? = null
    private var totalIntervals = 0
    private var intervalTime = 0L
    var summary = RecordingSummary()
        private set

    fun add(sample: Acceleration): Boolean {
        val delta = previous?.let { sample.nanos - it }
        val invalid = sample.axes.any { !it.isFinite() }
        val gap = delta != null && delta > GaitWindow.MAX_GAP
        if (invalid) {
            previous = null
        } else {
            if (delta != null && delta in 1..GaitWindow.MAX_GAP) {
                totalIntervals++
                intervalTime += delta
            }
            previous = sample.nanos
        }
        val windowReady = buffer.add(sample) != null
        summary = RecordingSummary(
            samples = summary.samples + 1,
            gaps = summary.gaps + if (gap) 1 else 0,
            maxGapMs = maxOf(summary.maxGapMs, if (delta != null && gap) delta / 1e6 else 0.0),
            duplicateTimestamps = summary.duplicateTimestamps + if (delta == 0L) 1 else 0,
            clockResets = summary.clockResets + if (delta != null && delta < 0) 1 else 0,
            invalidSamples = summary.invalidSamples + if (invalid) 1 else 0,
            windows = summary.windows + if (windowReady) 1 else 0,
            measuredHz = if (intervalTime > 0) totalIntervals * 1e9 / intervalTime else null,
        )
        return windowReady
    }
}
