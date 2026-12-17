package edu.spbstu.gait.data

import edu.spbstu.gait.domain.Accelerometer
import edu.spbstu.gait.domain.RecordingDiagnostics
import edu.spbstu.gait.domain.RecordingSummary
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.flow
import okio.FileSystem
import okio.Path
import okio.buffer
import okio.use
import kotlin.time.Clock
import kotlin.uuid.ExperimentalUuidApi
import kotlin.uuid.Uuid

internal data class RecordedCsv(val path: Path, val summary: RecordingSummary? = null)

internal class CsvRecordings(private val directory: Path, private val accelerometer: Accelerometer) {
    private val files = FileSystem.SYSTEM
    private val latest = MutableStateFlow(
        files.listOrNull(directory)?.filter { it.name.endsWith(".csv") }
            ?.maxByOrNull { it.name }?.let { RecordedCsv(it) }
    )
    val saved = latest.asStateFlow()

    @OptIn(ExperimentalUuidApi::class)
    fun record() = flow<RecordingSummary> {
        files.createDirectories(directory)
        val name = "gait-${Clock.System.now().toEpochMilliseconds()}-${Uuid.random()}"
        val partial = directory / "$name.partial"
        val output = directory / "$name.csv"
        val diagnostics = RecordingDiagnostics()
        var complete = false
        try {
            files.sink(partial).buffer().use { csv ->
                csv.writeUtf8("timestamp_ns,ax_m_s2,ay_m_s2,az_m_s2\n")
                emit(diagnostics.summary)
                accelerometer.samples().collect { sample ->
                    val (x, y, z) = sample.axes
                    csv.writeUtf8("${sample.nanos},$x,$y,$z\n")
                    val windowReady = diagnostics.add(sample)
                    if (diagnostics.summary.samples % 20 == 0 || windowReady) emit(diagnostics.summary)
                }
            }
            complete = true
        } catch (cancelled: CancellationException) {
            complete = true
            throw cancelled
        } finally {
            val summary = diagnostics.summary
            if (complete && summary.samples > 0) {
                files.atomicMove(partial, output)
                latest.value = RecordedCsv(output, summary)
            } else {
                files.delete(partial)
            }
        }
    }
}
